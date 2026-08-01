"""Step 8 - Coverage Check.

Compares each scored cluster against the existing blog corpus by embedding
similarity, and classifies it as Covered (drop - already have this topic),
Refresh (close match - update the matched post), or New (write fresh
content). A cluster with any own-domain-ranking ("positions") member is
always forced to Refresh, since we're already ranking for it regardless of
how similar our blog copy reads to the cluster label.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from content_gap_pipeline.cluster_keywords import embed_keywords
from content_gap_pipeline.config import COVERAGE
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

REQUIRED_SCORED_COLUMNS = [
    "topic_id", "cluster_hash", "label", "combined_volume", "member_count",
    "avg_difficulty", "relevance", "intent", "audience",
]
REQUIRED_MEMBERS_COLUMNS = [
    "topic_id", "cluster_hash", "normalised_keyword", "keyword", "volume",
    "difficulty", "source", "ranking_url",
]
OUTPUT_EXTRA_COLUMNS = ["coverage_status", "similarity_score", "matched_url"]


def _combine_blog_text(title: object, h1: object, body: object, body_chars: int) -> str:
    """title + h1 + first `body_chars` characters of the body, space-joined."""
    title = "" if pd.isna(title) else str(title)
    h1 = "" if pd.isna(h1) else str(h1)
    body = "" if pd.isna(body) else str(body)
    return f"{title} {h1} {body[:body_chars]}".strip()


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _load_json(path: Path, what: str) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read %s at %s (%s); starting fresh", what, path, exc)
        return {}


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_npy(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        return np.load(path)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read cached blog embeddings at %s (%s); will re-embed everything", path, exc)
        return None


def _save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def embed_blog_corpus(
    blog_df: pd.DataFrame,
    embeddings_path: Optional[Path] = None,
    index_path: Optional[Path] = None,
) -> tuple[np.ndarray, list[str]]:
    """Embed each blog post's title+h1+body, reusing cached embeddings for
    posts whose combined text is unchanged since the last run (matched by
    url + content hash). Returns (embeddings in blog_df row order, urls).

    Cache paths default to COVERAGE's configured locations but can be
    overridden explicitly (e.g. by tests) so callers don't have to touch the
    real project's cache files.
    """
    embeddings_path = embeddings_path or COVERAGE.blog_embeddings_path
    index_path = index_path or COVERAGE.blog_embeddings_index_path

    urls = blog_df["url"].astype(str).tolist()
    if not urls:
        return np.empty((0, 0), dtype=np.float32), []

    texts = [
        _combine_blog_text(row.get("title"), row.get("h1"), row.get(COVERAGE.blog_body_column), COVERAGE.blog_body_chars)
        for _, row in blog_df.iterrows()
    ]
    hashes = [_content_hash(t) for t in texts]

    index = _load_json(index_path, "blog embeddings index")
    old_array = _load_npy(embeddings_path)

    cached_vectors: list[Optional[np.ndarray]] = [None] * len(texts)
    to_embed_positions: list[int] = []
    to_embed_texts: list[str] = []

    for i, (url, content_hash) in enumerate(zip(urls, hashes)):
        entry = index.get(url)
        if (
            entry is not None
            and entry.get("content_hash") == content_hash
            and old_array is not None
            and 0 <= entry.get("row", -1) < len(old_array)
        ):
            cached_vectors[i] = old_array[entry["row"]]
        else:
            to_embed_positions.append(i)
            to_embed_texts.append(texts[i])

    reused = len(texts) - len(to_embed_texts)
    if to_embed_texts:
        fresh = embed_keywords(to_embed_texts, model_name=COVERAGE.embedding_model_name)
        for pos, vec in zip(to_embed_positions, fresh):
            cached_vectors[pos] = vec

    embeddings = np.vstack(cached_vectors)

    new_index = {url: {"content_hash": h, "row": i} for i, (url, h) in enumerate(zip(urls, hashes))}
    _save_npy(embeddings_path, embeddings)
    _save_json(index_path, new_index)

    logger.info("Blog embeddings: %d reused from cache, %d freshly embedded", reused, len(to_embed_texts))
    return embeddings, urls


def embed_cluster_labels(
    clusters_df: pd.DataFrame, cache_path: Optional[Path] = None
) -> dict[str, np.ndarray]:
    """One embedding per cluster (its label), reusing a cache keyed by
    cluster_hash - which is itself a content hash of the cluster's members
    (Step 5), so a changed cluster gets a new hash and is embedded fresh
    automatically, with no separate "did this change" check needed.

    `cache_path` defaults to COVERAGE's configured location but can be
    overridden explicitly (e.g. by tests).
    """
    cache_path = cache_path or COVERAGE.cluster_embeddings_cache_path
    cache = _load_json(cache_path, "cluster embeddings cache")

    result: dict[str, np.ndarray] = {}
    to_embed_hashes: list[str] = []
    to_embed_labels: list[str] = []

    for _, row in clusters_df.iterrows():
        cluster_hash = row["cluster_hash"]
        if cluster_hash in cache:
            result[cluster_hash] = np.array(cache[cluster_hash], dtype=np.float32)
        else:
            to_embed_hashes.append(cluster_hash)
            to_embed_labels.append(str(row["label"]))

    reused = len(clusters_df) - len(to_embed_labels)
    if to_embed_labels:
        fresh = embed_keywords(to_embed_labels, model_name=COVERAGE.embedding_model_name)
        for cluster_hash, vec in zip(to_embed_hashes, fresh):
            result[cluster_hash] = vec
            cache[cluster_hash] = vec.tolist()
        _save_json(cache_path, cache)

    logger.info("Cluster label embeddings: %d reused from cache, %d freshly embedded", reused, len(to_embed_labels))
    return result


def compute_similarity_and_match(
    cluster_embeddings: dict[str, np.ndarray], blog_embeddings: np.ndarray, blog_urls: list[str]
) -> dict[str, tuple[float, Optional[str]]]:
    """cluster_hash -> (max cosine similarity against the blog corpus, matched url)."""
    if blog_embeddings.shape[0] == 0:
        return {cluster_hash: (0.0, None) for cluster_hash in cluster_embeddings}

    results: dict[str, tuple[float, Optional[str]]] = {}
    for cluster_hash, vec in cluster_embeddings.items():
        similarities = cosine_similarity(vec.reshape(1, -1), blog_embeddings)[0]
        best_idx = int(np.argmax(similarities))
        results[cluster_hash] = (float(similarities[best_idx]), blog_urls[best_idx])
    return results


def classify_coverage(similarity: float, covered_threshold: float, refresh_threshold: float) -> str:
    """> covered_threshold -> Covered; refresh_threshold..covered_threshold
    (inclusive) -> Refresh; below refresh_threshold -> New."""
    if similarity > covered_threshold:
        return "Covered"
    if similarity >= refresh_threshold:
        return "Refresh"
    return "New"


def positions_override_map(members_df: pd.DataFrame) -> dict[str, Optional[str]]:
    """cluster_hash -> matched_url for every cluster with >=1 member sourced
    from 'positions' (we already rank for it, regardless of similarity
    score). The url is the highest-volume such member's ranking_url, or None
    if none of them have one (the override to Refresh still applies).
    """
    positions_members = members_df[members_df["source"] == "positions"]
    if positions_members.empty:
        return {}

    result: dict[str, Optional[str]] = {}
    for cluster_hash, group in positions_members.groupby("cluster_hash"):
        with_url = group.dropna(subset=["ranking_url"])
        if with_url.empty:
            result[cluster_hash] = None
        elif with_url["volume"].notna().any():
            result[cluster_hash] = with_url.loc[with_url["volume"].idxmax(), "ranking_url"]
        else:
            result[cluster_hash] = with_url["ranking_url"].iloc[0]
    return result


def _load_csv(path: Path, required_columns: Sequence[str], step_hint: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected {step_hint} output at {path} but it does not exist.")
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_coverage_check(
    scored_clusters_csv: Optional[Path] = None,
    cluster_members_csv: Optional[Path] = None,
    blog_corpus_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    blog_embeddings_path: Optional[Path] = None,
    blog_embeddings_index_path: Optional[Path] = None,
    cluster_embeddings_cache_path: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 6's scored clusters + Step 5's members + the blog corpus,
    classify each cluster's coverage, drop Covered rows, write
    coverage_{date}.csv, and return the surviving DataFrame.

    The three embedding-cache paths default to COVERAGE's configured
    locations but can be overridden (e.g. by tests) so callers don't have to
    touch the real project's cache files.
    """
    run_date = run_date or date.today()
    output_dir = output_dir or COVERAGE.output_dir
    scored_clusters_csv = scored_clusters_csv or (COVERAGE.scored_clusters_dir / f"scored_clusters_{run_date.isoformat()}.csv")
    cluster_members_csv = cluster_members_csv or (COVERAGE.cluster_members_dir / f"cluster_members_{run_date.isoformat()}.csv")
    blog_corpus_csv = blog_corpus_csv or COVERAGE.blog_corpus_csv

    clusters_df = _load_csv(scored_clusters_csv, REQUIRED_SCORED_COLUMNS, "Step 6 (score_clusters)")
    members_df = _load_csv(cluster_members_csv, REQUIRED_MEMBERS_COLUMNS, "Step 5 (cluster_keywords)")
    blog_df = _load_csv(blog_corpus_csv, ["url", "title", "h1", COVERAGE.blog_body_column], "Step 2 (blog crawl)")
    logger.info("Loaded %d scored clusters, %d members, %d blog posts", len(clusters_df), len(members_df), len(blog_df))

    blog_embeddings, blog_urls = embed_blog_corpus(blog_df, blog_embeddings_path, blog_embeddings_index_path)
    cluster_embeddings = embed_cluster_labels(clusters_df, cluster_embeddings_cache_path)
    similarity_map = compute_similarity_and_match(cluster_embeddings, blog_embeddings, blog_urls)

    clusters_df = clusters_df.copy()
    clusters_df["similarity_score"] = clusters_df["cluster_hash"].map(
        lambda h: similarity_map.get(h, (0.0, None))[0]
    )
    clusters_df["coverage_status"] = clusters_df["similarity_score"].map(
        lambda s: classify_coverage(s, COVERAGE.covered_threshold, COVERAGE.refresh_threshold)
    )
    # matched_url is only meaningful for a genuine Refresh match (the brief
    # says "attach matched_url" for Refresh specifically) - leaving it blank
    # for New would otherwise misleadingly imply a close match that isn't there.
    clusters_df["matched_url"] = [
        similarity_map.get(h, (0.0, None))[1] if status == "Refresh" else None
        for h, status in zip(clusters_df["cluster_hash"], clusters_df["coverage_status"])
    ]

    override_map = positions_override_map(members_df)
    overridden = 0
    for cluster_hash, matched_url in override_map.items():
        mask = clusters_df["cluster_hash"] == cluster_hash
        if not mask.any():
            continue
        clusters_df.loc[mask, "coverage_status"] = "Refresh"
        if matched_url is not None:
            clusters_df.loc[mask, "matched_url"] = matched_url
        overridden += 1

    total_in = len(clusters_df)
    status_counts = clusters_df["coverage_status"].value_counts()
    covered_count = int(status_counts.get("Covered", 0))
    refresh_count = int(status_counts.get("Refresh", 0))
    new_count = int(status_counts.get("New", 0))
    logger.info(
        "Coverage: Covered=%d Refresh=%d New=%d (positions overrides applied=%d)",
        covered_count, refresh_count, new_count, overridden,
    )

    result = clusters_df[clusters_df["coverage_status"] != "Covered"].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"coverage_{run_date.isoformat()}.csv"
    result.to_csv(output_path, index=False)
    logger.info("Wrote %d rows (Covered dropped) to %s", len(result), output_path)

    print(f"Total clusters in: {total_in}")
    print(f"Covered: {covered_count}")
    print(f"Refresh: {refresh_count}")
    print(f"New: {new_count}")
    print(f"Output written to: {output_path}")

    return result


if __name__ == "__main__":
    run_coverage_check()
