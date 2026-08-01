"""Step 5 - Cluster.

Groups Step 4's filtered keywords into semantic topic clusters using
sentence embeddings + agglomerative clustering, then assigns each cluster a
stable topic_id via a persisted registry (matched by centroid cosine
similarity) so the same real-world topic keeps its id across pipeline runs.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

from content_gap_pipeline.config import CLUSTER
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

REQUIRED_INPUT_COLUMNS = [
    "normalised_keyword", "keyword", "volume", "difficulty", "source",
    "competitor_domain", "competitor_position", "competitor_count",
    "brand_position", "ranking_url",
]
CLUSTERS_OUTPUT_COLUMNS = [
    "topic_id", "cluster_hash", "label", "combined_volume", "member_count", "avg_difficulty",
]
MEMBERS_OUTPUT_COLUMNS = [
    "topic_id", "cluster_hash", "normalised_keyword", "keyword", "volume",
    "difficulty", "source", "ranking_url",
]

_model_cache: dict[str, object] = {}


def _get_model(model_name: str):
    """Lazily load and cache the sentence-transformers model by name."""
    if model_name not in _model_cache:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s", model_name)
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def embed_keywords(keywords: Sequence[str], model_name: Optional[str] = None) -> np.ndarray:
    """Embed keyword strings into an (n_keywords, embedding_dim) float array."""
    model = _get_model(model_name or CLUSTER.embedding_model_name)
    return np.asarray(model.encode(list(keywords), show_progress_bar=False, convert_to_numpy=True))


def cluster_embeddings(
    embeddings: np.ndarray,
    distance_threshold: Optional[float] = None,
    linkage: Optional[str] = None,
) -> np.ndarray:
    """Agglomerative clustering on cosine distance, n_clusters=None.

    Returns an integer cluster label per row. A single embedding is always
    its own cluster (AgglomerativeClustering requires >= 2 samples).
    """
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)

    kwargs = dict(
        n_clusters=None,
        distance_threshold=distance_threshold if distance_threshold is not None else CLUSTER.distance_threshold,
        linkage=linkage or CLUSTER.linkage,
    )
    try:
        model = AgglomerativeClustering(metric="cosine", **kwargs)
    except TypeError:
        # scikit-learn < 1.2 used `affinity` instead of `metric`.
        model = AgglomerativeClustering(affinity="cosine", **kwargs)
    return model.fit_predict(embeddings)


def _cluster_hash(member_keywords: Sequence[str]) -> str:
    """Stable hash of the sorted set of member normalised_keywords."""
    joined = "|".join(sorted(member_keywords))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def _summarize_cluster(group: pd.DataFrame) -> dict:
    """Compute cluster_hash, combined_volume, member_count, avg_difficulty,
    and label (the highest-volume member's original keyword) for one
    cluster's member rows."""
    cluster_hash = _cluster_hash(group["normalised_keyword"].tolist())
    combined_volume = float(group["volume"].fillna(0).sum())
    member_count = int(len(group))
    avg_difficulty = group["difficulty"].mean()

    if group["volume"].notna().any():
        label = group.loc[group["volume"].idxmax(), "keyword"]
    else:
        label = group["keyword"].iloc[0]

    return {
        "cluster_hash": cluster_hash,
        "label": label,
        "combined_volume": combined_volume,
        "member_count": member_count,
        "avg_difficulty": avg_difficulty,
    }


def cluster_and_summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Embed, cluster, and summarize keywords. No file I/O, no topic registry.

    Returns (cluster_summaries_df, members_df, centroids) where members_df
    carries a cluster_hash column joining it to cluster_summaries_df, and
    centroids[i] is the mean embedding for cluster_summaries_df.iloc[i].
    """
    missing = set(REQUIRED_INPUT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    df = df.reset_index(drop=True)
    if df.empty:
        empty_clusters = pd.DataFrame(
            columns=["cluster_hash", "label", "combined_volume", "member_count", "avg_difficulty"]
        )
        empty_members = df.assign(cluster_hash=pd.Series(dtype="object"))
        return empty_clusters, empty_members, np.empty((0, 0))

    embeddings = embed_keywords(df["normalised_keyword"].tolist())
    cluster_labels = cluster_embeddings(embeddings)

    summaries: list[dict] = []
    centroids: list[np.ndarray] = []
    member_frames: list[pd.DataFrame] = []

    for cluster_label in sorted(set(cluster_labels)):
        row_positions = np.where(cluster_labels == cluster_label)[0]
        group = df.iloc[row_positions]
        summary = _summarize_cluster(group)
        summaries.append(summary)
        centroids.append(embeddings[row_positions].mean(axis=0))
        member_frames.append(group.assign(cluster_hash=summary["cluster_hash"]))

    cluster_summaries_df = pd.DataFrame(summaries)
    members_df = pd.concat(member_frames, ignore_index=True)
    centroids_arr = np.vstack(centroids)

    logger.info(
        "Embedded %d keywords into %d clusters (distance_threshold=%s, linkage=%s)",
        len(df), len(cluster_summaries_df), CLUSTER.distance_threshold, CLUSTER.linkage,
    )
    return cluster_summaries_df, members_df, centroids_arr


def _load_registry(path: Path) -> dict:
    if not path.exists():
        return {"topics": {}}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("topics", {})
        return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read topic registry at %s (%s); starting a fresh registry", path, exc)
        return {"topics": {}}


def _save_registry(path: Path, registry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def assign_topic_ids(
    cluster_summaries: list[dict],
    centroids: np.ndarray,
    registry: dict,
    similarity_threshold: Optional[float] = None,
    run_date: Optional[date] = None,
) -> list[dict]:
    """Match each cluster centroid against the registry (cosine similarity).

    Above `similarity_threshold` -> reuse the closest existing topic_id and
    update its stored centroid/last_seen. Otherwise mint a new uuid4 topic_id
    and add it to the registry. Mutates `registry["topics"]` in place; also
    returns `cluster_summaries` with a topic_id key added to each dict.
    """
    similarity_threshold = similarity_threshold if similarity_threshold is not None else CLUSTER.topic_similarity_threshold
    run_date = run_date or date.today()

    topics = registry.setdefault("topics", {})
    known_ids = list(topics.keys())
    known_centroids = (
        np.array([topics[tid]["centroid"] for tid in known_ids], dtype=np.float32)
        if known_ids
        else np.empty((0, centroids.shape[1] if centroids.size else 0), dtype=np.float32)
    )

    for i, summary in enumerate(cluster_summaries):
        centroid = np.asarray(centroids[i], dtype=np.float32)
        topic_id: Optional[str] = None

        if len(known_ids) > 0:
            similarities = cosine_similarity(centroid.reshape(1, -1), known_centroids)[0]
            best_idx = int(np.argmax(similarities))
            best_similarity = float(similarities[best_idx])
            if best_similarity > similarity_threshold:
                topic_id = known_ids[best_idx]

        if topic_id is None:
            topic_id = str(uuid.uuid4())
            topics[topic_id] = {
                "centroid": centroid.tolist(),
                "label": summary["label"],
                "first_seen": run_date.isoformat(),
                "last_seen": run_date.isoformat(),
            }
            known_ids.append(topic_id)
            known_centroids = (
                np.vstack([known_centroids, centroid.reshape(1, -1)])
                if known_centroids.size
                else centroid.reshape(1, -1)
            )
        else:
            topics[topic_id]["centroid"] = centroid.tolist()
            topics[topic_id]["label"] = summary["label"]
            topics[topic_id]["last_seen"] = run_date.isoformat()
            known_centroids[known_ids.index(topic_id)] = centroid

        summary["topic_id"] = topic_id

    return cluster_summaries


def _load_csv(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Step 4 output at {path} but it does not exist. Run Step 4 "
            f"(content_gap_pipeline.filter_keywords) first."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_cluster(
    input_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Step 4's filtered-keywords CSV, cluster it, assign topic ids,
    write both output CSVs and the updated registry, and return
    (cluster_summaries_df, members_df)."""
    run_date = run_date or date.today()
    output_dir = output_dir or CLUSTER.output_dir
    registry_path = registry_path or CLUSTER.topic_registry_path
    input_csv = input_csv or (CLUSTER.filtered_keywords_dir / f"filtered_keywords_{run_date.isoformat()}.csv")

    df = _load_csv(input_csv, REQUIRED_INPUT_COLUMNS)
    logger.info("Loaded filtered keywords: %d rows from %s", len(df), input_csv)

    cluster_summaries, members_df, centroids = cluster_and_summarize(df)
    total_before = len(cluster_summaries)
    print(f"Total clusters before volume drop: {total_before}")

    keep_mask = (cluster_summaries["combined_volume"] >= CLUSTER.min_combined_volume).to_numpy()
    dropped_hashes = set(cluster_summaries.loc[~keep_mask, "cluster_hash"])
    cluster_summaries = cluster_summaries.loc[keep_mask].reset_index(drop=True)
    centroids = centroids[keep_mask] if centroids.size else centroids
    members_df = members_df[~members_df["cluster_hash"].isin(dropped_hashes)].reset_index(drop=True)

    total_after = len(cluster_summaries)
    print(
        f"Total clusters after volume drop (combined_volume < {CLUSTER.min_combined_volume} dropped): {total_after}"
    )
    logger.info(
        "Clusters: %d before volume filter, %d after (dropped %d)",
        total_before, total_after, total_before - total_after,
    )

    registry = _load_registry(registry_path)
    summaries_list = assign_topic_ids(
        cluster_summaries.to_dict("records"), centroids, registry, run_date=run_date
    )
    _save_registry(registry_path, registry)
    logger.info("Saved topic registry (%d known topics) to %s", len(registry["topics"]), registry_path)

    cluster_summaries = pd.DataFrame(summaries_list)
    topic_by_hash = dict(zip(cluster_summaries["cluster_hash"], cluster_summaries["topic_id"]))
    members_df["topic_id"] = members_df["cluster_hash"].map(topic_by_hash)

    output_dir.mkdir(parents=True, exist_ok=True)
    clusters_path = output_dir / f"clusters_{run_date.isoformat()}.csv"
    members_path = output_dir / f"cluster_members_{run_date.isoformat()}.csv"

    cluster_summaries = cluster_summaries[CLUSTERS_OUTPUT_COLUMNS]
    members_df = members_df[MEMBERS_OUTPUT_COLUMNS]
    cluster_summaries.to_csv(clusters_path, index=False)
    members_df.to_csv(members_path, index=False)

    logger.info("Wrote %d clusters to %s", len(cluster_summaries), clusters_path)
    logger.info("Wrote %d cluster members to %s", len(members_df), members_path)

    print(f"Final cluster count: {len(cluster_summaries)}")
    print(f"Clusters written to: {clusters_path}")
    print(f"Cluster members written to: {members_path}")

    return cluster_summaries, members_df


if __name__ == "__main__":
    run_cluster()
