"""Step 6 - LLM Relevance Scoring.

Sends each cluster's member keywords (no volumes) to an LLM and asks it to
score relevance, search intent, and target audience for a UK estate and
letting agency blog. Results are cached by cluster_hash, which is itself a
content hash of the cluster's members (see Step 5) - so a cluster whose
membership changes automatically gets a new cache key and is rescored,
with no separate "did this change" check needed.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd
import requests

from content_gap_pipeline.config import SCORING
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

REQUIRED_CLUSTERS_COLUMNS = [
    "topic_id", "cluster_hash", "label", "combined_volume", "member_count", "avg_difficulty",
]
REQUIRED_MEMBERS_COLUMNS = [
    "topic_id", "cluster_hash", "normalised_keyword", "keyword", "volume",
    "difficulty", "source", "ranking_url",
]
SCORE_FIELDS = ["relevance", "intent", "audience"]
VALID_INTENTS = {"informational", "commercial", "transactional"}
VALID_AUDIENCES = {"landlord", "tenant", "buyer", "seller", "general"}

PROMPT_TEMPLATE = """You are the SEO lead for a UK estate and letting agency.
Below are keyword clusters. For each cluster, return:
- relevance: integer 1-10 (how useful is this topic for a landlord, tenant,
  buyer or seller audience on an estate agency blog)
- intent: one of [informational, commercial, transactional]
- audience: one of [landlord, tenant, buyer, seller, general]

Return JSON only. No preamble. No explanation.
Format: [{"cluster_hash": "...", "relevance": 8, "intent": "informational",
"audience": "landlord"}, ...]

Clusters:
{batch}"""


class LLMCallError(RuntimeError):
    """Raised when a provider call fails or returns an unparsable response."""


def build_batch_prompt(batch: Sequence[dict]) -> str:
    """Fill the prompt template with a JSON array of {cluster_hash, keywords}.

    Uses a plain string replace (not str.format) because the prompt's own
    example JSON contains literal curly braces.
    """
    batch_json = json.dumps(list(batch), ensure_ascii=False)
    return PROMPT_TEMPLATE.replace("{batch}", batch_json)


def _parse_llm_json(content: str) -> list[dict]:
    """Parse the LLM's response text as a JSON array, tolerating a markdown
    code fence around it even though the prompt asks for JSON only."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```\s*$", "", text)
        text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMCallError(
            f"Could not parse LLM response as JSON: {exc}. Raw response (first 300 chars): {content[:300]!r}"
        ) from exc
    if not isinstance(data, list):
        raise LLMCallError(f"Expected a JSON array from the LLM, got {type(data).__name__}")
    return data


def _post_chat_completion(
    base_url: str, api_key: str, model: str, prompt: str, temperature: float, timeout: int
) -> requests.Response:
    """POST a chat completion request. Network-level failures (connection
    refused, DNS failure, timeout - e.g. an unreachable local Omniroute
    endpoint) are raised as LLMCallError, same as an HTTP error status, so
    callers only need to handle one exception type."""
    try:
        return requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        raise LLMCallError(f"Request to {base_url} failed: {exc}") from exc


def _extract_content(response: requests.Response, provider_name: str) -> str:
    try:
        return response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise LLMCallError(
            f"{provider_name} returned an unexpected response shape: {response.text[:300]!r}"
        ) from exc


def call_llm_with_fallback(prompt: str, temperature: float, timeout: int) -> tuple[str, str]:
    """Send `prompt` to Groq; on HTTP 429 wait SCORING.rate_limit_retry_wait_seconds
    and retry once; if still 429, fall back to Omniroute. Shared by any step
    using "Groq primary, Omniroute fallback on 429" (Steps 6 and 10).

    Returns (raw_content_string, provider_name_used). Raises LLMCallError on
    any non-recoverable HTTP status, network failure, or missing config.
    """
    if not SCORING.groq_api_key:
        raise LLMCallError("GROQ_API_KEY is not set")

    response = _post_chat_completion(
        SCORING.groq_base_url, SCORING.groq_api_key, SCORING.groq_model, prompt, temperature, timeout,
    )

    if response.status_code == 429:
        logger.warning(
            "Groq rate-limited (429); waiting %ss and retrying once", SCORING.rate_limit_retry_wait_seconds
        )
        time.sleep(SCORING.rate_limit_retry_wait_seconds)
        response = _post_chat_completion(
            SCORING.groq_base_url, SCORING.groq_api_key, SCORING.groq_model, prompt, temperature, timeout,
        )

    if response.status_code == 429:
        logger.warning("Groq still rate-limited after retry; falling back to Omniroute")
        if not SCORING.omniroute_api_key or not SCORING.omniroute_base_url:
            raise LLMCallError(
                "Groq is rate-limited and Omniroute fallback is not configured "
                "(set OMNIROUTE_API_KEY and OMNIROUTE_BASE_URL)"
            )
        omni_response = _post_chat_completion(
            SCORING.omniroute_base_url, SCORING.omniroute_api_key, SCORING.omniroute_model, prompt, temperature, timeout,
        )
        if omni_response.status_code != 200:
            raise LLMCallError(
                f"Omniroute returned HTTP {omni_response.status_code}: {omni_response.text[:300]}"
            )
        return _extract_content(omni_response, "Omniroute"), "omniroute"

    if response.status_code != 200:
        raise LLMCallError(f"Groq returned HTTP {response.status_code}: {response.text[:300]}")

    return _extract_content(response, "Groq"), "groq"


def score_batch(batch: Sequence[dict]) -> tuple[list[dict], str]:
    """Score one batch of {cluster_hash, keywords} dicts.

    Returns (parsed_results, provider_name_used).
    """
    prompt = build_batch_prompt(batch)
    content, provider = call_llm_with_fallback(prompt, SCORING.temperature, SCORING.request_timeout_seconds)
    return _parse_llm_json(content), provider


def _normalize_score(item: dict) -> dict:
    """Coerce/validate one LLM-returned score dict; logs but does not drop
    values that fall outside the expected enums."""
    relevance = item.get("relevance")
    try:
        relevance = int(relevance)
    except (TypeError, ValueError):
        logger.warning("Non-integer relevance for cluster_hash=%s: %r", item.get("cluster_hash"), relevance)

    intent = str(item.get("intent", "")).strip().lower()
    if intent not in VALID_INTENTS:
        logger.warning("Unexpected intent value for cluster_hash=%s: %r", item.get("cluster_hash"), intent)

    audience = str(item.get("audience", "")).strip().lower()
    if audience not in VALID_AUDIENCES:
        logger.warning("Unexpected audience value for cluster_hash=%s: %r", item.get("cluster_hash"), audience)

    return {"relevance": relevance, "intent": intent, "audience": audience}


def _load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read scoring cache at %s (%s); starting a fresh cache", path, exc)
        return {}


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def _load_csv(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Step 5 output at {path} but it does not exist. Run Step 5 "
            f"(content_gap_pipeline.cluster_keywords) first."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_scoring(
    clusters_csv: Optional[Path] = None,
    members_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 5's cluster CSVs, score every un-cached cluster via LLM,
    write scored_clusters_{date}.csv, and return the scored DataFrame."""
    run_date = run_date or date.today()
    output_dir = output_dir or SCORING.output_dir
    cache_path = cache_path or SCORING.cache_path
    clusters_csv = clusters_csv or (SCORING.clusters_dir / f"clusters_{run_date.isoformat()}.csv")
    members_csv = members_csv or (SCORING.clusters_dir / f"cluster_members_{run_date.isoformat()}.csv")

    clusters_df = _load_csv(clusters_csv, REQUIRED_CLUSTERS_COLUMNS)
    members_df = _load_csv(members_csv, REQUIRED_MEMBERS_COLUMNS)
    logger.info("Loaded %d clusters, %d members", len(clusters_df), len(members_df))

    cache = _load_cache(cache_path)

    keywords_by_hash = (
        members_df.dropna(subset=["keyword"]).groupby("cluster_hash")["keyword"].apply(list).to_dict()
    )

    cache_hits: list[str] = []
    to_score: list[dict] = []
    for cluster_hash in clusters_df["cluster_hash"]:
        if cluster_hash in cache:
            cache_hits.append(cluster_hash)
        else:
            to_score.append({"cluster_hash": cluster_hash, "keywords": keywords_by_hash.get(cluster_hash, [])})

    logger.info("%d clusters already cached, %d need scoring", len(cache_hits), len(to_score))

    scored: dict[str, dict] = {}
    failed_hashes: set[str] = set()

    for batch_number, start in enumerate(range(0, len(to_score), SCORING.batch_size), start=1):
        batch = to_score[start:start + SCORING.batch_size]
        batch_hashes = {c["cluster_hash"] for c in batch}

        try:
            results, provider = score_batch(batch)
        except LLMCallError as exc:
            logger.error("Batch %d failed: %s", batch_number, exc)
            print(f"Batch {batch_number}: FAILED ({exc})")
            failed_hashes |= batch_hashes
            continue

        matched_hashes: set[str] = set()
        for item in results:
            cluster_hash = item.get("cluster_hash")
            if cluster_hash not in batch_hashes:
                continue
            if cluster_hash in matched_hashes:
                logger.warning(
                    "Batch %d (%s): LLM returned more than one entry for cluster_hash=%s; "
                    "using the last one",
                    batch_number, provider, cluster_hash,
                )
            scored[cluster_hash] = _normalize_score(item)
            cache[cluster_hash] = scored[cluster_hash]
            matched_hashes.add(cluster_hash)

        missing = batch_hashes - matched_hashes
        if missing:
            logger.warning(
                "Batch %d (%s): LLM response missing %d of %d expected clusters",
                batch_number, provider, len(missing), len(batch),
            )
            failed_hashes |= missing

        matched = len(matched_hashes)
        print(f"Batch {batch_number}: provider={provider}, clusters scored={matched}/{len(batch)}")
        logger.info("Batch %d handled by %s: %d/%d clusters scored", batch_number, provider, matched, len(batch))

        _save_cache(cache_path, cache)  # incremental save so partial progress survives a crash

        if start + SCORING.batch_size < len(to_score):
            time.sleep(SCORING.batch_delay_seconds)

    for cluster_hash in cache_hits:
        scored[cluster_hash] = cache[cluster_hash]

    clusters_df = clusters_df.copy()
    for field in SCORE_FIELDS:
        clusters_df[field] = clusters_df["cluster_hash"].map(
            lambda h, field=field: scored.get(h, {}).get(field)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"scored_clusters_{run_date.isoformat()}.csv"
    clusters_df.to_csv(output_path, index=False)
    logger.info("Wrote %d scored clusters to %s", len(clusters_df), output_path)

    total_scored_via_llm = len(to_score) - len(failed_hashes)
    print(f"Total scored (LLM calls this run): {total_scored_via_llm}")
    print(f"Total from cache: {len(cache_hits)}")
    if failed_hashes:
        print(f"Total unscored (batch/provider failures): {len(failed_hashes)}")
    print("Total cost estimate: skipped (no provider pricing data configured)")
    print(f"Output written to: {output_path}")

    return clusters_df


if __name__ == "__main__":
    run_scoring()
