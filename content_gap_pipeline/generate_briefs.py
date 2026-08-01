"""Step 10 - Brief Generation.

For each of Step 9's shortlisted clusters, asks an LLM to generate a content
brief (article title + H2 subtopics, each assigned one member keyword), then
joins each assigned keyword back to the cluster's real member data to attach
a verified primary_keyword/primary_volume. Flags (but does not drop) any
primary_keyword claimed by more than one brief.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from content_gap_pipeline.config import BRIEF
from content_gap_pipeline.logging_setup import get_logger
from content_gap_pipeline.merge_keywords import normalize_keyword
from content_gap_pipeline.score_clusters import LLMCallError, call_llm_with_fallback

logger = get_logger(__name__)

REQUIRED_SHORTLIST_COLUMNS = [
    "topic_id", "cluster_hash", "label", "combined_volume", "member_count",
    "avg_difficulty", "relevance", "intent", "audience", "coverage_status",
    "similarity_score", "matched_url", "priority_score",
]
REQUIRED_MEMBERS_COLUMNS = [
    "topic_id", "cluster_hash", "normalised_keyword", "keyword", "volume",
    "difficulty", "source", "ranking_url",
]
OUTPUT_COLUMNS = ["cluster_id", "topic", "section_order", "subtopic", "primary_keyword", "primary_volume"]

PROMPT_TEMPLATE = """You are the SEO lead for a UK estate and letting agency.
Below is a keyword cluster. Generate a content brief.

Cluster label: {label}
Member keywords: {keywords}

Return JSON only. No preamble. No explanation.
Format:
{
  "topic": "article title under 65 characters",
  "subtopics": [
    {
      "subtopic": "H2 text",
      "assigned_keyword": "one keyword from the member list"
    }
  ]
}

Rules:
- 5 to 8 subtopics.
- Every assigned_keyword must come from the member keywords list.
- Do not invent keywords.
- Do not include search volumes."""


def build_brief_prompt(label: str, keywords: Sequence[str]) -> str:
    """Fill the prompt template via plain string replace (not str.format) -
    the template's own JSON example contains literal curly braces."""
    return PROMPT_TEMPLATE.replace("{label}", str(label)).replace("{keywords}", ", ".join(keywords))


def _parse_brief_json(content: str) -> dict:
    """Parse the LLM's response as a single JSON object, tolerating a
    markdown code fence even though the prompt asks for JSON only."""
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
    if not isinstance(data, dict):
        raise LLMCallError(f"Expected a JSON object from the LLM, got {type(data).__name__}")
    if "topic" not in data or "subtopics" not in data:
        raise LLMCallError(f"LLM response missing 'topic' or 'subtopics' key: {str(data)[:300]}")
    if not isinstance(data["subtopics"], list):
        raise LLMCallError(f"'subtopics' is not a list: {str(data['subtopics'])[:300]}")

    n = len(data["subtopics"])
    if not (BRIEF.min_subtopics <= n <= BRIEF.max_subtopics):
        logger.warning(
            "Brief for %r has %d subtopics, outside the expected [%d, %d] range",
            data.get("topic"), n, BRIEF.min_subtopics, BRIEF.max_subtopics,
        )
    return data


def generate_brief(label: str, keywords: Sequence[str]) -> tuple[dict, str]:
    """Call the LLM (Groq, falling back to Omniroute on repeated 429 - see
    score_clusters.call_llm_with_fallback) for one cluster's brief.
    Returns (brief_dict, provider_name_used).
    """
    prompt = build_brief_prompt(label, keywords)
    content, provider = call_llm_with_fallback(prompt, BRIEF.temperature, BRIEF.request_timeout_seconds)
    return _parse_brief_json(content), provider


def join_primary_keyword(
    assigned_keyword: str, cluster_members: pd.DataFrame
) -> tuple[Optional[str], Optional[float]]:
    """Match `assigned_keyword` (normalised) against this cluster's members
    (also normalised, same lowercase/punctuation/article-stripping rules as
    Step 3's join). Returns the highest-volume match's (original keyword,
    volume), or (None, None) if nothing in this cluster matches - the brief
    row is still kept, per the brief.
    """
    target = normalize_keyword(assigned_keyword)
    if not target:
        return None, None
    matches = cluster_members[cluster_members["_normalised_keyword_for_join"] == target]
    if matches.empty:
        return None, None
    if matches["volume"].notna().any():
        best = matches.loc[matches["volume"].idxmax()]
    else:
        best = matches.iloc[0]
    return best["keyword"], best["volume"]


def check_cannibalisation(briefs_df: pd.DataFrame) -> list[dict]:
    """Group by primary_keyword (ignoring blanks) across every generated
    brief; a primary_keyword claimed by subtopics in more than one cluster
    is cannibalisation - flagged, never dropped."""
    non_blank = briefs_df[briefs_df["primary_keyword"].notna() & (briefs_df["primary_keyword"] != "")]
    warnings: list[dict] = []
    for keyword, group in non_blank.groupby("primary_keyword"):
        cluster_ids = sorted(str(c) for c in group["cluster_id"].unique())
        if len(cluster_ids) > 1:
            warnings.append({"primary_keyword": keyword, "cluster_ids": cluster_ids})
    return warnings


def _load_csv(path: Path, required_columns: Sequence[str], step_hint: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected {step_hint} output at {path} but it does not exist.")
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_generate_briefs(
    shortlist_csv: Optional[Path] = None,
    cluster_members_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 9's shortlist + Step 5's cluster members, generate one LLM
    brief per shortlisted cluster, join primary keyword/volume per subtopic,
    check for cannibalisation, write briefs_{date}.csv, and return it."""
    run_date = run_date or date.today()
    output_dir = output_dir or BRIEF.output_dir
    shortlist_csv = shortlist_csv or (BRIEF.shortlist_dir / f"shortlist_{run_date.isoformat()}.csv")
    cluster_members_csv = cluster_members_csv or (BRIEF.cluster_members_dir / f"cluster_members_{run_date.isoformat()}.csv")

    shortlist_df = _load_csv(shortlist_csv, REQUIRED_SHORTLIST_COLUMNS, "Step 9 (prioritise_clusters)")
    members_df = _load_csv(cluster_members_csv, REQUIRED_MEMBERS_COLUMNS, "Step 5 (cluster_keywords)")
    logger.info("Loaded %d shortlisted clusters, %d members", len(shortlist_df), len(members_df))

    members_df = members_df.copy()
    members_df["_normalised_keyword_for_join"] = members_df["keyword"].map(normalize_keyword)

    rows: list[dict] = []
    briefs_generated = 0
    total = len(shortlist_df)

    for i, cluster_row in enumerate(shortlist_df.itertuples(), start=1):
        cluster_id = cluster_row.topic_id
        cluster_hash = cluster_row.cluster_hash
        label = cluster_row.label
        cluster_members = members_df[members_df["cluster_hash"] == cluster_hash]
        keywords = cluster_members["keyword"].dropna().tolist()

        try:
            brief, provider = generate_brief(label, keywords)
        except LLMCallError as exc:
            logger.error("Brief generation failed for cluster_id=%s (%r): %s", cluster_id, label, exc)
            print(f"Cluster {i}/{total} ({label}): FAILED ({exc})")
            continue

        topic = brief.get("topic", "")
        for section_order, subtopic_item in enumerate(brief.get("subtopics", []), start=1):
            assigned_keyword = subtopic_item.get("assigned_keyword", "")
            primary_keyword, primary_volume = join_primary_keyword(assigned_keyword, cluster_members)
            rows.append(
                {
                    "cluster_id": cluster_id,
                    "topic": topic,
                    "section_order": section_order,
                    "subtopic": subtopic_item.get("subtopic", ""),
                    "primary_keyword": primary_keyword,
                    "primary_volume": primary_volume,
                }
            )

        briefs_generated += 1
        n_subtopics = len(brief.get("subtopics", []))
        print(f"Cluster {i}/{total} ({label}): provider={provider}, subtopics={n_subtopics}")
        logger.info("Cluster %s (%s) handled by %s: %d subtopics", cluster_id, label, provider, n_subtopics)

        if i < total:
            time.sleep(BRIEF.call_delay_seconds)

    briefs_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

    cannibalisation_warnings = check_cannibalisation(briefs_df)
    for warning in cannibalisation_warnings:
        logger.warning(
            "Cannibalisation: primary_keyword=%r claimed by clusters %s",
            warning["primary_keyword"], warning["cluster_ids"],
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"briefs_{run_date.isoformat()}.csv"
    # Default (QUOTE_MINIMAL) quoting, same as csv.writer's default.
    briefs_df.to_csv(output_path, index=False)
    logger.info("Wrote %d brief rows (%d clusters) to %s", len(briefs_df), briefs_generated, output_path)

    print(f"Briefs generated: {briefs_generated}/{total}")
    if cannibalisation_warnings:
        print(f"Cannibalisation warnings: {len(cannibalisation_warnings)}")
        for warning in cannibalisation_warnings:
            print(f"  - {warning['primary_keyword']!r} claimed by clusters {warning['cluster_ids']}")
    else:
        print("Cannibalisation warnings: none")
    print(f"Output written to: {output_path}")

    return briefs_df


if __name__ == "__main__":
    run_generate_briefs()
