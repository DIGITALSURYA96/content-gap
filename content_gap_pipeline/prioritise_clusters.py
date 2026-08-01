"""Step 9 - Prioritise clusters and select the top N.

Scores every surviving cluster from Step 8's coverage check with a simple
priority formula and returns the top N (config-driven, default 20). No
filtering, clustering, scoring, or coverage logic lives here.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from content_gap_pipeline.config import PRIORITY
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "topic_id", "cluster_hash", "label", "combined_volume", "member_count",
    "avg_difficulty", "relevance", "intent", "audience", "coverage_status",
    "similarity_score", "matched_url",
]
PRINT_TABLE_COLUMNS = [
    "label", "coverage_status", "combined_volume", "relevance", "avg_difficulty", "priority_score",
]


def compute_priority_score(row: pd.Series) -> float:
    """priority = (combined_volume x relevance) / avg_difficulty, x1.5 if
    coverage_status is the configured Refresh value.

    avg_difficulty is floored at PRIORITY.min_avg_difficulty so a zero or
    missing difficulty can't produce a division-by-zero / inf / NaN result.
    """
    combined_volume = row.get("combined_volume") or 0.0
    relevance = row.get("relevance") or 0.0
    avg_difficulty = row.get("avg_difficulty")

    if pd.isna(avg_difficulty) or avg_difficulty <= 0:
        logger.warning(
            "cluster_hash=%s has avg_difficulty=%r; flooring at %s to avoid divide-by-zero",
            row.get("cluster_hash"), avg_difficulty, PRIORITY.min_avg_difficulty,
        )
        avg_difficulty = PRIORITY.min_avg_difficulty
    avg_difficulty = max(avg_difficulty, PRIORITY.min_avg_difficulty)

    priority = (float(combined_volume) * float(relevance)) / float(avg_difficulty)
    if row.get("coverage_status") == PRIORITY.refresh_status_value:
        priority *= PRIORITY.refresh_multiplier
    return priority


def prioritise(df: pd.DataFrame, shortlist_size: Optional[int] = None) -> pd.DataFrame:
    """Apply the priority formula to every row, sort descending, and return
    the top `shortlist_size` (default PRIORITY.shortlist_size) rows with a
    new priority_score column."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    shortlist_size = shortlist_size if shortlist_size is not None else PRIORITY.shortlist_size

    result = df.copy()
    result["priority_score"] = result.apply(compute_priority_score, axis=1)
    result = result.sort_values("priority_score", ascending=False).reset_index(drop=True)
    return result.head(shortlist_size)


def _load_csv(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Step 8 output at {path} but it does not exist. Run Step 8 "
            f"(content_gap_pipeline.coverage_check) first."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def _print_table(df: pd.DataFrame) -> None:
    display = df[PRINT_TABLE_COLUMNS].copy()
    display.insert(0, "rank", range(1, len(display) + 1))
    display["priority_score"] = display["priority_score"].map(lambda v: f"{v:.1f}")
    print(display.to_string(index=False))


def run_prioritise(
    coverage_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    shortlist_size: Optional[int] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 8's coverage CSV, score and rank every cluster, write the
    top-N shortlist CSV, print it as a table, and return it."""
    run_date = run_date or date.today()
    output_dir = output_dir or PRIORITY.output_dir
    coverage_csv = coverage_csv or (PRIORITY.coverage_dir / f"coverage_{run_date.isoformat()}.csv")

    df = _load_csv(coverage_csv, REQUIRED_COLUMNS)
    logger.info("Loaded %d clusters from %s", len(df), coverage_csv)

    shortlist = prioritise(df, shortlist_size)
    logger.info("Selected top %d of %d clusters by priority_score", len(shortlist), len(df))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"shortlist_{run_date.isoformat()}.csv"
    shortlist.to_csv(output_path, index=False)
    logger.info("Wrote shortlist to %s", output_path)

    _print_table(shortlist)
    print(f"Output written to: {output_path}")

    return shortlist


if __name__ == "__main__":
    run_prioritise()
