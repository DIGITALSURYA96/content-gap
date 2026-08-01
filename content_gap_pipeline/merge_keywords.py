"""Step 3 - Merge.

Combines the two SEMrush datasets from Step 2 (keyword_gap.csv and
organic_positions.csv) into one keyword-level dataset, joined on a
normalised form of the keyword string. This stage does not filter, cluster,
or score - every keyword from either input survives into the output.
"""
from __future__ import annotations

import re
import string
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from content_gap_pipeline.config import MERGE
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
_WHITESPACE_PATTERN = re.compile(r"\s+")

MERGE_OUTPUT_COLUMNS = [
    "normalised_keyword",
    "keyword",
    "volume",
    "difficulty",
    "source",
    "competitor_domain",
    "competitor_position",
    "competitor_count",
    "brand_position",
    "ranking_url",
]


def normalize_keyword(keyword: object, leading_articles: Sequence[str] = MERGE.leading_articles) -> str:
    """Normalise a keyword string for cross-dataset joining.

    Lowercases, strips punctuation, collapses whitespace, and drops a single
    leading article (a/an/the). This form is a join key only - the original
    keyword string is preserved separately in a different column.
    """
    if not isinstance(keyword, str):
        return ""
    text = keyword.strip().lower()
    text = text.translate(_PUNCTUATION_TABLE)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()

    words = text.split(" ") if text else []
    if words and words[0] in leading_articles:
        words = words[1:]
    return " ".join(words)


def add_normalized_keyword_column(
    df: pd.DataFrame,
    keyword_col: str = "keyword",
    leading_articles: Sequence[str] = MERGE.leading_articles,
) -> pd.DataFrame:
    """Return a copy of `df` with a normalised_keyword column added."""
    if keyword_col not in df.columns:
        raise ValueError(f"'{keyword_col}' column not found; have {list(df.columns)}")
    result = df.copy()
    result["normalised_keyword"] = result[keyword_col].map(
        lambda k: normalize_keyword(k, leading_articles)
    )
    return result


def collapse_gap_file(gap_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the keyword-gap dataset to one row per normalised_keyword.

    Where several competitors rank for the same normalised keyword, keeps
    the row with the best (lowest) competitor_position and adds
    competitor_count = number of distinct competitors that ranked for it.
    """
    required = {"normalised_keyword", "competitor_domain", "competitor_position"}
    missing = required - set(gap_df.columns)
    if missing:
        raise ValueError(f"keyword_gap data is missing required columns: {sorted(missing)}")

    if gap_df.empty:
        return gap_df.assign(competitor_count=pd.Series(dtype="Int64"))

    working = gap_df.dropna(subset=["normalised_keyword", "competitor_position"]).copy()
    if working.empty:
        return working.assign(competitor_count=pd.Series(dtype="Int64"))

    counts = (
        working.groupby("normalised_keyword")["competitor_domain"]
        .nunique()
        .rename("competitor_count")
    )
    best_idx = working.groupby("normalised_keyword")["competitor_position"].idxmin()
    collapsed = working.loc[best_idx].merge(counts, on="normalised_keyword", how="left")
    return collapsed.reset_index(drop=True)


def _coalesce(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Row-wise first-non-null across `columns`, in priority order.

    Columns absent from `df` are treated as entirely null rather than
    raising, so callers can list a column that only exists on one side of a
    merge.
    """
    result: Optional[pd.Series] = None
    for col in columns:
        series = df[col] if col in df.columns else pd.Series(pd.NA, index=df.index)
        result = series if result is None else result.where(result.notna(), series)
    if result is None:
        return pd.Series(pd.NA, index=df.index)
    return result


def _log_conflict_stats(merged: pd.DataFrame, label: str, gap_col: str, pos_col: str) -> None:
    """Log how many overlapping rows disagree on `label` and the largest gap.

    Purely informational - conflicting values are not corrected here.
    """
    if gap_col not in merged.columns or pos_col not in merged.columns:
        return
    both_mask = merged["_merge"] == "both"
    sub = merged.loc[both_mask, [gap_col, pos_col]].dropna()
    if sub.empty:
        logger.info("%s: no overlapping rows with values on both sides", label)
        return
    diffs = (sub[gap_col].astype(float) - sub[pos_col].astype(float)).abs()
    mismatches = diffs[diffs > 0]
    if mismatches.empty:
        logger.info("%s: %d overlapping rows, no mismatches", label, len(sub))
    else:
        logger.info(
            "%s: %d/%d overlapping rows mismatched between gap and positions files; "
            "largest discrepancy=%.2f (not corrected)",
            label,
            len(mismatches),
            len(sub),
            mismatches.max(),
        )


def merge_normalized_datasets(collapsed_gap_df: pd.DataFrame, positions_df: pd.DataFrame) -> pd.DataFrame:
    """Full outer join of the collapsed gap dataset and the positions dataset.

    Both inputs must already carry a normalised_keyword column. Returns the
    merged dataset with exactly the columns in MERGE_OUTPUT_COLUMNS.
    """
    gap_renamed = collapsed_gap_df.rename(
        columns={
            "keyword": "keyword_gap",
            "search_volume": "volume_gap",
            "keyword_difficulty": "difficulty_gap",
        }
    )
    pos_renamed = positions_df.rename(
        columns={
            "keyword": "keyword_pos",
            "search_volume": "volume_pos",
            "keyword_difficulty": "difficulty_pos",
            "position": "brand_position_pos",
            "url": "ranking_url_pos",
        }
    )

    merged = gap_renamed.merge(pos_renamed, on="normalised_keyword", how="outer", indicator=True)

    merged["keyword"] = _coalesce(merged, ["keyword_gap", "keyword_pos"])
    merged["volume"] = _coalesce(merged, ["volume_pos", "volume_gap"])
    merged["difficulty"] = _coalesce(merged, ["difficulty_pos", "difficulty_gap"])
    # brand_position/ranking_url only exist on the positions side today, but
    # listed generically (positions first) in case a future gap export adds
    # its own value - _coalesce no-ops on a column that isn't present.
    merged["brand_position"] = _coalesce(merged, ["brand_position_pos", "brand_position_gap"])
    merged["ranking_url"] = _coalesce(merged, ["ranking_url_pos", "ranking_url_gap"])
    merged["source"] = merged["_merge"].map({"left_only": "gap", "right_only": "positions", "both": "both"})

    _log_conflict_stats(merged, "volume", "volume_gap", "volume_pos")
    _log_conflict_stats(merged, "difficulty", "difficulty_gap", "difficulty_pos")

    for col in MERGE_OUTPUT_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA

    return merged[MERGE_OUTPUT_COLUMNS].reset_index(drop=True)


def _load_csv(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Step 2 output at {path} but it does not exist. Run Step 2 "
            f"(content_gap_pipeline.run_data_collection) first."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_merge(
    keyword_gap_csv: Optional[Path] = None,
    organic_positions_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 2's two CSVs, merge them, write the output CSV, and return it."""
    keyword_gap_csv = keyword_gap_csv or MERGE.keyword_gap_csv
    organic_positions_csv = organic_positions_csv or MERGE.organic_positions_csv
    output_dir = output_dir or MERGE.output_dir
    run_date = run_date or date.today()

    gap_df = _load_csv(
        keyword_gap_csv,
        required_columns=["keyword", "search_volume", "keyword_difficulty", "competitor_domain", "competitor_position"],
    )
    positions_df = _load_csv(
        organic_positions_csv,
        required_columns=["keyword", "position", "url", "search_volume", "keyword_difficulty"],
    )
    logger.info("Loaded keyword_gap: %d rows from %s", len(gap_df), keyword_gap_csv)
    logger.info("Loaded organic_positions: %d rows from %s", len(positions_df), organic_positions_csv)

    gap_norm = add_normalized_keyword_column(gap_df) if not gap_df.empty else gap_df.assign(
        normalised_keyword=pd.Series(dtype="object")
    )
    pos_norm = add_normalized_keyword_column(positions_df) if not positions_df.empty else positions_df.assign(
        normalised_keyword=pd.Series(dtype="object")
    )

    collapsed_gap = collapse_gap_file(gap_norm)
    logger.info(
        "Collapsed keyword_gap: %d rows -> %d rows (one per normalised_keyword)",
        len(gap_norm),
        len(collapsed_gap),
    )

    merged = merge_normalized_datasets(collapsed_gap, pos_norm)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"merged_keywords_{run_date.isoformat()}.csv"
    merged.to_csv(output_path, index=False)
    logger.info("Wrote %d merged rows to %s", len(merged), output_path)

    source_counts = merged["source"].value_counts().to_dict()
    print(f"Input rows: keyword_gap.csv={len(gap_df)}, organic_positions.csv={len(positions_df)}")
    print(f"Collapsed keyword_gap rows: {len(collapsed_gap)}")
    print(f"Final merged rows: {len(merged)}")
    print(
        "Source breakdown: gap={}, positions={}, both={}".format(
            source_counts.get("gap", 0), source_counts.get("positions", 0), source_counts.get("both", 0)
        )
    )
    print(f"Output written to: {output_path}")

    return merged


if __name__ == "__main__":
    run_merge()
