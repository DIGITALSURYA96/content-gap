"""Step 4 - Filter.

Applies a fixed, ordered sequence of drop-rules to Step 3's merged keyword
dataset. Filtering only - no clustering, no scoring, no word-count or
volume-floor rules (those apply later, at cluster level).
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd
from nltk.stem import PorterStemmer

from content_gap_pipeline.config import FILTER
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

REQUIRED_INPUT_COLUMNS = [
    "normalised_keyword", "keyword", "volume", "difficulty", "source",
    "competitor_domain", "competitor_position", "competitor_count",
    "brand_position", "ranking_url",
]

FILTER_LOG_COLUMNS = ["stage", "in_count", "out_count", "dropped_count"]


def _mask_contains_any(series: pd.Series, patterns: Sequence[str]) -> pd.Series:
    """Boolean mask: True where the text contains any pattern as a whole
    phrase (word-boundary matched, with tolerance for a trailing plural 's',
    e.g. "estate agent" also matches "estate agents"). Plain substring
    matching would false-positive on cases like "property in" matching
    inside "property investment".
    """
    cleaned = [re.escape(p.strip().lower()) for p in patterns if p and p.strip()]
    if not cleaned:
        return pd.Series(False, index=series.index)
    combined = "|".join(rf"\b{p}s?\b" for p in cleaned)
    return series.fillna("").str.contains(combined, regex=True, case=False)


def _mask_street_suffix(series: pd.Series, suffixes: Sequence[str]) -> pd.Series:
    """Boolean mask: True where the LAST word of a multi-word keyword is a
    configured street/place suffix. A single-word keyword is never matched -
    with nothing preceding it, the word is a topic, not a suffix.
    """
    suffix_set = {s.strip().lower() for s in suffixes if s and s.strip()}

    def _is_match(text: object) -> bool:
        words = str(text).split()
        return len(words) >= 2 and words[-1] in suffix_set

    return series.fillna("").map(_is_match)


def _drop_duplicate_stems(df: pd.DataFrame, stemmer: PorterStemmer) -> pd.DataFrame:
    """Drop rows whose normalised_keyword stems to the same thing, keeping
    the first occurrence."""
    def _stem(text: object) -> str:
        return " ".join(stemmer.stem(w) for w in str(text).split())

    stems = df["normalised_keyword"].map(_stem)
    return df.loc[~stems.duplicated(keep="first")]


def _apply_stage(
    df: pd.DataFrame,
    stage: str,
    filter_func: Callable[[pd.DataFrame], pd.DataFrame],
    log_rows: list[dict],
) -> pd.DataFrame:
    in_count = len(df)
    result = filter_func(df)
    out_count = len(result)
    dropped = in_count - out_count
    logger.info("%s: in=%d out=%d dropped=%d", stage, in_count, out_count, dropped)
    log_rows.append(
        {"stage": stage, "in_count": in_count, "out_count": out_count, "dropped_count": dropped}
    )
    return result


def filter_keywords(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the six ordered filter stages over a merged-keywords DataFrame.

    Returns (filtered_df, filter_log_df). Does not read or write any files.
    """
    missing = set(REQUIRED_INPUT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    log_rows: list[dict] = []
    stemmer = PorterStemmer()
    result = df.copy()

    result = _apply_stage(
        result,
        "brand_and_competitor_terms",
        lambda d: d[~_mask_contains_any(d["normalised_keyword"], FILTER.brand_terms)],
        log_rows,
    )
    result = _apply_stage(
        result,
        "navigational_and_location",
        lambda d: d[
            ~(
                _mask_contains_any(d["normalised_keyword"], FILTER.navigational_patterns)
                | _mask_contains_any(d["normalised_keyword"], FILTER.location_terms)
            )
        ],
        log_rows,
    )
    result = _apply_stage(
        result,
        "postcodes",
        lambda d: d[~d["normalised_keyword"].fillna("").str.contains(FILTER.postcode_pattern, regex=True)],
        log_rows,
    )
    result = _apply_stage(
        result,
        "street_names",
        lambda d: d[~_mask_street_suffix(d["normalised_keyword"], FILTER.street_suffixes)],
        log_rows,
    )
    result = _apply_stage(
        result,
        "volume_ceiling",
        lambda d: d[~(d["volume"] > FILTER.volume_ceiling)],
        log_rows,
    )
    result = _apply_stage(
        result,
        "duplicate_stems",
        lambda d: _drop_duplicate_stems(d, stemmer),
        log_rows,
    )

    filter_log = pd.DataFrame(log_rows, columns=FILTER_LOG_COLUMNS)
    return result.reset_index(drop=True), filter_log


def _load_csv(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Step 3 output at {path} but it does not exist. Run Step 3 "
            f"(content_gap_pipeline.merge_keywords) first."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def run_filter(
    input_csv: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    run_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load Step 3's merged-keywords CSV, filter it, write both outputs, and
    return the filtered DataFrame."""
    run_date = run_date or date.today()
    output_dir = output_dir or FILTER.output_dir
    input_csv = input_csv or (FILTER.merged_keywords_dir / f"merged_keywords_{run_date.isoformat()}.csv")

    df = _load_csv(input_csv, REQUIRED_INPUT_COLUMNS)
    logger.info("Loaded merged keywords: %d rows from %s", len(df), input_csv)

    filtered, filter_log = filter_keywords(df)

    output_dir.mkdir(parents=True, exist_ok=True)
    filtered_path = output_dir / f"filtered_keywords_{run_date.isoformat()}.csv"
    log_path = output_dir / f"filter_log_{run_date.isoformat()}.csv"
    filtered.to_csv(filtered_path, index=False)
    filter_log.to_csv(log_path, index=False)
    logger.info("Wrote %d filtered rows to %s", len(filtered), filtered_path)
    logger.info("Wrote filter log to %s", log_path)

    print(filter_log.to_string(index=False))
    print(f"Filtered rows written to: {filtered_path}")
    print(f"Filter log written to: {log_path}")

    if len(filtered) < FILTER.min_survivors_warning:
        warning = (
            f"WARNING: only {len(filtered)} rows survived filtering "
            f"(< {FILTER.min_survivors_warning}) - a filter may be too aggressive."
        )
        logger.warning(warning)
        print(warning)

    return filtered


if __name__ == "__main__":
    run_filter()
