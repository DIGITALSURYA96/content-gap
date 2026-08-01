"""Source 2 – SEMrush Organic Positions (own domain).

Fetches our own domain's ranking keywords and filters to a configurable
position band (default: 11-30), which typically represents "page 2/3"
keywords worth refreshing to push toward page 1. The ranking URL is retained
so a later pipeline stage can match these keywords back to existing blog
content for "Refresh" recommendations.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from content_gap_pipeline.config import ORGANIC_POSITIONS
from content_gap_pipeline.logging_setup import get_logger
from content_gap_pipeline.sources.semrush_client import SemrushClient

logger = get_logger(__name__)

OUTPUT_COLUMNS = [
    "keyword",
    "position",
    "url",
    "search_volume",
    "keyword_difficulty",
    "search_intent",
]


def collect_organic_positions(
    my_domain: Optional[str] = None,
    position_range_min: Optional[int] = None,
    position_range_max: Optional[int] = None,
    client: Optional[SemrushClient] = None,
) -> pd.DataFrame:
    """Fetch our own domain's organic keywords ranking within a position band.

    Returns a DataFrame with keyword, position, url, search_volume,
    keyword_difficulty, and search_intent (when available).
    """
    my_domain = my_domain or ORGANIC_POSITIONS.my_domain
    position_range_min = (
        position_range_min
        if position_range_min is not None
        else ORGANIC_POSITIONS.position_range_min
    )
    position_range_max = (
        position_range_max
        if position_range_max is not None
        else ORGANIC_POSITIONS.position_range_max
    )

    if not my_domain:
        raise ValueError("my_domain is required (set MY_DOMAIN env var or pass explicitly)")

    client = client or SemrushClient()

    logger.info(
        "Fetching organic positions for domain=%s in range [%d, %d]",
        my_domain,
        position_range_min,
        position_range_max,
    )

    # Server-side filter to position < max+1 keeps payload size reasonable;
    # the lower bound is applied locally to avoid relying on multi-condition
    # SEMrush filter-chaining syntax.
    display_filter = f"+|Po|Lt|{position_range_max + 1}"
    df = client.domain_organic(
        domain=my_domain,
        display_limit=1000,
        display_filter=display_filter,
        max_records=50000,
    )

    if df.empty:
        logger.warning("No organic keywords returned for domain=%s", my_domain)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = df[
        (df["position"] >= position_range_min) & (df["position"] <= position_range_max)
    ].copy()

    df = df[[c for c in OUTPUT_COLUMNS if c in df.columns]]
    df = df.drop_duplicates(subset=["keyword", "url"])
    df = df.sort_values("search_volume", ascending=False, na_position="last")

    logger.info(
        "Found %d keywords in position range [%d, %d] for domain=%s",
        len(df),
        position_range_min,
        position_range_max,
        my_domain,
    )
    return df.reset_index(drop=True)
