"""Source 1 – SEMrush Keyword Gap.

Identifies keywords where one or more competitor domains rank well but our
own domain either does not rank at all or ranks worse than a configured
threshold.

Approach
--------
SEMrush's bulk "Domain vs. Domain" comparison endpoint uses a fairly opaque
boolean-filter query format and does not directly expose an "absent or worse
than position N" comparison mode. Instead, this module composes the gap from
two well-documented "Domain Organic" (domain_organic) calls:

  1. For each competitor domain, fetch keywords ranked at position <=
     `competitor_max_position`.
  2. Fetch our own domain's full organic keyword set once and build a
     keyword -> position lookup.
  3. For every competitor keyword, keep it only if our domain's position for
     that keyword is missing (we don't rank) or greater than
     `my_domain_min_gap_position`.

This keeps the comparison logic transparent, testable, and independent of
SEMrush's internal gap-report semantics.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from content_gap_pipeline.config import KEYWORD_GAP
from content_gap_pipeline.logging_setup import get_logger
from content_gap_pipeline.sources.semrush_client import SemrushClient

logger = get_logger(__name__)

OUTPUT_COLUMNS = [
    "keyword",
    "search_volume",
    "keyword_difficulty",
    "competitor_domain",
    "competitor_position",
    "search_intent",
]


def _fetch_my_domain_position_lookup(
    client: SemrushClient, my_domain: str
) -> dict[str, float]:
    """Return {keyword: best_position} for every keyword our domain ranks for."""
    logger.info("Fetching full organic keyword set for own domain=%s", my_domain)
    df = client.domain_organic(domain=my_domain, display_limit=1000, max_records=50000)
    if df.empty:
        logger.warning("No organic keywords found for own domain=%s", my_domain)
        return {}

    # A domain can rank multiple URLs for the same keyword; keep the best position.
    best = df.groupby("keyword")["position"].min()
    return best.to_dict()


def _fetch_competitor_ranked_keywords(
    client: SemrushClient, competitor_domain: str, max_position: int
) -> pd.DataFrame:
    """Return keywords where `competitor_domain` ranks at <= max_position."""
    logger.info(
        "Fetching keywords for competitor=%s at position <= %d",
        competitor_domain,
        max_position,
    )
    display_filter = f"+|Po|Lt|{max_position + 1}"
    df = client.domain_organic(
        domain=competitor_domain,
        display_limit=1000,
        display_filter=display_filter,
        max_records=50000,
    )
    if df.empty:
        logger.warning("No ranked keywords found for competitor=%s", competitor_domain)
        return df

    # Belt-and-braces local filter in case the server-side filter isn't honored.
    df = df[df["position"] <= max_position].copy()
    return df


def collect_keyword_gap(
    my_domain: Optional[str] = None,
    competitor_domains: Optional[list[str]] = None,
    competitor_max_position: Optional[int] = None,
    my_domain_min_gap_position: Optional[int] = None,
    client: Optional[SemrushClient] = None,
) -> pd.DataFrame:
    """Build the keyword gap dataset described in the pipeline spec.

    Returns a DataFrame with one row per (keyword, competitor_domain) gap,
    including keyword, search_volume, keyword_difficulty, competitor_domain,
    competitor_position, and search_intent (when available).
    """
    my_domain = my_domain or KEYWORD_GAP.my_domain
    competitor_domains = competitor_domains or KEYWORD_GAP.competitor_domains
    competitor_max_position = (
        competitor_max_position
        if competitor_max_position is not None
        else KEYWORD_GAP.competitor_max_position
    )
    my_domain_min_gap_position = (
        my_domain_min_gap_position
        if my_domain_min_gap_position is not None
        else KEYWORD_GAP.my_domain_min_gap_position
    )

    if not my_domain:
        raise ValueError("my_domain is required (set MY_DOMAIN env var or pass explicitly)")
    if not competitor_domains:
        raise ValueError(
            "competitor_domains is required (set COMPETITOR_DOMAINS env var or pass explicitly)"
        )

    client = client or SemrushClient()

    my_positions = _fetch_my_domain_position_lookup(client, my_domain)

    gap_rows: list[pd.DataFrame] = []
    for competitor_domain in competitor_domains:
        try:
            competitor_df = _fetch_competitor_ranked_keywords(
                client, competitor_domain, competitor_max_position
            )
        except Exception:
            logger.exception(
                "Skipping competitor=%s after repeated failures", competitor_domain
            )
            continue

        if competitor_df.empty:
            continue

        competitor_df["my_position"] = competitor_df["keyword"].map(my_positions)
        gap_mask = competitor_df["my_position"].isna() | (
            competitor_df["my_position"] > my_domain_min_gap_position
        )
        gap_df = competitor_df[gap_mask].copy()
        gap_df["competitor_domain"] = competitor_domain
        gap_df = gap_df.rename(columns={"position": "competitor_position"})
        gap_rows.append(gap_df)

        logger.info(
            "competitor=%s: %d ranked keywords, %d are gaps for %s",
            competitor_domain,
            len(competitor_df),
            len(gap_df),
            my_domain,
        )

    if not gap_rows:
        logger.warning("No keyword gaps found across any competitor domain")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    result = pd.concat(gap_rows, ignore_index=True)
    result = result.drop_duplicates(subset=["keyword", "competitor_domain"])
    result = result[[c for c in OUTPUT_COLUMNS if c in result.columns]]
    result = result.sort_values("search_volume", ascending=False, na_position="last")
    return result.reset_index(drop=True)
