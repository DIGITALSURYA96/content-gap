"""Step 2 – Data Collection entrypoint.

Runs all three data sources and writes their outputs as CSV files to
data/output/. Each source is independent: a failure in one does not prevent
the others from running.

Usage:
    python -m content_gap_pipeline.run_data_collection
    python -m content_gap_pipeline.run_data_collection --sources gap positions
    python -m content_gap_pipeline.run_data_collection --force-refresh-cache
"""
from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd

from content_gap_pipeline.config import OUTPUT_DIR
from content_gap_pipeline.logging_setup import get_logger
from content_gap_pipeline.sources.blog_sitemap import collect_blog_sitemap_content
from content_gap_pipeline.sources.keyword_gap import collect_keyword_gap
from content_gap_pipeline.sources.organic_positions import collect_organic_positions

logger = get_logger(__name__)

KEYWORD_GAP_CSV = OUTPUT_DIR / "keyword_gap.csv"
ORGANIC_POSITIONS_CSV = OUTPUT_DIR / "organic_positions.csv"
BLOG_SITEMAP_CSV = OUTPUT_DIR / "blog_sitemap_content.csv"


def run_keyword_gap() -> Optional[pd.DataFrame]:
    logger.info("=== Source 1: SEMrush Keyword Gap ===")
    try:
        df = collect_keyword_gap()
    except Exception:
        logger.exception("Keyword gap collection failed")
        return None
    df.to_csv(KEYWORD_GAP_CSV, index=False)
    logger.info("Wrote %d rows to %s", len(df), KEYWORD_GAP_CSV)
    return df


def run_organic_positions() -> Optional[pd.DataFrame]:
    logger.info("=== Source 2: SEMrush Organic Positions ===")
    try:
        df = collect_organic_positions()
    except Exception:
        logger.exception("Organic positions collection failed")
        return None
    df.to_csv(ORGANIC_POSITIONS_CSV, index=False)
    logger.info("Wrote %d rows to %s", len(df), ORGANIC_POSITIONS_CSV)
    return df


def run_blog_sitemap(force_refresh: bool) -> Optional[pd.DataFrame]:
    logger.info("=== Source 3: Blog Sitemap Crawl ===")
    try:
        df = collect_blog_sitemap_content(force_refresh=force_refresh)
    except Exception:
        logger.exception("Blog sitemap collection failed")
        return None
    df.to_csv(BLOG_SITEMAP_CSV, index=False)
    logger.info("Wrote %d rows to %s", len(df), BLOG_SITEMAP_CSV)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2 - Data Collection")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["gap", "positions", "sitemap"],
        default=["gap", "positions", "sitemap"],
        help="Which sources to run (default: all three)",
    )
    parser.add_argument(
        "--force-refresh-cache",
        action="store_true",
        help="Ignore the blog page cache and re-crawl every URL",
    )
    args = parser.parse_args()

    if "gap" in args.sources:
        run_keyword_gap()
    if "positions" in args.sources:
        run_organic_positions()
    if "sitemap" in args.sources:
        run_blog_sitemap(force_refresh=args.force_refresh_cache)

    logger.info("Data collection stage complete. Outputs in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
