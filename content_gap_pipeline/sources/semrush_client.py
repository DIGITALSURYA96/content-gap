"""Low-level SEMrush API client.

Wraps the SEMrush "Analytics" REST API (https://api.semrush.com/) with:
  * API-key auth via environment variable (never hard-coded)
  * Rate limiting (configurable requests/second)
  * Retry with exponential backoff on transient errors (HTTP 5xx, timeouts,
    connection errors)
  * Parsing of SEMrush's semicolon-delimited CSV responses into DataFrames
  * Pagination helper for reports that exceed a single page of results

NOTE on export columns: SEMrush's available export columns and their exact
codes can change between API versions / subscription plans. The column codes
used as defaults below (Ph, Po, Nq, Cp, Co, Nr, Td, Kd, Ur, Ic, Do) reflect
the documented "Domain Organic" report as of this writing. If your account
returns a "column not supported" error, check the current SEMrush API docs
for your plan and adjust `DEFAULT_ORGANIC_COLUMNS` in this module.
"""
from __future__ import annotations

import io
import time
from typing import Optional

import pandas as pd
import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from content_gap_pipeline.config import SEMRUSH
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

BASE_URL = "https://api.semrush.com/"

# Default export columns for the "domain_organic" (Organic Positions) report.
# Ph=Keyword, Po=Position, Nq=Search Volume, Cp=CPC, Co=Competition,
# Nr=Number of Results, Td=Trend, Kd=Keyword Difficulty, Ur=URL,
# Ic=Search Intent (may be unavailable on some plans/regions), Do=Domain
DEFAULT_ORGANIC_COLUMNS = "Ph,Po,Nq,Cp,Co,Nr,Td,Kd,Ur,Ic,Do"

# Columns to fall back to if the account/plan rejects the intent column ("Ic").
FALLBACK_ORGANIC_COLUMNS = "Ph,Po,Nq,Cp,Co,Nr,Td,Kd,Ur,Do"

# Friendly names for SEMrush's CSV column headers, applied after parsing.
# NOTE: the API returns full header names (e.g. "Keyword", "Position"), not
# the short codes used in the export_columns request parameter (e.g. "Ph",
# "Po") - confirmed against live responses.
COLUMN_RENAME_MAP = {
    "Keyword": "keyword",
    "Position": "position",
    "Search Volume": "search_volume",
    "CPC": "cpc",
    "Competition": "competition",
    "Number of Results": "number_of_results",
    "Trends": "trend",
    "Keyword Difficulty": "keyword_difficulty",
    "Url": "url",
    "Search Intent": "search_intent",
    "Domain": "domain",
}


class SemrushAPIError(RuntimeError):
    """Raised when SEMrush returns an application-level error payload."""


class SemrushClient:
    """Thin, rate-limited, retrying wrapper around the SEMrush Analytics API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        database: Optional[str] = None,
        requests_per_second: Optional[float] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        self.api_key = api_key or SEMRUSH.api_key
        if not self.api_key:
            raise ValueError(
                "SEMRUSH_API_KEY is not set. Add it to your environment or .env file."
            )
        self.database = database or SEMRUSH.database
        self.min_interval = 1.0 / (requests_per_second or SEMRUSH.requests_per_second)
        self.timeout_seconds = timeout_seconds or SEMRUSH.timeout_seconds
        self._session = requests.Session()
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        """Enforce the configured requests-per-second rate limit."""
        elapsed = time.monotonic() - self._last_request_ts
        wait_for = self.min_interval - elapsed
        if wait_for > 0:
            time.sleep(wait_for)
        self._last_request_ts = time.monotonic()

    @retry(
        reraise=True,
        stop=stop_after_attempt(SEMRUSH.max_retries),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(
            (requests.exceptions.ConnectionError, requests.exceptions.Timeout, SemrushAPIError)
        ),
    )
    def _get(self, params: dict) -> str:
        """Issue a single rate-limited, retried GET request and return raw text."""
        self._throttle()
        query = {**params, "key": self.api_key}
        response = self._session.get(BASE_URL, params=query, timeout=self.timeout_seconds)

        if response.status_code >= 500:
            logger.warning("SEMrush server error %s, will retry", response.status_code)
            response.raise_for_status()

        if response.status_code == 429:
            logger.warning("SEMrush rate limit hit (429), backing off and retrying")
            raise SemrushAPIError("Rate limited by SEMrush (429)")

        response.raise_for_status()
        text = response.text

        if text.startswith("ERROR"):
            # SEMrush signals application errors (bad params, quota, invalid
            # domain, etc.) as plain-text "ERROR :: message" with HTTP 200.
            if "TOO MANY REQUESTS" in text.upper():
                raise SemrushAPIError(text.strip())
            raise SemrushAPIError(f"SEMrush API error: {text.strip()}")

        return text

    def _parse_csv(self, text: str) -> pd.DataFrame:
        if not text.strip():
            return pd.DataFrame()
        return pd.read_csv(io.StringIO(text), sep=";")

    def domain_organic(
        self,
        domain: str,
        display_limit: int = 1000,
        display_filter: Optional[str] = None,
        export_columns: str = DEFAULT_ORGANIC_COLUMNS,
        max_records: int = 20000,
    ) -> pd.DataFrame:
        """Fetch organic ranking keywords for a domain (Domain Organic report).

        Paginates automatically (via display_offset) until `max_records` is
        reached or the API returns fewer rows than requested, whichever comes
        first.

        SEMrush requires display_offset < display_limit (HTTP 400 "ERROR 605"
        otherwise) and treats display_offset as "skip this many rows, then
        return rows up to display_limit" - i.e. both are measured from the
        start of the full ranked result set, not per-page. So page N is
        fetched with display_offset=N*page_size and
        display_limit=(N+1)*page_size (display_offset omitted on the first
        page), which returns exactly the next page_size rows.
        """
        page_size = min(display_limit, 1000)
        offset = 0
        frames: list[pd.DataFrame] = []
        columns = export_columns

        while offset < max_records:
            params = {
                "type": "domain_organic",
                "domain": domain,
                "database": self.database,
                "display_limit": offset + page_size,
                "export_columns": columns,
            }
            if offset > 0:
                params["display_offset"] = offset
            if display_filter:
                params["display_filter"] = display_filter

            try:
                text = self._get(params)
            except SemrushAPIError as exc:
                if "Ic" in columns and "COLUMN" in str(exc).upper():
                    logger.warning(
                        "Search intent column ('Ic') rejected for domain=%s; retrying "
                        "without it",
                        domain,
                    )
                    columns = FALLBACK_ORGANIC_COLUMNS
                    continue
                logger.error("Failed to fetch domain_organic for %s: %s", domain, exc)
                raise

            page_df = self._parse_csv(text)
            if page_df.empty:
                break

            frames.append(page_df)
            logger.info(
                "Fetched %d rows for domain=%s (offset=%d)", len(page_df), domain, offset
            )

            if len(page_df) < page_size:
                break
            offset += page_size

        if not frames:
            return pd.DataFrame()

        result = pd.concat(frames, ignore_index=True)
        result = result.rename(columns=COLUMN_RENAME_MAP)
        if "search_intent" not in result.columns:
            result["search_intent"] = pd.NA
        return result
