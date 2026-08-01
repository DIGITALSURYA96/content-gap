"""Source 3 – Blog Sitemap crawler.

Reads sitemap.xml (following sitemap-index files if present), extracts blog
post URLs, crawls each page, and pulls out title / H1 / first ~N words of
main body content while attempting to skip nav/footer/sidebar boilerplate.

Crawled pages are cached to disk by URL so re-running the pipeline does not
re-download pages that were already fetched.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.robotparser as robotparser
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import urlparse
from xml.etree import ElementTree

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from content_gap_pipeline.config import CACHE_DIR, SITEMAP
from content_gap_pipeline.logging_setup import get_logger

logger = get_logger(__name__)

SITEMAP_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
BOILERPLATE_TAGS = ["nav", "footer", "header", "aside", "script", "style", "noscript", "form"]
BOILERPLATE_HINTS = (
    "nav",
    "footer",
    "sidebar",
    "menu",
    "breadcrumb",
    "cookie",
    "newsletter",
    "share",
    "social",
    "comment",
    "advert",
    "skip-link",
    "screen-reader-text",
)

# Label tokens for a CMS-rendered post-meta row (date / categories / share
# button) that commonly appears as plain text right after the title, before
# the real article body. Page-builder markup (e.g. Elementor) often wraps
# these in non-semantic, auto-generated class names that can't be targeted
# reliably via DOM hints, so this is matched on the extracted text instead.
POST_META_START_LABEL = ("date", "posted")
POST_META_END_LABEL = "share"
POST_META_SEARCH_WINDOW_WORDS = 60

OUTPUT_COLUMNS = ["url", "title", "h1", "content_excerpt"]


def _cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.json"


def _load_from_cache(url: str) -> Optional[dict]:
    path = _cache_path(url)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cache file for %s is unreadable (%s); will re-crawl", url, exc)
        return None


def _save_to_cache(url: str, record: dict) -> None:
    path = _cache_path(url)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


class _RobotsCache:
    """Caches one robotparser per site so robots.txt is fetched once per host.

    Uses `requests` (with the configured crawler User-Agent) to fetch
    robots.txt instead of robotparser.read(), which issues its own bare
    urllib request with no custom headers - sites that 403 a UA-less
    request would otherwise cause robotparser to conservatively disallow
    the entire site, even when the real robots.txt permits crawling.
    """

    def __init__(self) -> None:
        self._parsers: dict[str, robotparser.RobotFileParser] = {}

    def can_fetch(self, url: str, user_agent: str) -> bool:
        if not SITEMAP.respect_robots_txt:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._parsers:
            rp = robotparser.RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            try:
                response = requests.get(
                    robots_url,
                    headers={"User-Agent": user_agent},
                    timeout=SITEMAP.request_timeout_seconds,
                )
                if response.status_code in (401, 403):
                    logger.warning("robots.txt for %s returned %s; disallowing all", origin, response.status_code)
                    rp.disallow_all = True
                elif response.status_code >= 400:
                    rp.allow_all = True
                else:
                    rp.parse(response.text.splitlines())
            except requests.RequestException as exc:
                logger.warning("Could not read robots.txt for %s (%s); allowing by default", origin, exc)
                rp.allow_all = True
            self._parsers[origin] = rp
        return self._parsers[origin].can_fetch(user_agent, url)


_robots_cache = _RobotsCache()


def _fetch_sitemap_xml(url: str, session: requests.Session) -> Optional[ElementTree.Element]:
    try:
        response = session.get(url, timeout=SITEMAP.request_timeout_seconds)
        response.raise_for_status()
        return ElementTree.fromstring(response.content)
    except (requests.RequestException, ElementTree.ParseError) as exc:
        logger.error("Failed to fetch/parse sitemap %s: %s", url, exc)
        return None


def _extract_locs(root: ElementTree.Element) -> list[str]:
    return [
        loc.text.strip()
        for loc in root.findall(f".//{SITEMAP_NS}loc")
        if loc.text
    ]


def discover_blog_urls(
    sitemap_url: Optional[str] = None,
    blog_url_pattern: Optional[str] = None,
) -> list[str]:
    """Resolve a sitemap.xml (recursing into sitemap indexes) into blog URLs.

    Any <urlset> loc entries are collected; any <sitemapindex> entries are
    followed one level (and recursively, in case of nested indexes).
    """
    sitemap_url = sitemap_url or SITEMAP.sitemap_url
    blog_url_pattern = blog_url_pattern or SITEMAP.blog_url_pattern
    if not sitemap_url:
        raise ValueError("sitemap_url is required (set SITEMAP_URL env var or pass explicitly)")

    session = requests.Session()
    session.headers.update({"User-Agent": SITEMAP.user_agent})

    to_visit = [sitemap_url]
    visited: set[str] = set()
    all_urls: list[str] = []

    while to_visit:
        current = to_visit.pop(0)
        if current in visited:
            continue
        visited.add(current)

        root = _fetch_sitemap_xml(current, session)
        if root is None:
            continue

        tag = root.tag.replace(SITEMAP_NS, "")
        locs = _extract_locs(root)

        if tag == "sitemapindex":
            logger.info("Sitemap index %s references %d child sitemaps", current, len(locs))
            to_visit.extend(loc for loc in locs if loc not in visited)
        else:
            logger.info("Sitemap %s lists %d URLs", current, len(locs))
            all_urls.extend(locs)

    blog_urls = [u for u in all_urls if blog_url_pattern in u] if blog_url_pattern else all_urls
    blog_urls = sorted(set(blog_urls))
    logger.info(
        "Discovered %d blog URLs (of %d total sitemap URLs) matching pattern=%r",
        len(blog_urls),
        len(all_urls),
        blog_url_pattern,
    )
    return blog_urls


def _resolve_encoding(response: requests.Response) -> str:
    """Determine the real text encoding from HTTP headers or HTML meta charset.

    requests' own guess falls back to Latin-1 for text/* content when the
    Content-Type header omits a charset, which mangles non-ASCII characters
    (e.g. curly quotes) even though the bytes themselves are valid UTF-8.
    """
    content_type = response.headers.get("Content-Type", "")
    header_match = re.search(r"charset=([\w-]+)", content_type, re.IGNORECASE)
    if header_match:
        return header_match.group(1).strip("\"'")

    meta_match = re.search(
        rb'<meta[^>]+charset=["\']?\s*([\w-]+)', response.content[:4096], re.IGNORECASE
    )
    if meta_match:
        return meta_match.group(1).decode("ascii", errors="ignore")

    return response.apparent_encoding or "utf-8"


@retry(
    reraise=True,
    stop=stop_after_attempt(SITEMAP.max_retries),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((requests.exceptions.ConnectionError, requests.exceptions.Timeout)),
)
def _fetch_page(url: str, session: requests.Session) -> Optional[str]:
    response = session.get(url, timeout=SITEMAP.request_timeout_seconds)
    if response.status_code >= 500:
        response.raise_for_status()  # triggers retry
    if response.status_code != 200:
        logger.warning("Non-200 status %s for %s; skipping", response.status_code, url)
        return None
    response.encoding = _resolve_encoding(response)
    return response.text


def _find_main_content(soup: BeautifulSoup):
    """Best-effort locate the main body element, stripping obvious boilerplate."""
    for tag_name in BOILERPLATE_TAGS:
        for tag in soup.find_all(tag_name):
            if tag.parent is not None:
                tag.decompose()

    # Evaluate all tags against the static snapshot first, then decompose -
    # decomposing an ancestor while iterating would invalidate its
    # descendants still pending later in the same loop.
    to_remove = []
    for tag in soup.find_all(True):
        attrs_blob = " ".join(
            [tag.get("id", "") or "", " ".join(tag.get("class", []) or [])]
        ).lower()
        if any(hint in attrs_blob for hint in BOILERPLATE_HINTS):
            to_remove.append(tag)

    for tag in to_remove:
        if tag.parent is not None:
            tag.decompose()

    main = soup.find("article") or soup.find("main")
    if main is not None:
        return main

    # Fallback: pick the element with the most visible text.
    candidates = soup.find_all(["div", "section", "body"])
    if not candidates:
        return soup
    return max(candidates, key=lambda el: len(el.get_text(strip=True)))


def _strip_post_meta_block(text: str) -> str:
    """Remove a leading 'Date Posted ... Categories ... Share' meta block.

    Only searched within the first POST_META_SEARCH_WINDOW_WORDS words, so a
    legitimate later use of "share" deep in the article body isn't stripped.
    """
    words = text.split()
    window = words[:POST_META_SEARCH_WINDOW_WORDS]
    lower_window = [w.lower() for w in window]

    start_idx = None
    for i in range(len(lower_window) - 1):
        if (lower_window[i], lower_window[i + 1]) == POST_META_START_LABEL:
            start_idx = i
            break
    if start_idx is None:
        return text

    end_idx = None
    for i in range(start_idx, len(lower_window)):
        if lower_window[i] == POST_META_END_LABEL:
            end_idx = i + 1
            break
    if end_idx is None:
        return text

    return " ".join(words[:start_idx] + words[end_idx:])


def _extract_page_data(html: str, url: str, max_words: int) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("title")
    og_title = soup.find("meta", attrs={"property": "og:title"})
    title = (
        (title_tag.get_text(strip=True) if title_tag else None)
        or (og_title.get("content", "").strip() if og_title else None)
        or ""
    )

    h1_tag = soup.find("h1")
    h1 = h1_tag.get_text(strip=True) if h1_tag else ""

    main_content = _find_main_content(soup)
    text = main_content.get_text(separator=" ", strip=True)
    text = _strip_post_meta_block(text)
    words = text.split()
    excerpt = " ".join(words[:max_words])

    return {"url": url, "title": title, "h1": h1, "content_excerpt": excerpt}


def crawl_blog_pages(
    urls: Sequence[str],
    max_words: Optional[int] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Crawl each URL (using the on-disk cache where available) and extract content.

    Returns a DataFrame with url, title, h1, content_excerpt.
    """
    max_words = max_words or SITEMAP.max_words
    session = requests.Session()
    session.headers.update({"User-Agent": SITEMAP.user_agent})

    records: list[dict] = []
    cache_hits = 0
    fetched = 0
    failed = 0

    for url in urls:
        cached = None if force_refresh else _load_from_cache(url)
        if cached is not None:
            records.append(cached)
            cache_hits += 1
            continue

        if not _robots_cache.can_fetch(url, SITEMAP.user_agent):
            logger.info("robots.txt disallows crawling %s; skipping", url)
            failed += 1
            continue

        try:
            html = _fetch_page(url, session)
        except requests.RequestException as exc:
            logger.error("Failed to fetch %s after retries: %s", url, exc)
            failed += 1
            continue

        if html is None:
            failed += 1
            continue

        try:
            record = _extract_page_data(html, url, max_words)
        except Exception:
            logger.exception("Failed to parse content for %s", url)
            failed += 1
            continue

        _save_to_cache(url, record)
        records.append(record)
        fetched += 1

        time.sleep(SITEMAP.crawl_delay_seconds)

    logger.info(
        "Crawl complete: %d cached, %d freshly fetched, %d failed (of %d total)",
        cache_hits,
        fetched,
        failed,
        len(urls),
    )

    if not records:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.DataFrame.from_records(records)
    return df[[c for c in OUTPUT_COLUMNS if c in df.columns]].reset_index(drop=True)


def collect_blog_sitemap_content(
    sitemap_url: Optional[str] = None,
    blog_url_pattern: Optional[str] = None,
    max_words: Optional[int] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """End-to-end: discover blog URLs from the sitemap, then crawl each one."""
    urls = discover_blog_urls(sitemap_url=sitemap_url, blog_url_pattern=blog_url_pattern)
    if not urls:
        logger.warning("No blog URLs discovered; returning empty dataset")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return crawl_blog_pages(urls, max_words=max_words, force_refresh=force_refresh)
