"""Central configuration for Step 2 – Data Collection.

All values are sourced from environment variables (optionally loaded from a
.env file via python-dotenv) so no secrets or environment-specific values are
hard-coded in source control.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "output"
CACHE_DIR = DATA_DIR / "cache" / "pages"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _split_env_list(name: str) -> list[str]:
    raw = os.getenv(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw) if raw else default


def _env_list_or_default(name: str, default: list[str]) -> tuple[str, ...]:
    values = _split_env_list(name)
    return tuple(values) if values else tuple(default)


@dataclass(frozen=True)
class SemrushConfig:
    api_key: str = os.getenv("SEMRUSH_API_KEY", "")
    database: str = os.getenv("SEMRUSH_DATABASE", "us")
    requests_per_second: float = _env_float("SEMRUSH_REQUESTS_PER_SECOND", 1.0)
    max_retries: int = _env_int("SEMRUSH_MAX_RETRIES", 5)
    timeout_seconds: int = _env_int("SEMRUSH_TIMEOUT_SECONDS", 30)


@dataclass(frozen=True)
class KeywordGapConfig:
    my_domain: str = os.getenv("MY_DOMAIN", "")
    competitor_domains: list[str] = field(
        default_factory=lambda: _split_env_list("COMPETITOR_DOMAINS")
    )
    competitor_max_position: int = _env_int("COMPETITOR_MAX_POSITION", 20)
    my_domain_min_gap_position: int = _env_int("MY_DOMAIN_MIN_GAP_POSITION", 30)


@dataclass(frozen=True)
class OrganicPositionsConfig:
    my_domain: str = os.getenv("MY_DOMAIN", "")
    position_range_min: int = _env_int("ORGANIC_POSITION_RANGE_MIN", 11)
    position_range_max: int = _env_int("ORGANIC_POSITION_RANGE_MAX", 30)


@dataclass(frozen=True)
class SitemapConfig:
    sitemap_url: str = os.getenv("SITEMAP_URL", "")
    blog_url_pattern: str = os.getenv("BLOG_URL_PATTERN", "/blog/")
    crawl_delay_seconds: float = _env_float("CRAWL_DELAY_SECONDS", 1.0)
    max_words: int = _env_int("SITEMAP_CONTENT_MAX_WORDS", 500)
    request_timeout_seconds: int = _env_int("CRAWL_TIMEOUT_SECONDS", 20)
    max_retries: int = _env_int("CRAWL_MAX_RETRIES", 3)
    respect_robots_txt: bool = os.getenv("RESPECT_ROBOTS_TXT", "true").lower() == "true"
    user_agent: str = os.getenv(
        "CRAWLER_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    )


@dataclass(frozen=True)
class MergeConfig:
    keyword_gap_csv: Path = _env_path("KEYWORD_GAP_CSV_PATH", OUTPUT_DIR / "keyword_gap.csv")
    organic_positions_csv: Path = _env_path(
        "ORGANIC_POSITIONS_CSV_PATH", OUTPUT_DIR / "organic_positions.csv"
    )
    output_dir: Path = _env_path("MERGE_OUTPUT_DIR", OUTPUT_DIR)
    leading_articles: tuple[str, ...] = field(
        default_factory=lambda: tuple(_split_env_list("MERGE_LEADING_ARTICLES") or ["a", "an", "the"])
    )


@dataclass(frozen=True)
class FilterConfig:
    merged_keywords_dir: Path = _env_path("MERGE_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("FILTER_OUTPUT_DIR", OUTPUT_DIR)

    # Filter 1: brand/competitor names. Includes a small seed list of known
    # or plausible misspellings ("mullocks" is a real observed SEMrush query
    # variant of "mullucks") - extend via env var for any client's actual
    # brand and its competitors.
    brand_terms: tuple[str, ...] = field(
        default_factory=lambda: _env_list_or_default(
            "FILTER_BRAND_TERMS",
            [
                "mullucks", "mullocks", "mulluks",
                "intercounty", "inter county", "intercountry",
                "willmottandlake", "willmott lake", "willmott and lake", "wilmott and lake",
                "kevinhenry", "kevin henry",
            ],
        )
    )

    # Filter 2: navigational / property-listing phrases and local place names.
    navigational_patterns: tuple[str, ...] = field(
        default_factory=lambda: _env_list_or_default(
            "FILTER_NAVIGATIONAL_PATTERNS",
            [
                "for sale", "to rent", "for rent", "to let", "houses in",
                "flats in", "property in", "estate agent", "letting agent",
            ],
        )
    )
    # "plus surrounding villages" per the brief - this seed list covers the
    # named towns only; add further villages via FILTER_LOCATION_TERMS since
    # guessing place names beyond what was specified risks silently wrong
    # filtering.
    location_terms: tuple[str, ...] = field(
        default_factory=lambda: _env_list_or_default(
            "FILTER_LOCATION_TERMS",
            [
                "bishops stortford", "saffron walden", "harlow", "great dunmow",
                "epping", "stansted", "sawbridgeworth", "hatfield heath",
                "takeley", "ongar", "chelmsford", "braintree", "hertford",
            ],
        )
    )

    # Filter 3: UK postcodes, full (e.g. "cm17 0ff") or outward-only
    # (e.g. "sg11"). Matches on word boundaries within the keyword text.
    postcode_pattern: str = os.getenv(
        "FILTER_POSTCODE_PATTERN", r"\b[a-z]{1,2}\d[a-z\d]?(?:\s\d[a-z]{2})?\b"
    )

    # Filter 4: street/place-name suffixes - dropped only when they are the
    # last word of a multi-word keyword (a suffix), never when the word is
    # the entire keyword (a topic on its own, e.g. a lone "park" survives).
    street_suffixes: tuple[str, ...] = field(
        default_factory=lambda: _env_list_or_default(
            "FILTER_STREET_SUFFIXES",
            [
                "road", "close", "avenue", "drive", "lane", "street", "way",
                "court", "gardens", "crescent", "mead", "walk", "end",
                "green", "hill", "park", "estate",
            ],
        )
    )

    # Filter 5: drop rows with volume strictly above this ceiling.
    volume_ceiling: int = _env_int("FILTER_VOLUME_CEILING", 5000)

    # Warn (not fail) if fewer than this many rows survive filtering.
    min_survivors_warning: int = _env_int("FILTER_MIN_SURVIVORS_WARNING", 200)


@dataclass(frozen=True)
class ClusterConfig:
    filtered_keywords_dir: Path = _env_path("FILTER_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("CLUSTER_OUTPUT_DIR", OUTPUT_DIR)
    topic_registry_path: Path = _env_path("CLUSTER_TOPIC_REGISTRY_PATH", DATA_DIR / "topic_registry.json")

    embedding_model_name: str = os.getenv("CLUSTER_EMBEDDING_MODEL", "paraphrase-MiniLM-L3-v2")

    # Agglomerative clustering: cosine distance, no fixed cluster count -
    # clusters merge until the nearest pair exceeds this distance.
    distance_threshold: float = _env_float("CLUSTER_DISTANCE_THRESHOLD", 0.3)
    linkage: str = os.getenv("CLUSTER_LINKAGE", "average")

    # Drop clusters whose combined member volume is below this.
    min_combined_volume: int = _env_int("CLUSTER_MIN_COMBINED_VOLUME", 150)

    # Cosine similarity above which a cluster is treated as a pre-existing
    # topic (reuse its topic_id) rather than a new one.
    topic_similarity_threshold: float = _env_float("CLUSTER_TOPIC_SIMILARITY_THRESHOLD", 0.85)


@dataclass(frozen=True)
class ScoringConfig:
    clusters_dir: Path = _env_path("CLUSTER_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("SCORING_OUTPUT_DIR", OUTPUT_DIR)
    cache_path: Path = _env_path("SCORING_CACHE_PATH", OUTPUT_DIR / "scoring_cache.json")

    # Primary provider.
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_base_url: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    # Fallback provider, used only when Groq is still 429 after one retry.
    omniroute_api_key: str = os.getenv("OMNIROUTE_API_KEY", "")
    omniroute_base_url: str = os.getenv("OMNIROUTE_BASE_URL", "")
    omniroute_model: str = os.getenv("OMNIROUTE_MODEL", "")

    batch_size: int = _env_int("SCORING_BATCH_SIZE", 10)
    batch_delay_seconds: float = _env_float("SCORING_BATCH_DELAY_SECONDS", 3.0)
    temperature: float = _env_float("SCORING_TEMPERATURE", 0.0)
    rate_limit_retry_wait_seconds: float = _env_float("SCORING_RATE_LIMIT_RETRY_WAIT_SECONDS", 5.0)
    request_timeout_seconds: int = _env_int("SCORING_REQUEST_TIMEOUT_SECONDS", 60)


@dataclass(frozen=True)
class CoverageConfig:
    scored_clusters_dir: Path = _env_path("SCORING_OUTPUT_DIR", OUTPUT_DIR)
    cluster_members_dir: Path = _env_path("CLUSTER_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("COVERAGE_OUTPUT_DIR", OUTPUT_DIR)

    # Step 2's blog crawl output has no date in its filename and its body
    # column is called "content_excerpt", not "blog_corpus_{date}.csv" /
    # "body_extract" as named in the brief - pointed at the real file/column
    # here, overridable if that ever changes.
    blog_corpus_csv: Path = _env_path("BLOG_CORPUS_CSV_PATH", OUTPUT_DIR / "blog_sitemap_content.csv")
    blog_body_column: str = os.getenv("BLOG_CORPUS_BODY_COLUMN", "content_excerpt")
    blog_body_chars: int = _env_int("BLOG_CORPUS_BODY_CHARS", 500)

    embedding_model_name: str = os.getenv("COVERAGE_EMBEDDING_MODEL", "paraphrase-MiniLM-L3-v2")
    blog_embeddings_path: Path = _env_path("COVERAGE_BLOG_EMBEDDINGS_PATH", OUTPUT_DIR / "blog_embeddings.npy")
    blog_embeddings_index_path: Path = _env_path(
        "COVERAGE_BLOG_EMBEDDINGS_INDEX_PATH", OUTPUT_DIR / "blog_embeddings_index.json"
    )
    cluster_embeddings_cache_path: Path = _env_path(
        "COVERAGE_CLUSTER_EMBEDDINGS_CACHE_PATH", OUTPUT_DIR / "cluster_embeddings_cache.json"
    )

    # > covered_threshold -> Covered; between refresh_threshold and
    # covered_threshold (inclusive) -> Refresh; < refresh_threshold -> New.
    covered_threshold: float = _env_float("COVERAGE_COVERED_THRESHOLD", 0.75)
    refresh_threshold: float = _env_float("COVERAGE_REFRESH_THRESHOLD", 0.60)


SEMRUSH = SemrushConfig()
KEYWORD_GAP = KeywordGapConfig()
ORGANIC_POSITIONS = OrganicPositionsConfig()
SITEMAP = SitemapConfig()
@dataclass(frozen=True)
class PriorityConfig:
    coverage_dir: Path = _env_path("COVERAGE_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("PRIORITY_OUTPUT_DIR", OUTPUT_DIR)

    shortlist_size: int = _env_int("PRIORITY_SHORTLIST_SIZE", 20)
    refresh_multiplier: float = _env_float("PRIORITY_REFRESH_MULTIPLIER", 1.5)
    refresh_status_value: str = os.getenv("PRIORITY_REFRESH_STATUS_VALUE", "Refresh")

    # avg_difficulty is a denominator; a zero or missing value would divide
    # by zero. Floored at this value instead of crashing or producing inf/NaN.
    min_avg_difficulty: float = _env_float("PRIORITY_MIN_AVG_DIFFICULTY", 1.0)


@dataclass(frozen=True)
class BriefConfig:
    shortlist_dir: Path = _env_path("PRIORITY_OUTPUT_DIR", OUTPUT_DIR)
    cluster_members_dir: Path = _env_path("CLUSTER_OUTPUT_DIR", OUTPUT_DIR)
    output_dir: Path = _env_path("BRIEF_OUTPUT_DIR", OUTPUT_DIR)

    # Providers are shared with Step 6 (SCORING.groq_*/omniroute_*) - only
    # the parameters that differ per-call are configured here.
    temperature: float = _env_float("BRIEF_TEMPERATURE", 0.0)
    call_delay_seconds: float = _env_float("BRIEF_CALL_DELAY_SECONDS", 2.0)
    request_timeout_seconds: int = _env_int("BRIEF_REQUEST_TIMEOUT_SECONDS", 60)

    min_subtopics: int = _env_int("BRIEF_MIN_SUBTOPICS", 5)
    max_subtopics: int = _env_int("BRIEF_MAX_SUBTOPICS", 8)


MERGE = MergeConfig()
FILTER = FilterConfig()
CLUSTER = ClusterConfig()
SCORING = ScoringConfig()
COVERAGE = CoverageConfig()
PRIORITY = PriorityConfig()
BRIEF = BriefConfig()
