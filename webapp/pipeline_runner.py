"""Runs the full content-gap pipeline (Steps 2, 3, 4, 5, 6, 8, 9, 10) for one
brand/job, writing every intermediate and final artifact under that job's own
data/{job_id}/raw and data/{job_id}/output directories.

Every pipeline module is reused unchanged (no edits to content_gap_pipeline/*.py)
- each step's own run_*()/collect_*() function already accepts explicit
input/output path parameters, which is what makes true per-job isolation
possible without touching global config. The one exception is
filter_keywords.py, whose brand/competitor term list has no override
parameter; see _run_filter_for_brand below for how that's handled without
editing the module.
"""
from __future__ import annotations

import dataclasses
import threading
import traceback
from datetime import date
from pathlib import Path

from content_gap_pipeline import filter_keywords
from content_gap_pipeline.cluster_keywords import run_cluster
from content_gap_pipeline.config import FILTER
from content_gap_pipeline.coverage_check import run_coverage_check
from content_gap_pipeline.generate_briefs import run_generate_briefs
from content_gap_pipeline.logging_setup import get_logger
from content_gap_pipeline.merge_keywords import run_merge
from content_gap_pipeline.prioritise_clusters import run_prioritise
from content_gap_pipeline.score_clusters import run_scoring
from content_gap_pipeline.sources.blog_sitemap import collect_blog_sitemap_content
from content_gap_pipeline.sources.keyword_gap import collect_keyword_gap
from content_gap_pipeline.sources.organic_positions import collect_organic_positions

from webapp import jobs
from webapp.brands import Brand

logger = get_logger(__name__)

# filter_keywords.FILTER is a module-level global with no per-call override
# parameter (it's business config, not a path). Reassigning that name on the
# module is a legitimate way to reuse the module "unchanged" (no source edit)
# while still making brand_terms brand-specific - but it's a shared mutable
# global, so it's protected by a lock for the few milliseconds it's swapped in.
_filter_config_lock = threading.Lock()


def _domain_stem(domain: str) -> str:
    """'willmottandlake.co.uk' -> 'willmottandlake' - a safe substring term
    without guessing word boundaries the domain string doesn't actually have."""
    stem = domain.lower().strip()
    for suffix in (".co.uk", ".com", ".org.uk", ".net"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def _brand_terms_for_job(brand: Brand, competitor_domains: list[str]) -> tuple[str, ...]:
    """Brand/competitor terms derivable from real job input (brand name,
    brand domain, submitted competitor domains) - the only part of Step 4's
    filter config brands.yaml actually supplies enough data to customise per
    brand. Location terms, street suffixes, navigational phrases, and the
    postcode pattern stay on the globally configured (Mullucks-derived)
    defaults, since brands.yaml has no per-brand town list to draw from and
    guessing one would risk silently wrong filtering for other brands.
    """
    terms = [brand.name.lower(), _domain_stem(brand.domain), brand.domain.lower()]
    for domain in competitor_domains:
        terms.append(domain.lower())
        terms.append(_domain_stem(domain))
    # de-duplicate while preserving order
    seen: set[str] = set()
    unique_terms = []
    for term in terms:
        if term and term not in seen:
            seen.add(term)
            unique_terms.append(term)
    return tuple(unique_terms)


def _run_filter_for_brand(brand: Brand, competitor_domains: list[str], input_csv: Path, output_dir: Path, run_date: date):
    """Call filter_keywords.run_filter() with a brand-specific brand_terms
    list, without editing filter_keywords.py. Swaps the module's FILTER
    global for the duration of the call under a lock (module globals are
    shared across threads, and FastAPI BackgroundTasks run sync functions in
    a real thread pool, so concurrent jobs could otherwise interleave)."""
    job_filter_config = dataclasses.replace(
        FILTER, brand_terms=_brand_terms_for_job(brand, competitor_domains)
    )
    with _filter_config_lock:
        original = filter_keywords.FILTER
        filter_keywords.FILTER = job_filter_config
        try:
            return filter_keywords.run_filter(input_csv=input_csv, output_dir=output_dir, run_date=run_date)
        finally:
            filter_keywords.FILTER = original


def run_pipeline_for_job(job_id: str, brand: Brand, competitor_domains: list[str]) -> None:
    """Run Steps 2 -> 3 -> 4 -> 5 -> 6 -> 8 -> 9 -> 10 in sequence for one
    job, updating status.json before each step and on completion/failure.
    Intended to run inside a FastAPI BackgroundTask - swallows all exceptions
    (writes them to status.json/pipeline.log instead) so a failed job never
    crashes the server process.
    """
    raw = jobs.raw_dir(job_id)
    out = jobs.output_dir(job_id)
    run_date = date.today()

    def step(name: str) -> None:
        jobs.write_status(job_id, step=name)
        jobs.append_log(job_id, f"START {name}")

    try:
        step("Step 2 - Data Collection")
        gap_df = collect_keyword_gap(my_domain=brand.domain, competitor_domains=competitor_domains)
        gap_csv = raw / "keyword_gap.csv"
        gap_df.to_csv(gap_csv, index=False)
        jobs.append_log(job_id, f"keyword_gap: {len(gap_df)} rows")

        positions_df = collect_organic_positions(my_domain=brand.domain)
        positions_csv = raw / "organic_positions.csv"
        positions_df.to_csv(positions_csv, index=False)
        jobs.append_log(job_id, f"organic_positions: {len(positions_df)} rows")

        blog_df = collect_blog_sitemap_content(sitemap_url=brand.sitemap, blog_url_pattern=brand.blog_url_pattern)
        blog_csv = raw / "blog_sitemap_content.csv"
        blog_df.to_csv(blog_csv, index=False)
        jobs.append_log(job_id, f"blog corpus: {len(blog_df)} rows")

        step("Step 3 - Merge")
        run_merge(keyword_gap_csv=gap_csv, organic_positions_csv=positions_csv, output_dir=out, run_date=run_date)
        merged_csv = out / f"merged_keywords_{run_date.isoformat()}.csv"

        step("Step 4 - Filter")
        _run_filter_for_brand(brand, competitor_domains, input_csv=merged_csv, output_dir=out, run_date=run_date)
        filtered_csv = out / f"filtered_keywords_{run_date.isoformat()}.csv"

        step("Step 5 - Cluster")
        run_cluster(
            input_csv=filtered_csv,
            output_dir=out,
            registry_path=out / "topic_registry.json",
            run_date=run_date,
        )
        clusters_csv = out / f"clusters_{run_date.isoformat()}.csv"
        members_csv = out / f"cluster_members_{run_date.isoformat()}.csv"

        step("Step 6 - LLM Relevance Scoring")
        run_scoring(
            clusters_csv=clusters_csv,
            members_csv=members_csv,
            output_dir=out,
            cache_path=out / "scoring_cache.json",
            run_date=run_date,
        )
        scored_csv = out / f"scored_clusters_{run_date.isoformat()}.csv"

        step("Step 8 - Coverage Check")
        run_coverage_check(
            scored_clusters_csv=scored_csv,
            cluster_members_csv=members_csv,
            blog_corpus_csv=blog_csv,
            output_dir=out,
            blog_embeddings_path=out / "blog_embeddings.npy",
            blog_embeddings_index_path=out / "blog_embeddings_index.json",
            cluster_embeddings_cache_path=out / "cluster_embeddings_cache.json",
            run_date=run_date,
        )
        coverage_csv = out / f"coverage_{run_date.isoformat()}.csv"

        step("Step 9 - Prioritise")
        run_prioritise(coverage_csv=coverage_csv, output_dir=out, run_date=run_date)
        shortlist_csv = out / f"shortlist_{run_date.isoformat()}.csv"

        step("Step 10 - Brief Generation")
        run_generate_briefs(
            shortlist_csv=shortlist_csv, cluster_members_csv=members_csv, output_dir=out, run_date=run_date
        )

        jobs.write_status(
            job_id,
            status="done",
            step="Done",
            finished_at=jobs.now_iso(),
            run_date=run_date.isoformat(),
        )
        jobs.append_log(job_id, "Pipeline completed successfully")

    except Exception as exc:  # noqa: BLE001 - a job failure must never crash the server
        logger.exception("Pipeline failed for job_id=%s", job_id)
        jobs.append_log(job_id, f"ERROR: {exc}\n{traceback.format_exc()}")
        jobs.write_status(
            job_id,
            status="failed",
            error=str(exc),
            finished_at=jobs.now_iso(),
        )
