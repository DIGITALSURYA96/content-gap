# Content Gap Analysis Pipeline

## Step 2: Data Collection

This stage collects raw data from three sources and writes clean,
structured CSV/DataFrame outputs for the next pipeline stage (merge,
filtering, clustering, LLM scoring — not implemented here).

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your values:

```bash
copy .env.example .env
```

| Variable | Description |
|---|---|
| `SEMRUSH_API_KEY` | Your SEMrush API key (**required**, never commit it) |
| `SEMRUSH_DATABASE` | SEMrush regional database, e.g. `us`, `uk` |
| `SEMRUSH_REQUESTS_PER_SECOND` | Client-side rate limit for SEMrush calls |
| `MY_DOMAIN` | Your brand domain, e.g. `example.com` |
| `COMPETITOR_DOMAINS` | Comma-separated competitor domains |
| `COMPETITOR_MAX_POSITION` | Competitor rank threshold for Source 1 (default 20) |
| `MY_DOMAIN_MIN_GAP_POSITION` | "Worse than" threshold for Source 1 (default 30) |
| `ORGANIC_POSITION_RANGE_MIN/MAX` | Position band for Source 2 (default 11–30) |
| `SITEMAP_URL` | Full URL to your `sitemap.xml` (or a sitemap index) |
| `BLOG_URL_PATTERN` | Substring used to filter sitemap URLs to blog posts, e.g. `/blog/` |
| `CRAWL_DELAY_SECONDS` | Delay between page fetches (politeness) |
| `RESPECT_ROBOTS_TXT` | If `true`, skips URLs disallowed by robots.txt |

## 2. Run

```bash
python -m content_gap_pipeline.run_data_collection
```

Run a subset of sources:

```bash
python -m content_gap_pipeline.run_data_collection --sources gap positions
```

Force the blog crawler to re-download every page (ignore cache):

```bash
python -m content_gap_pipeline.run_data_collection --sources sitemap --force-refresh-cache
```

Outputs are written to `data/output/`:

* `keyword_gap.csv`
* `organic_positions.csv`
* `blog_sitemap_content.csv`

Example (synthetic) outputs illustrating the expected schema are in
`data/output/examples/`.

Each function can also be imported and called directly if you want the
DataFrame in-process instead of writing to CSV:

```python
from content_gap_pipeline.sources.keyword_gap import collect_keyword_gap
from content_gap_pipeline.sources.organic_positions import collect_organic_positions
from content_gap_pipeline.sources.blog_sitemap import collect_blog_sitemap_content

gap_df = collect_keyword_gap()
positions_df = collect_organic_positions()
content_df = collect_blog_sitemap_content()
```

## 3. Code structure

```
content_gap_pipeline/
├── config.py                    # env-var driven config (dataclasses per source)
├── logging_setup.py             # shared logger factory
├── run_data_collection.py       # CLI entrypoint, runs all 3 sources → CSV
└── sources/
    ├── semrush_client.py        # low-level SEMrush API wrapper: auth, rate
    │                             # limiting, retry/backoff, CSV parsing,
    │                             # pagination — shared by sources 1 & 2
    ├── keyword_gap.py           # Source 1: competitor-vs-mine keyword gap
    ├── organic_positions.py     # Source 2: own domain, position 11-30 band
    └── blog_sitemap.py          # Source 3: sitemap discovery + page crawl
                                  # + content extraction + on-disk cache
data/
├── cache/pages/                 # cached crawled-page JSON, keyed by URL hash
└── output/                      # CSV outputs from a real run
    └── examples/                # sample CSVs showing the expected schema
```

**Why this split:** each source is a self-contained module with a single
public `collect_*()` function that returns a pandas DataFrame. `run_data_collection.py`
is a thin orchestrator — it doesn't know how any source works internally, it
just calls each `collect_*()`, catches exceptions so one source's failure
doesn't block the others, and writes CSVs. `semrush_client.py` centralizes
everything SEMrush-API-specific (auth, retry, throttling, response parsing)
so sources 1 and 2 stay focused on business logic instead of HTTP mechanics.

### Source 1 — Keyword Gap logic

SEMrush's bulk domain-vs-domain comparison endpoint uses an opaque
boolean-filter query format and doesn't expose an "absent or worse than
position N" comparison mode directly. Instead, `keyword_gap.py`:

1. Fetches each competitor's keywords ranked at position ≤ `COMPETITOR_MAX_POSITION`.
2. Fetches your domain's full organic keyword set once, building a
   `keyword → best position` lookup.
3. Keeps a competitor keyword as a "gap" if your domain doesn't appear in
   that lookup, or ranks worse than `MY_DOMAIN_MIN_GAP_POSITION`.

This keeps the comparison rule transparent and independent of SEMrush's
internal report semantics, and matches the exact thresholds requested.

### Source 3 — Content extraction heuristic

`blog_sitemap.py` strips obvious boilerplate tags (`nav`, `footer`, `header`,
`aside`, `script`, `style`, `form`) and any element whose `id`/`class`
contains hints like `sidebar`, `menu`, `cookie`, `newsletter`, `share`,
`comment`, etc. It then prefers `<article>` or `<main>`; if neither exists,
it falls back to the element with the most visible text. This is a
heuristic, not a full readability algorithm — pages with unusual markup may
need `BOILERPLATE_HINTS` tuned in that file.

## 4. Notes & caveats

* **SEMrush export columns**: the API's column codes (e.g. `Ph`, `Po`, `Ic`)
  can vary by plan/version. `semrush_client.py` defaults to including the
  search-intent column (`Ic`) and automatically retries without it if your
  account rejects it — `search_intent` will simply be empty in that case.
* **Rate limiting**: both the SEMrush client and the blog crawler throttle
  themselves (`SEMRUSH_REQUESTS_PER_SECOND`, `CRAWL_DELAY_SECONDS`). Raise
  these cautiously and in line with your SEMrush plan's limits and the
  target site's tolerance for automated requests.
* **Retries**: transient errors (connection errors, timeouts, HTTP 5xx, 429)
  are retried with exponential backoff via `tenacity`. Application-level
  SEMrush errors (bad domain, invalid params, quota exhausted) are logged
  and raised/skipped rather than retried indefinitely.
* **Caching**: crawled pages are cached as JSON in `data/cache/pages/`,
  keyed by a hash of the URL. Delete that directory (or pass
  `--force-refresh-cache`) to force a full re-crawl.
* **This module does not implement** merging, filtering, clustering, or LLM
  scoring — those belong to later pipeline stages.

## Step 3: Merge

Combines `keyword_gap.csv` and `organic_positions.csv` (Step 2's outputs)
into one keyword-level dataset, joined on a normalised form of the keyword.
Merge only — no filtering, clustering, or scoring.

```bash
python -m content_gap_pipeline.merge_keywords
```

Writes `data/output/merged_keywords_{YYYY-MM-DD}.csv` and prints input row
counts, the collapsed keyword_gap row count, the final merged row count, and
the gap/positions/both source breakdown.

**Join logic** (`content_gap_pipeline/merge_keywords.py`):
1. Add a `normalised_keyword` column to both datasets (lowercase, strip
   punctuation, collapse whitespace, drop a single leading a/an/the). The
   original `keyword` string is preserved separately.
2. Collapse `keyword_gap.csv` to one row per `normalised_keyword`, keeping
   the best (lowest) `competitor_position` and adding `competitor_count`
   (distinct competitors that ranked for it). `organic_positions.csv` is
   *not* collapsed — if it has multiple ranking URLs for the same
   normalised keyword, the merge fans out accordingly.
3. Full outer join on `normalised_keyword`. Where both files supply
   `volume`/`difficulty`, the positions file wins (it's the brand's own
   data); mismatches are logged (count + largest discrepancy) but not
   corrected. `keyword` prefers the gap file's original spelling.

Config (`.env`, see `.env.example`): `KEYWORD_GAP_CSV_PATH`,
`ORGANIC_POSITIONS_CSV_PATH`, `MERGE_OUTPUT_DIR`, `MERGE_LEADING_ARTICLES`
(comma-separated, default `a,an,the`) — all optional, default to Step 2's
own output locations.

## Step 4: Filter

Applies six ordered drop-rules to Step 3's merged keyword dataset. Filtering
only — no clustering or scoring, and deliberately no word-count filter or
volume floor (those apply later, at cluster level).

```bash
python -m content_gap_pipeline.filter_keywords
```

Reads `data/output/merged_keywords_{date}.csv`, writes
`data/output/filtered_keywords_{date}.csv` (same columns as the input) and
`data/output/filter_log_{date}.csv` (stage, in_count, out_count,
dropped_count), and prints the attrition table. Warns to stdout/log if fewer
than `FILTER_MIN_SURVIVORS_WARNING` (default 200) rows survive.

**Stages, in order** (`content_gap_pipeline/filter_keywords.py`):
1. **Brand and competitor terms** — drops rows containing any brand/competitor
   name or known misspelling (`FILTER_BRAND_TERMS`).
2. **Navigational and location** — drops rows matching a listing/navigational
   phrase (`FILTER_NAVIGATIONAL_PATTERNS`, e.g. "for sale", "to rent") or
   containing a configured local place name (`FILTER_LOCATION_TERMS`). Both
   phrase lists are matched as whole words with tolerance for a trailing
   plural 's' (so "estate agent" also catches "estate agents") — plain
   substring matching was tried first and rejected because it false-positived
   on cases like "property in" matching inside "property investment".
3. **Postcodes** — drops rows matching a UK postcode pattern, full
   (`cm17 0ff`) or outward-only (`sg11`) (`FILTER_POSTCODE_PATTERN`).
4. **Street names** — drops rows where a configured street/place suffix
   (`FILTER_STREET_SUFFIXES`, e.g. "road", "close") is the *last word* of a
   multi-word keyword. A single-word keyword is never dropped by this rule —
   with nothing preceding it, the word is a topic (e.g. a bare "park"
   survives), not a street-name suffix.
5. **Volume ceiling** — drops rows with volume strictly above
   `FILTER_VOLUME_CEILING` (default 5000). Rows with no volume data are kept.
6. **Duplicate stems** — stems each word of `normalised_keyword` (NLTK's
   `PorterStemmer`) and drops rows whose stemmed form repeats an earlier row
   (e.g. "new house development near me" and "...developments..." collapse
   to one).

**Note on "plus surrounding villages"**: the location list only includes the
towns explicitly named in the brief. I didn't invent additional village
names — extend `FILTER_LOCATION_TERMS` with any more the client wants
excluded.

## Step 5: Cluster

Groups Step 4's filtered keywords into semantic topic clusters using
sentence embeddings + agglomerative clustering, and assigns each cluster a
stable `topic_id` via a persisted registry so the same real-world topic
keeps its id across separate pipeline runs. No filtering or scoring here.

```bash
python -m content_gap_pipeline.cluster_keywords
```

Reads `data/output/filtered_keywords_{date}.csv`, writes
`data/output/clusters_{date}.csv` (one row per cluster) and
`data/output/cluster_members_{date}.csv` (one row per keyword), and updates
`data/topic_registry.json`. Prints cluster counts before/after the volume
drop and the final count.

**Pipeline** (`content_gap_pipeline/cluster_keywords.py`):
1. **Embed** every `normalised_keyword` with `sentence-transformers`
   (`CLUSTER_EMBEDDING_MODEL`, default `paraphrase-MiniLM-L3-v2`).
2. **Cluster** with `sklearn.cluster.AgglomerativeClustering`
   (`n_clusters=None`, cosine metric, `CLUSTER_DISTANCE_THRESHOLD` default
   0.3, `CLUSTER_LINKAGE` default `average`).
3. **Summarize** each cluster: `cluster_hash` (sha256 of the sorted member
   `normalised_keyword`s — a stable content-based cache key), `combined_volume`
   (sum, missing treated as 0), `member_count`, `avg_difficulty` (mean,
   ignoring missing), `label` (the highest-volume member's original
   `keyword`, or the first member if none have volume data).
4. **Drop** clusters with `combined_volume < CLUSTER_MIN_COMBINED_VOLUME`
   (default 150).
5. **Assign `topic_id`**: load `topic_registry.json`, compute each surviving
   cluster's centroid (mean embedding), and compare by cosine similarity
   against every known topic's stored centroid. Above
   `CLUSTER_TOPIC_SIMILARITY_THRESHOLD` (default 0.85) → reuse that
   `topic_id`, overwrite its stored centroid with this run's (and bump
   `last_seen`); otherwise mint a new `topic_id` (uuid4) and add it to the
   registry. The registry is saved back after every run.

**Note on distance_threshold**: 0.3 is the brief's own starting point, not a
tuned value. On the real Mullucks data it correctly merged some near-duplicate
phrasings ("landlord duties"/"landlord responsibilities") but left some
similar ones separate ("how to sell a house" / "selling a house guide") —
tune `CLUSTER_DISTANCE_THRESHOLD` against real output rather than assuming
0.3 is final.

**Note on topic_id vs cluster_hash**: because clustering (step 2, distance
threshold) and topic matching (step 5, similarity threshold) are two
independent comparisons, two distinct clusters in the same run can
occasionally end up sharing one `topic_id` if their centroids are similar
enough — this was observed on the real data (a "new houses to buy near me"
cluster and a "house prices near me" cluster matched to the same topic).
That's expected from the two-threshold design as specified, not a bug; a
`topic_id` groups clusters at the topic level, `cluster_hash` still
identifies each cluster individually.

## Step 6: LLM Relevance Scoring

Sends each cluster's member keywords (no volumes) to an LLM and asks it to
score relevance/intent/audience for a UK estate and letting agency blog.
Scoring only — clustering and filtering already happened.

```bash
python -m content_gap_pipeline.score_clusters
```

Reads `data/output/clusters_{date}.csv` and `cluster_members_{date}.csv`,
writes `data/output/scored_clusters_{date}.csv` (same columns as
`clusters_{date}.csv` plus `relevance`, `intent`, `audience`), and updates
`data/output/scoring_cache.json`. Prints per-batch provider/result counts and
a final summary.

**Providers** (`content_gap_pipeline/score_clusters.py`): primary is Groq
(`GROQ_API_KEY`, `GROQ_BASE_URL` default `https://api.groq.com/openai/v1`,
`GROQ_MODEL` default `llama-3.1-8b-instant`). On HTTP 429 it waits
`SCORING_RATE_LIMIT_RETRY_WAIT_SECONDS` (default 5s) and retries once; if
still 429, that batch falls back to Omniroute (`OMNIROUTE_API_KEY`,
`OMNIROUTE_BASE_URL`, `OMNIROUTE_MODEL` — all required for the fallback to
work, since none have a sensible default). Network-level failures
(connection refused, timeout — not just HTTP error statuses) are caught and
handled the same way as an HTTP error, not left to crash the run.

**Caching**: keyed by `cluster_hash`, which is already a content hash of a
cluster's members (from Step 5) — so a cluster whose membership changes gets
a new `cluster_hash` automatically and is treated as new, with no separate
"did this change" check needed. The cache is saved after every batch, so an
interrupted run resumes from where it left off on the next invocation
instead of re-scoring everything.

**Batching**: `SCORING_BATCH_SIZE` clusters per LLM call (default 10),
`SCORING_BATCH_DELAY_SECONDS` between batches (default 3s),
`SCORING_TEMPERATURE` (default 0).

**Real-run findings, both fixed before the final run:**
1. The LLM occasionally returns two entries for the same `cluster_hash` in
   one batch (observed live, two different `audience` guesses for the same
   cluster). Handled by keeping the last one and logging a warning, and by
   counting *distinct* matched cluster hashes for the batch summary rather
   than raw item count (which would otherwise overcount, e.g. print
   "4/3 scored").
2. A real Groq 429 mid-run triggered the documented retry-then-fallback
   path, and the fallback (Omniroute, a local endpoint) was unreachable in
   this environment — the resulting `requests.exceptions.ConnectionError`
   wasn't being caught, crashing the whole run instead of failing just that
   batch. Fixed by wrapping the HTTP call so any network-level failure is
   raised as the same `LLMCallError` an HTTP error status would produce.
   Verified the fix, then verified the cache-based resume by re-running:
   picked up the 80 already-cached clusters and only called the LLM for the
   remaining 64.

**Note on Omniroute**: `OMNIROUTE_BASE_URL` in this project's `.env` points
at `localhost`, which isn't reachable from wherever this pipeline runs — the
fallback logic is verified correct by simulation (mocked 429 responses) and
by the real crash above, but never against a real Omniroute response. If
that local service should be reachable, confirm from the same machine the
pipeline actually runs on.

**intent/audience values**: normalized to lowercase and checked against the
fixed enums in the brief (`informational|commercial|transactional`,
`landlord|tenant|buyer|seller|general`), but an out-of-enum value is
logged as a warning and kept, not discarded — on the real run, 5/144
clusters came back with `intent="unknown"` from the LLM despite the prompt's
explicit format. Worth a manual look or a rescore (delete those entries from
`scoring_cache.json` to force it) rather than silently trusting them.

**Cost estimate**: intentionally not computed — no per-token pricing data
was provided for either provider, and fabricating a number would be
misleading. The end-of-run print says so explicitly rather than guessing.

## Step 8: Coverage Check

Compares each scored cluster against the existing blog corpus and classifies
it as Covered (drop — already have this), Refresh (close match — update
that post), or New (write fresh content). No filtering/clustering/scoring
logic lives here — just the comparison and classification.

```bash
python -m content_gap_pipeline.coverage_check
```

Reads `data/output/scored_clusters_{date}.csv`, `cluster_members_{date}.csv`,
and the blog corpus; writes `data/output/coverage_{date}.csv` (scored_clusters
columns plus `coverage_status`, `similarity_score`, `matched_url`, with
`Covered` rows dropped) and prints the Covered/Refresh/New counts.

**Naming mismatch, resolved via config**: the brief names the input as
`data/output/blog_corpus_{date}.csv` with a `body_extract` column. Step 2's
actual output is `data/output/blog_sitemap_content.csv` (no date in the
filename) with a `content_excerpt` column. `CoverageConfig` points at the
real file/column by default (`BLOG_CORPUS_CSV_PATH`,
`BLOG_CORPUS_BODY_COLUMN`) — override either if that ever changes.

**Pipeline** (`content_gap_pipeline/coverage_check.py`):
1. **Embed the blog corpus**: `title + h1 + first 500 chars of the body`
   per post, via `sentence-transformers` (`COVERAGE_EMBEDDING_MODEL`,
   default `paraphrase-MiniLM-L3-v2` — a separate config from Step 5's, even
   though they default to the same model). Cached to
   `data/output/blog_embeddings.npy` plus a companion
   `blog_embeddings_index.json` (url → content hash → row) so a post whose
   text hasn't changed since the last run is never re-embedded; the `.npy`
   alone can't carry that lookup, hence the index file.
2. **Embed clusters**: one embedding per cluster label, cached in
   `data/output/cluster_embeddings_cache.json` keyed by `cluster_hash` —
   already a content hash of the cluster's members (Step 5), so a changed
   cluster is embedded fresh automatically.
3. **Similarity**: max cosine similarity of each cluster against every blog
   post embedding; the matching post's URL is recorded alongside it.
4. **Classify**: `> COVERAGE_COVERED_THRESHOLD` (0.75) → Covered;
   `COVERAGE_REFRESH_THRESHOLD`–`COVERAGE_COVERED_THRESHOLD` (0.60–0.75,
   inclusive) → Refresh; below 0.60 → New. `matched_url` is only populated
   for Refresh — the brief's classify step says "attach matched_url" for
   Refresh specifically, so leaving it populated for New would misleadingly
   imply a close match that isn't there.
5. **Override**: any cluster with a `source="positions"` member (we already
   rank for it on our own domain) is forced to `Refresh` regardless of
   similarity — even overriding what would otherwise have been `Covered`
   (confirmed on the real data: a cluster with similarity 0.798, above the
   Covered threshold, was correctly forced to Refresh instead of dropped).
   `matched_url` becomes that member's `ranking_url` (highest-volume member
   if more than one), unless no positions member has a URL, in which case
   whatever `matched_url` was already computed is left alone rather than
   being blanked out.

**Two real bugs caught and fixed before the final run:**
1. `matched_url` was being populated for every row regardless of status,
   including `New` — fixed to only attach it for a genuine Refresh (see
   classify step above).
2. The embedding-cache paths (`blog_embeddings.npy` etc.) weren't threaded
   through as function parameters the way every other I/O path in this
   project is — a synthetic test run using a temp `output_dir` still wrote
   its fake embeddings into the *real* project's cache files, because the
   cache path was read from the global config instead of an argument. Caught
   because a second real run showed suspicious instant cache hits; fixed by
   making `blog_embeddings_path`, `blog_embeddings_index_path`, and
   `cluster_embeddings_cache_path` explicit parameters (still defaulting to
   `COVERAGE`'s configured locations), deleted the polluted real cache
   files, and re-verified both isolated test caching and the real run from
   clean state.

**Real run result** (144 clusters, 54 blog posts, all fresh — no prior
embedding cache existed):
```
Total clusters in: 144
Covered: 0
Refresh: 53
New: 91
```
`Covered: 0` is plausible, not a bug — cosine similarity between a short
cluster label and a long title+h1+body block tends to score lower than
between two similarly-sized texts, even on-topic. Spot-checked the top
matches and they're semantically right (e.g. a "pets in rental properties
law uk 2025" cluster matched a real Mullucks post about pets under the
Renters' Rights Act, at 0.798 similarity — then correctly forced to Refresh
by the positions override rather than dropped as Covered). 47 of the 53
Refresh rows came from the positions override; 6 landed in the 0.60–0.75
band on similarity alone.

## Step 9: Prioritise

Scores every surviving cluster from Step 8 and returns the top N
(`PRIORITY_SHORTLIST_SIZE`, default 20). No filtering/clustering/scoring
logic here — just the formula, the sort, and the cut.

```bash
python -m content_gap_pipeline.prioritise_clusters
```

Reads `data/output/coverage_{date}.csv`, writes
`data/output/shortlist_{date}.csv` (coverage columns plus `priority_score`),
and prints the top N as a table (rank, label, coverage_status,
combined_volume, relevance, avg_difficulty, priority_score).

**Formula** (`content_gap_pipeline/prioritise_clusters.py`):
```
priority = (combined_volume x relevance) / avg_difficulty
priority x= PRIORITY_REFRESH_MULTIPLIER (default 1.5) if coverage_status == "Refresh"
```
`avg_difficulty` is a denominator; a zero or missing value is floored at
`PRIORITY_MIN_AVG_DIFFICULTY` (default 1.0, logged as a warning when it
kicks in) instead of dividing by zero or propagating a `NaN`/`inf` into the
sort. Didn't come up on the real data (`avg_difficulty` ranged 4.5–64, no
zeros or nulls), but a future run with cleaner/sparser SEMrush data could
hit it.

**Verified independently**, not just run once: recomputed `priority_score`
for all 144 real clusters outside the module and confirmed the top-20
selection matches exactly, the sort is strictly descending, and the 21st-
ranked cluster genuinely scores below the 20th. Real top result: "rent
affordability calculator uk" (volume 5,970, relevance 9, difficulty 5.9) at
priority 9081.1 — an easy, high-volume, highly-relevant `New` topic
outscoring even higher-volume clusters that need more effort to rank for.

## Step 10: Brief Generation

For each of Step 9's 20 shortlisted clusters, asks an LLM for a content
brief (article title + 5-8 H2 subtopics, each assigned one member keyword),
then joins each assigned keyword back to real member data for a verified
`primary_keyword`/`primary_volume`. Flags but never drops keyword
cannibalisation across briefs.

```bash
python -m content_gap_pipeline.generate_briefs
```

Reads `data/output/shortlist_{date}.csv` and `cluster_members_{date}.csv`,
writes `data/output/briefs_{date}.csv` (`cluster_id, topic, section_order,
subtopic, primary_keyword, primary_volume`), and prints per-cluster
provider/subtopic-count plus a final summary.

**Providers**: same Groq-primary/Omniroute-fallback mechanism as Step 6,
literally reused — `score_clusters.py` was refactored to expose
`call_llm_with_fallback(prompt, temperature, timeout)` as the shared
retry/fallback primitive (extracted from `score_batch`, which now just
calls it and parses its own JSON-array shape). Step 10 calls the same
function and parses a JSON *object* instead (`{"topic":..., "subtopics":
[...]}`) — re-tested `score_batch` after the refactor to confirm no
regression. One call per cluster (20 total, not batched, per the brief),
`BRIEF_CALL_DELAY_SECONDS` (default 2s) between calls.

**Volume join** (`content_gap_pipeline/generate_briefs.py`): each
`assigned_keyword` is normalised with Step 3's own `normalize_keyword`
(lowercase, strip punctuation, drop a leading a/an/the — the exact rule
requested) and matched against *that same cluster's* members only, not the
whole dataset — an assigned keyword is contractually supposed to come from
the cluster's own member list, so scoping the join that way means a
hallucinated keyword correctly produces `(blank, blank)` rather than
accidentally matching an unrelated cluster's data. The highest-volume
match wins when normalisation collapses more than one member keyword to the
same form.

**Cannibalisation check**: groups by `primary_keyword` across every
generated brief (ignoring blanks); a keyword claimed by subtopics in more
than one *cluster* is flagged via `logger.warning` and the end-of-run print
— never dropped. Two subtopics in the *same* cluster sharing a
primary_keyword isn't flagged (that's just one article covering it twice,
not two articles competing for it).

**CSV quoting**: "csv.writer default quoting" is Python's `csv` module
default, `QUOTE_MINIMAL` (quote only fields containing the delimiter,
quote character, or a newline) — not `QUOTE_ALL`, which would produce
oddities like quoted integers (`"1"`, `"590.0"`). Used `pandas.to_csv()`
with no explicit `quoting=` argument, which delegates to the same `csv`
module with the same default, so the output is identical either way; wrote
it out this way rather than switching to raw `csv.writer` since every other
CSV in this project is written the same way.

**Real run, all 20 clusters live**: 20/20 succeeded (all via Groq, no 429s
hit), 159 total subtopic rows, **158/159 (99.4%) matched a real
`primary_keyword`** with real volume attached, every generated title under
65 characters (max 48), **zero cannibalisation** on `primary_keyword`. One
real observation from the data, outside what the brief asked me to check:
two *different* clusters ("sold properties" and another sold-related
cluster) both generated the literal title "Sold Properties in the UK" —
not flagged by the cannibalisation check since that's scoped to
`primary_keyword` only, as specified, but worth a manual look before
publishing both.

## Web App

A FastAPI wrapper around the whole pipeline: pick a brand, enter up to 3
competitor domains, click Run, poll status, download `briefs_{date}.csv`
when done. No auth, run history, database, or email — deliberately out of
scope.

```bash
python -m uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```
or via Docker:
```bash
docker build -t content-gap-pipeline .
docker run -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" content-gap-pipeline
```
Open `http://localhost:8000`.

**Note on "Steps 2 through 11"**: only Steps 2, 3, 4, 5, 6, 8, 9, 10 were
ever built in this project (there's no Step 7 or Step 11) — the OUTPUT
section's own `briefs_{date}.csv` target confirms Step 10 is the real final
stage, so that's what `webapp/pipeline_runner.py` orchestrates, in that
order.

**Layout**:
- `brands.yaml` — the 6 brands, at the project root.
- `webapp/brands.py` — loads it into `Brand` records.
- `webapp/jobs.py` — per-job directories, `status.json` read/write, a
  plain-text `pipeline.log` per job.
- `webapp/pipeline_runner.py` — runs Steps 2→3→4→5→6→8→9→10 in sequence for
  one job, updating `status.json` before each step.
- `webapp/main.py` — the four routes.
- `webapp/static/index.html` — the single-page frontend (inline CSS/JS, no
  build step).

**Endpoints**: `POST /run` (`{"brand": "...", "competitors": ["...", ...]}`
→ `{"job_id": "..."}`, backgrounded via `BackgroundTasks`), `GET
/status/{job_id}` (adds `download_url` when done, `error` — the last
`pipeline.log` line — when failed), `GET /download/{job_id}` (serves that
job's `briefs_{date}.csv`, 409 if not done yet), plus `GET /api/brands` for
the dropdown (not in the brief's endpoint list, but the dropdown can't
populate without it) and `GET /` for the page itself.

**Job isolation, and why it was mostly free**: every `run_*()`/`collect_*()`
function built across Steps 2-10 already accepts explicit input/output path
parameters (a deliberate choice from early on, mainly so tests could avoid
touching real project files — see Step 8's cache-path bug). That turned out
to be exactly what per-job isolation needs: `pipeline_runner.py` passes
`data/{job_id}/raw/...` and `data/{job_id}/output/...` paths straight
through, with zero edits to any `content_gap_pipeline/*.py` file. Two
exceptions, both documented in code:
1. **`filter_keywords.py`'s brand/competitor term list** has no override
   parameter (it's business config, not a path) — `brand_terms` is instead
   built from the job's real inputs (brand name, brand domain, submitted
   competitor domains) and applied by swapping `filter_keywords.FILTER` for
   the duration of that one call, under a lock (module globals are shared,
   and BackgroundTasks run sync functions in a real thread pool, so
   concurrent jobs could otherwise interleave). Verified this actually
   filters brand-specific terms correctly and restores the original global
   afterward. Step 4's *other* term lists (location names, street suffixes,
   navigational phrases, postcode pattern) stay on the globally configured
   defaults — brands.yaml has no per-brand town list to draw from, and I
   won't invent one; a location-heavy filter tuned for Mullucks' Essex/Herts
   area will do less for e.g. CJ Hole's Bristol patch. Worth knowing before
   running other brands for real.
2. **The blog page crawl cache** (`data/cache/pages/`, from Step 2) stays
   global/shared across all jobs rather than being job-scoped — it's keyed
   by a hash of the URL, so different brands' different domains can't
   collide; sharing it is a feature (repeat crawls of the same brand across
   jobs reuse the cache), not a correctness risk.

**Verified for real**, not just wired up: ran a complete job through the
actual HTTP API (Mullucks + intercounty.co.uk) end to end — `POST /run` →
polled `/status` through all 8 real steps → `GET /download` returned a real
159-row `briefs_2026-08-01.csv`. Inspected the resulting `data/{job_id}/`
tree directly and confirmed `raw/`/`output/` hold exactly the files each
step is supposed to produce. Separately forced a failure (mocked Step 2 to
raise) and confirmed `status.json` flips to `failed` with a real error
message and `/status` surfaces it. Two real bugs were caught and fixed
during this testing, both before the successful run above:
- `jobs.write_status(job_id, ...)` collided with also passing `job_id=job_id`
  as a field (`TypeError: got multiple values for argument 'job_id'`) —
  every `/run` call 500'd. Fixed by having `write_status` inject `job_id`
  into the stored content itself rather than accept it twice.
- A stale `uvicorn` process from an earlier test was still holding the dev
  port after a Unix-style `pkill` silently failed to touch it on Windows —
  requests kept hitting the *old*, unfixed code even after the fix landed,
  making the same bug appear to persist. Found via `Get-NetTCPConnection`
  and killed by PID.

**Deployment**: `Dockerfile` pre-downloads the `paraphrase-MiniLM-L3-v2` embedding
model at build time (so the container has no runtime dependency on internet
access for it), copies only `content_gap_pipeline/`, `webapp/`, and
`brands.yaml` (see `.dockerignore` — `.env` is deliberately never baked into
the image), and declares `/app/data` as a volume. All API keys come from
environment variables at `docker run` time, per the brief.
# content-gap
