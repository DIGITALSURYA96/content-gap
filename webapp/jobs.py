"""Per-job working directories, status.json, and lightweight per-job logging.

Each job gets its own data/{job_id}/raw and data/{job_id}/output directories
so concurrent runs for different brands never share output files. status.json
is the single source of truth the frontend polls; pipeline.log is a plain
append-only text log used only to surface "the last error line" on failure.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from content_gap_pipeline.config import DATA_DIR

JOBS_ROOT = DATA_DIR
_status_lock = threading.Lock()


def new_job_id() -> str:
    return uuid.uuid4().hex


def job_root(job_id: str) -> Path:
    return JOBS_ROOT / job_id


def raw_dir(job_id: str) -> Path:
    return job_root(job_id) / "raw"


def output_dir(job_id: str) -> Path:
    return job_root(job_id) / "output"


def status_path(job_id: str) -> Path:
    return job_root(job_id) / "status.json"


def log_path(job_id: str) -> Path:
    return job_root(job_id) / "pipeline.log"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_job(job_id: str, brand_name: str, competitor_domains: list[str]) -> None:
    """Create the job's directories and its initial status.json."""
    raw_dir(job_id).mkdir(parents=True, exist_ok=True)
    output_dir(job_id).mkdir(parents=True, exist_ok=True)
    write_status(
        job_id,
        status="running",
        step="Queued",
        brand=brand_name,
        competitor_domains=competitor_domains,
        started_at=now_iso(),
        finished_at=None,
        error=None,
        run_date=None,
    )


def write_status(job_id: str, **fields: object) -> None:
    """Merge `fields` into this job's status.json (read-modify-write).
    job_id itself is always included in the stored content."""
    with _status_lock:
        path = status_path(job_id)
        current: dict = {}
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                current = {}
        current["job_id"] = job_id
        current.update(fields)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def read_status(job_id: str) -> Optional[dict]:
    """Return this job's status.json contents, or None if the job is unknown."""
    path = status_path(job_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def append_log(job_id: str, line: str) -> None:
    """Append one timestamped line to this job's plain-text pipeline log."""
    path = log_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{now_iso()} {line}\n")


def last_log_line(job_id: str) -> Optional[str]:
    """The most recent non-blank line of this job's log (used as the
    "last error line" surfaced on failure)."""
    path = log_path(job_id)
    if not path.exists():
        return None
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-1] if lines else None
