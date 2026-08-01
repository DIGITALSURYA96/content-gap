"""FastAPI app: one HTML page, POST /run, GET /status/{job_id}, GET /download/{job_id}.

Runs the full content-gap pipeline (Steps 2, 3, 4, 5, 6, 8, 9, 10) as a
background task per job. No auth, no run history/database, no email - each
job's state lives entirely in its own data/{job_id}/status.json file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from webapp import jobs
from webapp.brands import Brand, load_brands
from webapp.pipeline_runner import run_pipeline_for_job

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Content Gap Pipeline")


class RunRequest(BaseModel):
    brand: str
    competitors: list[str] = Field(default_factory=list)


class RunResponse(BaseModel):
    job_id: str


def _get_brand_or_404(name: str) -> Brand:
    for brand in load_brands():
        if brand.name == name:
            return brand
    raise HTTPException(status_code=404, detail=f"Unknown brand: {name!r}")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/brands")
def api_brands() -> list[dict]:
    """Brand list for the dropdown - name only, the frontend doesn't need
    domain/sitemap/blog_url_pattern (those stay server-side)."""
    return [{"name": b.name} for b in load_brands()]


@app.post("/run", response_model=RunResponse)
def run_pipeline(request: RunRequest, background_tasks: BackgroundTasks) -> RunResponse:
    brand = _get_brand_or_404(request.brand)

    competitors = [c.strip() for c in request.competitors if c and c.strip()]
    if not competitors:
        raise HTTPException(status_code=400, detail="At least one competitor domain is required")
    if len(competitors) > 3:
        raise HTTPException(status_code=400, detail="At most three competitor domains are allowed")

    job_id = jobs.new_job_id()
    jobs.init_job(job_id, brand.name, competitors)
    background_tasks.add_task(run_pipeline_for_job, job_id, brand, competitors)

    return RunResponse(job_id=job_id)


@app.get("/status/{job_id}")
def get_status(job_id: str) -> JSONResponse:
    status = jobs.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")

    response = dict(status)
    if status.get("status") == "done":
        response["download_url"] = f"/download/{job_id}"
    elif status.get("status") == "failed":
        response["error"] = jobs.last_log_line(job_id) or status.get("error")

    return JSONResponse(response)


@app.get("/download/{job_id}")
def download(job_id: str) -> FileResponse:
    status = jobs.read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    if status.get("status") != "done":
        raise HTTPException(status_code=409, detail=f"Job is not done (status={status.get('status')})")

    matches = sorted(jobs.output_dir(job_id).glob("briefs_*.csv"))
    if not matches:
        raise HTTPException(status_code=404, detail="briefs CSV not found for this job")

    briefs_path = matches[-1]
    return FileResponse(briefs_path, media_type="text/csv", filename=briefs_path.name)
