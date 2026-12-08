import csv
import time
import uuid
from pathlib import Path
from typing import BinaryIO

import anyio
from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from core.config import Settings
from core.schemas import JobCreated, JobStatus

router = APIRouter()
STREAM = "jobs"
CHUNK = 1 << 16


class UploadError(Exception):
    def __init__(self, status: int, detail: str):
        self.status, self.detail = status, detail


def save_csv(src: BinaryIO, dest: Path, max_bytes: int) -> None:
    """Copy the upload to the shared volume with a size cap, then check the header. Runs in a thread."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with open(dest, "wb") as out:
            while chunk := src.read(CHUNK):
                written += len(chunk)
                if written > max_bytes:
                    raise UploadError(413, f"file exceeds {max_bytes // (1 << 20)} MB")
                out.write(chunk)
        with open(dest, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), None)
        if not header or "text" not in [h.strip() for h in header]:
            raise UploadError(422, "CSV must have a header row with a 'text' column")
    except UnicodeDecodeError:
        dest.unlink(missing_ok=True)
        raise UploadError(422, "CSV must be UTF-8")
    except UploadError:
        dest.unlink(missing_ok=True)
        raise


def job_key(job_id: str) -> str:
    return f"job:{job_id}"


@router.post("/v1/jobs", status_code=202, response_model=JobCreated)
async def create_job(file: UploadFile, request: Request) -> JobCreated:
    settings: Settings = request.app.state.settings
    redis = request.app.state.redis
    job_id = uuid.uuid4().hex
    path = settings.uploads_dir / f"{job_id}.csv"
    try:
        await run_in_threadpool(save_csv, file.file, path, settings.max_upload_mb << 20)
    except UploadError as e:
        raise HTTPException(e.status, e.detail)

    key = job_key(job_id)
    await redis.hset(key, mapping={"status": "queued", "processed": 0, "total": 0, "created_at": int(time.time())})
    await redis.expire(key, settings.job_ttl_seconds)
    await redis.xadd(STREAM, {"job_id": job_id, "path": str(path)})
    return JobCreated(job_id=job_id)


async def _get_job(request: Request, job_id: str) -> dict[str, str]:
    raw = await request.app.state.redis.hgetall(job_key(job_id))
    if not raw:
        raise HTTPException(404, "job not found")
    return {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
            for k, v in raw.items()}


@router.get("/v1/jobs/{job_id}", response_model=JobStatus)
async def job_status(job_id: str, request: Request) -> JobStatus:
    job = await _get_job(request, job_id)
    return JobStatus(job_id=job_id, status=job["status"], processed=int(job.get("processed", 0)),
                     total=int(job.get("total", 0)), error=job.get("error") or None)


@router.get("/v1/jobs/{job_id}/results")
async def job_results(job_id: str, request: Request) -> StreamingResponse:
    job = await _get_job(request, job_id)
    if job["status"] != "done":
        raise HTTPException(409, f"job is {job['status']}")
    path = request.app.state.settings.results_dir / f"{job_id}.jsonl"
    if not path.exists():
        raise HTTPException(410, "results expired")

    async def stream():
        async with await anyio.open_file(path, "rb") as f:
            while chunk := await f.read(CHUNK):
                yield chunk

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="{job_id}.jsonl"'})

