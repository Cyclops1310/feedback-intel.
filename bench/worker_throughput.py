"""Bulk-path throughput: 100k rows through real worker processes and a real Redis (Docker).

The 100k rows are submitted as JOBS equal jobs: a single job is owned by one worker,
so scaling out only helps when there is more than one job in the stream.

  python -m bench.worker_throughput --rows 100000 --jobs 4 --workers 1 3
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pandas as pd
import psutil
import redis

from bench.guard import SuspendGuard

ROOT = Path(__file__).resolve().parent.parent
REDIS_PORT = 6391
CONTAINER = "feedback-intel-bench-redis"


def start_redis() -> redis.Redis:
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--rm", "--name", CONTAINER, "-p", f"{REDIS_PORT}:6379", "redis:7-alpine"],
                   check=True, capture_output=True)
    r = redis.Redis(port=REDIS_PORT)
    for _ in range(50):
        try:
            if r.ping():
                return r
        except redis.ConnectionError:
            time.sleep(0.2)
    raise RuntimeError("redis did not start")


def make_csvs(data: Path, rows: int, jobs: int) -> list[Path]:
    texts = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")["text"].tolist()
    per = rows // jobs
    paths = []
    for j in range(jobs):
        p = data / f"src_{j}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "text"])
            for i in range(per):
                w.writerow([j * per + i, texts[(j * per + i) % len(texts)]])
        paths.append(p)
    return paths


def run(n_workers: int, csvs: list[Path], data: Path, r: redis.Redis, total_threads: int, batch: int) -> dict:
    r.flushall()
    threads = max(total_threads // n_workers, 1)
    env = os.environ | {"REDIS_URL": f"redis://127.0.0.1:{REDIS_PORT}/0", "DATA_DIR": str(data),
                        "ORT_THREADS": str(threads), "WORKER_BATCH": str(batch)}
    logdir = ROOT / "bench" / "out"
    logdir.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(n_workers):
        with open(logdir / f"worker_{n_workers}w_{i}.log", "w") as log_f:
            procs.append(subprocess.Popen([sys.executable, "-m", "worker.main"], cwd=ROOT, env=env,
                                          stdout=log_f, stderr=subprocess.STDOUT))
    try:
        # Wait until every worker has registered in the consumer group (model loaded).
        end = time.time() + 120
        while time.time() < end:
            try:
                if len(r.xinfo_consumers("jobs", "workers")) >= n_workers:
                    break
            except redis.ResponseError:
                pass
            r.xadd("warmup", {"x": 1})  # no-op traffic; keeps the loop simple
            time.sleep(0.5)
        ids = []
        t0 = time.perf_counter()
        for src in csvs:
            job_id = uuid.uuid4().hex
            dst = data / "uploads" / f"{job_id}.csv"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            r.hset(f"job:{job_id}", mapping={"status": "queued", "processed": 0, "total": 0})
            r.xadd("jobs", {"job_id": job_id, "path": str(dst)})
            ids.append(job_id)
        while True:
            st = [r.hget(f"job:{j}", "status") for j in ids]
            if all(s in (b"done", b"failed") for s in st):
                break
            time.sleep(0.2)
        wall = time.perf_counter() - t0
        rows = sum(int(r.hget(f"job:{j}", "processed")) for j in ids)
        if not all(s == b"done" for s in st):
            errors = [r.hget(f"job:{j}", "error") for j in ids]
            raise RuntimeError(f"jobs failed with {n_workers} worker(s): {errors} (logs in {logdir})")
        return {"workers": n_workers, "threads_per_worker": threads, "rows": rows, "seconds": wall,
                "rows_per_sec": rows / wall}
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--total-threads", type=int, default=psutil.cpu_count())
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    guard = SuspendGuard()
    guard.start()
    r = start_redis()
    data = Path(tempfile.mkdtemp(prefix="fi-bench-"))
    try:
        csvs = make_csvs(data, args.rows, args.jobs)
        results = [run(n, csvs, data, r, args.total_threads, args.batch) for n in args.workers]
    finally:
        guard.stop = True
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
        shutil.rmtree(data, ignore_errors=True)
    if guard.problems:
        sys.exit(f"run invalid, not writing report: {'; '.join(guard.problems)}")

    out = ROOT / "bench" / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "worker_throughput.json").write_text(json.dumps(results, indent=2))
    L = ["# Worker throughput", "", "_Generated by `python -m bench.worker_throughput`. Do not edit by hand._", "",
         f"- {args.rows:,} rows of test-set text split into {args.jobs} CSV jobs, WORKER_BATCH={args.batch}, "
         f"ONNX int8, Redis 7 in Docker",
         f"- the CPU budget is fixed at {args.total_threads} threads, divided evenly between the workers",
         f"- machine: {platform.processor() or platform.machine()}, {psutil.cpu_count()} logical CPUs", "",
         "| Workers | Threads/worker | Rows | Wall s | Rows/s |", "|---|---|---|---|---|"]
    for x in results:
        L.append(f"| {x['workers']} | {x['threads_per_worker']} | {x['rows']:,} | {x['seconds']:.1f} | "
                 f"{x['rows_per_sec']:.0f} |")
    (ROOT / "reports" / "worker_throughput.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
