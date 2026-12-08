"""Runs every serving variant under the same k6 load and writes reports/benchmark.md.

  python -m bench.run_benchmark --duration 30s --vus 32 --threads 6
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd
import psutil

from bench.guard import SuspendGuard

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "out"
PORT = 8765

VARIANTS = [  # (name, app, model file, batching, length bucketing)
    ("PyTorch", "bench.torch_app:app", None, False, True),
    ("ONNX fp32", "api.main:app", "model.onnx", False, True),
    ("ONNX int8", "api.main:app", "model.int8.onnx", False, True),
    ("ONNX int8", "api.main:app", "model.int8.onnx", True, False),
    ("ONNX int8", "api.main:app", "model.int8.onnx", True, True),
]


def write_payload(n: int = 500) -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet").sample(n, random_state=0)
    (ROOT / "bench" / "payload.json").write_text(json.dumps([t[:2000] for t in df["text"]]))


def wait_ready(server: subprocess.Popen, log: Path, timeout: float = 600) -> None:
    # Generous timeout: a cold first import of torch from a synced folder can take minutes.
    end = time.time() + timeout
    while time.time() < end:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with {server.returncode}; see {log}")
        try:
            body = json.dumps({"texts": ["warm up"]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/analyze", body, {"Content-Type": "application/json"})
            if urllib.request.urlopen(req, timeout=5).status == 200:
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"server not ready after {timeout:.0f}s; see {log}")


class RssSampler(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.proc, self.peak, self.stop = psutil.Process(pid), 0, False

    def run(self) -> None:
        while not self.stop:
            try:
                procs = [self.proc] + self.proc.children(recursive=True)
                self.peak = max(self.peak, sum(p.memory_info().rss for p in procs))
            except psutil.NoSuchProcess:
                return
            time.sleep(0.25)


def run_variant(name, app, model_file, batching, bucketing, args) -> dict:
    env = os.environ | {"BATCHING_ENABLED": str(batching).lower(), "ORT_THREADS": str(args.threads),
                        "BUCKET_RATIO": "1.5" if bucketing else "0",
                        "MAX_BATCH": "32", "MAX_WAIT_MS": "5", "DATA_DIR": str(OUT / "data"),
                        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONWARNINGS": "ignore"}
    if model_file:
        env["MODEL_FILE"] = model_file
    tag = f"{name.replace(' ', '_')}_{'batch' if batching else 'nobatch'}_{'bucket' if bucketing else 'nobucket'}"
    log = OUT / f"server_{tag}.log"
    with open(log, "w") as log_f:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", app, "--port", str(PORT), "--log-level", "warning"],
                                  cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        wait_ready(server, log)
        print(f"{tag}: ready in {time.time() - t0:.0f}s", flush=True)
        rss = RssSampler(server.pid); rss.start()
        summary = OUT / f"k6_{tag}.json"
        subprocess.run(["k6", "run", "--quiet", "-e", f"BASE_URL=http://127.0.0.1:{PORT}", "-e", f"VUS={args.vus}",
                        "-e", f"DURATION={args.duration}", "--summary-export", str(summary), "bench/k6_analyze.js"],
                       cwd=ROOT, check=False)
        rss.stop = True; rss.join()
        m = json.loads(summary.read_text())["metrics"]
        d = m["http_req_duration"]
        failed = m.get("http_req_failed", {}).get("value", 0.0)
        batching_label = ("on, length-bucketed" if bucketing else "on, pad-to-longest") if batching else "off"
        return {"variant": name, "batching": batching_label, "p50": d["p(50)"], "p95": d["p(95)"],
                "p99": d["p(99)"], "rps": m["http_reqs"]["rate"], "rss_mb": rss.peak / 2**20, "error_rate": failed}
    finally:
        server.terminate()
        server.wait(30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", default="30s")
    ap.add_argument("--vus", type=int, default=32)
    ap.add_argument("--threads", type=int, default=6, help="intra-op threads for every variant")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_payload()

    guard = SuspendGuard()
    guard.start()
    rows = [run_variant(*v, args) for v in VARIANTS]
    guard.stop = True
    if guard.problems:
        sys.exit(f"run invalid, not writing report: {'; '.join(guard.problems)}")
    (OUT / "benchmark.json").write_text(json.dumps(rows, indent=2))

    cpu = platform.processor() or platform.machine()
    L = ["# Serving benchmark", "", "_Generated by `python -m bench.run_benchmark`. Do not edit by hand._", "",
         f"- load: k6, {args.vus} closed-loop virtual users, {args.duration} per variant, 1 text per request, "
         f"texts sampled from the test set (`bench/payload.json`)",
         f"- server: 1 uvicorn process, {args.threads} intra-op threads, MAX_BATCH=32, MAX_WAIT_MS=5",
         f"- machine: {cpu}, {psutil.cpu_count()} logical CPUs, {psutil.virtual_memory().total / 2**30:.0f} GB RAM, "
         f"{platform.system()}, on AC power; k6 runs on the same machine and competes for CPU",
         "- RSS: peak resident memory of the server process during the run", "",
         "| Variant | Batching | p50 ms | p95 ms | p99 ms | req/s | RSS MB | errors |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['variant']} | {r['batching']} | {r['p50']:.1f} | {r['p95']:.1f} | {r['p99']:.1f} | "
                 f"{r['rps']:.1f} | {r['rss_mb']:.0f} | {r['error_rate']:.2%} |")
    (ROOT / "reports" / "benchmark.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
