"""Bulk CSV worker: consumes the `jobs` stream, runs the shared InferenceEngine in large batches."""
import csv
import json
import logging
import os
import signal
import socket
import time
from collections.abc import Iterator
from pathlib import Path

import redis

from core.config import Settings, get_settings
from core.inference import InferenceEngine

log = logging.getLogger("worker")
STREAM, GROUP = "jobs", "workers"
BLOCK_MS = 5000


def _s(v) -> str:
    return v.decode() if isinstance(v, bytes) else v


def count_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def iter_chunks(path: Path, size: int) -> Iterator[list[dict[str, str]]]:
    """Stream rows in chunks; the file is never fully loaded."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [h.strip() for h in reader.fieldnames or []]
        chunk: list[dict[str, str]] = []
        for row in reader:
            chunk.append(row)
            if len(chunk) == size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


class Worker:
    def __init__(self, r: redis.Redis, engine, settings: Settings, consumer: str | None = None):
        self.r, self.engine, self.settings = r, engine, settings
        self.consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self.stopping = False
        self._last_cleanup = 0.0

    def ensure_group(self) -> None:
        try:
            self.r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def reclaim(self) -> int:
        """Take over jobs left pending by a dead worker (idle > CLAIM_IDLE_MS) and run them from scratch."""
        n, start = 0, "0-0"
        while True:
            start, msgs, *_ = self.r.xautoclaim(STREAM, GROUP, self.consumer, self.settings.claim_idle_ms,
                                                start_id=start, count=10)
            for msg_id, fields in msgs:
                if fields:  # entries trimmed from the stream come back empty
                    log.info("reclaimed %s", _s(msg_id))
                    self.process(msg_id, fields)
                    n += 1
                else:
                    self.r.xack(STREAM, GROUP, msg_id)
            if _s(start) == "0-0":
                return n

    def run_once(self, block_ms: int = BLOCK_MS) -> bool:
        resp = self.r.xreadgroup(GROUP, self.consumer, {STREAM: ">"}, count=1, block=block_ms)
        if not resp:
            return False
        for _, msgs in resp:
            for msg_id, fields in msgs:
                self.process(msg_id, fields)
        return True

    def process(self, msg_id, fields: dict) -> None:
        fields = {_s(k): _s(v) for k, v in fields.items()}
        job_id, src = fields["job_id"], Path(fields["path"])
        key = f"job:{job_id}"
        out = self.settings.results_dir / f"{job_id}.jsonl"
        t0 = time.perf_counter()
        try:
            total = count_rows(src)
            self.r.hset(key, mapping={"status": "running", "total": total, "processed": 0, "error": ""})
            out.parent.mkdir(parents=True, exist_ok=True)
            version = self.engine.model_version
            row = 0
            # "w" truncates any partial output from a previous (crashed) attempt: reruns are idempotent.
            with open(out, "w", encoding="utf-8") as f:
                for chunk in iter_chunks(src, self.settings.worker_batch):
                    if "text" not in chunk[0]:
                        raise ValueError("CSV has no 'text' column")
                    preds = self.engine.predict_batch([(r.get("text") or "")[:5000] for r in chunk])
                    for r, p in zip(chunk, preds):
                        line = {"row": row, "model_version": version, **p.model_dump()}
                        if "id" in r:
                            line["id"] = r["id"]
                        f.write(json.dumps(line) + "\n")
                        row += 1
                    f.flush()
                    self.r.hincrby(key, "processed", len(chunk))
                    # Heartbeat: re-claiming our own message resets its idle time, so a long
                    # job is not stolen by another worker's XAUTOCLAIM.
                    self.r.xclaim(STREAM, GROUP, self.consumer, 0, [msg_id], justid=True)
            self.r.hset(key, mapping={"status": "done", "finished_at": int(time.time())})
            src.unlink(missing_ok=True)
            log.info("job %s done: %d rows in %.1fs", job_id, row, time.perf_counter() - t0)
        except redis.RedisError:
            # Infrastructure problem, not bad input: leave the message un-ACKed so XAUTOCLAIM
            # re-runs the job (from scratch) once Redis is reachable again.
            log.exception("job %s interrupted by a Redis error; left pending for retry", job_id)
            raise
        except Exception as e:
            # Bad input is not retried: mark failed and ack.
            log.exception("job %s failed", job_id)
            self.r.hset(key, mapping={"status": "failed", "error": f"{type(e).__name__}: {e}"[:500]})
            self._finish(key, msg_id)
        else:
            self._finish(key, msg_id)

    def _finish(self, key: str, msg_id) -> None:
        self.r.expire(key, self.settings.job_ttl_seconds)
        self.r.xack(STREAM, GROUP, msg_id)

    def cleanup_expired_files(self, every_s: float = 600) -> int:
        now = time.time()
        if now - self._last_cleanup < every_s:
            return 0
        self._last_cleanup = now
        cutoff, n = now - self.settings.job_ttl_seconds, 0
        for d in (self.settings.uploads_dir, self.settings.results_dir):
            if d.exists():
                for p in d.iterdir():
                    if p.is_file() and p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                        n += 1
        return n

    def run_forever(self) -> None:
        backoff = 1.0
        while not self.stopping:
            try:
                self.ensure_group()
                self.reclaim()
                while not self.stopping:
                    self.run_once()
                    self.cleanup_expired_files()
                    if not self.stopping:
                        self.reclaim()
                    backoff = 1.0
            except redis.RedisError as e:
                # Survive Redis restarts / network blips instead of exiting.
                log.warning("redis error (%s); retrying in %.0fs", e, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    s = get_settings()
    engine = InferenceEngine().load(s.artifacts_dir, s.model_file, s.max_seq_len, s.ort_threads, s.bucket_ratio,
                                    s.ort_spinning)
    # redis-py defaults socket_timeout to 5s, the same as our XREADGROUP BLOCK: an idle
    # stream then races the socket timeout. Keep the socket timeout well above the block time.
    w = Worker(redis.Redis.from_url(s.redis_url, socket_timeout=BLOCK_MS / 1000 + 25, health_check_interval=30), engine, s)

    def stop(*_):
        log.info("stopping after current job")
        w.stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("worker %s ready, model %s", w.consumer, engine.model_version)
    w.run_forever()


if __name__ == "__main__":
    main()
