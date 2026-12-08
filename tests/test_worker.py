import json

import fakeredis
import redis
import pytest

from core.config import Settings
from tests.conftest import FakeEngine
from worker.main import GROUP, STREAM, Worker, count_rows

CSV = 'id,text\n1,hello\n2,"multi\nline, with comma"\n3,third\n4,\n5,fifth\n'


@pytest.fixture
def setup(tmp_path):
    r = fakeredis.FakeRedis()
    s = Settings(data_dir=tmp_path, worker_batch=2, claim_idle_ms=0)
    s.uploads_dir.mkdir(parents=True)

    def submit(job_id: str, content: str = CSV) -> None:
        path = s.uploads_dir / f"{job_id}.csv"
        path.write_text(content, encoding="utf-8")
        r.hset(f"job:{job_id}", mapping={"status": "queued", "processed": 0, "total": 0})
        r.xadd(STREAM, {"job_id": job_id, "path": str(path)})

    return r, s, submit


def results(s: Settings, job_id: str) -> list[dict]:
    return [json.loads(l) for l in (s.results_dir / f"{job_id}.jsonl").read_text().splitlines()]


def test_count_rows_handles_quoted_newlines(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(CSV, encoding="utf-8")
    assert count_rows(p) == 5


def test_processes_job_in_chunks(setup):
    r, s, submit = setup
    eng = FakeEngine()
    w = Worker(r, eng, s, consumer="w1")
    w.ensure_group()
    submit("j1")
    assert w.run_once(block_ms=10)

    job = {k.decode(): v.decode() for k, v in r.hgetall("job:j1").items()}
    assert job["status"] == "done" and job["processed"] == "5" and job["total"] == "5"
    out = results(s, "j1")
    assert [o["row"] for o in out] == [0, 1, 2, 3, 4]
    assert [o["id"] for o in out] == ["1", "2", "3", "4", "5"]
    assert out[0]["model_version"] == "fake-0.0.1"
    assert [len(b) for b in eng.batches] == [2, 2, 1]  # WORKER_BATCH=2
    assert r.xpending(STREAM, GROUP)["pending"] == 0
    assert r.ttl("job:j1") > 0
    assert not (s.uploads_dir / "j1.csv").exists()


def test_bad_input_fails_without_retry(setup):
    r, s, submit = setup
    w = Worker(r, FakeEngine(), s, consumer="w1")
    w.ensure_group()
    submit("bad", "id,body\n1,x\n")
    w.run_once(block_ms=10)
    job = {k.decode(): v.decode() for k, v in r.hgetall("job:bad").items()}
    assert job["status"] == "failed" and "text" in job["error"]
    assert r.xpending(STREAM, GROUP)["pending"] == 0  # acked: no infinite retry


def test_engine_crash_marks_failed(setup):
    r, s, submit = setup
    w = Worker(r, FakeEngine(fail=True), s, consumer="w1")
    w.ensure_group()
    submit("boom")
    w.run_once(block_ms=10)
    assert r.hget("job:boom", "status") == b"failed"


def test_reclaims_job_from_dead_worker(setup):
    r, s, submit = setup
    dead = Worker(r, FakeEngine(), s, consumer="dead")
    dead.ensure_group()
    submit("j2")
    # "dead" receives the message, writes partial output, then dies without ACK.
    msgs = r.xreadgroup(GROUP, "dead", {STREAM: ">"}, count=1)
    assert msgs and r.xpending(STREAM, GROUP)["pending"] == 1
    s.results_dir.mkdir(parents=True, exist_ok=True)
    (s.results_dir / "j2.jsonl").write_text('{"row": 0, "partial": true}\n')
    r.hset("job:j2", mapping={"status": "running", "processed": 2})

    alive = Worker(r, FakeEngine(), s, consumer="alive")
    assert alive.reclaim() == 1
    out = results(s, "j2")
    assert [o["row"] for o in out] == [0, 1, 2, 3, 4]  # restarted from scratch, no duplicates
    assert not any(o.get("partial") for o in out)
    assert r.hget("job:j2", "status") == b"done" and r.hget("job:j2", "processed") == b"5"
    assert r.xpending(STREAM, GROUP)["pending"] == 0


def test_cleanup_removes_expired_files(setup):
    import os
    import time

    r, s, _ = setup
    old = s.uploads_dir / "old.csv"
    new = s.uploads_dir / "new.csv"
    old.write_text("text\n"), new.write_text("text\n")
    past = time.time() - s.job_ttl_seconds - 10
    os.utime(old, (past, past))
    w = Worker(r, FakeEngine(), s)
    assert w.cleanup_expired_files(every_s=0) == 1
    assert not old.exists() and new.exists()


class FlakyRedis:
    """Proxy that raises a Redis TimeoutError on the first `fail_on` call, like a socket timeout."""

    def __init__(self, inner, fail_on: str):
        self.inner, self.fail_on, self.failed = inner, fail_on, False

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if name == self.fail_on and not self.failed:
            def boom(*a, **kw):
                self.failed = True
                raise redis.exceptions.TimeoutError("Timeout reading from socket")
            return boom
        return attr


def test_redis_error_mid_job_is_retried_not_failed(setup):
    r, s, submit = setup
    flaky = FlakyRedis(r, fail_on="hincrby")
    w = Worker(flaky, FakeEngine(), s, consumer="w1")
    w.ensure_group()
    submit("j3")
    with pytest.raises(redis.exceptions.TimeoutError):
        w.run_once(block_ms=10)
    assert r.hget("job:j3", "status") != b"failed"        # not treated as bad input
    assert r.xpending(STREAM, GROUP)["pending"] == 1      # not ACKed: still owned, reclaimable
    assert w.reclaim() == 1                               # claim_idle_ms=0 in this fixture
    assert r.hget("job:j3", "status") == b"done"
    assert [o["row"] for o in results(s, "j3")] == [0, 1, 2, 3, 4]


def test_run_forever_survives_redis_outage(setup, monkeypatch):
    r, s, submit = setup
    flaky = FlakyRedis(r, fail_on="xreadgroup")
    w = Worker(flaky, FakeEngine(), s, consumer="w1")
    monkeypatch.setattr("worker.main.time.sleep", lambda _: None)
    calls = {"n": 0}
    real = w.run_once

    def run_once(block_ms=10):
        calls["n"] += 1
        if calls["n"] >= 3:
            w.stopping = True
        return real(block_ms=10)

    w.run_once = run_once
    submit("j4")
    w.run_forever()  # must not raise
    assert flaky.failed and calls["n"] >= 2
    assert r.hget("job:j4", "status") == b"done"
