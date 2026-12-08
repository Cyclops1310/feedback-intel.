import fakeredis
import httpx
import pytest

from api.main import create_app
from core.config import Settings
from tests.conftest import FakeEngine

pytestmark = pytest.mark.anyio


@pytest.fixture
async def ctx(tmp_path):
    """Yields (client, redis, settings) for a fresh app with a fake engine and fakeredis."""
    async def make(**overrides):
        settings = Settings(data_dir=tmp_path, **overrides)
        redis = fakeredis.aioredis.FakeRedis()
        app = create_app(settings=settings, engine=FakeEngine(), redis=redis)
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        opened.append((client, lifespan))
        return client, redis, settings

    opened: list = []
    yield make
    for client, lifespan in opened:
        await client.aclose()
        await lifespan.__aexit__(None, None, None)


async def test_analyze_returns_in_order(ctx):
    client, *_ = await ctx()
    texts = ["a", "bbb", "cc"]
    r = await client.post("/v1/analyze", json={"texts": texts})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "fake-0.0.1"
    assert [res["urgency"] for res in body["results"]] == [1.0, 3.0, 2.0]
    assert body["results"][0]["sentiment"]["label"] == "neutral"


@pytest.mark.parametrize("payload", [
    {"texts": []}, {"texts": ["x"] * 33}, {"texts": ["x" * 5001]}, {"wrong": ["x"]}, {"texts": [1]},
])
async def test_analyze_validation(ctx, payload):
    client, *_ = await ctx()
    r = await client.post("/v1/analyze", json=payload)
    assert r.status_code == 422


async def test_analyze_backpressure_503(ctx):
    client, *_ = await ctx(max_queue=0)
    r = await client.post("/v1/analyze", json={"texts": ["hi"]})
    assert r.status_code == 503 and "retry-after" in r.headers


async def test_analyze_without_batching(ctx):
    client, *_ = await ctx(batching_enabled=False)
    r = await client.post("/v1/analyze", json={"texts": ["a", "bb"]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


async def test_health_ready_metrics(ctx):
    client, *_ = await ctx()
    assert (await client.get("/healthz")).status_code == 200
    ready = await client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["ready"] is True
    await client.post("/v1/analyze", json={"texts": ["x"]})
    m = (await client.get("/metrics")).text
    for name in ("request_latency_seconds", "batch_size", "batcher_queue_depth", "inference_seconds"):
        assert name in m


async def test_create_job_and_status(ctx):
    client, redis, settings = await ctx()
    csv_bytes = b"id,text\n1,hello\n2,world\n"
    r = await client.post("/v1/jobs", files={"file": ("f.csv", csv_bytes, "text/csv")})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert (settings.uploads_dir / f"{job_id}.csv").read_bytes() == csv_bytes
    entries = await redis.xrange("jobs")
    assert entries[0][1][b"job_id"].decode() == job_id
    assert await redis.ttl(f"job:{job_id}") > 0

    s = await client.get(f"/v1/jobs/{job_id}")
    assert s.json() == {"job_id": job_id, "status": "queued", "processed": 0, "total": 0, "error": None}
    assert (await client.get(f"/v1/jobs/{job_id}/results")).status_code == 409


async def test_create_job_rejects_bad_csv(ctx):
    client, redis, settings = await ctx()
    r = await client.post("/v1/jobs", files={"file": ("f.csv", b"id,body\n1,x\n", "text/csv")})
    assert r.status_code == 422
    assert await redis.xlen("jobs") == 0
    assert not any(settings.uploads_dir.iterdir())


async def test_create_job_rejects_large_file(ctx):
    client, *_ = await ctx(max_upload_mb=0)
    r = await client.post("/v1/jobs", files={"file": ("f.csv", b"text\nhello\n", "text/csv")})
    assert r.status_code == 413


async def test_unknown_job_404(ctx):
    client, *_ = await ctx()
    assert (await client.get("/v1/jobs/nope")).status_code == 404
    assert (await client.get("/v1/jobs/nope/results")).status_code == 404


async def test_results_streamed_when_done(ctx):
    client, redis, settings = await ctx()
    settings.results_dir.mkdir(parents=True)
    (settings.results_dir / "j1.jsonl").write_text('{"row": 0}\n{"row": 1}\n')
    await redis.hset("job:j1", mapping={"status": "done", "processed": 2, "total": 2})
    r = await client.get("/v1/jobs/j1/results")
    assert r.status_code == 200
    assert r.text.splitlines() == ['{"row": 0}', '{"row": 1}']
    assert r.headers["content-type"].startswith("application/x-ndjson")
