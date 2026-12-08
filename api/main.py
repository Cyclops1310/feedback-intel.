import asyncio
import logging
import time
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from api import metrics
from api.batcher import Batcher, DirectRunner
from api.routes_analyze import router as analyze_router
from api.routes_jobs import router as jobs_router
from core.config import Settings, get_settings
from core.inference import InferenceEngine

log = logging.getLogger("api")


def create_app(settings: Settings | None = None, engine=None, redis=None) -> FastAPI:
    """App factory. Tests inject a fake engine and fakeredis; production builds both in lifespan."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.engine = engine
        if app.state.engine is None:
            # Load once per process, off the event loop (it takes a second or two).
            app.state.engine = await asyncio.to_thread(
                InferenceEngine().load, settings.artifacts_dir, settings.model_file, settings.max_seq_len,
                settings.ort_threads, settings.bucket_ratio, settings.ort_spinning)
            log.info("model %s loaded", app.state.engine.model_version)
        app.state.redis = redis if redis is not None else aioredis.from_url(settings.redis_url)
        runner = (Batcher(app.state.engine, settings.max_batch, settings.max_wait_ms, settings.max_queue)
                  if settings.batching_enabled else DirectRunner(app.state.engine))
        runner.start()
        app.state.runner = runner
        try:
            yield
        finally:
            await runner.shutdown()
            if redis is None:
                await app.state.redis.aclose()

    app = FastAPI(title="Feedback Intelligence API", version="1.0", lifespan=lifespan)
    app.include_router(analyze_router)
    app.include_router(jobs_router)

    @app.middleware("http")
    async def observe_latency(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        if path != "/metrics":
            metrics.REQUEST_LATENCY.labels(path, request.method, str(response.status_code)).observe(
                time.perf_counter() - t0)
        return response

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        engine = getattr(request.app.state, "engine", None)
        model_ok = engine is not None and engine.loaded
        try:
            redis_ok = bool(await asyncio.wait_for(request.app.state.redis.ping(), 1.0))
        except Exception:
            redis_ok = False
        ready = model_ok and redis_ok
        return JSONResponse({"ready": ready, "model_loaded": model_ok, "redis": redis_ok,
                             "model_version": engine.model_version if model_ok else None},
                            status_code=200 if ready else 503)

    @app.get("/metrics")
    async def prometheus() -> Response:
        body, ctype = metrics.render()
        return Response(body, media_type=ctype)

    return app


app = create_app()  # uvicorn api.main:app (model loads in lifespan, not at import)
