from fastapi import APIRouter, HTTPException, Request

from api.batcher import QueueFullError, ShuttingDownError
from core.schemas import AnalyzeRequest, AnalyzeResponse

router = APIRouter()


@router.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
    state = request.app.state
    if state.engine is None or not state.engine.loaded:
        raise HTTPException(503, "model not loaded", headers={"Retry-After": "5"})
    try:
        preds = await state.runner.submit(body.texts)
    except QueueFullError:
        raise HTTPException(503, "server overloaded, retry later", headers={"Retry-After": "1"})
    except ShuttingDownError:
        raise HTTPException(503, "shutting down", headers={"Retry-After": "5"})
    return AnalyzeResponse(model_version=state.engine.model_version, results=preds)
