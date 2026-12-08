from typing import Literal

from pydantic import BaseModel, Field, field_validator

SentimentLabel = Literal["negative", "neutral", "positive"]
JobState = Literal["queued", "running", "done", "failed"]

MAX_TEXTS = 32
MAX_CHARS = 5000


class TopicScore(BaseModel):
    label: str
    score: float


class Sentiment(BaseModel):
    label: SentimentLabel
    scores: dict[str, float]


class Prediction(BaseModel):
    topics: list[TopicScore]
    sentiment: Sentiment
    urgency: float


class AnalyzeRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)

    @field_validator("texts")
    @classmethod
    def _check_lengths(cls, texts: list[str]) -> list[str]:
        for i, t in enumerate(texts):
            if len(t) > MAX_CHARS:
                raise ValueError(f"texts[{i}] exceeds {MAX_CHARS} characters")
        return texts


class AnalyzeResponse(BaseModel):
    model_version: str
    results: list[Prediction]


class JobCreated(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    job_id: str
    status: JobState
    processed: int
    total: int
    error: str | None = None
