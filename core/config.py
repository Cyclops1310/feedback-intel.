from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # model
    artifacts_dir: Path = Path("artifacts")
    model_file: str = "model.int8.onnx"  # model.onnx = fp32 variant (benchmarks)
    max_seq_len: int = 128
    ort_threads: int = 0  # 0 = let onnxruntime decide
    # Off by default: on hybrid / shared CPUs, spin-waiting intra-op threads measured 4x slower
    # (see README, "Design notes"). Turn on for dedicated, homogeneous cores.
    ort_spinning: bool = False
    bucket_ratio: float = 1.5  # split batches into similar-length groups; 0 = off (see InferenceEngine._buckets)

    # batching
    batching_enabled: bool = True
    max_batch: int = 32
    max_wait_ms: float = 5.0
    max_queue: int = 1000

    # bulk jobs
    worker_batch: int = 64
    redis_url: str = "redis://localhost:6379/0"
    data_dir: Path = Path("/data")
    max_upload_mb: int = 20
    job_ttl_hours: int = 24
    claim_idle_ms: int = 60_000

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def job_ttl_seconds(self) -> int:
        return self.job_ttl_hours * 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
