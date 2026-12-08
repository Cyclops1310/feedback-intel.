"""Shared helpers for the offline pipeline (never imported by serving code)."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
CHECKPOINTS = ROOT / "checkpoints"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
SENTIMENT = ["negative", "neutral", "positive"]
SEED = 13


def load_label_map() -> dict:
    with open(ROOT / "training" / "label_map.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def topics() -> list[str]:
    return load_label_map()["topics"]


def load_split(split: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{split}.parquet")


def topic_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df["topics"].to_numpy()).astype(np.float32)
