from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).with_name("urgency.yaml")


class UrgencyScorer:
    """Deterministic triage heuristic (see urgency.yaml). Explainable by design; not learned."""

    def __init__(self, topics: list[str], config_path: Path = DEFAULT_CONFIG):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.w_neg = float(cfg["w_neg"])
        self.w_topic = float(cfg["w_topic"])
        self.w_kw = float(cfg["w_kw"])
        self.topic_weight = np.array([float(cfg["topic_weight"].get(t, 0.0)) for t in topics], dtype=np.float32)
        self.keywords = [k.lower() for k in cfg["keywords"]]

    def keyword_hit(self, text: str) -> float:
        # Normalise curly apostrophes so "can’t login" matches "can't login".
        t = text.lower().replace("’", "'")
        return 1.0 if any(k in t for k in self.keywords) else 0.0

    def score(self, texts: list[str], topic_probs: np.ndarray, p_negative: np.ndarray) -> np.ndarray:
        topic_term = (topic_probs * self.topic_weight).max(axis=1) if topic_probs.shape[1] else 0.0
        kw = np.array([self.keyword_hit(t) for t in texts], dtype=np.float32)
        raw = self.w_neg * p_negative + self.w_topic * topic_term + self.w_kw * kw
        return np.clip(raw, 0.0, 1.0)
