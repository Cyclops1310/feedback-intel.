import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from training.common import SENTIMENT

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def tune_thresholds(probs: np.ndarray, y: np.ndarray, topics: list[str]) -> dict[str, float]:
    """Per-topic threshold that maximises that topic's F1 on validation data."""
    out = {}
    for k, t in enumerate(topics):
        scores = [f1_score(y[:, k], probs[:, k] >= g, zero_division=0) for g in GRID]
        out[t] = float(GRID[int(np.argmax(scores))])
    return out


def topic_metrics(probs: np.ndarray, y: np.ndarray, topics: list[str], thresholds: dict[str, float]) -> dict:
    thr = np.array([thresholds[t] for t in topics])
    pred = (probs >= thr).astype(int)
    p, r, f, s = precision_recall_fscore_support(y, pred, zero_division=0)
    # Macro-average only over topics that occur in this data: a topic absent from a subset
    # (e.g. support_experience in tickets) would otherwise count as F1 = 0.
    present = [k for k in range(len(topics)) if s[k] > 0]
    return {
        "macro_f1": float(np.mean([f[k] for k in present])) if present else 0.0,
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "per_class": {t: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(s[k])}
                      for k, t in enumerate(topics)},
        "n": int(len(y)),
    }


def sentiment_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float((pred == y).mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(SENTIMENT)},
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "n": int(len(y)),
    }


def full_report(topic_probs, topic_y, sources, sent_probs, sent_y, topics, thresholds) -> dict:
    """Overall metrics plus a per-source topic breakdown (the easy and hard sources behave very differently)."""
    rep = {
        "topic": topic_metrics(topic_probs, topic_y, topics, thresholds),
        "sentiment": sentiment_metrics(sent_probs, sent_y),
        "thresholds": thresholds,
        "topic_by_source": {},
    }
    for src in sorted(set(sources)):
        m = np.asarray(sources) == src
        rep["topic_by_source"][src] = topic_metrics(topic_probs[m], topic_y[m], topics, thresholds)
    return rep
