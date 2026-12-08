"""Synchronous, framework-free inference. Shared by the API and the worker (one instance per process)."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from core.schemas import Prediction, Sentiment, TopicScore
from core.urgency import UrgencyScorer


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class InferenceEngine:
    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Tokenizer | None = None
        self.topics: list[str] = []
        self.thresholds = np.zeros(0, dtype=np.float32)
        self.sentiment_labels: list[str] = []
        self.model_version = "unknown"
        self.urgency: UrgencyScorer | None = None
        self.bucket_ratio = 1.5
        self.pad_id = 0

    @property
    def loaded(self) -> bool:
        return self.session is not None

    def load(self, artifacts_dir: Path | str, model_file: str = "model.int8.onnx", max_seq_len: int = 128,
             threads: int = 0, bucket_ratio: float = 1.5, spinning: bool = False) -> "InferenceEngine":
        d = Path(artifacts_dir)
        self._load_meta(d, max_seq_len)
        self.bucket_ratio = bucket_ratio
        if "int8" not in model_file:
            self.model_version = self.model_version.replace("-int8", "-fp32")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if spinning else "0")
        self.session = ort.InferenceSession(str(d / model_file), sess_options=opts, providers=["CPUExecutionProvider"])
        return self

    def _load_meta(self, d: Path, max_seq_len: int) -> None:
        """Labels, thresholds, version, tokenizer and urgency config: everything except the model itself."""
        labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        self.topics = labels["topics"]
        self.thresholds = np.array([labels["topic_thresholds"][t] for t in self.topics], dtype=np.float32)
        self.sentiment_labels = labels["sentiment"]
        card = d / "model_card.json"
        if card.exists():
            self.model_version = json.loads(card.read_text(encoding="utf-8"))["version"]

        tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        tok.enable_truncation(max_length=max_seq_len)
        tok.no_padding()  # we pad ourselves, per length bucket (see _buckets)
        self.pad_id = tok.token_to_id("[PAD]") or 0
        self.tokenizer = tok
        self.urgency = UrgencyScorer(self.topics)

    def _forward(self, ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(self.session.run(["topic_logits", "sentiment_logits"], {"input_ids": ids, "attention_mask": mask}))

    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Raw probabilities: topic [B,K] (sigmoid) and sentiment [B,3] (softmax)."""
        assert self.loaded and self.tokenizer is not None, "call load() first"
        if not texts:
            return np.zeros((0, len(self.topics)), np.float32), np.zeros((0, len(self.sentiment_labels)), np.float32)
        seqs = [e.ids for e in self.tokenizer.encode_batch(texts)]
        topic = np.zeros((len(texts), len(self.topics)), np.float32)
        sent = np.zeros((len(texts), len(self.sentiment_labels)), np.float32)
        for group in self._buckets([len(s) for s in seqs]):
            # Pad to the longest item in this group, not to MAX_SEQ_LEN.
            width = max(len(seqs[i]) for i in group)
            ids = np.full((len(group), width), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(group), width), dtype=np.int64)
            for r, i in enumerate(group):
                ids[r, :len(seqs[i])] = seqs[i]
                mask[r, :len(seqs[i])] = 1
            t, s = self._forward(ids, mask)
            topic[group], sent[group] = sigmoid(t), softmax(s)
        return topic, sent

    def _buckets(self, lengths: list[int]) -> list[list[int]]:
        """Split a batch into groups of similar length, in input-index space.

        Feedback length is very skewed (median ~19 tokens, p90 ~87). Padding a whole batch to
        its longest text made batch-32 cost ~4x more per text than batch-1 on CPU. Grouping
        texts whose length is within bucket_ratio of the group's shortest removes that waste.
        bucket_ratio <= 0 disables it (one group, plain pad-to-longest).
        """
        if self.bucket_ratio <= 0 or len(lengths) == 1:
            return [list(range(len(lengths)))]
        order = sorted(range(len(lengths)), key=lengths.__getitem__)
        groups, cur = [], [order[0]]
        for i in order[1:]:
            if lengths[i] > self.bucket_ratio * lengths[cur[0]] + 8:  # +8: don't split tiny texts
                groups.append(cur)
                cur = [i]
            else:
                cur.append(i)
        groups.append(cur)
        return groups

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        topic_p, sent_p = self.predict_proba(texts)
        neg = sent_p[:, self.sentiment_labels.index("negative")] if len(texts) else np.zeros(0)
        urgency = self.urgency.score(texts, topic_p, neg) if len(texts) else np.zeros(0)
        out = []
        for i in range(len(texts)):
            hits = np.flatnonzero(topic_p[i] >= self.thresholds)
            hits = hits[np.argsort(-topic_p[i][hits])]
            out.append(Prediction(
                topics=[TopicScore(label=self.topics[k], score=round(float(topic_p[i, k]), 4)) for k in hits],
                sentiment=Sentiment(
                    label=self.sentiment_labels[int(sent_p[i].argmax())],
                    scores={l: round(float(sent_p[i, j]), 4) for j, l in enumerate(self.sentiment_labels)},
                ),
                urgency=round(float(urgency[i]), 4),
            ))
        return out
