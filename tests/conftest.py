import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.schemas import Prediction, Sentiment, TopicScore

TOPICS = ["billing", "delivery", "app_bug", "account", "product_quality", "support_experience"]
SENT = ["negative", "neutral", "positive"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


class FakeEngine:
    """Stands in for InferenceEngine in API/batcher/worker tests. urgency encodes the input so order is checkable."""

    loaded = True
    model_version = "fake-0.0.1"

    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.delay, self.fail = delay, fail
        self.batches: list[list[str]] = []
        self.lock = threading.Lock()

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        with self.lock:
            self.batches.append(list(texts))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("engine exploded")
        return [Prediction(topics=[TopicScore(label="billing", score=0.9)],
                           sentiment=Sentiment(label="neutral", scores={s: 1 / 3 for s in SENT}),
                           urgency=float(len(t))) for t in texts]


@pytest.fixture(scope="session")
def tiny_artifacts(tmp_path_factory) -> Path:
    """A real (tiny) artifact set: word-level tokenizer + mean-pool ONNX graph with hand-set weights.

    'refund' -> billing, 'parcel' -> delivery, 'bad' -> negative, 'great' -> positive.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    d = tmp_path_factory.mktemp("artifacts")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "refund", "parcel", "bad", "great", "the", "is", "my", "please"]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    tok.save(str(d / "tokenizer.json"))

    H = 8
    E = np.zeros((len(words), H), np.float32)
    E[vocab["refund"], 0] = E[vocab["parcel"], 1] = E[vocab["bad"], 2] = E[vocab["great"], 3] = 8.0
    E[vocab["[PAD]"]] = 100.0  # poison: if padding leaks into the pooling, outputs change visibly
    Wt = np.zeros((H, len(TOPICS)), np.float32)
    Wt[0, 0] = Wt[1, 1] = 10.0
    Ws = np.zeros((H, 3), np.float32)
    Ws[2, 0] = Ws[3, 2] = 10.0

    nodes = [
        helper.make_node("Gather", ["E", "input_ids"], ["emb"]),
        helper.make_node("Cast", ["attention_mask"], ["maskf"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["maskf", "ax2"], ["mask3"]),
        helper.make_node("Mul", ["emb", "mask3"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "ax1"], ["summed"], keepdims=0),
        helper.make_node("ReduceSum", ["mask3", "ax1"], ["count"], keepdims=0),
        helper.make_node("Max", ["count", "eps"], ["count_safe"]),
        helper.make_node("Div", ["summed", "count_safe"], ["pooled"]),
        helper.make_node("MatMul", ["pooled", "Wt"], ["topic_logits"]),
        helper.make_node("MatMul", ["pooled", "Ws"], ["sentiment_logits"]),
    ]
    inits = [numpy_helper.from_array(E, "E"), numpy_helper.from_array(Wt, "Wt"), numpy_helper.from_array(Ws, "Ws"),
             numpy_helper.from_array(np.array([2], np.int64), "ax2"),
             numpy_helper.from_array(np.array([1], np.int64), "ax1"),
             numpy_helper.from_array(np.array([1e-6], np.float32), "eps")]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"])],
        [helper.make_tensor_value_info("topic_logits", TensorProto.FLOAT, ["batch", len(TOPICS)]),
         helper.make_tensor_value_info("sentiment_logits", TensorProto.FLOAT, ["batch", 3])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(d / "model.int8.onnx"))

    (d / "labels.json").write_text(json.dumps(
        {"topics": TOPICS, "topic_thresholds": {t: 0.6 for t in TOPICS}, "sentiment": SENT}))
    (d / "model_card.json").write_text(json.dumps({"version": "tiny-test-int8", "metrics": {}}))
    return d
