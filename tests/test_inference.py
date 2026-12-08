import numpy as np
import pytest

from core.inference import InferenceEngine
from tests.conftest import TOPICS


@pytest.fixture(scope="module")
def engine(tiny_artifacts):
    return InferenceEngine().load(tiny_artifacts, "model.int8.onnx", max_seq_len=16)


def test_load_metadata(engine):
    assert engine.loaded
    assert engine.topics == TOPICS
    assert engine.model_version == "tiny-test-int8"


def test_output_shapes(engine):
    tp, sp = engine.predict_proba(["refund please", "the parcel", "great"])
    assert tp.shape == (3, len(TOPICS)) and sp.shape == (3, 3)
    np.testing.assert_allclose(sp.sum(1), 1.0, rtol=1e-5)
    assert ((tp >= 0) & (tp <= 1)).all()


def test_thresholds_select_topics(engine):
    refund, parcel, neutral = engine.predict_batch(["my refund please", "the parcel", "the is my"])
    assert [t.label for t in refund.topics] == ["billing"]
    assert [t.label for t in parcel.topics] == ["delivery"]
    assert neutral.topics == []  # every topic sits at p=0.5 < threshold 0.6


def test_sentiment_labels(engine):
    bad, great = engine.predict_batch(["bad bad", "great great"])
    assert bad.sentiment.label == "negative" and bad.sentiment.scores["negative"] > 0.9
    assert great.sentiment.label == "positive"
    assert set(bad.sentiment.scores) == {"negative", "neutral", "positive"}


def test_order_preserved(engine):
    texts = ["great", "refund", "bad", "parcel"] * 5
    preds = engine.predict_batch(texts)
    topic_of = [p.topics[0].label if p.topics else None for p in preds]
    assert topic_of == [None, "billing", None, "delivery"] * 5
    assert [p.sentiment.label for p in preds[0::4]] == ["positive"] * 5
    assert [p.sentiment.label for p in preds[2::4]] == ["negative"] * 5


def test_padding_does_not_change_scores(engine):
    # Batch-mate is much longer, so "refund" gets padded; the [PAD] embedding is poisoned in the fixture.
    alone = engine.predict_proba(["refund"])
    batched = engine.predict_proba(["refund", "the is my please the is my please parcel"])
    np.testing.assert_allclose(alone[0][0], batched[0][0], atol=1e-6)
    np.testing.assert_allclose(alone[1][0], batched[1][0], atol=1e-6)


def test_pads_to_longest_not_max_len(engine):
    widths = []
    real = engine._forward
    engine._forward = lambda ids, mask: (widths.append(ids.shape[1]), real(ids, mask))[1]
    try:
        old, engine.bucket_ratio = engine.bucket_ratio, 0
        engine.predict_proba(["refund", "the parcel"])
    finally:
        engine._forward, engine.bucket_ratio = real, old
    assert widths == [4]  # [CLS] the parcel [SEP], not max_seq_len=16


def test_length_buckets_group_similar_lengths(engine):
    groups = engine._buckets([5, 100, 6, 90, 7])
    assert sorted(map(sorted, groups)) == [[0, 2, 4], [1, 3]]
    engine.bucket_ratio, old = 0, engine.bucket_ratio
    assert engine._buckets([5, 100, 6]) == [[0, 1, 2]]
    engine.bucket_ratio = old


def test_bucketing_does_not_change_results(tiny_artifacts):
    texts = ["refund", "the is my please " * 3 + "parcel", "great", "bad bad bad bad bad bad bad bad bad bad"]
    on = InferenceEngine().load(tiny_artifacts, max_seq_len=64, bucket_ratio=1.5).predict_proba(texts)
    off = InferenceEngine().load(tiny_artifacts, max_seq_len=64, bucket_ratio=0).predict_proba(texts)
    np.testing.assert_allclose(on[0], off[0], atol=1e-6)
    np.testing.assert_allclose(on[1], off[1], atol=1e-6)


def test_empty_and_long_input(engine):
    preds = engine.predict_batch(["", "refund " * 10_000])
    assert len(preds) == 2
    assert preds[1].topics[0].label == "billing"  # truncated, still classified
    assert engine.predict_batch([]) == []


def test_urgency_bounds_and_keywords(engine):
    calm, angry = engine.predict_batch(["great great", "bad refund, charged twice!"])
    assert 0.0 <= calm.urgency <= 1.0 and 0.0 <= angry.urgency <= 1.0
    assert angry.urgency > calm.urgency
