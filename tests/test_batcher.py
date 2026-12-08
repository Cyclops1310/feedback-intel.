import asyncio
import time

import pytest

from api.batcher import Batcher, DirectRunner, QueueFullError, ShuttingDownError
from tests.conftest import FakeEngine

pytestmark = pytest.mark.anyio


async def test_flush_on_size():
    eng = FakeEngine()
    b = Batcher(eng, max_batch=4, max_wait_ms=10_000, max_queue=100)
    b.start()
    t0 = time.perf_counter()
    await b.submit(["a", "bb", "ccc", "dddd"])
    # A full batch must go out immediately, not after the 10 s wait.
    assert time.perf_counter() - t0 < 1.0
    assert eng.batches == [["a", "bb", "ccc", "dddd"]]
    await b.shutdown()


async def test_flush_on_timeout():
    eng = FakeEngine()
    b = Batcher(eng, max_batch=32, max_wait_ms=50, max_queue=100)
    b.start()
    t0 = time.perf_counter()
    await b.submit(["only one"])
    elapsed = time.perf_counter() - t0
    assert 0.04 <= elapsed < 1.0
    assert eng.batches == [["only one"]]
    await b.shutdown()


async def test_concurrent_requests_are_coalesced():
    eng = FakeEngine()
    b = Batcher(eng, max_batch=32, max_wait_ms=50, max_queue=100)
    b.start()
    results = await asyncio.gather(*(b.submit([f"text-{i}"]) for i in range(10)))
    assert len(eng.batches) == 1 and len(eng.batches[0]) == 10
    assert all(len(r) == 1 for r in results)
    await b.shutdown()


async def test_order_preserved_across_batches():
    eng = FakeEngine()
    b = Batcher(eng, max_batch=3, max_wait_ms=5, max_queue=100)
    b.start()
    texts = ["x" * n for n in range(1, 11)]  # urgency == len(text) in FakeEngine
    preds = await b.submit(texts)
    assert [p.urgency for p in preds] == list(range(1, 11))
    assert all(len(batch) <= 3 for batch in eng.batches)
    await b.shutdown()


async def test_backpressure():
    eng = FakeEngine(delay=0.3)
    b = Batcher(eng, max_batch=2, max_wait_ms=1, max_queue=4)
    b.start()
    first = asyncio.create_task(b.submit(["a", "b"]))  # occupies the engine
    await asyncio.sleep(0.05)
    second = asyncio.create_task(b.submit(["c", "d", "e"]))  # queued (3 <= 4)
    await asyncio.sleep(0.01)
    with pytest.raises(QueueFullError):
        await b.submit(["f", "g"])  # 3 + 2 > 4
    await asyncio.gather(first, second)
    await b.shutdown()


async def test_engine_error_propagates_and_loop_survives():
    eng = FakeEngine(fail=True)
    b = Batcher(eng, max_batch=4, max_wait_ms=1, max_queue=100)
    b.start()
    with pytest.raises(RuntimeError):
        await b.submit(["boom"])
    eng.fail = False
    assert len(await b.submit(["ok"])) == 1
    await b.shutdown()


async def test_shutdown_drains_then_rejects():
    eng = FakeEngine(delay=0.05)
    b = Batcher(eng, max_batch=2, max_wait_ms=1, max_queue=100)
    b.start()
    pending = [asyncio.create_task(b.submit([f"t{i}"])) for i in range(6)]
    await asyncio.sleep(0)  # let them enqueue
    await b.shutdown()
    done = await asyncio.wait_for(asyncio.gather(*pending), 1.0)  # every accepted request got an answer
    assert all(len(r) == 1 for r in done)
    assert sum(len(x) for x in eng.batches) == 6
    with pytest.raises(ShuttingDownError):
        await b.submit(["late"])


async def test_direct_runner_calls_engine_per_request():
    eng = FakeEngine()
    r = DirectRunner(eng)
    await asyncio.gather(r.submit(["a"]), r.submit(["b"]))
    assert sorted(eng.batches) == [["a"], ["b"]]
    await r.shutdown()
