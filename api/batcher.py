"""Dynamic batcher: coalesces concurrent single-text requests into one engine call."""
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from api import metrics
from core.schemas import Prediction

log = logging.getLogger(__name__)


class Engine(Protocol):
    def predict_batch(self, texts: list[str]) -> list[Prediction]: ...


class QueueFullError(Exception):
    """Raised when accepting more work would exceed MAX_QUEUE (mapped to HTTP 503)."""


class ShuttingDownError(Exception):
    pass


Item = tuple[str, asyncio.Future]
_STOP = ("", None)  # sentinel: enqueued last on shutdown, so everything before it is drained


class Batcher:
    def __init__(self, engine: Engine, max_batch: int = 32, max_wait_ms: float = 5.0, max_queue: int = 1000):
        self.engine = engine
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000
        self.max_queue = max_queue
        self.queue: asyncio.Queue[Item] = asyncio.Queue()
        # One inference at a time: ONNX already uses all intra-op threads, so parallel
        # batches would only fight over cores.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self._task: asyncio.Task | None = None
        self._accepting = False
        self._stopping = False

    def start(self) -> None:
        self._accepting = True
        self._task = asyncio.create_task(self._run(), name="batcher")

    async def submit(self, texts: list[str]) -> list[Prediction]:
        if not self._accepting:
            raise ShuttingDownError()
        # All-or-nothing admission so a request never gets partially queued.
        if self.queue.qsize() + len(texts) > self.max_queue:
            raise QueueFullError()
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in texts]
        for text, fut in zip(texts, futures):
            self.queue.put_nowait((text, fut))
        metrics.QUEUE_DEPTH.set(self.queue.qsize())
        return list(await asyncio.gather(*futures))

    async def _collect(self) -> list[Item]:
        batch: list[Item] = []
        item = await self.queue.get()
        deadline = time.perf_counter() + self.max_wait
        while True:
            if item is _STOP:
                self._stopping = True
                break
            batch.append(item)
            if len(batch) >= self.max_batch:
                break
            # Take whatever is already queued without yielding first.
            try:
                item = self.queue.get_nowait()
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                item = await asyncio.wait_for(self.queue.get(), remaining)
            except TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopping:
            batch = await self._collect()
            metrics.QUEUE_DEPTH.set(self.queue.qsize())
            # Skip items whose caller already went away (cancelled request).
            batch = [(t, f) for t, f in batch if not f.done()]
            if not batch:
                continue
            texts = [t for t, _ in batch]
            t0 = time.perf_counter()
            try:
                preds = await loop.run_in_executor(self.executor, self.engine.predict_batch, texts)
            except Exception as e:  # propagate to every waiting request, keep the loop alive
                log.exception("batch inference failed")
                for _, f in batch:
                    if not f.done():
                        f.set_exception(e)
                continue
            metrics.INFERENCE_TIME.observe(time.perf_counter() - t0)
            metrics.BATCH_SIZE.observe(len(batch))
            for (_, f), p in zip(batch, preds):
                if not f.done():
                    f.set_result(p)

    async def shutdown(self, timeout: float = 10.0) -> None:
        """Stop accepting, drain everything already queued, then stop the loop."""
        self._accepting = False
        if self._task:
            self.queue.put_nowait(_STOP)
            try:
                await asyncio.wait_for(self._task, timeout)
            except TimeoutError:
                log.warning("batcher drain timed out; failing remaining requests")
                while not self.queue.empty():
                    _, f = self.queue.get_nowait()
                    if f is not None and not f.done():
                        f.set_exception(ShuttingDownError())
        self.executor.shutdown(wait=True)


class DirectRunner:
    """BATCHING_ENABLED=false: one engine call per request (benchmark comparison)."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

    def start(self) -> None:
        pass

    async def submit(self, texts: list[str]) -> list[Prediction]:
        t0 = time.perf_counter()
        preds = await asyncio.get_running_loop().run_in_executor(self.executor, self.engine.predict_batch, texts)
        metrics.INFERENCE_TIME.observe(time.perf_counter() - t0)
        metrics.BATCH_SIZE.observe(len(texts))
        return preds

    async def shutdown(self, timeout: float = 10.0) -> None:
        self.executor.shutdown(wait=True)
