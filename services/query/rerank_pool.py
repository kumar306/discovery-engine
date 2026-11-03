"""The rerank pool of the query service: the cross encoder behind the async Reranker seam.

The chunk flow asks a Reranker for scores (rerank.py). The real model (rerank_onnx.py) is a
blocking cpu call that cannot be interrupted, so it runs here on threads of its own, apart from
the threads of the query encoder, and a rerank never makes a plain search wait in the encoder's
queue. The pool adds what the flow relies on:

- a bulkhead: how many requests may be inside at once, a full one refuses at once, never waits
- a time limit: the caller is answered when it passes, and the thread is given the same deadline
  so it stops at the next batch instead of finishing work nobody waits for
- a load step at start up that can fail without taking the service down: plain search must
  keep working when the model file is broken

Every way a rerank can be refused is a RerankUnavailable with a reason, the flow then answers in
fusion order and says so. What the pool does not do is create cores: rerank threads and encoder
threads share the cpu of the pod.
"""

import asyncio
import functools
import logging
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from libs.observability.metrics import QueryMetrics
from libs.resilience.bulkhead import Bulkhead, Overloaded
from services.query.rerank import RerankUnavailable
from services.query.rerank_onnx import build_onnx_cross_encoder
from services.query.settings import QuerySettings

log = logging.getLogger("query.rerank_pool")


class BlockingScorer(Protocol):
    """What the pool needs from the model side, the real cross encoder and the test stubs fit."""

    def score_blocking(
        self, question: str, texts: Sequence[str], deadline: float
    ) -> list[float | None]: ...


class RerankPool:
    def __init__(
        self,
        load: Callable[[], BlockingScorer],
        workers: int,
        max_inflight: int,
        timeout_s: float,
        start_timeout_s: float,
        wait_observer: Callable[[float], None] | None = None,
    ) -> None:
        self._load = load
        self._timeout_s = timeout_s
        self._start_timeout_s = start_timeout_s
        # told, from the model thread, how long a job waited in the queue before its call began,
        # nothing happens when it is None
        self._wait_observer = wait_observer
        # threads of their own, apart from the executor of the query encoder
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rerank")
        # a permit is one request inside the pool, queued or running, a wait of zero means a full
        # bulkhead refuses at once
        self._bulkhead = Bulkhead(max_inflight, wait_timeout=0.0)
        # set by start, None while the model is not loaded
        self._scorer: BlockingScorer | None = None

    @property
    def model_loaded(self) -> bool:
        return self._scorer is not None

    @property
    def in_flight(self) -> int:
        return self._bulkhead.in_flight

    async def score(self, question: str, texts: Sequence[str]) -> list[float | None]:
        scorer = self._scorer
        if scorer is None:
            # start logged why the model is not there, every rerank falls back
            raise RerankUnavailable("error")
        try:
            # no waiting for a permit: a full bulkhead means the caller falls back at once
            async with self._bulkhead:
                loop = asyncio.get_running_loop()
                # the clock starts when the job is handed to the pool, so the wait in the queue is
                # part of the budget, and the thread gets the same deadline to stop on
                submitted = time.monotonic()
                job = functools.partial(
                    self._run, scorer, question, list(texts), submitted + self._timeout_s, submitted
                )
                # the model call cannot be interrupted, the timeout stops the waiting, and a job
                # that is still queued when its caller gives up is dropped and never runs
                return await asyncio.wait_for(
                    loop.run_in_executor(self._executor, job), timeout=self._timeout_s
                )
        except Overloaded:
            raise RerankUnavailable("overloaded") from None
        except TimeoutError:
            # the caller's wait ran out, or the thread stopped itself at the deadline
            raise RerankUnavailable("timeout") from None

    def _run(
        self,
        scorer: BlockingScorer,
        question: str,
        texts: list[str],
        deadline: float,
        submitted: float,
    ) -> list[float | None]:
        # the job just left the queue: the time since it was handed over is the wait, a job
        # dropped while queued never gets here, so it never reports a wait
        if self._wait_observer is not None:
            self._wait_observer(time.monotonic() - submitted)
        return scorer.score_blocking(question, texts, deadline)

    async def start(self) -> None:
        """Load the model and run one small call. A model that cannot be loaded costs the rerank.

        It never raises: a missing or broken model file, a wrong model name or a load that takes
        longer than start_timeout_s are logged (the exception type only) and leave the pool
        without a model, so every rerank falls back while plain search keeps working.
        """
        try:
            async with asyncio.timeout(self._start_timeout_s):
                # reading the files and building the onnx session is seconds of cpu, off the loop
                scorer = await asyncio.to_thread(self._load)
                # one small call on a rerank thread, so the first real request does not pay for
                # the first run of the session
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    self._executor, scorer.score_blocking, "warm up", ["warm up"], math.inf
                )
        except Exception as error:
            log.error(
                "rerank model not available",
                extra={"fields": {"error_type": type(error).__name__}},
            )
            return
        self._scorer = scorer

    def close(self) -> None:
        # a running job ends at its next batch boundary, queued jobs are dropped, not run
        self._executor.shutdown(wait=True, cancel_futures=True)


def build_rerank_pool(settings: QuerySettings, metrics: QueryMetrics) -> RerankPool | None:
    """The pool for the configured model, wired to its metrics. None when no model is configured."""
    if settings.rerank_model is None:
        return None
    model_name = settings.rerank_model
    pool = RerankPool(
        load=functools.partial(
            build_onnx_cross_encoder,
            model_name,
            settings.rerank_threads,
            settings.rerank_batch,
            # the model name comes from the settings, a closed set, never from a request
            lambda count: metrics.rerank_nonfinite.labels(model=model_name).inc(count),
        ),
        workers=settings.rerank_workers,
        max_inflight=settings.max_inflight_rerank,
        timeout_s=settings.rerank_timeout_s,
        start_timeout_s=settings.rerank_start_timeout_s,
        wait_observer=metrics.rerank_wait_seconds.observe,
    )
    # read at the moment of a scrape, nothing is counted on the request path
    metrics.rerank_inflight.set_function(lambda: pool.in_flight)
    metrics.rerank_model_loaded.set_function(lambda: 1.0 if pool.model_loaded else 0.0)
    return pool
