"""The relevance service: one query and its candidate products in, one score per product out.

It owns the gpu and serves product search. The model runs on one thread: a gpu runs one call at a
time. In front of it a count of jobs in flight (running or queued) refuses at once when it is full,
so a burst turns into fast 503s that search answers with its fusion order instead of a pile of slow
requests. A job keeps its place in that count until it really ends: a job past its deadline that is
already running cannot be stopped, it keeps the gpu busy, so it keeps its place too.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from pydantic import BaseModel, ConfigDict, Field

from libs.observability.health import add_health_routes
from services.query.primitives import QueryText
from services.relevance.model import QueryTooLong, RelevanceModel
from services.relevance.settings import RelevanceSettings

log = logging.getLogger("relevance")

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: QueryText
    product_ids: list[str] = Field(min_length=1)


class ScoreResponse(BaseModel):
    # one per product id, in the same order; None for a product the model has no fields for
    scores: list[float | None]


class RelevanceMetrics:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.score_seconds = Histogram(
            "relevance_score_seconds",
            "one request: queue wait and model time",
            registry=registry,
            buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0),
        )
        self.products = Histogram(
            "relevance_products_per_request",
            "products asked about in one request",
            registry=registry,
            buckets=(1, 10, 25, 50, 100, 200, 300),
        )
        self.unknown_products = Counter(
            "relevance_unknown_products_total", "product ids with no fields", registry=registry
        )
        self.refused = Counter(
            "relevance_refused_total", "requests answered 503", ["reason"], registry=registry
        )
        self.jobs_in_flight = Gauge(
            "relevance_jobs_in_flight",
            "model jobs running or queued, including ones whose caller already gave up",
            registry=registry,
        )


class Scorer:
    """The model on one thread of its own, behind a count of jobs in flight and a deadline."""

    def __init__(self, settings: RelevanceSettings, metrics: RelevanceMetrics) -> None:
        self._settings = settings
        self._metrics = metrics
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relevance")
        # jobs running or queued; only the event loop thread changes it, so a plain integer is
        # enough (the end of a job on the model thread is handed back to the loop)
        self.jobs_in_flight = 0
        metrics.jobs_in_flight.set_function(lambda: self.jobs_in_flight)
        self.model: RelevanceModel | None = None

    async def score(self, query: str, product_ids: list[str]) -> list[float | None]:
        model = self.model
        if model is None:
            self._metrics.refused.labels(reason="not_loaded").inc()
            raise HTTPException(503, "the model is not loaded")
        if self.jobs_in_flight >= self._settings.max_inflight:
            self._metrics.refused.labels(reason="overloaded").inc()
            raise HTTPException(503, "overloaded")
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        self.jobs_in_flight += 1
        job: Future[list[float | None]] = self._executor.submit(
            model.score_blocking, query, product_ids
        )
        # the place is given back when the job really ends (done, failed, or cancelled while still
        # queued), on the loop thread, never when its caller stops waiting
        job.add_done_callback(lambda _: loop.call_soon_threadsafe(self._job_ended))
        try:
            # on time out the wrapper is cancelled, which cancels the job if it is still queued (it
            # then never runs); a job already running finishes and keeps its place until then
            scores = await asyncio.wait_for(asyncio.wrap_future(job), self._settings.timeout_s)
        except TimeoutError:
            self._metrics.refused.labels(reason="timeout").inc()
            raise HTTPException(503, "timeout") from None
        except QueryTooLong as error:
            raise HTTPException(422, str(error)) from None
        self._metrics.score_seconds.observe(time.perf_counter() - started)
        self._metrics.products.observe(len(product_ids))
        self._metrics.unknown_products.inc(sum(score is None for score in scores))
        return scores

    def _job_ended(self) -> None:
        self.jobs_in_flight -= 1

    async def start(self, load: Callable[[], RelevanceModel]) -> None:
        """Load the model and score one real product, so the first request does not pay for the
        first run of the session (tokenizing, building the input, the onnx call)."""
        async with asyncio.timeout(self._settings.start_timeout_s):
            model = await asyncio.to_thread(load)
            loop = asyncio.get_running_loop()
            warm = await loop.run_in_executor(
                self._executor, model.score_blocking, "warm up", [model.sample_product_id]
            )
        if warm[0] is None:
            raise RuntimeError("the warm up product was not scored")
        self.model = model
        log.info("relevance model ready", extra={"fields": {"products": model.product_count}})

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def create_app(
    scorer: Scorer,
    settings: RelevanceSettings,
    registry: CollectorRegistry,
    lifespan: Lifespan | None = None,
) -> FastAPI:
    app = FastAPI(title="relevance service", lifespan=lifespan)

    async def model_loaded() -> None:
        if scorer.model is None:
            raise RuntimeError("the model is not loaded")

    add_health_routes(
        app,
        probes={"model": model_loaded},
        registry=registry,
        alive=lambda: True,
        readiness_cache_s=settings.readiness_cache_s,
        probe_timeout_s=settings.probe_timeout_s,
    )

    @app.middleware("http")
    async def limit_body(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # a body over the limit is refused before it is read; 300 product ids and a query are a
        # few kilobytes, so the limit only stops a mistaken or hostile caller
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    @app.post("/v1/score")
    async def score(body: ScoreRequest) -> ScoreResponse:
        if len(body.product_ids) > settings.max_products:
            raise HTTPException(422, f"at most {settings.max_products} products per request")
        return ScoreResponse(scores=await scorer.score(body.query, body.product_ids))

    return app
