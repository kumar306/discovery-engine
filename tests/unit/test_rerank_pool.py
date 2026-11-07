"""The rerank pool: its limits and its load step, with a scorer that waits on a gate.

No model here: a fake scorer stands in for the cross encoder and a threading.Event holds it, so a
test can have a job running, queued or finished exactly when it needs one. What the model scores
is tested in test_rerank_onnx.py.
"""

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence

import pytest
from prometheus_client import CollectorRegistry

from libs.observability.metrics import QueryMetrics
from services.query import rerank_pool as rerank_pool_module
from services.query.rerank import RerankUnavailable
from services.query.rerank_pool import BlockingScorer, RerankPool, build_rerank_pool
from services.query.settings import QuerySettings
from tests.unit.test_query_api import Rig, chunk_rankings, chunks
from tests.unit.test_query_encoder import FakeDense, FakeSparse, embedder_with


class FakeScorer:
    """Stands in for the cross encoder. It answers after its gate opens, a text's score is its
    length unless the test gave scores by the first words of the text."""

    def __init__(self) -> None:
        # open by default, a test closes it to hold a job inside the model
        self.gate = threading.Event()
        self.gate.set()
        self.error: BaseException | None = None
        self.scores: dict[str, float] = {}
        # one entry per call: the question, the texts and the deadline it was given
        self.calls: list[tuple[str, list[str], float]] = []
        # the questions of the calls that ran to the end
        self.finished: list[str] = []

    def score_blocking(
        self, question: str, texts: Sequence[str], deadline: float
    ) -> list[float | None]:
        self.calls.append((question, list(texts), deadline))
        self.gate.wait(5.0)
        if self.error is not None:
            raise self.error
        self.finished.append(question)
        return [self.scores.get(text.split(" word")[0], float(len(text))) for text in texts]


# every pool a test starts, closed after the test with its gate open, so no thread outlives it
POOLS: list[tuple[RerankPool, FakeScorer]] = []


@pytest.fixture(autouse=True)
def release_and_close_every_pool() -> Iterator[None]:
    yield
    for pool, scorer in POOLS:
        scorer.gate.set()
        pool.close()
    POOLS.clear()


async def started(
    scorer: FakeScorer,
    load: Callable[[], BlockingScorer] | None = None,
    workers: int = 2,
    max_inflight: int = 4,
    timeout_s: float = 1.0,
    start_timeout_s: float = 5.0,
    wait_observer: Callable[[float], None] | None = None,
) -> RerankPool:
    pool = RerankPool(
        load or (lambda: scorer),
        workers,
        max_inflight,
        timeout_s,
        start_timeout_s,
        wait_observer,
    )
    POOLS.append((pool, scorer))
    await pool.start()
    return pool


async def until(condition: Callable[[], bool], limit_s: float = 2.0) -> None:
    deadline = time.monotonic() + limit_s
    while not condition():
        assert time.monotonic() < deadline, "the condition never became true"
        await asyncio.sleep(0.005)


def questions(scorer: FakeScorer) -> list[str]:
    return [question for question, _, _ in scorer.calls]


async def test_scores_come_back_one_per_text_in_order() -> None:
    pool = await started(FakeScorer())
    assert await pool.score("q", ["a", "bbb", "cc"]) == [1.0, 3.0, 2.0]


async def test_start_loads_the_model_and_warms_it_up_once() -> None:
    scorer = FakeScorer()
    loads: list[int] = []

    def load() -> FakeScorer:
        loads.append(1)
        return scorer

    pool = RerankPool(load, 2, 4, 1.0, 5.0)
    POOLS.append((pool, scorer))
    assert not pool.model_loaded
    await pool.start()
    assert pool.model_loaded
    assert loads == [1]
    assert questions(scorer) == ["warm up"]


async def test_a_model_that_cannot_be_loaded_costs_the_rerank_and_not_the_start(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def load() -> FakeScorer:
        raise OSError("secret path of the model file")

    with caplog.at_level(logging.ERROR, logger="query.rerank_pool"):
        pool = await started(FakeScorer(), load=load)
    assert not pool.model_loaded
    with pytest.raises(RerankUnavailable) as caught:
        await pool.score("q", ["a"])
    assert caught.value.reason == "error"
    (record,) = [record for record in caplog.records if record.name == "query.rerank_pool"]
    assert record.__dict__["fields"] == {"error_type": "OSError"}
    assert "secret" not in caplog.text


async def test_a_load_that_never_ends_is_given_up_and_the_service_starts_anyway() -> None:
    release = threading.Event()

    def load() -> FakeScorer:
        release.wait(5.0)
        return FakeScorer()

    try:
        began = time.perf_counter()
        pool = await started(FakeScorer(), load=load, start_timeout_s=0.05)
        assert time.perf_counter() - began < 2.0
        assert not pool.model_loaded
    finally:
        release.set()


async def test_a_model_that_is_too_slow_becomes_a_timeout_and_frees_its_permit() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, timeout_s=0.05)
    scorer.gate.clear()
    with pytest.raises(RerankUnavailable) as caught:
        await pool.score("q", ["a"])
    assert caught.value.reason == "timeout"
    assert pool.in_flight == 0


async def test_a_full_bulkhead_refuses_at_once_without_waiting_or_reaching_the_model() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, max_inflight=1, timeout_s=5.0)
    scorer.gate.clear()
    first = asyncio.create_task(pool.score("first", ["a"]))
    await until(lambda: pool.in_flight == 1)
    began = time.perf_counter()
    with pytest.raises(RerankUnavailable) as caught:
        await pool.score("second", ["b"])
    assert caught.value.reason == "overloaded"
    assert time.perf_counter() - began < 0.1
    assert not first.done()
    scorer.gate.set()
    assert await first == [1.0]
    assert "second" not in questions(scorer)


async def test_a_job_dropped_while_it_is_queued_never_runs() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, workers=1, max_inflight=2, timeout_s=0.1)
    scorer.gate.clear()
    running = asyncio.create_task(pool.score("running", ["a"]))
    await until(lambda: "running" in questions(scorer))
    # the only thread is busy, so this job waits in the queue until its caller gives up
    with pytest.raises(RerankUnavailable) as queued:
        await pool.score("queued", ["b"])
    assert queued.value.reason == "timeout"
    with pytest.raises(RerankUnavailable):
        await running
    scorer.gate.set()
    pool.close()
    assert questions(scorer) == ["warm up", "running"]


async def test_the_thread_gets_a_deadline_that_matches_the_timeout() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, timeout_s=2.0)
    before = time.monotonic()
    await pool.score("q", ["a"])
    after = time.monotonic()
    deadline = scorer.calls[-1][2]
    assert before + 2.0 <= deadline <= after + 2.0


async def test_the_wait_in_the_queue_is_reported_when_a_job_starts() -> None:
    waits: list[float] = []
    pool = await started(FakeScorer(), wait_observer=waits.append)
    await pool.score("q", ["a"])
    assert len(waits) == 1
    assert 0.0 <= waits[0] < 1.0


async def test_a_crash_of_the_model_comes_through_and_frees_the_permit() -> None:
    scorer = FakeScorer()
    pool = await started(scorer)
    scorer.error = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        await pool.score("q", ["a"])
    assert pool.in_flight == 0


async def test_a_saturated_rerank_pool_does_not_delay_the_query_encoder() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, workers=2, max_inflight=4, timeout_s=5.0)
    scorer.gate.clear()
    busy = [asyncio.create_task(pool.score(f"busy {n}", ["a"])) for n in (1, 2)]
    await until(lambda: len(scorer.calls) == 3)
    embedder = embedder_with(FakeDense(), FakeSparse(), workers=1)
    try:
        vector = await asyncio.wait_for(embedder.embed_query_dense("shoes", 5.0), timeout=1.0)
        assert vector == [1.0] * 4
    finally:
        embedder.close()
        scorer.gate.set()
        await asyncio.gather(*busy)


async def test_close_waits_for_the_running_job_and_drops_the_queued_ones() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, workers=1, max_inflight=2, timeout_s=5.0)
    scorer.gate.clear()
    running = asyncio.create_task(pool.score("running", ["a"]))
    await until(lambda: "running" in questions(scorer))
    queued = asyncio.create_task(pool.score("queued", ["b"]))
    await until(lambda: pool.in_flight == 2)
    threading.Timer(0.1, scorer.gate.set).start()
    pool.close()
    assert "running" in scorer.finished
    assert "queued" not in questions(scorer)
    assert await running == [1.0]
    with pytest.raises(asyncio.CancelledError):
        await queued


# ---------------- through the chunk route, with the real pool and a fake scorer


async def test_a_reranked_chunk_request_goes_through_the_pool() -> None:
    scorer = FakeScorer()
    scorer.scores = {"p2 chunk 0": 0.9, "p3 chunk 0": 0.5, "p1 chunk 1": 0.1, "p1 chunk 0": -2.0}
    rig = Rig(reranker=await started(scorer))
    chunk_rankings(rig)
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == ["p2-0", "p3-0", "p1-1", "p1-0"]
    assert body["degraded"] == []


async def test_a_full_pool_gives_the_fusion_order_and_says_rerank_is_degraded() -> None:
    scorer = FakeScorer()
    pool = await started(scorer, max_inflight=1, timeout_s=5.0)
    rig = Rig(reranker=pool)
    chunk_rankings(rig)
    scorer.gate.clear()
    holder = asyncio.create_task(pool.score("holder", ["a"]))
    await until(lambda: pool.in_flight == 1)
    response = await chunks(rig, {"query": "shoes", "rerank": True})
    scorer.gate.set()
    await holder
    assert response.status_code == 200
    body = response.json()
    assert [item["point_id"] for item in body["chunks"]] == ["p1-1", "p1-0", "p3-0", "p2-0"]
    assert body["degraded"] == ["rerank"]
    assert rig.rerank_fallback_count("overloaded") == 1


async def test_a_slow_model_gives_the_fusion_order_and_a_timeout_reason() -> None:
    scorer = FakeScorer()
    rig = Rig(reranker=await started(scorer, timeout_s=0.05))
    chunk_rankings(rig)
    scorer.gate.clear()
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == ["p1-1", "p1-0", "p3-0", "p2-0"]
    assert body["degraded"] == ["rerank"]
    assert rig.rerank_fallback_count("timeout") == 1


async def test_a_pool_without_a_model_gives_the_fusion_order_and_an_error_reason() -> None:
    def load() -> FakeScorer:
        raise OSError("no model file")

    rig = Rig(reranker=await started(FakeScorer(), load=load))
    chunk_rankings(rig)
    response = await chunks(rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 200
    assert response.json()["degraded"] == ["rerank"]
    assert rig.rerank_fallback_count("error") == 1


# ---------------- the wiring of the pool to the settings and the metrics


def test_no_model_in_the_settings_means_no_pool() -> None:
    settings = QuerySettings(rerank_model=None)
    assert build_rerank_pool(settings, QueryMetrics(CollectorRegistry())) is None


async def test_the_pool_for_a_configured_model_is_wired_to_its_settings_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scorer = FakeScorer()
    built: list[tuple[str, int, int]] = []
    callbacks: list[Callable[[int], None]] = []

    def fake_build(
        model_name: str, threads: int, batch_size: int, on_nonfinite: Callable[[int], None]
    ) -> FakeScorer:
        built.append((model_name, threads, batch_size))
        callbacks.append(on_nonfinite)
        return scorer

    monkeypatch.setattr(rerank_pool_module, "build_onnx_cross_encoder", fake_build)
    registry = CollectorRegistry()
    settings = QuerySettings(rerank_model="some/model", rerank_threads=3, rerank_batch=8)
    pool = build_rerank_pool(settings, QueryMetrics(registry))
    assert pool is not None
    POOLS.append((pool, scorer))
    assert registry.get_sample_value("query_rerank_model_loaded") == 0.0
    await pool.start()
    assert built == [("some/model", 3, 8)]
    assert registry.get_sample_value("query_rerank_model_loaded") == 1.0
    assert registry.get_sample_value("query_rerank_inflight") == 0.0
    await pool.score("q", ["a"])
    assert registry.get_sample_value("query_rerank_wait_seconds_count") == 1.0
    # the callback given to the model side counts garbage scores under the model's name
    callbacks[0](3)
    assert registry.get_sample_value("query_rerank_nonfinite_total", {"model": "some/model"}) == 3.0
