"""The relevance service's contract and its refusals, with a fake model in place of the gpu one."""

import asyncio
import threading
import time
from collections.abc import Sequence

import httpx
import pytest
from prometheus_client import CollectorRegistry

from services.relevance.app import RelevanceMetrics, Scorer, create_app
from services.relevance.model import QueryTooLong
from services.relevance.settings import RelevanceSettings


class FakeModel:
    """Scores a product by its id: p1 gets 0.1, p2 gets 0.2; ids starting with x are unknown.
    The query "long" is refused as too long."""

    def __init__(self, delay_s: float = 0.0, gate: threading.Event | None = None) -> None:
        self._delay_s = delay_s
        self._gate = gate
        self.product_count = 2
        self.sample_product_id = "p1"
        self.calls: list[tuple[str, list[str]]] = []

    def score_blocking(self, query: str, product_ids: Sequence[str]) -> list[float | None]:
        self.calls.append((query, list(product_ids)))
        if query == "long":
            raise QueryTooLong("the query has 94 tokens, the model reads at most 93")
        if self._gate is not None:
            self._gate.wait(timeout=5)
        time.sleep(self._delay_s)
        return [None if p.startswith("x") else int(p[1:]) / 10 for p in product_ids]


def client_for(scorer: Scorer, settings: RelevanceSettings) -> httpx.AsyncClient:
    app = create_app(scorer, settings, CollectorRegistry())
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def scorer_with(
    model: FakeModel | None, **settings_values: object
) -> tuple[Scorer, RelevanceSettings]:
    settings = RelevanceSettings(**settings_values)  # type: ignore[arg-type]
    scorer = Scorer(settings, RelevanceMetrics(CollectorRegistry()))
    scorer.model = model  # type: ignore[assignment]
    return scorer, settings


async def test_scores_come_back_in_the_order_asked_and_an_unknown_product_gets_none() -> None:
    scorer, settings = scorer_with(FakeModel())
    async with client_for(scorer, settings) as client:
        answer = await client.post(
            "/v1/score", json={"query": "mouse", "product_ids": ["p2", "x9", "p1"]}
        )
    assert answer.status_code == 200
    assert answer.json() == {"scores": [0.2, None, 0.1]}


async def test_more_products_than_allowed_is_a_client_error() -> None:
    scorer, settings = scorer_with(FakeModel(), max_products=2)
    async with client_for(scorer, settings) as client:
        answer = await client.post(
            "/v1/score", json={"query": "mouse", "product_ids": ["p1", "p2", "p3"]}
        )
    assert answer.status_code == 422


async def test_before_the_model_is_loaded_every_request_is_refused_and_not_ready() -> None:
    scorer, settings = scorer_with(None)
    async with client_for(scorer, settings) as client:
        answer = await client.post("/v1/score", json={"query": "mouse", "product_ids": ["p1"]})
        ready = await client.get("/readyz")
    assert answer.status_code == 503
    assert ready.status_code == 503


async def test_a_full_queue_refuses_at_once_instead_of_waiting() -> None:
    gate = threading.Event()
    scorer, settings = scorer_with(FakeModel(gate=gate), max_inflight=1)
    async with client_for(scorer, settings) as client:
        first = asyncio.create_task(
            client.post("/v1/score", json={"query": "a", "product_ids": ["p1"]})
        )
        await asyncio.sleep(0.05)
        started = time.perf_counter()
        second = await client.post("/v1/score", json={"query": "b", "product_ids": ["p1"]})
        refused_after = time.perf_counter() - started
        gate.set()
        assert (await first).status_code == 200
    assert second.status_code == 503
    assert refused_after < 0.5
    scorer.close()


async def test_a_slow_model_call_is_cut_at_the_deadline() -> None:
    scorer, settings = scorer_with(FakeModel(delay_s=0.5), timeout_s=0.05)
    async with client_for(scorer, settings) as client:
        answer = await client.post("/v1/score", json={"query": "mouse", "product_ids": ["p1"]})
    assert answer.status_code == 503
    scorer.close()


async def test_a_loaded_model_makes_the_service_ready() -> None:
    scorer, settings = scorer_with(FakeModel())
    async with client_for(scorer, settings) as client:
        assert (await client.get("/readyz")).status_code == 200


@pytest.mark.parametrize(
    "body", [{"query": "", "product_ids": ["p1"]}, {"query": "mouse", "product_ids": []}]
)
async def test_an_empty_query_or_no_products_is_a_client_error(body: dict[str, object]) -> None:
    scorer, settings = scorer_with(FakeModel())
    async with client_for(scorer, settings) as client:
        assert (await client.post("/v1/score", json=body)).status_code == 422


async def test_the_warm_up_scores_one_real_product_before_the_service_is_ready() -> None:
    model = FakeModel()
    scorer, _ = scorer_with(None)
    await scorer.start(lambda: model)  # type: ignore[arg-type,return-value]
    assert model.calls == [("warm up", ["p1"])]
    assert scorer.model is model
    scorer.close()


async def test_a_query_longer_than_training_is_a_client_error() -> None:
    scorer, settings = scorer_with(FakeModel())
    async with client_for(scorer, settings) as client:
        answer = await client.post("/v1/score", json={"query": "long", "product_ids": ["p1"]})
    assert answer.status_code == 422
    assert scorer.jobs_in_flight == 0
    scorer.close()


async def test_a_job_past_its_deadline_keeps_its_place_until_the_gpu_is_really_free() -> None:
    gate = threading.Event()
    scorer, settings = scorer_with(FakeModel(gate=gate), max_inflight=1, timeout_s=0.05)
    async with client_for(scorer, settings) as client:
        late = await client.post("/v1/score", json={"query": "a", "product_ids": ["p1"]})
        # the caller got its 503, but the job is still running on the model thread
        assert late.status_code == 503
        assert scorer.jobs_in_flight == 1
        refused = await client.post("/v1/score", json={"query": "b", "product_ids": ["p1"]})
        assert refused.status_code == 503
        assert refused.json()["detail"] == "overloaded"
        # the job ends, its place comes back on the loop
        gate.set()
        for _ in range(100):
            if scorer.jobs_in_flight == 0:
                break
            await asyncio.sleep(0.01)
        assert scorer.jobs_in_flight == 0
        assert (
            await client.post("/v1/score", json={"query": "c", "product_ids": ["p1"]})
        ).status_code == 200
    scorer.close()


async def test_a_body_over_the_limit_is_refused_before_it_is_read() -> None:
    scorer, settings = scorer_with(FakeModel(), max_body_bytes=200)
    async with client_for(scorer, settings) as client:
        answer = await client.post(
            "/v1/score", json={"query": "mouse", "product_ids": ["p1"] * 100}
        )
    assert answer.status_code == 413
