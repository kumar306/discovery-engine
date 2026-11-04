"""The http client for `query`: its request, every way the answer goes wrong, the breaker."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

import httpx
import pytest
from pydantic import ValidationError

from libs.resilience.breaker import CircuitState
from services.rag.context import RagConfigError
from services.rag.query_client import QueryClient, QueryUnavailable
from services.rag.query_http import HttpQueryClient, query_probe
from services.rag.settings import RagSettings

CHUNK = {
    "point_id": "p1",
    "doc_id": "d1",
    "chunk_idx": 0,
    "text": "Title | Brand | red\nbody",
    "title": "Title",
    "brand": "Brand",
    "color": "red",
    "rrf": 0.03,
    "dense_rank": 1,
    "sparse_rank": None,
    "rerank_score": 4.5,
    "rerank_rank": 1,
}
ANSWER = {
    "request_id": "r-1",
    "chunks": [CHUNK],
    "degraded": [],
    "rerank_skipped": [],
    "timings_ms": {"total": 12.0},
}

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Rig:
    """A client wired to a fake `query`: `answer` decides what comes back, `seen` records calls."""

    def __init__(self, **settings: float) -> None:
        self.settings = RagSettings.model_validate(settings)
        self.seen: list[httpx.Request] = []
        self.answer: Handler = self.ok
        self.clock = FakeClock()
        self.http = httpx.AsyncClient(
            transport=httpx.MockTransport(self.handle), base_url="http://query"
        )
        self.client = HttpQueryClient(self.http, self.settings, self.clock)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return await self.answer(request)

    async def ok(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ANSWER)

    def always(self, status: int, **kwargs: object) -> None:
        async def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, **kwargs)  # type: ignore[arg-type]

        self.answer = answer


# ---- the request and the answer --------------------------------------------------------------


async def test_it_asks_for_reranked_chunks_with_the_request_id() -> None:
    rig = Rig()
    await rig.client.chunks("red shoes", "r-1")
    (request,) = rig.seen
    assert (request.method, request.url.path) == ("POST", "/v1/chunks")
    assert request.headers["x-request-id"] == "r-1"
    assert json.loads(request.content) == {
        "query": "red shoes",
        "per_retriever_limit": 30,
        "rerank": True,
    }


async def test_the_limit_per_retriever_is_the_setting() -> None:
    rig = Rig(chunks_per_retriever=45)
    await rig.client.chunks("red shoes", "r-1")
    assert json.loads(rig.seen[0].content)["per_retriever_limit"] == 45


async def test_a_good_answer_becomes_the_result_and_extra_fields_are_ignored() -> None:
    client: QueryClient = Rig().client
    result = await client.chunks("red shoes", "r-1")
    assert [c.point_id for c in result.chunks] == ["p1"]
    assert result.chunks[0].rerank_score == 4.5
    assert (result.degraded, result.rerank_skipped) == ((), ())


async def test_what_was_left_out_and_what_was_too_long_are_passed_on() -> None:
    rig = Rig()
    body = {**ANSWER, "degraded": ["sparse", "rerank"], "rerank_skipped": ["p9"]}
    rig.always(200, json=body)
    result = await rig.client.chunks("red shoes", "r-1")
    assert (result.degraded, result.rerank_skipped) == (("sparse", "rerank"), ("p9",))


async def test_an_answer_with_no_chunks_is_an_empty_result_not_an_error() -> None:
    rig = Rig()
    rig.always(200, json={**ANSWER, "chunks": []})
    assert (await rig.client.chunks("red shoes", "r-1")).chunks == ()
    assert rig.client.breaker.state is CircuitState.CLOSED


# ---- everything that can go wrong ------------------------------------------------------------


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_a_server_error_is_unavailable(status: int) -> None:
    rig = Rig()
    rig.always(status)
    with pytest.raises(QueryUnavailable, match=str(status)):
        await rig.client.chunks("red shoes", "r-1")


async def test_a_network_failure_is_unavailable() -> None:
    rig = Rig()

    async def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    rig.answer = refuse
    with pytest.raises(QueryUnavailable, match="ConnectError"):
        await rig.client.chunks("red shoes", "r-1")


async def test_a_slow_answer_is_unavailable_within_the_limit() -> None:
    rig = Rig(query_http_timeout_s=0.05)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200, json=ANSWER)

    rig.answer = slow
    async with asyncio.timeout(2):
        with pytest.raises(QueryUnavailable, match="TimeoutError"):
            await rig.client.chunks("red shoes", "r-1")


async def test_answers_that_are_too_slow_open_the_breaker() -> None:
    rig = Rig(query_http_timeout_s=0.02, query_breaker_failures=2)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(30)
        return httpx.Response(200, json=ANSWER)

    rig.answer = slow
    for _ in range(2):
        with pytest.raises(QueryUnavailable):
            await rig.client.chunks("red shoes", "r-1")
    assert rig.client.breaker.state is CircuitState.OPEN


@pytest.mark.parametrize(
    "kwargs",
    [
        {"content": b"not json at all"},
        {"json": {"chunks": "none"}},
        {"json": {"nothing": 1}},
        {"json": {**ANSWER, "degraded": ["telepathy"]}},
        {"json": {**ANSWER, "chunks": [{**CHUNK, "rrf": "high"}]}},
    ],
)
async def test_an_answer_that_is_not_the_promised_shape_is_unavailable(
    kwargs: dict[str, object],
) -> None:
    rig = Rig()
    rig.always(200, **kwargs)
    with pytest.raises(QueryUnavailable, match="ValidationError"):
        await rig.client.chunks("red shoes", "r-1")


async def test_the_error_names_the_type_and_never_what_query_sent_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    rig.always(200, content=b"secret-token-from-query")
    with caplog.at_level(logging.WARNING, logger="rag.query"), pytest.raises(QueryUnavailable) as e:
        await rig.client.chunks("red shoes", "r-1")
    assert "secret-token" not in str(e.value)
    assert "secret-token" not in caplog.text
    assert [r.fields for r in caplog.records] == [{"error": "ValidationError"}]  # type: ignore[attr-defined]


async def test_a_refused_request_is_unavailable_but_never_opens_the_breaker() -> None:
    rig = Rig(query_breaker_failures=2)
    rig.always(422, json={"error": "validation_failed"})
    for _ in range(5):
        with pytest.raises(QueryUnavailable, match="HTTPStatusError"):
            await rig.client.chunks("red shoes", "r-1")
    assert rig.client.breaker.state is CircuitState.CLOSED
    assert len(rig.seen) == 5


async def test_a_caller_that_gives_up_is_cancelled_and_the_breaker_is_untouched() -> None:
    rig = Rig(query_breaker_failures=1)
    entered = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.sleep(30)
        return httpx.Response(200, json=ANSWER)

    rig.answer = hang
    task = asyncio.create_task(rig.client.chunks("red shoes", "r-1"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rig.client.breaker.state is CircuitState.CLOSED


# ---- the breaker -----------------------------------------------------------------------------


async def test_failures_in_a_row_open_the_breaker_and_then_no_request_is_made() -> None:
    rig = Rig(query_breaker_failures=3)
    rig.always(503)
    for _ in range(3):
        with pytest.raises(QueryUnavailable):
            await rig.client.chunks("red shoes", "r-1")
    assert rig.client.breaker.state is CircuitState.OPEN
    with pytest.raises(QueryUnavailable, match="circuit"):
        await rig.client.chunks("red shoes", "r-1")
    assert len(rig.seen) == 3


async def test_after_the_time_one_call_tests_query_and_a_good_answer_closes_it() -> None:
    rig = Rig(query_breaker_failures=1, query_breaker_open_s=10)
    rig.always(503)
    with pytest.raises(QueryUnavailable):
        await rig.client.chunks("red shoes", "r-1")
    rig.answer = rig.ok
    rig.clock.now += 10
    assert (await rig.client.chunks("red shoes", "r-2")).chunks
    assert rig.client.breaker.state is CircuitState.CLOSED


# ---- the readiness probe ---------------------------------------------------------------------


async def test_the_probe_passes_when_query_is_ready() -> None:
    rig = Rig()
    await query_probe(rig.http)()
    assert [(r.method, r.url.path) for r in rig.seen] == [("GET", "/readyz")]


async def test_the_probe_fails_when_query_is_not_ready_or_not_there() -> None:
    rig = Rig()
    rig.always(503, json={"ready": False})
    with pytest.raises(httpx.HTTPStatusError):
        await query_probe(rig.http)()

    async def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    rig.answer = refuse
    with pytest.raises(httpx.ConnectError):
        await query_probe(rig.http)()


async def test_an_open_breaker_does_not_stop_the_probe() -> None:
    rig = Rig(query_breaker_failures=1)
    rig.always(503)
    with pytest.raises(QueryUnavailable):
        await rig.client.chunks("red shoes", "r-1")
    rig.always(200, json={"ready": True})
    await query_probe(rig.http)()


# ---- the settings ----------------------------------------------------------------------------


def test_the_defaults_leave_the_http_limit_inside_the_flow_limit() -> None:
    settings = RagSettings()
    assert settings.query_http_timeout_s < settings.query_timeout_s
    assert settings.query_url == "http://127.0.0.1:8010"


def test_a_client_whose_http_limit_is_not_under_the_flow_limit_is_not_built() -> None:
    settings = RagSettings(query_timeout_s=2.0, query_http_timeout_s=2.0)
    with pytest.raises(RagConfigError, match="query_http_timeout_s"):
        HttpQueryClient(httpx.AsyncClient(), settings)


@pytest.mark.parametrize("limit", [0, 101])
def test_a_limit_per_retriever_outside_what_query_accepts_is_refused(limit: int) -> None:
    with pytest.raises(ValidationError):
        RagSettings(chunks_per_retriever=limit)
