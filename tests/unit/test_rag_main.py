"""The wiring of the rag service: a real app, a fake `query` behind http, the stand in model."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from libs.resilience.breaker import CircuitBreaker
from services.rag import main
from services.rag.audit import AuditRecord
from services.rag.context import RagConfigError
from services.rag.llm import StubLlm
from services.rag.settings import RagSettings

CHUNKS = [
    {
        "point_id": f"p{n}",
        "doc_id": f"d{n}",
        "chunk_idx": 0,
        "text": f"Title {n} | Brand | red\nbody of chunk {n}",
        "title": f"Title {n}",
        "brand": "Brand",
        "color": "red",
        "rrf": 0.03 - n / 1000,
        "dense_rank": n,
        "sparse_rank": None,
        "rerank_score": 5.0 - n,
        "rerank_rank": n,
    }
    for n in (1, 2, 3)
]
QUESTION = "which red shoes are good for running?"

Handler = Callable[[httpx.Request], Awaitable[httpx.Response]]


class FakeQuery(httpx.AsyncBaseTransport):
    """The `query` service behind http: `answer` decides what comes back, `seen` records calls."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.closed = False
        self.chunks_answer: Handler = self.good
        self.ready = True

    async def good(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"request_id": "x", "chunks": CHUNKS, "degraded": []})

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if request.url.path == "/readyz":
            return httpx.Response(200 if self.ready else 503, json={"ready": self.ready})
        return await self.chunks_answer(request)

    async def aclose(self) -> None:
        self.closed = True


def service(query: FakeQuery, **settings: float) -> httpx.AsyncClient:
    app = main.build(RagSettings.model_validate(settings), query_transport=query)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rag")


def frames(text: str) -> list[tuple[str, dict[str, Any]]]:
    result = []
    for frame in text.removesuffix("\n\n").split("\n\n"):
        name_line, data_line = frame.split("\n")
        result.append(
            (name_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: ")))
        )
    return result


async def metric(client: httpx.AsyncClient, name: str) -> float:
    text = (await client.get("/metrics")).text
    (line,) = [line for line in text.splitlines() if line.startswith(f"{name} ")]
    return float(line.split()[1])


async def test_a_question_is_answered_from_the_search_through_the_whole_service() -> None:
    query = FakeQuery()
    async with service(query) as client:
        response = await client.post("/v1/answer", json={"question": QUESTION})
    assert response.status_code == 200
    events = frames(response.text)
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"
    assert events[-1][1]["finish"] == "stop"
    (request,) = query.seen
    assert request.url.path == "/v1/chunks"
    assert request.headers["x-request-id"] == response.headers["x-request-id"]
    assert json.loads(request.content)["rerank"] is True


async def test_a_dead_search_is_a_503_and_after_enough_failures_the_circuit_shows_open() -> None:
    query = FakeQuery()

    async def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    query.chunks_answer = down
    async with service(query, query_breaker_failures=2) as client:
        assert await metric(client, "rag_query_circuit_state") == 0.0
        for _ in range(2):
            response = await client.post("/v1/answer", json={"question": QUESTION})
            assert response.status_code == 503
            assert response.json()["error"] == "unavailable"
            assert response.headers["retry-after"] == "1"
        assert await metric(client, "rag_query_circuit_state") == 2.0
        before = len(query.seen)
        refused = await client.post("/v1/answer", json={"question": QUESTION})
        assert refused.status_code == 503
        assert len(query.seen) == before


async def test_a_dead_model_still_shows_the_products_and_the_circuit_shows_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = StubLlm(fail=True)
    monkeypatch.setattr(main, "StubLlm", lambda: stub)
    async with service(FakeQuery(), llm_breaker_failures=2) as client:
        for _ in range(3):
            response = await client.post("/v1/answer", json={"question": QUESTION})
            events = frames(response.text)
            assert events[0][0] == "meta"
            assert len(events[0][1]["products"]) == 3
            assert events[-1][1]["finish"] == "llm_unavailable"
        assert await metric(client, "rag_llm_circuit_state") == 2.0
        # two answers failed, the third was refused and is counted apart
        assert await metric(client, "rag_llm_errors_total") == 2.0
        assert await metric(client, "rag_llm_refused_total") == 1.0
    # two calls were made, the third answer was refused without calling the model
    assert len(stub.prompts_received) == 2


async def test_ready_means_that_query_is_ready_and_the_model_is_not_asked() -> None:
    query = FakeQuery()
    async with service(query, readiness_cache_s=0.001) as client:
        assert (await client.get("/readyz")).status_code == 200
        query.ready = False
        # the check is cached for a moment, the next one sees the change
        await client.get("/readyz")
        await asyncio.sleep(0.01)
        assert (await client.get("/readyz")).status_code == 503


async def test_the_http_client_to_query_is_closed_when_the_service_stops() -> None:
    query = FakeQuery()
    app = main.build(RagSettings(), query_transport=query)
    async with app.router.lifespan_context(app):
        assert not query.closed
    assert query.closed


class FakeClaude(httpx.AsyncBaseTransport):
    """The provider behind http, answering a stream of text pieces, recording the requests."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.closed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        pieces = ["Title 1 is red ", "[1]. ", "That is all."]
        events = [{"type": "message_start", "message": {}}]
        events += [
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}}
            for p in pieces
        ]
        events.append({"type": "message_stop"})
        body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(200, content=body.encode())

    async def aclose(self) -> None:
        self.closed = True


def test_the_model_is_the_stand_in_unless_the_setting_says_otherwise() -> None:
    settings = RagSettings()
    assert (settings.llm_provider, settings.llm_model_id) == ("stub", "claude-haiku-5-5")
    assert (settings.llm_max_output_tokens, settings.llm_connect_timeout_s) == (400, 2.0)


async def test_with_the_provider_claude_the_answer_comes_from_the_model_through_the_whole_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    claude = FakeClaude()
    app = main.build(
        RagSettings(llm_provider="anthropic"), query_transport=FakeQuery(), llm_transport=claude
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://rag"
    ) as client:
        response = await client.post("/v1/answer", json={"question": QUESTION})
    events = frames(response.text)
    assert events[-1][1]["finish"] == "stop"
    assert "Title 1 is red" in "".join(
        data["text"] for name, data in events if name == "token" and "text" in data
    )
    (request,) = claude.seen
    assert request.headers["x-api-key"] == "sk-ant-test-key"
    assert json.loads(request.content)["model"] == "claude-haiku-5-5"
    assert json.loads(request.content)["max_tokens"] == 400


async def test_the_http_client_to_the_model_is_closed_when_the_service_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    claude = FakeClaude()
    app = main.build(
        RagSettings(llm_provider="anthropic"), query_transport=FakeQuery(), llm_transport=claude
    )
    async with app.router.lifespan_context(app):
        assert not claude.closed
    assert claude.closed


@pytest.mark.parametrize("key", [None, "", "   "])
def test_the_provider_claude_without_a_key_does_not_start(
    monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(RagConfigError, match="ANTHROPIC_API_KEY"):
        main.build(RagSettings(llm_provider="anthropic"), llm_transport=FakeClaude())


def test_a_model_limit_that_cannot_work_stops_the_service_before_it_starts() -> None:
    with pytest.raises(RagConfigError, match="llm_first_piece_s"):
        main.build(RagSettings(llm_first_token_timeout_s=3.0, llm_first_piece_s=3.0))


def test_the_gauge_numbers_follow_the_breaker_states() -> None:
    breaker = CircuitBreaker(1, 10.0, (ValueError,))
    assert main.CIRCUIT_STATE_VALUE[breaker.state] == 0
    assert sorted(main.CIRCUIT_STATE_VALUE.values()) == [0, 1, 2]


async def test_each_answer_leaves_a_line_in_the_audit_folder_and_stopping_empties_the_queue(
    tmp_path: Path,
) -> None:
    app = main.build(RagSettings(audit_dir=tmp_path / "audit"), query_transport=FakeQuery())
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://rag") as client,
    ):
        response = await client.post("/v1/answer", json={"question": QUESTION})
    # the line is written after the answer, by the writer that the service started and stopped
    (file,) = (tmp_path / "audit").glob("*.jsonl")
    (line,) = file.read_text(encoding="utf-8").splitlines()
    record = AuditRecord.model_validate_json(line)
    assert record.request_id == response.headers["x-request-id"]
    assert record.question == QUESTION
    assert record.outcome == "stop"
    assert record.llm_model_id == "stub"
    assert [chunk.point_id for chunk in record.fetched] == ["p1", "p2", "p3"]


async def test_an_answer_that_could_not_start_still_leaves_a_line(tmp_path: Path) -> None:
    query = FakeQuery()

    async def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    query.chunks_answer = down
    app = main.build(RagSettings(audit_dir=tmp_path / "audit"), query_transport=query)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://rag") as client,
    ):
        response = await client.post("/v1/answer", json={"question": QUESTION})
    assert response.status_code == 503
    (file,) = (tmp_path / "audit").glob("*.jsonl")
    (line,) = file.read_text(encoding="utf-8").splitlines()
    assert AuditRecord.model_validate_json(line).outcome == "query_unavailable"
