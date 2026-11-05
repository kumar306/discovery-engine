import asyncio
import json
import os
import re
from collections.abc import AsyncGenerator

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from starlette.types import Message

from libs.observability.metrics import RagMetrics
from libs.resilience.bulkhead import Bulkhead
from services.rag.app import create_app
from services.rag.context import FetchedChunk, RagConfigError
from services.rag.flow import AnswerFlow
from services.rag.llm import LlmClient, Prompt, StubLlm
from services.rag.query_client import QueryClient, StubQuery
from services.rag.settings import RagSettings
from tests.support.rag_audit import RecordingAudit

QUESTION = "light running shoes"
STUB_TEXT = (
    "Passage 1 supports the answer. Passage 2 supports the answer. "
    "Passage 3 supports the answer. That is the whole answer."
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)


def chunk(point_id: str, doc_id: str) -> FetchedChunk:
    return FetchedChunk(
        point_id=point_id,
        doc_id=doc_id,
        chunk_idx=0,
        text="Title | Brand | red\nsome words of the body",
        title="Title",
        brand="Brand",
        color="red",
        rrf=0.01,
        dense_rank=1,
        sparse_rank=None,
    )


THREE = (chunk("a-0", "a"), chunk("b-0", "b"), chunk("c-0", "c"))


class GateLlm:
    """A model that waits until the test lets it speak, so a stream can be held open."""

    model_id = "gate"

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        self.started.set()
        await self.release.wait()
        yield "all done [1]."


class Rig:
    def __init__(
        self,
        query: QueryClient | None = None,
        llm: LlmClient | None = None,
        probes: dict[str, object] | None = None,
        **settings: float,
    ) -> None:
        self.registry = CollectorRegistry()
        self.metrics = RagMetrics(self.registry)
        self.settings = RagSettings.model_validate(settings)
        self.admission = Bulkhead(self.settings.max_inflight_requests, 0.01)
        flow = AnswerFlow(
            query or StubQuery(chunks=THREE),
            llm or StubLlm(),
            self.settings,
            self.metrics,
            RecordingAudit(),
        )
        self.app: FastAPI = create_app(
            flow,
            self.settings,
            self.metrics,
            self.registry,
            admission=self.admission,
            probes=probes,  # type: ignore[arg-type]
        )

    def client(self, **kwargs: bool) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=self.app, **kwargs)
        return httpx.AsyncClient(transport=transport, base_url="http://rag")

    def counted(self, name: str, **labels: str) -> float:
        return self.registry.get_sample_value(name, labels) or 0.0


def frames(text: str) -> list[tuple[str, dict[str, object]]]:
    result = []
    for frame in text.removesuffix("\n\n").split("\n\n"):
        name_line, data_line = frame.split("\n")
        result.append(
            (name_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: ")))
        )
    return result


# ---- a normal answer -------------------------------------------------------------------------


async def test_a_question_gets_a_stream_of_events_from_meta_to_done() -> None:
    async with Rig().client() as client:
        response = await client.post("/v1/answer", json={"question": QUESTION})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = frames(response.text)
    assert events[0][0] == "meta"
    assert "".join(str(d["text"]) for name, d in events if name == "token") == STUB_TEXT
    assert [d["n"] for name, d in events if name == "citation"] == [1, 2, 3]
    assert events[-1] == (
        "done",
        {"degraded": [], "invalid_citations": 0, "cited": [1, 2, 3], "finish": "stop"},
    )


async def test_the_question_is_stripped_and_the_search_gets_it_with_the_request_id() -> None:
    query = StubQuery(chunks=THREE)
    async with Rig(query=query).client() as client:
        await client.post(
            "/v1/answer", json={"question": f"  {QUESTION}  "}, headers={"X-Request-ID": "r-7"}
        )
    assert query.requests_received == [(QUESTION, "r-7")]


async def test_a_safe_request_id_of_the_client_is_used_and_an_unsafe_one_is_replaced() -> None:
    async with Rig().client() as client:
        used = await client.post(
            "/v1/answer", json={"question": QUESTION}, headers={"X-Request-ID": "client-1"}
        )
        replaced = await client.post(
            "/v1/answer", json={"question": QUESTION}, headers={"X-Request-ID": "bad id;<x>"}
        )
        generated = await client.post("/v1/answer", json={"question": QUESTION})
    assert used.headers["x-request-id"] == "client-1"
    assert frames(used.text)[0][1]["request_id"] == "client-1"
    for response in (replaced, generated):
        assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])
        assert frames(response.text)[0][1]["request_id"] == response.headers["x-request-id"]


# ---- the request is refused before any work --------------------------------------------------


async def test_a_question_over_the_limit_is_refused_naming_the_limit() -> None:
    query = StubQuery(chunks=THREE)
    rig = Rig(query=query)
    async with rig.client() as client:
        response = await client.post("/v1/answer", json={"question": "a" * 513})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "question_too_long"
    assert body["max_question_chars"] == 512
    assert "512" in body["message"]
    assert body["request_id"] == response.headers["x-request-id"]
    assert query.requests_received == []
    assert rig.counted("rag_rejected_total", reason="question_too_long") == 1


async def test_a_question_exactly_at_the_limit_is_answered() -> None:
    async with Rig().client() as client:
        response = await client.post("/v1/answer", json={"question": "a" * 512})
    assert response.status_code == 200


async def test_a_body_over_the_size_limit_is_a_413_before_anything_runs() -> None:
    query = StubQuery(chunks=THREE)
    rig = Rig(query=query, max_body_bytes=200)
    async with rig.client() as client:
        response = await client.post("/v1/answer", json={"question": "x" * 400})
    assert response.status_code == 413
    body = response.json()
    assert body["error"] == "payload_too_large"
    assert "200" in body["message"]
    assert body["request_id"] == response.headers["x-request-id"]
    assert query.requests_received == []
    assert rig.counted("rag_rejected_total", reason="payload_too_large") == 1


async def test_a_body_exactly_at_the_size_limit_is_answered() -> None:
    raw = json.dumps({"question": QUESTION}, separators=(",", ":")).encode()
    rig = Rig(max_body_bytes=len(raw))
    async with rig.client() as client:
        at_limit = await client.post(
            "/v1/answer", content=raw, headers={"content-type": "application/json"}
        )
        over_limit = await client.post(
            "/v1/answer", content=raw + b" ", headers={"content-type": "application/json"}
        )
    assert at_limit.status_code == 200
    assert over_limit.status_code == 413


@pytest.mark.parametrize(
    "body",
    [{"question": ""}, {"question": "   "}, {}, {"question": 5}, {"question": "x", "extra": 1}],
)
async def test_a_request_that_breaks_the_rules_is_refused_without_echoing_it(
    body: dict[str, object],
) -> None:
    rig = Rig()
    async with rig.client() as client:
        response = await client.post("/v1/answer", json=body)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_failed"
    assert rig.counted("rag_rejected_total", reason="invalid_request") == 1


async def test_a_body_that_is_not_json_is_refused() -> None:
    async with Rig().client() as client:
        response = await client.post(
            "/v1/answer", content=b"{not json", headers={"Content-Type": "application/json"}
        )
    assert response.status_code == 422


def test_the_openapi_document_states_the_question_limit() -> None:
    schema = Rig().app.openapi()["components"]["schemas"]["AnswerRequest"]
    assert schema["properties"]["question"]["maxLength"] == 512
    assert schema["properties"]["question"]["minLength"] == 1


def test_settings_that_leave_no_room_for_a_question_stop_the_app_from_being_built() -> None:
    with pytest.raises(RagConfigError):
        Rig(token_budget=900)


# ---- the search is down, or every place is taken ---------------------------------------------


async def test_the_search_down_is_a_503_with_retry_after_and_no_place_stays_taken() -> None:
    rig = Rig(query=StubQuery(fail=True))
    async with rig.client() as client:
        response = await client.post("/v1/answer", json={"question": QUESTION})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == "unavailable"
    assert rig.admission.in_flight == 0


async def test_when_every_place_is_taken_the_next_request_gets_a_503_until_one_is_free() -> None:
    llm = GateLlm()
    rig = Rig(llm=llm, max_inflight_requests=1)
    async with rig.client() as client:
        first = asyncio.create_task(client.post("/v1/answer", json={"question": QUESTION}))
        async with asyncio.timeout(5):
            await llm.started.wait()
        refused = await client.post("/v1/answer", json={"question": QUESTION})
        assert refused.status_code == 503
        assert refused.headers["retry-after"] == "1"
        assert refused.json()["error"] == "overloaded"
        assert rig.counted("rag_overloaded_total") == 1
        llm.release.set()
        assert (await first).status_code == 200
        assert rig.admission.in_flight == 0
        again = await client.post("/v1/answer", json={"question": QUESTION})
        assert again.status_code == 200


async def test_an_unplanned_error_before_the_stream_is_a_500_without_details() -> None:
    class Broken:
        async def chunks(self, question: str, request_id: str) -> object:
            raise RuntimeError("a secret detail")

    rig = Rig(query=Broken())  # type: ignore[arg-type]
    async with rig.client(raise_app_exceptions=False) as client:
        response = await client.post("/v1/answer", json={"question": QUESTION})
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "secret" not in response.text
    assert rig.admission.in_flight == 0


# ---- the client leaves -----------------------------------------------------------------------


async def test_a_client_that_leaves_stops_the_model_call_and_frees_the_place() -> None:
    llm = StubLlm(slow_s=3600)
    rig = Rig(llm=llm)
    body = json.dumps({"question": QUESTION}).encode()
    gone = asyncio.Event()
    request_sent = False

    async def receive() -> Message:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        # the client leaves as soon as the first frame (the products) has reached it
        if message["type"] == "http.response.body" and message.get("body"):
            gone.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/answer",
        "raw_path": b"/v1/answer",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "scheme": "http",
        "root_path": "",
        "server": ("rag", 80),
        "client": ("test", 1),
    }
    async with asyncio.timeout(5):
        await rig.app(scope, receive, send)
    assert llm.streams_open == 0
    assert rig.admission.in_flight == 0
    assert rig.counted("rag_cancelled_total") == 1


async def test_a_client_that_leaves_while_a_frame_is_being_written_closes_the_stream_too() -> None:
    # the second frame (the first text) never finishes being written: the client is stuck and
    # then gone, and the generator is suspended at a yield with the model call open
    llm = StubLlm()
    rig = Rig(llm=llm)
    body = json.dumps({"question": QUESTION}).encode()
    gone = asyncio.Event()
    request_sent = False
    frames_written = 0

    async def receive() -> Message:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        nonlocal frames_written
        if message["type"] == "http.response.body" and message.get("body"):
            frames_written += 1
            if frames_written == 2:
                gone.set()
                await asyncio.sleep(3600)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/answer",
        "raw_path": b"/v1/answer",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "scheme": "http",
        "root_path": "",
        "server": ("rag", 80),
        "client": ("test", 1),
    }
    async with asyncio.timeout(5):
        await rig.app(scope, receive, send)
    assert llm.streams_open == 0
    assert rig.admission.in_flight == 0
    assert rig.counted("rag_cancelled_total") == 1


# ---- the platform routes ---------------------------------------------------------------------


async def test_alive_ready_and_metrics_answer() -> None:
    async def search_ok() -> None:
        return None

    rig = Rig(probes={"query": search_ok})
    async with rig.client() as client:
        assert (await client.get("/healthz")).status_code == 200
        ready = await client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["checks"] == {"query": "ok"}
        metrics = await client.get("/metrics")
    assert "rag_cancelled_total" in metrics.text


async def test_not_ready_when_the_search_does_not_answer() -> None:
    async def search_down() -> None:
        raise ConnectionError

    rig = Rig(probes={"query": search_down})
    async with rig.client() as client:
        ready = await client.get("/readyz")
    assert ready.status_code == 503
    assert ready.json()["checks"] == {"query": "failed: ConnectionError"}


def test_the_http_settings_have_their_defaults() -> None:
    settings = RagSettings()
    assert (settings.host, settings.port, settings.retry_after_s) == ("127.0.0.1", 8020, 1)
    assert settings.max_inflight_requests == 20
