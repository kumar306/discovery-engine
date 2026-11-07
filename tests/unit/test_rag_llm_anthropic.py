"""The real model of the rag service: Claude over the Messages API, read as a stream."""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable, Prompt
from services.rag.llm_anthropic import AnthropicLlm
from services.rag.llm_breaker import BreakerLlm
from services.rag.settings import RagSettings

PROMPT = Prompt(text="rules\n[1] Nike Pegasus\nwhich shoe is light?", chunk_count=1)
KEY = "sk-ant-test-key"


def event(kind: str, **fields: Any) -> bytes:
    payload = {"type": kind, **fields}
    return f"event: {kind}\ndata: {json.dumps(payload)}\n\n".encode()


def text(piece: str) -> bytes:
    return event("content_block_delta", index=0, delta={"type": "text_delta", "text": piece})


def normal(*pieces: str, stop_reason: str = "end_turn") -> list[bytes]:
    return [
        event("message_start", message={"id": "m", "usage": {"input_tokens": 9}}),
        event("content_block_start", index=0, content_block={"type": "text", "text": ""}),
        event("ping"),
        *[text(piece) for piece in pieces],
        event("content_block_stop", index=0),
        event("message_delta", delta={"stop_reason": stop_reason}, usage={"output_tokens": 5}),
        event("message_stop"),
    ]


class Sse(httpx.AsyncByteStream):
    """The body of a streamed reply: parts one after the other, then maybe an error."""

    def __init__(
        self, parts: list[bytes], gap_s: float = 0.0, then: Exception | None = None
    ) -> None:
        self._parts = parts
        self._gap_s = gap_s
        self._then = then
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self._parts:
            if self._gap_s:
                await asyncio.sleep(self._gap_s)
            yield part
        if self._then is not None:
            raise self._then

    async def aclose(self) -> None:
        self.closed = True


class FakeAnthropic(httpx.AsyncBaseTransport):
    """The provider behind http: `reply` makes the answer, `seen` records the requests."""

    def __init__(self, reply: Callable[[], httpx.Response]) -> None:
        self.seen: list[httpx.Request] = []
        self._reply = reply

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return self._reply()


def streaming(sse: Sse) -> FakeAnthropic:
    return FakeAnthropic(lambda: httpx.Response(200, stream=sse))


def claude(transport: httpx.AsyncBaseTransport) -> AnthropicLlm:
    return AnthropicLlm(
        httpx.AsyncClient(transport=transport),
        api_key=KEY,
        model_id="claude-haiku-5-5",
        max_output_tokens=400,
    )


async def answer_of(llm: LlmClient) -> list[str]:
    return [piece async for piece in llm.stream(PROMPT)]


async def read_into(llm: LlmClient, pieces: list[str]) -> None:
    async for piece in llm.stream(PROMPT):
        pieces.append(piece)


async def test_the_pieces_arrive_in_order_and_join_into_the_answer() -> None:
    llm = claude(streaming(Sse(normal("Nike", " Pegasus", " is light", " [1]."))))
    assert await answer_of(llm) == ["Nike", " Pegasus", " is light", " [1]."]


async def test_every_event_that_is_not_text_is_left_out() -> None:
    parts = [
        event("message_start", message={}),
        event("ping"),
        event("content_block_delta", index=0, delta={"type": "thinking_delta", "thinking": "x"}),
        event("content_block_delta", index=0, delta={"type": "text_delta", "text": ""}),
        text("Nike"),
        event("some_event_of_the_future", anything=True),
        event("message_stop"),
    ]
    assert await answer_of(claude(streaming(Sse(parts)))) == ["Nike"]


async def test_the_request_has_the_model_the_limit_the_key_and_the_prompt_and_thinking_off() -> (
    None
):
    transport = streaming(Sse(normal("ok")))
    await answer_of(claude(transport))
    (request,) = transport.seen
    assert (request.method, str(request.url)) == ("POST", "https://api.anthropic.com/v1/messages")
    assert request.headers["x-api-key"] == KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(request.content)
    assert body == {
        "model": "claude-haiku-5-5",
        "max_tokens": 400,
        "stream": True,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": PROMPT.text}],
    }
    assert KEY not in request.content.decode()


async def test_the_model_id_is_the_one_it_was_built_with() -> None:
    assert claude(streaming(Sse([]))).model_id == "claude-haiku-5-5"


@pytest.mark.parametrize("status", [400, 401, 429, 500, 529])
async def test_a_status_that_is_not_200_is_unavailable_and_the_body_is_never_echoed(
    status: int,
) -> None:
    transport = FakeAnthropic(lambda: httpx.Response(status, text="echo of Nike Pegasus " + KEY))
    with pytest.raises(LlmUnavailable) as raised:
        await answer_of(claude(transport))
    assert str(status) in str(raised.value)
    assert "Nike" not in str(raised.value)
    assert KEY not in str(raised.value)


async def test_a_network_error_is_unavailable_and_names_only_its_kind() -> None:
    def refuse() -> httpx.Response:
        raise httpx.ConnectError(f"boom {KEY} https://api.anthropic.com/v1/messages")

    with pytest.raises(LlmUnavailable) as raised:
        await answer_of(claude(FakeAnthropic(refuse)))
    assert "ConnectError" in str(raised.value)
    assert KEY not in str(raised.value)
    assert "anthropic.com" not in str(raised.value)


async def test_an_error_event_in_the_middle_keeps_what_came_before_and_names_only_its_type() -> (
    None
):
    parts = [
        event("message_start", message={}),
        text("Nike"),
        event("error", error={"type": "overloaded_error", "message": "echo of the prompt"}),
    ]
    pieces: list[str] = []
    with pytest.raises(LlmUnavailable) as raised:
        await read_into(claude(streaming(Sse(parts))), pieces)
    assert pieces == ["Nike"]
    assert "overloaded_error" in str(raised.value)
    assert "echo" not in str(raised.value)


async def test_an_error_type_that_is_not_a_short_word_is_not_copied() -> None:
    parts = [event("error", error={"type": "bad type with spaces and " + "x" * 80})]
    with pytest.raises(LlmUnavailable) as raised:
        await answer_of(claude(streaming(Sse(parts))))
    assert "spaces" not in str(raised.value)
    assert "unknown" in str(raised.value)


async def test_a_stream_that_ends_before_message_stop_is_unavailable() -> None:
    parts = normal("Nike")[:-1]
    pieces: list[str] = []
    with pytest.raises(LlmUnavailable, match="before the answer was complete"):
        await read_into(claude(streaming(Sse(parts))), pieces)
    assert pieces == ["Nike"]


async def test_a_connection_that_breaks_while_reading_is_unavailable() -> None:
    sse = Sse([text("Nike")], then=httpx.ReadError("cut"))
    pieces: list[str] = []
    with pytest.raises(LlmUnavailable, match="ReadError"):
        await read_into(claude(streaming(sse)), pieces)
    assert pieces == ["Nike"]


async def test_a_line_that_is_not_json_is_unavailable() -> None:
    with pytest.raises(LlmUnavailable, match="unreadable"):
        await answer_of(claude(streaming(Sse([b"data: {not json\n\n"]))))


async def test_an_answer_cut_by_the_output_limit_ends_normally_and_the_log_has_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = claude(streaming(Sse(normal("Nike is light", stop_reason="max_tokens"))))
    with caplog.at_level(logging.WARNING, logger="rag.llm"):
        assert await answer_of(llm) == ["Nike is light"]
    assert "output limit" in caplog.text
    assert "Nike" not in caplog.text


async def test_a_reader_that_stops_closes_the_connection() -> None:
    sse = Sse(normal(*["word "] * 20), gap_s=0.01)
    pieces = claude(streaming(sse)).stream(PROMPT)
    assert await anext(pieces) == "word "
    await pieces.aclose()
    assert sse.closed


async def test_a_cancelled_reader_closes_the_connection() -> None:
    sse = Sse(normal(*["word "] * 200), gap_s=0.05)
    task = asyncio.create_task(answer_of(claude(streaming(sse))))
    await asyncio.sleep(0.2)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert sse.closed


async def test_nothing_is_sent_until_the_caller_starts_reading() -> None:
    transport = streaming(Sse(normal("ok")))
    pieces = claude(transport).stream(PROMPT)
    assert transport.seen == []
    await pieces.aclose()
    assert transport.seen == []


async def test_a_failing_provider_opens_the_breaker_and_then_nothing_is_sent() -> None:
    transport = FakeAnthropic(lambda: httpx.Response(500, text="down"))
    llm = BreakerLlm(claude(transport), RagSettings(llm_breaker_failures=2))
    for _ in range(2):
        with pytest.raises(LlmUnavailable):
            await answer_of(llm)
    with pytest.raises(LlmRefused):
        await answer_of(llm)
    assert len(transport.seen) == 2
    assert llm.model_id == "claude-haiku-5-5"
