import asyncio
import os
from collections.abc import AsyncGenerator

import pytest
from prometheus_client import CollectorRegistry
from pydantic import ValidationError

from libs.observability.metrics import RagMetrics
from services.rag.context import FetchedChunk
from services.rag.events import (
    AnswerEvent,
    CitationEvent,
    DoneEvent,
    MetaEvent,
    MetaProduct,
    TokenEvent,
)
from services.rag.flow import AnswerFlow
from services.rag.llm import LlmClient, LlmRefused, Prompt, StubLlm
from services.rag.query_client import QueryClient, QueryUnavailable, StubQuery
from services.rag.settings import RagSettings

QUESTION = "light running shoes"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)


def chunk(point_id: str, doc_id: str, chunk_idx: int = 0, title: str = "Title") -> FetchedChunk:
    return FetchedChunk(
        point_id=point_id,
        doc_id=doc_id,
        chunk_idx=chunk_idx,
        text=f"{title} | Brand | red\nsome words of the body",
        title=title,
        brand="Brand",
        color="red",
        rrf=0.01,
        dense_rank=1,
        sparse_rank=None,
    )


# prompt numbers 1, 2, 3 are a-0, b-0, a-1: product a has two chunks, not next to each other
THREE = (chunk("a-0", "a"), chunk("b-0", "b"), chunk("a-1", "a", 1))
# what the stand in model answers for three passages, markers removed
STUB_TEXT = (
    "Passage 1 supports the answer. Passage 2 supports the answer. "
    "Passage 3 supports the answer. That is the whole answer."
)


class ScriptedLlm:
    """A model that sends exactly these pieces, then ends or raises."""

    def __init__(self, pieces: list[str], then: Exception | None = None) -> None:
        self._pieces = pieces
        self._then = then
        self.closed = False

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        try:
            for piece in self._pieces:
                yield piece
            if self._then is not None:
                raise self._then
        finally:
            self.closed = True


class RefusingLlm:
    """A breaker in front of the model that is open: it refuses on the first read."""

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        raise LlmRefused("the circuit to the model is open")
        yield ""  # makes this a generator, so the error shows up while reading, like a real stream


def build(
    query: QueryClient,
    llm: LlmClient,
    **settings: float,
) -> tuple[AnswerFlow, CollectorRegistry]:
    registry = CollectorRegistry()
    flow = AnswerFlow(query, llm, RagSettings.model_validate(settings), RagMetrics(registry))
    return flow, registry


def counted(registry: CollectorRegistry, name: str, **labels: str) -> float:
    return registry.get_sample_value(name, labels) or 0.0


async def events_of(flow: AnswerFlow) -> list[AnswerEvent]:
    return [event async for event in flow.run(QUESTION, "r-1")]


def text_of(events: list[AnswerEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TokenEvent))


def citations_of(events: list[AnswerEvent]) -> list[tuple[int, str, int, str, int]]:
    return [
        (e.n, e.doc_id, e.chunk_idx, e.point_id, e.at)
        for e in events
        if isinstance(e, CitationEvent)
    ]


# ---- a normal answer -------------------------------------------------------------------------


async def test_the_events_of_a_normal_answer_are_meta_then_text_and_badges_then_done() -> None:
    flow, registry = build(StubQuery(chunks=THREE), StubLlm())
    events = await events_of(flow)
    assert isinstance(events[0], MetaEvent)
    assert text_of(events) == STUB_TEXT
    assert citations_of(events) == [
        (1, "a", 0, "a-0", 29),
        (2, "b", 0, "b-0", 60),
        (3, "a", 1, "a-1", 91),
    ]
    assert events[-1] == DoneEvent(degraded=(), invalid_citations=0, cited=(1, 2, 3), finish="stop")
    assert counted(registry, "rag_cancelled_total") == 0


async def test_meta_lists_the_products_in_the_order_of_their_best_chunk_with_their_numbers() -> (
    None
):
    flow, _ = build(StubQuery(chunks=THREE), StubLlm())
    meta = (await events_of(flow))[0]
    assert meta == MetaEvent(
        request_id="r-1",
        products=(
            MetaProduct(doc_id="a", title="Title", brand="Brand", color="red", ns=(1, 3)),
            MetaProduct(doc_id="b", title="Title", brand="Brand", color="red", ns=(2,)),
        ),
        degraded=(),
    )


async def test_query_gets_the_question_and_the_request_id_and_the_model_gets_the_passages() -> None:
    query, llm = StubQuery(chunks=THREE), StubLlm()
    flow, _ = build(query, llm)
    await events_of(flow)
    assert query.requests_received == [(QUESTION, "r-1")]
    assert llm.prompts_received[0].chunk_count == 3
    assert QUESTION in llm.prompts_received[0].text


async def test_pieces_cut_inside_a_marker_give_the_same_answer() -> None:
    whole = await events_of(build(StubQuery(chunks=THREE), StubLlm())[0])
    cut = await events_of(build(StubQuery(chunks=THREE), StubLlm(split_markers=True))[0])
    assert text_of(cut) == text_of(whole)
    assert citations_of(cut) == citations_of(whole)


async def test_cited_is_each_number_once_in_ascending_order() -> None:
    llm = ScriptedLlm(["x [3] y [1] z [3]"])
    flow, _ = build(StubQuery(chunks=THREE), llm)
    events = await events_of(flow)
    assert [c[0] for c in citations_of(events)] == [3, 1, 3]
    assert events[-1] == DoneEvent(degraded=(), invalid_citations=0, cited=(1, 3), finish="stop")


async def test_what_the_parser_holds_back_is_sent_when_the_model_ends_normally() -> None:
    flow, _ = build(StubQuery(chunks=THREE), ScriptedLlm(["see [1"]))
    events = await events_of(flow)
    assert text_of(events) == "see [1"
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].finish == "stop"


async def test_an_invalid_marker_is_removed_counted_and_the_answer_goes_on() -> None:
    flow, registry = build(StubQuery(chunks=THREE), StubLlm(invalid_marker=True))
    events = await events_of(flow)
    assert "Another source says so too." in text_of(events)
    assert [c[0] for c in citations_of(events)] == [1, 2, 3]
    assert events[-1] == DoneEvent(degraded=(), invalid_citations=1, cited=(1, 2, 3), finish="stop")
    assert counted(registry, "rag_invalid_citations_total") == 1


# ---- nothing to answer from ------------------------------------------------------------------

NO_RESULTS = [
    MetaEvent(request_id="r-1", products=(), degraded=()),
    DoneEvent(degraded=(), invalid_citations=0, cited=(), finish="no_results"),
]


async def test_no_chunks_gives_an_empty_meta_and_done_and_never_calls_the_model() -> None:
    llm = StubLlm()
    flow, registry = build(StubQuery(), llm)
    assert await events_of(flow) == NO_RESULTS
    assert llm.prompts_received == []
    assert counted(registry, "rag_no_results_total") == 1


async def test_chunks_that_are_all_left_out_also_give_no_results() -> None:
    llm = StubLlm()
    too_long = (chunk("a-0", "a", title="t" * 301),)
    flow, registry = build(StubQuery(chunks=too_long), llm)
    assert await events_of(flow) == NO_RESULTS
    assert llm.prompts_received == []
    assert counted(registry, "rag_no_results_total") == 1


# ---- the search is down, late, or degraded ---------------------------------------------------


async def test_the_parts_query_left_out_reach_meta_done_and_the_counter() -> None:
    query = StubQuery(chunks=THREE, degraded=("rerank", "dense"))
    flow, registry = build(query, StubLlm())
    events = await events_of(flow)
    assert isinstance(events[0], MetaEvent)
    assert events[0].degraded == ("rerank", "dense")
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].degraded == ("rerank", "dense")
    assert counted(registry, "rag_degraded_total", part="rerank") == 1
    assert counted(registry, "rag_degraded_total", part="dense") == 1
    assert counted(registry, "rag_degraded_total", part="sparse") == 0


async def test_query_down_raises_before_any_event_and_the_model_is_not_called() -> None:
    llm = StubLlm()
    flow, registry = build(StubQuery(fail=True), llm)
    with pytest.raises(QueryUnavailable):
        await anext(flow.run(QUESTION, "r-1"))
    assert llm.prompts_received == []
    assert counted(registry, "rag_query_errors_total") == 1


async def test_query_too_late_raises_before_any_event_and_the_call_is_stopped() -> None:
    query = StubQuery(slow_s=60)
    flow, registry = build(query, StubLlm(), query_timeout_s=0.05)
    with pytest.raises(QueryUnavailable):
        await anext(flow.run(QUESTION, "r-1"))
    assert query.calls_open == 0
    assert counted(registry, "rag_query_errors_total") == 1


# ---- the model fails -------------------------------------------------------------------------


async def test_a_model_that_cannot_start_leaves_the_products_and_ends_with_llm_unavailable() -> (
    None
):
    llm = StubLlm(fail=True)
    flow, registry = build(StubQuery(chunks=THREE), llm)
    events = await events_of(flow)
    assert [type(e) for e in events] == [MetaEvent, DoneEvent]
    assert events[-1] == DoneEvent(
        degraded=(), invalid_citations=0, cited=(), finish="llm_unavailable"
    )
    assert counted(registry, "rag_llm_errors_total") == 1
    assert counted(registry, "rag_llm_interrupted_total") == 0
    assert counted(registry, "rag_llm_refused_total") == 0


async def test_a_call_the_breaker_refused_is_counted_apart_from_a_model_that_failed() -> None:
    llm = RefusingLlm()
    flow, registry = build(StubQuery(chunks=THREE), llm)
    events = await events_of(flow)
    # the client sees the same as for a model that is down
    assert [type(e) for e in events] == [MetaEvent, DoneEvent]
    assert events[-1] == DoneEvent(
        degraded=(), invalid_citations=0, cited=(), finish="llm_unavailable"
    )
    assert counted(registry, "rag_llm_refused_total") == 1
    assert counted(registry, "rag_llm_errors_total") == 0
    assert counted(registry, "rag_llm_interrupted_total") == 0


async def test_a_model_late_with_its_first_piece_ends_the_answer_and_is_stopped() -> None:
    llm = StubLlm(slow_s=60)
    flow, registry = build(StubQuery(chunks=THREE), llm, llm_first_token_timeout_s=0.05)
    events = await events_of(flow)
    assert [type(e) for e in events] == [MetaEvent, DoneEvent]
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].finish == "llm_unavailable"
    assert llm.streams_open == 0
    assert counted(registry, "rag_llm_errors_total") == 1


async def test_a_model_that_stops_half_way_keeps_the_text_and_drops_the_half_marker() -> None:
    # one character per piece, cut after "Passage 1 supports the answer [1": the space before the
    # marker and the open marker are held back by the parser, and are not text
    llm = StubLlm(split_markers=True, break_after_n=32)
    flow, registry = build(StubQuery(chunks=THREE), llm)
    events = await events_of(flow)
    assert text_of(events) == "Passage 1 supports the answer"
    assert citations_of(events) == []
    assert events[-1] == DoneEvent(
        degraded=(), invalid_citations=0, cited=(), finish="llm_unavailable"
    )
    assert counted(registry, "rag_llm_interrupted_total") == 1
    assert counted(registry, "rag_llm_errors_total") == 0


async def test_a_model_that_runs_out_of_time_ends_the_answer_with_the_text_so_far() -> None:
    llm = StubLlm(slow_s=0.05)
    flow, registry = build(StubQuery(chunks=THREE), llm, answer_timeout_s=0.3)
    events = await events_of(flow)
    assert any(isinstance(e, TokenEvent) for e in events)
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].finish == "llm_unavailable"
    assert llm.streams_open == 0
    assert counted(registry, "rag_llm_interrupted_total") == 1


async def test_an_error_that_is_not_a_model_failure_goes_up_and_the_stream_is_closed() -> None:
    llm = ScriptedLlm(["a"], then=RuntimeError("a bug"))
    flow, registry = build(StubQuery(chunks=THREE), llm)
    with pytest.raises(RuntimeError, match="a bug"):
        await events_of(flow)
    assert llm.closed
    assert counted(registry, "rag_cancelled_total") == 0


# ---- the client leaves -----------------------------------------------------------------------


async def test_a_client_that_leaves_while_the_model_is_silent_stops_the_model_call() -> None:
    llm = StubLlm(slow_s=3600)
    flow, registry = build(StubQuery(chunks=THREE), llm)
    events = flow.run(QUESTION, "r-1")
    assert isinstance(await anext(events), MetaEvent)
    waiting = asyncio.create_task(anext(events))
    await asyncio.sleep(0)
    assert llm.streams_open == 1
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert llm.streams_open == 0
    assert counted(registry, "rag_cancelled_total") == 1


async def test_a_reader_that_stops_reading_closes_the_model_stream() -> None:
    llm = StubLlm()
    flow, registry = build(StubQuery(chunks=THREE), llm)
    events = flow.run(QUESTION, "r-1")
    assert isinstance(await anext(events), MetaEvent)
    assert isinstance(await anext(events), TokenEvent)
    assert llm.streams_open == 1
    await events.aclose()
    assert llm.streams_open == 0
    assert counted(registry, "rag_cancelled_total") == 1


# ---- the shape of every answer ---------------------------------------------------------------

SCENARIOS = [
    (StubQuery(chunks=THREE), StubLlm()),
    (StubQuery(), StubLlm()),
    (StubQuery(chunks=THREE), StubLlm(fail=True)),
    (StubQuery(chunks=THREE), StubLlm(break_after_n=3)),
    (StubQuery(chunks=THREE), StubLlm(invalid_marker=True, split_markers=True)),
]


@pytest.mark.parametrize(("query", "llm"), SCENARIOS)
async def test_every_answer_has_one_meta_first_and_one_done_last(
    query: StubQuery, llm: StubLlm
) -> None:
    events = await events_of(build(query, llm)[0])
    assert isinstance(events[0], MetaEvent)
    assert isinstance(events[-1], DoneEvent)
    assert sum(isinstance(e, MetaEvent) for e in events) == 1
    assert sum(isinstance(e, DoneEvent) for e in events) == 1


# ---- the settings ----------------------------------------------------------------------------


def test_the_time_limits_have_their_defaults() -> None:
    settings = RagSettings()
    assert (settings.query_timeout_s, settings.llm_first_token_timeout_s) == (3.0, 5.0)
    assert settings.answer_timeout_s == 30.0


def test_the_time_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_QUERY_TIMEOUT_S", "1.5")
    assert RagSettings().query_timeout_s == 1.5


@pytest.mark.parametrize(
    "name", ["query_timeout_s", "llm_first_token_timeout_s", "answer_timeout_s"]
)
def test_a_time_limit_must_be_positive(name: str) -> None:
    with pytest.raises(ValidationError):
        RagSettings.model_validate({name: 0})
