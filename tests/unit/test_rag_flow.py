import asyncio
import hashlib
import os
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

import pytest
from prometheus_client import CollectorRegistry
from pydantic import ValidationError

from libs.observability.metrics import RagMetrics
from services.rag.audit import AuditDropped, AuditFetchedChunk, AuditRecord, AuditSink
from services.rag.context import (
    FIXED_PROMPT_TOKENS,
    FetchedChunk,
    build_context,
    estimate_tokens,
)
from services.rag.events import (
    AnswerEvent,
    CitationEvent,
    DoneEvent,
    MetaEvent,
    MetaProduct,
    TokenEvent,
)
from services.rag.flow import AUDITED_SETTINGS, AnswerFlow
from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable, Prompt, StubLlm
from services.rag.query_client import QueryClient, QueryUnavailable, StubQuery
from services.rag.settings import RagSettings
from tests.support.rag_audit import RaisingAudit, RecordingAudit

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

    model_id = "scripted"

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

    model_id = "refusing"

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        raise LlmRefused("the circuit to the model is open")
        yield ""  # makes this a generator, so the error shows up while reading, like a real stream


class UnnamedLlm:
    """A model that answers but cannot tell its own name: the audit record cannot be made."""

    @property
    def model_id(self) -> str:
        raise RuntimeError("no name")

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        yield "answer"


def build(
    query: QueryClient,
    llm: LlmClient,
    **settings: float,
) -> tuple[AnswerFlow, CollectorRegistry]:
    registry = CollectorRegistry()
    flow = AnswerFlow(
        query, llm, RagSettings.model_validate(settings), RagMetrics(registry), RecordingAudit()
    )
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


# ---- the audit record ------------------------------------------------------------------------


def audited(
    query: QueryClient,
    llm: LlmClient,
    audit: AuditSink | None = None,
    **settings: float,
) -> tuple[AnswerFlow, RecordingAudit, CollectorRegistry]:
    registry = CollectorRegistry()
    recording = RecordingAudit()
    flow = AnswerFlow(
        query,
        llm,
        RagSettings.model_validate(settings),
        RagMetrics(registry),
        audit or recording,
    )
    return flow, recording, registry


async def test_a_normal_answer_leaves_one_record_of_the_whole_funnel() -> None:
    llm = StubLlm()
    flow, audit, _ = audited(StubQuery(chunks=THREE), llm)
    before = datetime.now(UTC)
    await events_of(flow)
    after = datetime.now(UTC)
    (record,) = audit.records
    prompt = llm.prompts_received[0]
    assert record.request_id == "r-1"
    assert record.question == QUESTION
    assert before <= record.at <= after
    assert record.llm_model_id == "stub"
    assert [(c.point_id, c.rank) for c in record.fetched] == [("a-0", 1), ("b-0", 2), ("a-1", 3)]
    assert record.fetched[0].text_sha256 == hashlib.sha256(THREE[0].text.encode()).hexdigest()
    assert [(k.number, k.point_id, k.rank) for k in record.kept] == [
        (1, "a-0", 1),
        (2, "b-0", 2),
        (3, "a-1", 3),
    ]
    assert record.dropped == ()
    assert record.prompt == prompt.text
    expected_tokens = build_context(THREE, QUESTION, RagSettings()).tokens_estimated
    assert record.prompt_tokens_estimated == expected_tokens
    # the raw answer, with its markers, the way the model wrote it
    assert record.response == "".join([piece async for piece in StubLlm().stream(prompt)])
    assert [(c.n, c.at) for c in record.citations] == [(1, 29), (2, 60), (3, 91)]
    assert record.invalid_citations == 0
    assert record.outcome == "stop"
    assert record.degraded == ()
    assert record.rerank_skipped == ()
    timings = record.timings
    assert timings.query_s is not None
    assert timings.first_piece_s is not None
    assert 0 <= timings.query_s <= timings.total_s
    assert 0 <= timings.first_piece_s <= timings.total_s
    # one line of json that reads back the same: nothing in it is a type json cannot hold
    assert AuditRecord.model_validate_json(record.model_dump_json()) == record


async def test_the_timings_measure_the_wait_of_each_step() -> None:
    query = StubQuery(chunks=THREE, slow_s=0.05)
    flow, audit, _ = audited(query, StubLlm(slow_s=0.05, break_after_n=1))
    await events_of(flow)
    timings = audit.records[0].timings
    assert timings.query_s is not None
    assert timings.first_piece_s is not None
    # a wait of 0.05 s can end a little early on a coarse clock
    assert timings.query_s >= 0.04
    assert timings.first_piece_s >= 0.04
    assert timings.total_s >= timings.query_s + timings.first_piece_s


async def test_a_fetched_chunk_is_kept_by_its_ids_its_ranks_and_the_hash_of_its_text() -> None:
    scored = FetchedChunk(
        point_id="p",
        doc_id="d",
        chunk_idx=2,
        text="T | B | c\nthe body of the chunk",
        title="T",
        brand=None,
        color=None,
        rrf=0.02,
        dense_rank=4,
        sparse_rank=None,
        rerank_score=3.5,
        rerank_rank=1,
    )
    flow, audit, _ = audited(StubQuery(chunks=(scored,)), StubLlm())
    await events_of(flow)
    (fetched,) = audit.records[0].fetched
    assert fetched == AuditFetchedChunk(
        point_id="p",
        doc_id="d",
        chunk_idx=2,
        text_sha256=hashlib.sha256(scored.text.encode()).hexdigest(),
        rank=1,
        rrf=0.02,
        dense_rank=4,
        sparse_rank=None,
        rerank_score=3.5,
        rerank_rank=1,
    )
    assert "the body of the chunk" not in fetched.model_dump_json()


async def test_the_parts_query_left_out_and_the_pairs_it_could_not_score_are_copied() -> None:
    query = StubQuery(chunks=THREE, degraded=("rerank",), rerank_skipped=("a-1",))
    flow, audit, _ = audited(query, StubLlm())
    await events_of(flow)
    assert audit.records[0].degraded == ("rerank",)
    assert audit.records[0].rerank_skipped == ("a-1",)


async def test_a_chunk_left_out_by_the_limit_of_chunks_is_dropped_with_its_rank() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(), chunks_in_prompt=2)
    await events_of(flow)
    record = audit.records[0]
    assert [k.point_id for k in record.kept] == ["a-0", "b-0"]
    assert record.dropped == (
        AuditDropped(point_id="a-1", reason="k_limit", rank=3, estimated_tokens=None),
    )


async def test_a_chunk_left_out_by_the_budget_is_dropped_with_its_rank_and_its_size() -> None:
    # room for the fixed text, the question and exactly two chunks
    budget = FIXED_PROMPT_TOKENS + estimate_tokens(QUESTION) + 2 * estimate_tokens(THREE[0].text)
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(), token_budget=budget)
    await events_of(flow)
    record = audit.records[0]
    assert [k.number for k in record.kept] == [1, 2]
    assert record.dropped == (
        AuditDropped(
            point_id="a-1",
            reason="budget",
            rank=3,
            estimated_tokens=estimate_tokens(THREE[2].text),
        ),
    )
    assert record.prompt_tokens_estimated == budget


async def test_an_answer_with_no_chunks_has_no_prompt_and_no_response() -> None:
    llm = StubLlm()
    flow, audit, _ = audited(StubQuery(), llm)
    await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "no_results"
    assert (record.fetched, record.kept, record.dropped) == ((), (), ())
    assert record.prompt is None
    assert record.prompt_tokens_estimated is None
    assert record.response is None
    assert record.timings.query_s is not None
    assert record.timings.first_piece_s is None
    assert llm.prompts_received == []


async def test_chunks_that_are_all_left_out_still_show_what_was_fetched_and_why() -> None:
    too_long = (chunk("a-0", "a", title="t" * 301),)
    flow, audit, _ = audited(StubQuery(chunks=too_long), StubLlm())
    await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "no_results"
    assert [c.point_id for c in record.fetched] == ["a-0"]
    assert [(d.point_id, d.reason) for d in record.dropped] == [("a-0", "field_too_long")]
    assert record.response is None


async def test_a_model_that_cannot_start_leaves_the_prompt_and_an_empty_response() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(fail=True))
    await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "llm_unavailable"
    assert record.prompt is not None
    assert record.response == ""
    assert record.citations == ()
    assert record.timings.first_piece_s is None


async def test_a_call_the_breaker_refused_ends_the_record_like_a_model_that_failed() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), RefusingLlm())
    await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "llm_unavailable"
    assert record.response == ""


async def test_a_model_that_stops_half_way_keeps_its_raw_text_with_the_half_marker() -> None:
    llm = ScriptedLlm(["Passage one [1", "] and [2"], then=LlmUnavailable("cut"))
    flow, audit, _ = audited(StubQuery(chunks=THREE), llm)
    await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "llm_unavailable"
    # the client never sees the half marker, the record keeps what the model wrote
    assert record.response == "Passage one [1] and [2"
    assert [(c.n, c.at) for c in record.citations] == [(1, 11)]
    assert record.timings.first_piece_s is not None


async def test_an_invalid_marker_is_in_the_raw_response_and_counted_not_cited() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(invalid_marker=True))
    await events_of(flow)
    (record,) = audit.records
    assert record.invalid_citations == 1
    assert record.response is not None
    assert "[4]" in record.response
    assert [c.n for c in record.citations] == [1, 2, 3]


async def test_query_down_leaves_a_record_with_nothing_fetched() -> None:
    flow, audit, _ = audited(StubQuery(fail=True), StubLlm())
    with pytest.raises(QueryUnavailable):
        await anext(flow.run(QUESTION, "r-1"))
    (record,) = audit.records
    assert record.outcome == "query_unavailable"
    assert (record.fetched, record.kept, record.dropped) == ((), (), ())
    assert record.prompt is None
    assert record.timings.query_s is not None
    assert record.timings.first_piece_s is None


async def test_query_too_late_leaves_a_record_that_shows_how_long_it_waited() -> None:
    flow, audit, _ = audited(StubQuery(slow_s=60), StubLlm(), query_timeout_s=0.05)
    with pytest.raises(QueryUnavailable):
        await anext(flow.run(QUESTION, "r-1"))
    (record,) = audit.records
    assert record.outcome == "query_unavailable"
    assert record.timings.query_s is not None
    assert record.timings.query_s >= 0.04


async def test_a_client_that_leaves_after_the_products_leaves_a_record_without_a_prompt() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm())
    events = flow.run(QUESTION, "r-1")
    assert isinstance(await anext(events), MetaEvent)
    await events.aclose()
    (record,) = audit.records
    assert record.outcome == "client_left"
    assert len(record.fetched) == 3
    assert len(record.kept) == 3
    assert record.prompt is None
    assert record.response is None


async def test_a_client_that_leaves_while_the_model_is_silent_leaves_the_prompt() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(slow_s=3600))
    events = flow.run(QUESTION, "r-1")
    assert isinstance(await anext(events), MetaEvent)
    waiting = asyncio.create_task(anext(events))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    (record,) = audit.records
    assert record.outcome == "client_left"
    assert record.prompt is not None
    assert record.response == ""


async def test_a_reader_that_stops_reading_leaves_the_part_of_the_answer_it_had_received() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm())
    events = flow.run(QUESTION, "r-1")
    assert isinstance(await anext(events), MetaEvent)
    assert isinstance(await anext(events), TokenEvent)
    await events.aclose()
    (record,) = audit.records
    full = "".join([piece async for piece in StubLlm().stream(Prompt(text="x", chunk_count=3))])
    assert record.outcome == "client_left"
    assert record.response is not None
    assert 0 < len(record.response) < len(full)
    assert full.startswith(record.response)


async def test_a_bug_is_recorded_as_an_internal_error_and_still_goes_up() -> None:
    llm = ScriptedLlm(["a"], then=RuntimeError("a bug"))
    flow, audit, _ = audited(StubQuery(chunks=THREE), llm)
    with pytest.raises(RuntimeError, match="a bug"):
        await events_of(flow)
    (record,) = audit.records
    assert record.outcome == "internal_error"
    assert record.response == "a"


async def test_a_writer_that_raises_does_not_change_the_answer_and_is_counted() -> None:
    flow, _, registry = audited(StubQuery(chunks=THREE), StubLlm(), audit=RaisingAudit())
    events = await events_of(flow)
    assert text_of(events) == STUB_TEXT
    assert events[-1] == DoneEvent(degraded=(), invalid_citations=0, cited=(1, 2, 3), finish="stop")
    assert counted(registry, "rag_audit_write_failures_total", reason="build_error") == 1


async def test_a_record_that_cannot_be_made_does_not_change_the_answer_and_is_counted() -> None:
    flow, audit, registry = audited(StubQuery(chunks=THREE), UnnamedLlm())
    events = await events_of(flow)
    assert text_of(events) == "answer"
    assert audit.records == []
    assert counted(registry, "rag_audit_write_failures_total", reason="build_error") == 1


# ---- the settings in the record --------------------------------------------------------------

# every setting is either copied into the record or left out on purpose: a setting added later
# makes the test below fail until someone decides which, so a key or an address is never copied
# by accident
NOT_AUDITED = {
    "admission_wait_s",
    "audit_close_wait_s",
    "audit_dir",
    "audit_queue_size",
    "audit_retention_days",
    "chunk_max_words",
    "health_host",
    "health_port",
    "host",
    "liveness_max_age_s",
    "llm_breaker_failures",
    "llm_breaker_open_s",
    "llm_connect_timeout_s",
    "llm_model_id",
    "llm_provider",
    "max_body_bytes",
    "max_inflight_requests",
    "min_chunks_in_prompt",
    "min_question_chars",
    "port",
    "probe_timeout_s",
    "query_breaker_failures",
    "query_breaker_open_s",
    "query_url",
    "readiness_cache_s",
    "retry_after_s",
    "shutdown_grace_s",
}


def test_every_setting_is_copied_into_the_record_or_left_out_on_purpose() -> None:
    assert set(RagSettings.model_fields) == AUDITED_SETTINGS | NOT_AUDITED
    assert AUDITED_SETTINGS.isdisjoint(NOT_AUDITED)


async def test_the_record_carries_the_settings_that_shape_the_answer_and_no_address() -> None:
    flow, audit, _ = audited(StubQuery(chunks=THREE), StubLlm(), chunks_in_prompt=4)
    await events_of(flow)
    recorded = audit.records[0].settings
    assert set(recorded) == AUDITED_SETTINGS
    assert recorded["chunks_in_prompt"] == 4
    assert recorded["token_budget"] == 1500
    assert recorded["max_chunks_per_product"] is None
    assert "query_url" not in recorded
    assert "audit_dir" not in recorded
