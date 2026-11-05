import asyncio
import re

import pytest
from pydantic import ValidationError

from services.rag.llm import LlmClient, LlmUnavailable, Prompt, StubLlm

THREE_PASSAGES = Prompt(text="rules, three numbered passages, the question", chunk_count=3)
THREE_PASSAGES_ANSWER = (
    "Passage 1 supports the answer [1]. Passage 2 supports the answer [2]. "
    "Passage 3 supports the answer [3]. That is the whole answer."
)
MARKER = re.compile(r"\[\d{1,4}\]")


async def test_the_answer_cites_every_passage_once_in_order() -> None:
    pieces = [piece async for piece in StubLlm().stream(THREE_PASSAGES)]
    assert "".join(pieces) == THREE_PASSAGES_ANSWER


async def test_the_pieces_are_words_and_a_space_starts_the_next_piece() -> None:
    pieces = [piece async for piece in StubLlm().stream(THREE_PASSAGES)]
    assert pieces[:4] == ["Passage", " 1", " supports", " the"]
    assert all(piece for piece in pieces)


async def test_the_same_prompt_gives_the_same_pieces_every_time() -> None:
    stub = StubLlm()
    first = [piece async for piece in stub.stream(THREE_PASSAGES)]
    second = [piece async for piece in stub.stream(THREE_PASSAGES)]
    assert first == second


async def test_the_answer_depends_on_the_number_of_passages_not_on_the_text() -> None:
    other_text = Prompt(text="a different prompt altogether", chunk_count=3)
    one_passage = Prompt(text="rules, one numbered passage, the question", chunk_count=1)
    stub = StubLlm()
    assert [p async for p in stub.stream(other_text)] == [
        p async for p in stub.stream(THREE_PASSAGES)
    ]
    assert "".join([p async for p in stub.stream(one_passage)]) == (
        "Passage 1 supports the answer [1]. That is the whole answer."
    )


async def test_without_the_split_switch_no_marker_is_cut() -> None:
    pieces = [piece async for piece in StubLlm().stream(THREE_PASSAGES)]
    assert sum(len(MARKER.findall(piece)) for piece in pieces) == 3


async def test_split_markers_gives_one_character_per_piece() -> None:
    pieces = [piece async for piece in StubLlm(split_markers=True).stream(THREE_PASSAGES)]
    assert all(len(piece) == 1 for piece in pieces)
    assert "".join(pieces) == THREE_PASSAGES_ANSWER
    assert sum(len(MARKER.findall(piece)) for piece in pieces) == 0


async def test_fail_raises_when_read_and_sends_nothing() -> None:
    stub = StubLlm(fail=True)
    stream = stub.stream(THREE_PASSAGES)
    with pytest.raises(LlmUnavailable, match="fail"):
        await anext(stream)
    assert stub.streams_open == 0


async def test_break_after_n_sends_n_pieces_and_then_raises() -> None:
    stub = StubLlm(break_after_n=4)
    stream = stub.stream(THREE_PASSAGES)
    received = [await anext(stream) for _ in range(4)]
    with pytest.raises(LlmUnavailable, match="middle"):
        await anext(stream)
    assert "".join(received) == "Passage 1 supports the"
    assert stub.streams_open == 0


async def test_break_after_n_beyond_the_end_changes_nothing() -> None:
    pieces = [piece async for piece in StubLlm(break_after_n=1000).stream(THREE_PASSAGES)]
    assert "".join(pieces) == THREE_PASSAGES_ANSWER


async def test_every_stream_counts_its_own_pieces_for_break_after_n() -> None:
    stub = StubLlm(break_after_n=2)
    for _ in range(2):
        stream = stub.stream(THREE_PASSAGES)
        received = [await anext(stream) for _ in range(2)]
        with pytest.raises(LlmUnavailable):
            await anext(stream)
        assert received == ["Passage", " 1"]


async def test_invalid_marker_cites_one_past_the_last_passage_and_goes_on() -> None:
    pieces = [piece async for piece in StubLlm(invalid_marker=True).stream(THREE_PASSAGES)]
    answer = "".join(pieces)
    assert MARKER.findall(answer) == ["[1]", "[2]", "[3]", "[4]"]
    assert answer.endswith("[4]. That is the whole answer.")


async def test_the_switches_can_be_combined() -> None:
    stub = StubLlm(split_markers=True, break_after_n=7)
    stream = stub.stream(THREE_PASSAGES)
    received = [await anext(stream) for _ in range(7)]
    with pytest.raises(LlmUnavailable):
        await anext(stream)
    assert "".join(received) == "Passage"


async def test_slow_waits_before_every_piece_the_first_one_included(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    async def record_the_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("services.rag.llm.asyncio.sleep", record_the_wait)
    pieces = [piece async for piece in StubLlm(slow_s=0.25).stream(THREE_PASSAGES)]
    assert waits == [0.25] * len(pieces)


async def test_slow_is_what_a_first_token_timeout_cuts_off() -> None:
    stub = StubLlm(slow_s=3600.0)
    stream = stub.stream(THREE_PASSAGES)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await anext(stream)
    assert stub.streams_open == 0


async def test_cancelling_the_reader_stops_the_stream() -> None:
    stub = StubLlm(slow_s=3600.0)

    async def read_everything() -> list[str]:
        return [piece async for piece in stub.stream(THREE_PASSAGES)]

    reader = asyncio.create_task(read_everything())
    # one turn of the event loop lets the reader run until it waits inside the stub
    await asyncio.sleep(0)
    assert stub.streams_open == 1
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert stub.streams_open == 0


async def test_closing_the_generator_stops_the_stream() -> None:
    stub = StubLlm()
    stream = stub.stream(THREE_PASSAGES)
    assert [await anext(stream), await anext(stream)] == ["Passage", " 1"]
    assert stub.streams_open == 1
    await stream.aclose()
    assert stub.streams_open == 0
    with pytest.raises(StopAsyncIteration):
        await anext(stream)


async def test_a_stream_nobody_reads_is_not_started() -> None:
    stub = StubLlm()
    stub.stream(THREE_PASSAGES)
    assert stub.streams_open == 0
    assert stub.prompts_received == []


async def test_parallel_streams_are_counted_together() -> None:
    stub = StubLlm()
    first = stub.stream(THREE_PASSAGES)
    second = stub.stream(THREE_PASSAGES)
    await anext(first)
    await anext(second)
    assert stub.streams_open == 2
    await first.aclose()
    assert stub.streams_open == 1
    await second.aclose()
    assert stub.streams_open == 0


async def test_the_stub_records_the_prompts_it_was_given_in_order() -> None:
    stub = StubLlm()
    one_passage = Prompt(text="the second prompt", chunk_count=1)
    for prompt in (THREE_PASSAGES, one_passage):
        _ = [piece async for piece in stub.stream(prompt)]
    assert stub.prompts_received == [THREE_PASSAGES, one_passage]


async def test_the_stub_fits_the_client_contract() -> None:
    # mypy in CI does not read the tests, this was also checked once with mypy by hand
    client: LlmClient = StubLlm()
    assert "".join([piece async for piece in client.stream(THREE_PASSAGES)]).endswith("answer.")


@pytest.mark.parametrize(
    "arguments",
    [
        {"text": "x", "chunk_count": 0},
        {"text": "x", "chunk_count": -1},
        {"text": "", "chunk_count": 1},
        {"text": "x", "chunk_count": "3"},
        {"text": "x", "chunk_count": 1, "extra": 1},
    ],
)
def test_a_prompt_that_makes_no_sense_is_refused(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Prompt(**arguments)  # type: ignore[arg-type]


def test_a_prompt_cannot_be_changed_after_it_is_made() -> None:
    with pytest.raises(ValidationError):
        THREE_PASSAGES.chunk_count = 5  # type: ignore[misc]


def test_a_negative_wait_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        StubLlm(slow_s=-0.1)


def test_break_after_zero_is_refused_because_that_is_fail() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        StubLlm(break_after_n=0)


def test_the_stub_gives_its_name_for_the_audit_record() -> None:
    assert StubLlm().model_id == "stub"
