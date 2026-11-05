"""The breaker around the model: what opens it, what does not, and that a refusal calls nothing."""

import asyncio
from collections.abc import AsyncGenerator

import pytest

from libs.resilience.breaker import CircuitState
from services.rag.context import RagConfigError
from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable, Prompt, StubLlm
from services.rag.llm_breaker import BreakerLlm
from services.rag.settings import RagSettings

PROMPT = Prompt(text="the rules, the passages, the question", chunk_count=2)
WHOLE_ANSWER = (
    "Passage 1 supports the answer [1]. Passage 2 supports the answer [2]. "
    "That is the whole answer."
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class StallsAfterFirstPiece:
    """A model that sends one piece and then goes silent."""

    model_id = "stalls"

    def __init__(self) -> None:
        self.streams_open = 0

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        self.streams_open += 1
        try:
            yield "Passage"
            await asyncio.sleep(30)
            yield " never"
        finally:
            self.streams_open -= 1


class Switch:
    """Passes every call to whichever model it points at, so one breaker sees good and bad ones."""

    def __init__(self, inner: LlmClient) -> None:
        self.inner = inner

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        return self.inner.stream(prompt)


def make(inner: LlmClient, **settings: float) -> tuple[BreakerLlm, FakeClock]:
    clock = FakeClock()
    return BreakerLlm(inner, RagSettings.model_validate(settings), clock), clock


async def read_all(llm: LlmClient) -> str:
    return "".join([piece async for piece in llm.stream(PROMPT)])


# ---- a model that works ----------------------------------------------------------------------


async def test_the_pieces_come_through_unchanged_and_the_inner_stream_is_closed() -> None:
    stub = StubLlm()
    llm, _ = make(stub)
    assert await read_all(llm) == WHOLE_ANSWER
    assert stub.streams_open == 0
    assert stub.prompts_received == [PROMPT]
    assert llm.breaker.state is CircuitState.CLOSED


async def test_an_answer_read_to_its_end_is_a_success_that_starts_the_count_again() -> None:
    model = Switch(StubLlm(fail=True))
    llm, _ = make(model, llm_breaker_failures=2)
    with pytest.raises(LlmUnavailable):
        await read_all(llm)
    model.inner = StubLlm()
    await read_all(llm)
    model.inner = StubLlm(fail=True)
    with pytest.raises(LlmUnavailable):
        await read_all(llm)
    assert llm.breaker.state is CircuitState.CLOSED
    with pytest.raises(LlmUnavailable):
        await read_all(llm)
    assert llm.breaker.state is CircuitState.OPEN


# ---- what counts as a failure ----------------------------------------------------------------


async def test_a_model_that_fails_at_the_start_is_unavailable_and_failures_open_the_breaker() -> (
    None
):
    stub = StubLlm(fail=True)
    llm, _ = make(stub, llm_breaker_failures=3)
    for _ in range(3):
        with pytest.raises(LlmUnavailable):
            await read_all(llm)
    assert llm.breaker.state is CircuitState.OPEN
    assert len(stub.prompts_received) == 3


async def test_an_open_breaker_calls_nothing_and_reads_as_a_model_that_is_down() -> None:
    stub = StubLlm(fail=True)
    llm, _ = make(stub, llm_breaker_failures=1)
    with pytest.raises(LlmUnavailable):
        await read_all(llm)
    with pytest.raises(LlmRefused, match="circuit"):
        await read_all(llm)
    assert len(stub.prompts_received) == 1


async def test_a_refusal_is_a_kind_of_unavailable_but_a_real_failure_is_not_a_refusal() -> None:
    assert issubclass(LlmRefused, LlmUnavailable)
    # a model that failed, and one that was too slow, are plain LlmUnavailable
    for stub, settings in (
        (StubLlm(fail=True), {}),
        (StubLlm(slow_s=30), {"llm_first_piece_s": 0.02}),
    ):
        llm, _ = make(stub, **settings)
        with pytest.raises(LlmUnavailable) as caught:
            await read_all(llm)
        assert not isinstance(caught.value, LlmRefused)


async def test_a_model_that_breaks_in_the_middle_is_a_failure() -> None:
    stub = StubLlm(break_after_n=2)
    llm, _ = make(stub, llm_breaker_failures=1)
    stream = llm.stream(PROMPT)
    received = [await anext(stream), await anext(stream)]
    with pytest.raises(LlmUnavailable):
        await anext(stream)
    assert len(received) == 2
    assert llm.breaker.state is CircuitState.OPEN


async def test_a_silent_first_piece_is_unavailable_within_the_limit_and_opens_the_breaker() -> None:
    stub = StubLlm(slow_s=30)
    llm, _ = make(stub, llm_first_piece_s=0.02, llm_breaker_failures=2)
    async with asyncio.timeout(2):
        for _ in range(2):
            with pytest.raises(LlmUnavailable, match="too slow"):
                await read_all(llm)
    assert llm.breaker.state is CircuitState.OPEN
    assert stub.streams_open == 0


async def test_a_model_that_goes_silent_after_the_first_piece_is_a_failure_too() -> None:
    stalls = StallsAfterFirstPiece()
    llm, _ = make(stalls, llm_piece_gap_s=0.02, llm_breaker_failures=1)
    async with asyncio.timeout(2):
        with pytest.raises(LlmUnavailable, match="too slow"):
            await read_all(llm)
    assert llm.breaker.state is CircuitState.OPEN
    assert stalls.streams_open == 0


# ---- what is no verdict ----------------------------------------------------------------------


async def test_a_reader_that_stops_early_closes_the_inner_stream_and_is_no_failure() -> None:
    stub = StubLlm()
    llm, _ = make(stub, llm_breaker_failures=1)
    stream = llm.stream(PROMPT)
    assert await anext(stream) == "Passage"
    await stream.aclose()
    assert stub.streams_open == 0
    assert llm.breaker.state is CircuitState.CLOSED


async def test_a_cancelled_reader_is_no_failure() -> None:
    stub = StubLlm(slow_s=30)
    llm, _ = make(stub, llm_breaker_failures=1)
    task = asyncio.create_task(read_all(llm))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stub.streams_open == 0
    assert llm.breaker.state is CircuitState.CLOSED


async def test_a_limit_set_from_outside_never_opens_the_breaker() -> None:
    # the flow's own limit wraps each read from outside: that is a cancel for the breaker, which
    # is why the limits of the breaker sit inside and are shorter
    llm, _ = make(StubLlm(slow_s=30), llm_breaker_failures=1)
    for _ in range(3):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await anext(llm.stream(PROMPT))
    assert llm.breaker.state is CircuitState.CLOSED


# ---- recovery --------------------------------------------------------------------------------


async def test_after_the_time_one_answer_tests_the_model_and_a_good_one_closes_it() -> None:
    model = Switch(StubLlm(fail=True))
    llm, clock = make(model, llm_breaker_failures=1, llm_breaker_open_s=10)
    with pytest.raises(LlmUnavailable):
        await read_all(llm)
    model.inner = StubLlm()
    clock.now += 10
    assert await read_all(llm) == WHOLE_ANSWER
    assert llm.breaker.state is CircuitState.CLOSED


# ---- the way it is built ---------------------------------------------------------------------


def test_a_first_piece_limit_not_under_the_flow_limit_is_not_built() -> None:
    settings = RagSettings(llm_first_token_timeout_s=3.0, llm_first_piece_s=3.0)
    with pytest.raises(RagConfigError, match="llm_first_piece_s"):
        BreakerLlm(StubLlm(), settings)


def test_the_defaults_leave_the_first_piece_limit_inside_the_flow_limit() -> None:
    settings = RagSettings()
    assert settings.llm_first_piece_s < settings.llm_first_token_timeout_s
    BreakerLlm(StubLlm(), settings)


# ---- who answered ----------------------------------------------------------------------------


def test_the_breaker_gives_the_name_of_the_model_it_guards() -> None:
    assert make(StubLlm())[0].model_id == "stub"
