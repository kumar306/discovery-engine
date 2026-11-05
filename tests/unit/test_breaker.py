"""The circuit breaker: when it opens, how it lets one probe through, what is not a verdict."""

import asyncio
import time
from contextlib import ExitStack

import pytest

from libs.resilience.breaker import CircuitBreaker, CircuitOpen, CircuitState
from libs.resilience.retry import DependencyUnavailable, FailureAction, decide


class Down(Exception):
    """The kind of error that means the dependency is in trouble."""


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(threshold: int = 3, open_for_s: float = 10.0) -> tuple[CircuitBreaker, FakeClock]:
    clock = FakeClock()
    return CircuitBreaker(threshold, open_for_s, (Down,), clock), clock


def succeed(breaker: CircuitBreaker) -> None:
    with breaker.guard():
        pass


def fail(breaker: CircuitBreaker) -> None:
    with pytest.raises(Down), breaker.guard():
        raise Down


def refused(breaker: CircuitBreaker) -> bool:
    ran = False
    with pytest.raises(CircuitOpen), breaker.guard():
        ran = True
    return not ran


# ---- closed ----------------------------------------------------------------------------------


def test_a_new_breaker_is_closed_and_lets_calls_through() -> None:
    breaker, _ = make()
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED


def test_failures_below_the_threshold_leave_it_closed() -> None:
    breaker, _ = make(threshold=3)
    fail(breaker)
    fail(breaker)
    assert breaker.state is CircuitState.CLOSED
    succeed(breaker)


def test_the_threshold_failure_opens_it_and_the_next_call_is_refused_unrun() -> None:
    breaker, _ = make(threshold=3)
    for _ in range(3):
        fail(breaker)
    assert breaker.state is CircuitState.OPEN
    assert refused(breaker)


def test_a_success_in_between_starts_the_count_again() -> None:
    breaker, _ = make(threshold=3)
    fail(breaker)
    fail(breaker)
    succeed(breaker)
    fail(breaker)
    fail(breaker)
    assert breaker.state is CircuitState.CLOSED


def test_an_error_that_is_not_a_failure_type_passes_through_and_counts_nothing() -> None:
    breaker, _ = make(threshold=2)
    for _ in range(5):
        with pytest.raises(ValueError, match="a bug of ours"), breaker.guard():
            raise ValueError("a bug of ours")
    assert breaker.state is CircuitState.CLOSED


def test_the_error_of_the_call_reaches_the_caller_unchanged() -> None:
    breaker, _ = make()
    error = Down("the dependency said so")
    with pytest.raises(Down) as caught, breaker.guard():
        raise error
    assert caught.value is error


# ---- open and half open ----------------------------------------------------------------------


def test_it_stays_open_until_the_time_is_up_and_then_lets_one_probe_in() -> None:
    breaker, clock = make(threshold=1, open_for_s=10.0)
    fail(breaker)
    clock.now += 9.99
    assert refused(breaker)
    clock.now += 0.01
    probe = breaker.guard()
    probe.__enter__()
    assert breaker.state is CircuitState.HALF_OPEN
    probe.__exit__(None, None, None)


def test_while_a_probe_is_out_every_other_call_is_refused() -> None:
    breaker, clock = make(threshold=1)
    fail(breaker)
    clock.now += 10
    with breaker.guard():
        assert refused(breaker)
        assert refused(breaker)


def test_a_probe_that_works_closes_it_and_the_count_starts_from_zero() -> None:
    breaker, clock = make(threshold=2)
    fail(breaker)
    fail(breaker)
    clock.now += 10
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED
    fail(breaker)
    assert breaker.state is CircuitState.CLOSED
    fail(breaker)
    assert breaker.state is CircuitState.OPEN


def test_a_probe_that_fails_opens_it_again_for_a_whole_new_stretch() -> None:
    breaker, clock = make(threshold=1, open_for_s=10.0)
    fail(breaker)
    clock.now += 10
    fail(breaker)
    assert breaker.state is CircuitState.OPEN
    # the stretch counts from the failed probe, not from the first opening
    clock.now += 9.99
    assert refused(breaker)
    clock.now += 0.01
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED


def test_the_state_still_says_open_after_the_time_is_up_until_a_call_arrives() -> None:
    breaker, clock = make(threshold=1, open_for_s=10.0)
    fail(breaker)
    clock.now += 100
    assert breaker.state is CircuitState.OPEN


# ---- no verdict ------------------------------------------------------------------------------


def test_a_cancelled_probe_gives_the_probe_place_back() -> None:
    breaker, clock = make(threshold=1)
    fail(breaker)
    clock.now += 10
    with pytest.raises(asyncio.CancelledError), breaker.guard():
        raise asyncio.CancelledError
    assert breaker.state is CircuitState.HALF_OPEN
    # the next call is the probe, the breaker is not stuck
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED


def test_a_probe_that_dies_of_a_bug_gives_the_probe_place_back_too() -> None:
    breaker, clock = make(threshold=1)
    fail(breaker)
    clock.now += 10
    with pytest.raises(ValueError, match="bug"), breaker.guard():
        raise ValueError("bug")
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED


async def test_a_task_cancelled_inside_the_block_is_no_failure() -> None:
    breaker, _ = make(threshold=1)
    inside = asyncio.Event()

    async def call() -> None:
        with breaker.guard():
            inside.set()
            await asyncio.sleep(60)

    task = asyncio.create_task(call())
    await inside.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert breaker.state is CircuitState.CLOSED


async def test_a_timeout_set_outside_the_block_never_opens_the_breaker() -> None:
    # the reason the timeout belongs inside: the outside one cancels the call, and a cancel is
    # no verdict
    breaker, _ = make(threshold=1)

    async def slow() -> None:
        with breaker.guard():
            await asyncio.sleep(60)

    for _ in range(3):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await slow()
    assert breaker.state is CircuitState.CLOSED


async def test_a_timeout_raised_inside_the_block_counts_as_a_failure() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(2, 10.0, (TimeoutError,), clock)

    async def slow() -> None:
        with breaker.guard():
            async with asyncio.timeout(0.01):
                await asyncio.sleep(60)

    for _ in range(2):
        with pytest.raises(TimeoutError):
            await slow()
    assert breaker.state is CircuitState.OPEN


# ---- calls that started before the breaker opened --------------------------------------------


def test_a_slow_old_call_that_succeeds_late_does_not_close_a_breaker_that_is_probing() -> None:
    breaker, clock = make(threshold=1)
    with ExitStack() as stack:
        # started while closed, still running
        stack.enter_context(breaker.guard())
        # another call fails and opens the breaker, the time passes, a probe goes out
        fail(breaker)
        clock.now += 10
        probe = breaker.guard()
        probe.__enter__()
        assert breaker.state is CircuitState.HALF_OPEN
        # the old call ends well, which is old news
        stack.close()
        assert breaker.state is CircuitState.HALF_OPEN
        probe.__exit__(None, None, None)
    assert breaker.state is CircuitState.CLOSED


def test_a_slow_old_call_that_fails_late_does_not_reopen_a_breaker_that_closed() -> None:
    breaker, clock = make(threshold=1)
    old = breaker.guard()
    old.__enter__()
    fail(breaker)
    clock.now += 10
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED
    # False means the error is not swallowed, it goes on to the caller of the old call
    assert old.__exit__(Down, Down(), None) is False
    assert breaker.state is CircuitState.CLOSED


def test_a_slow_old_call_that_succeeds_late_does_not_wipe_the_new_count() -> None:
    breaker, clock = make(threshold=2)
    old = breaker.guard()
    old.__enter__()
    fail(breaker)
    fail(breaker)
    clock.now += 10
    succeed(breaker)
    fail(breaker)
    old.__exit__(None, None, None)
    # the old success says nothing about now, so this is the second failure in a row
    fail(breaker)
    assert breaker.state is CircuitState.OPEN


# ---- the way it is built ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("threshold", "open_for_s", "failure_types"),
    [(0, 10.0, (Down,)), (1, 0.0, (Down,)), (1, -1.0, (Down,)), (1, 10.0, ())],
)
def test_settings_that_make_no_sense_are_refused(
    threshold: int, open_for_s: float, failure_types: tuple[type[Exception], ...]
) -> None:
    with pytest.raises(ValueError, match=r"must be|cannot be"):
        CircuitBreaker(threshold, open_for_s, failure_types)


def test_a_refusal_makes_the_pipeline_pause_and_not_dead_letter() -> None:
    breaker, _ = make(threshold=1)
    fail(breaker)
    with pytest.raises(CircuitOpen) as caught, breaker.guard():
        pass
    assert isinstance(caught.value, DependencyUnavailable)
    assert decide(caught.value, 1, 3) is FailureAction.FAILURE_PAUSE


def test_the_default_clock_is_a_real_one() -> None:
    breaker = CircuitBreaker(1, 0.05, (Down,))
    fail(breaker)
    assert refused(breaker)
    time.sleep(0.25)
    succeed(breaker)
    assert breaker.state is CircuitState.CLOSED
