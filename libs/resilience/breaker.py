"""A circuit breaker: stop calling a dependency that keeps failing, and try it again later.

When a dependency is down every call waits for its timeout and then fails, so the callers pile up
behind a thing that cannot answer. The breaker counts failures, and after enough in a row it
refuses calls at once (no wait at all) for a while. When that time is up it lets one call through,
a probe, and the probe decides: it worked, so the breaker closes, it failed, so the breaker opens
again for another stretch.

Use it around one call, with the timeout of that call INSIDE the guarded block:

    with breaker.guard():
        await client.post(..., timeout=2.0)

A timeout set outside the block cancels the call, and a cancelled call gives no verdict (see
`guard`), so a dependency that is up but too slow would never open the breaker.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum

from libs.resilience.retry import DependencyUnavailable

Clock = Callable[[], float]


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpen(DependencyUnavailable):
    """The call was not made: the breaker is open, or a probe is already out."""


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int,
        open_for_s: float,
        failure_types: tuple[type[Exception], ...],
        clock: Clock = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if open_for_s <= 0:
            raise ValueError("open_for_s must be positive")
        # with no failure type nothing could ever open it
        if not failure_types:
            raise ValueError("failure_types cannot be empty")
        self._failure_threshold = failure_threshold
        self._open_for_s = open_for_s
        self._failure_types = failure_types
        self._clock = clock
        self._state = CircuitState.CLOSED
        # failures since the last success, only counted while closed
        self._failures_in_a_row = 0
        self._opened_at = 0.0
        # half open lets exactly one call through, this says it is out
        self._probe_out = False
        # raised by one every time the breaker opens, a call that started before that and ends
        # after it is old news and must not move the breaker
        self._generation = 0

    @property
    def state(self) -> CircuitState:
        """The state as last decided. An open breaker whose time is up still says open until the
        next call arrives, because the move to half open happens when that call asks to go in."""
        return self._state

    @contextmanager
    def guard(self) -> Iterator[None]:
        """Wrap one call. Raises CircuitOpen without running the block when the call is refused.

        How the block ends is the verdict:
        - it returns: a success
        - it raises one of failure_types: a failure
        - it is cancelled, or raises anything else: no verdict. A client that left says nothing
          about the dependency, and an error of ours (a bug) is not its fault. If the call was
          the probe, the probe place is given back so the next call can be the probe.
        """
        probe = False
        if self._state is CircuitState.OPEN:
            if self._clock() - self._opened_at < self._open_for_s:
                raise CircuitOpen("the circuit is open")
            self._state = CircuitState.HALF_OPEN
        if self._state is CircuitState.HALF_OPEN:
            if self._probe_out:
                raise CircuitOpen("a probe is already out")
            self._probe_out = True
            probe = True
        generation = self._generation
        try:
            yield
        except self._failure_types:
            if generation == self._generation:
                if probe or self._failures_in_a_row + 1 >= self._failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = self._clock()
                    self._failures_in_a_row = 0
                    self._probe_out = False
                    self._generation += 1
                else:
                    self._failures_in_a_row += 1
            raise
        except BaseException:
            if probe and generation == self._generation:
                self._probe_out = False
            raise
        else:
            if generation == self._generation:
                self._failures_in_a_row = 0
                if probe:
                    self._state = CircuitState.CLOSED
                    self._probe_out = False
