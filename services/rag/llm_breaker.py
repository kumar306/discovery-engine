"""A circuit breaker around the model: a model that keeps failing is not called again for a while.

`BreakerLlm` fits the `LlmClient` port and wraps another one. A refused call surfaces on the first
read as `LlmRefused`, a kind of `LlmUnavailable`, so the client still gets the products and a
`done` with `llm_unavailable`, and no call is made. The flow counts a refusal apart from a model
that really failed.
"""

import asyncio
import time
from collections.abc import AsyncGenerator

from libs.resilience.breaker import CircuitBreaker, CircuitOpen, Clock
from services.rag.context import RagConfigError
from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable, Prompt
from services.rag.settings import RagSettings


class BreakerLlm:
    def __init__(
        self, inner: LlmClient, settings: RagSettings, clock: Clock = time.monotonic
    ) -> None:
        # the wait for the first piece must end inside the breaker before the flow cancels it from
        # outside, or the breaker would see a cancel (no verdict) and never open on a model that is
        # up but slow
        if settings.llm_first_piece_s >= settings.llm_first_token_timeout_s:
            raise RagConfigError(
                f"llm_first_piece_s {settings.llm_first_piece_s} must be under "
                f"llm_first_token_timeout_s {settings.llm_first_token_timeout_s}"
            )
        self._inner = inner
        self._first_piece_s = settings.llm_first_piece_s
        self._piece_gap_s = settings.llm_piece_gap_s
        # public: main reads its state for the gauge
        self.breaker = CircuitBreaker(
            settings.llm_breaker_failures,
            settings.llm_breaker_open_s,
            (LlmUnavailable, TimeoutError),
            clock,
        )

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        try:
            # the guard is held for the whole answer: a model that fails in the middle is a
            # failure, an answer read to its end is a success, a reader that leaves early (a
            # close or a cancel while the generator waits at its yield) gives no verdict
            with self.breaker.guard():
                pieces = self._inner.stream(prompt)
                try:
                    allowed = self._first_piece_s
                    while True:
                        try:
                            # every wait has its own limit, inside the guard, so a model that is
                            # up but silent is a TimeoutError the breaker counts
                            async with asyncio.timeout(allowed):
                                piece = await anext(pieces)
                        except StopAsyncIteration:
                            return
                        allowed = self._piece_gap_s
                        yield piece
                finally:
                    await pieces.aclose()
        except CircuitOpen:
            raise LlmRefused("the circuit to the model is open") from None
        except TimeoutError as error:
            raise LlmUnavailable("the model was too slow") from error
