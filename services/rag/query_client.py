"""The search seam of the rag service: what the answer flow needs from `query`.

The answer flow asks one question and gets the ranked chunks back, with the parts that were left
out. The real client (an http call to `query`, with its timeouts and a breaker) arrives in a later
change; here only the contract, the failure type and a stand in with switches exist, so the flow
and its tests do not depend on a running `query`.
"""

import asyncio
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from services.rag.context import FetchedChunk
from services.rag.events import DegradedPart


class ChunksResult(BaseModel):
    """What `query` returned for one question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # in the order to trust: reranked, or the fusion order when the rerank was left out
    chunks: tuple[FetchedChunk, ...]
    # the parts of the search that were left out, passed on to the client
    degraded: tuple[DegradedPart, ...] = ()
    # the chunks whose question and text were too long for the cross encoder, they are in chunks
    # after the scored ones, listed here for the audit record
    rerank_skipped: tuple[str, ...] = ()


class QueryUnavailable(Exception):
    """`query` could not answer in time, or at all."""


class QueryClient(Protocol):
    """What the answer flow needs, the real client and the stand in both fit."""

    async def chunks(self, question: str, request_id: str) -> ChunksResult:
        """The chunks for a question. The request id travels to `query` for the logs.

        How many chunks are asked of each retriever, whether the cross encoder is asked for, and
        the time allowed are settings of the client, not arguments of the flow.
        """
        ...


class StubQuery:
    """A `query` that answers the same way every time, with switches to make it misbehave."""

    def __init__(
        self,
        *,
        chunks: tuple[FetchedChunk, ...] = (),
        degraded: tuple[DegradedPart, ...] = (),
        rerank_skipped: tuple[str, ...] = (),
        slow_s: float = 0.0,
        fail: bool = False,
    ) -> None:
        if slow_s < 0:
            raise ValueError("slow_s cannot be negative")
        self._result = ChunksResult(chunks=chunks, degraded=degraded, rerank_skipped=rerank_skipped)
        # seconds to wait before answering, so a deadline can fire on it and a caller that gives
        # up while waiting can be tested
        self._slow_s = slow_s
        # the call raises QueryUnavailable, after the request is recorded
        self._fail = fail
        # calls that started and have not ended, ended by answering, failing or being cancelled;
        # a test reads it to see that a caller that gave up stopped the call
        self.calls_open = 0
        # every (question, request_id) a call was made with, in order
        self.requests_received: list[tuple[str, str]] = []

    async def chunks(self, question: str, request_id: str) -> ChunksResult:
        self.requests_received.append((question, request_id))
        self.calls_open += 1
        try:
            if self._fail:
                raise QueryUnavailable("the stub is set to fail")
            if self._slow_s > 0:
                await asyncio.sleep(self._slow_s)
            return self._result
        finally:
            self.calls_open -= 1
