"""The reranker seam of the chunk flow: what the flow needs from a cross encoder.

A reranker reads one question together with one chunk and gives a score, a higher score means
the chunk answers the question better. The flow asks for all the chunks of one request at once.
The real model arrives in a later change, here only the contract and the failure type exist, so
the flow and its tests do not depend on a model.
"""

from collections.abc import Sequence
from typing import Literal, Protocol

# why a rerank did not happen, a few fixed words because it is a metric label
type RerankFallbackReason = Literal[
    "not_configured", "timeout", "overloaded", "error", "all_skipped"
]


class RerankUnavailable(Exception):
    """The reranker cannot score this request now, the flow keeps the fusion order and says so."""

    def __init__(self, reason: RerankFallbackReason) -> None:
        super().__init__(reason)
        self.reason = reason


class Reranker(Protocol):
    """What the chunk flow needs, the real model and the test stubs both fit."""

    async def score(self, question: str, texts: Sequence[str]) -> list[float | None]:
        """One score per text, in the same order. None means that pair was not scored.

        A pair is not scored when the question and the text together are longer than the model
        can read. It is never cut to fit and never sent to the model. The chunk is not removed
        from the answer by this: the flow keeps it, after the scored chunks.
        """
        ...
