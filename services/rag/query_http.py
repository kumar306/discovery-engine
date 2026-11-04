"""The real search seam of the rag service: an http call to `query`, behind a circuit breaker.

`HttpQueryClient` fits the `QueryClient` port of the answer flow. It asks `query` for the chunks
of one question with the cross encoder switched on, and turns everything that can go wrong into
one type, `QueryUnavailable`, which the flow already knows how to answer (a 503 with Retry-After).
`query_probe` is the readiness check of `rag`: it asks `query` whether it is ready.
"""

import asyncio
import logging
import time

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from libs.observability.health import Probe
from libs.resilience.breaker import CircuitBreaker, CircuitOpen, Clock
from services.rag.context import FetchedChunk, RagConfigError
from services.rag.events import DegradedPart
from services.rag.query_client import ChunksResult, QueryUnavailable
from services.rag.settings import RagSettings

log = logging.getLogger("rag.query")

# what says that query is in trouble, and counts towards opening the breaker: the network failed
# (httpx.TransportError, which includes its own timeouts), the whole call took too long, query
# answered 5xx, or it answered 200 with something that is not the promised shape
# a 4xx is left out on purpose: our own request was refused, that is a bug of ours, it must not
# shut the door on a search that is working
QUERY_FAILURE_TYPES: tuple[type[Exception], ...] = (
    httpx.TransportError,
    TimeoutError,
    QueryUnavailable,
    ValidationError,
)


class _ChunksWire(BaseModel):
    """The part of the answer of `POST /v1/chunks` that rag reads, the rest is ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    chunks: tuple[FetchedChunk, ...]
    degraded: tuple[DegradedPart, ...] = ()
    rerank_skipped: tuple[str, ...] = ()


class HttpQueryClient:
    def __init__(
        self, http: httpx.AsyncClient, settings: RagSettings, clock: Clock = time.monotonic
    ) -> None:
        # the call must end inside the breaker before the flow cancels it from outside, or the
        # breaker would see a cancel (no verdict) and never open on a query that is slow
        if settings.query_http_timeout_s >= settings.query_timeout_s:
            raise RagConfigError(
                f"query_http_timeout_s {settings.query_http_timeout_s} must be under "
                f"query_timeout_s {settings.query_timeout_s}"
            )
        self._http = http
        self._timeout_s = settings.query_http_timeout_s
        self._per_retriever_limit = settings.chunks_per_retriever
        # public: the app reads its state for the gauge
        self.breaker = CircuitBreaker(
            settings.query_breaker_failures,
            settings.query_breaker_open_s,
            QUERY_FAILURE_TYPES,
            clock,
        )

    async def chunks(self, question: str, request_id: str) -> ChunksResult:
        try:
            with self.breaker.guard():
                # the whole call has its own limit, inside the breaker, so a query that is up but
                # too slow is a failure the breaker can count (httpx limits each wait, not the sum)
                async with asyncio.timeout(self._timeout_s):
                    response = await self._http.post(
                        "/v1/chunks",
                        json={
                            "query": question,
                            "per_retriever_limit": self._per_retriever_limit,
                            "rerank": True,
                        },
                        headers={"X-Request-ID": request_id},
                        timeout=self._timeout_s,
                    )
                if response.status_code >= 500:
                    raise QueryUnavailable(f"query answered {response.status_code}")
                # a 4xx raises here and is no failure for the breaker
                response.raise_for_status()
                wire = _ChunksWire.model_validate_json(response.content)
        except CircuitOpen:
            raise QueryUnavailable("the circuit to query is open") from None
        except QueryUnavailable:
            raise
        except Exception as error:
            # the type only: the text of an error can hold what query sent back
            log.warning("query call failed", extra={"fields": {"error": type(error).__name__}})
            raise QueryUnavailable(f"query call failed: {type(error).__name__}") from error
        return ChunksResult(
            chunks=wire.chunks, degraded=wire.degraded, rerank_skipped=wire.rerank_skipped
        )


def query_probe(http: httpx.AsyncClient) -> Probe:
    async def probe() -> None:
        # not through the breaker: a probe that asked "is it back" must see the real answer
        response = await http.get("/readyz")
        response.raise_for_status()

    return probe
