"""The entry point of the rag service: builds the pieces and hands them to the app.

Run it with `python -m services.rag.main`. The search is the real http client to `query`. The
model is still the stand in: the real provider is chosen by a study later (D18), and until then
this process answers with the canned text of `StubLlm`.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from libs.observability.logging import configure_logging
from libs.observability.metrics import RagMetrics
from libs.resilience.breaker import CircuitState
from services.rag.app import create_app
from services.rag.audit import AuditWriter
from services.rag.flow import AnswerFlow
from services.rag.llm import StubLlm
from services.rag.llm_breaker import BreakerLlm
from services.rag.query_http import HttpQueryClient, query_probe
from services.rag.settings import RagSettings

log = logging.getLogger("rag.main")

# the gauges of the two breakers are numbers: 0 closed, 1 half open (one probe is out), 2 open
CIRCUIT_STATE_VALUE = {
    CircuitState.CLOSED: 0,
    CircuitState.HALF_OPEN: 1,
    CircuitState.OPEN: 2,
}


def build(
    settings: RagSettings | None = None, query_transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    settings = settings or RagSettings()
    registry = CollectorRegistry()
    metrics = RagMetrics(registry)
    # one connection for each answer that can be in progress, and one more for the readiness check
    http = httpx.AsyncClient(
        base_url=settings.query_url,
        transport=query_transport,
        timeout=settings.query_http_timeout_s,
        limits=httpx.Limits(
            max_connections=settings.max_inflight_requests + 1,
            max_keepalive_connections=settings.max_inflight_requests + 1,
        ),
    )
    query = HttpQueryClient(http, settings)
    log.warning("the model is the stand in, answers are canned text")
    llm = BreakerLlm(StubLlm(), settings)
    audit = AuditWriter(settings, metrics)
    # read at the moment of a scrape
    metrics.query_circuit_state.set_function(lambda: CIRCUIT_STATE_VALUE[query.breaker.state])
    metrics.llm_circuit_state.set_function(lambda: CIRCUIT_STATE_VALUE[llm.breaker.state])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await audit.start()
        try:
            yield
        finally:
            # the writer first: it gives the last records a moment to reach the disk
            await audit.close()
            await http.aclose()

    # readiness asks for the search (query) only, never for the model: with the model down the
    # user still gets the products
    return create_app(
        AnswerFlow(query, llm, settings, metrics, audit),
        settings,
        metrics,
        registry,
        probes={"query": query_probe(http)},
        lifespan=lifespan,
    )


if __name__ == "__main__":
    configure_logging()
    config = RagSettings()
    uvicorn.run(build(config), host=config.host, port=config.port)
