"""The entry point of the rag service: builds the pieces and hands them to the app.

Run it with `python -m services.rag.main`. The search is the real http client to `query`. The
model is the canned stand in (`StubLlm`) unless `RAG_LLM_PROVIDER=anthropic` is set, then it is
Claude over the network and the key is read from `ANTHROPIC_API_KEY`, the one place a secret is
read, never from the settings that the audit record copies.
"""

import logging
import os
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
from services.rag.context import RagConfigError
from services.rag.flow import AnswerFlow
from services.rag.llm import LlmClient, StubLlm
from services.rag.llm_anthropic import AnthropicLlm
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
    settings: RagSettings | None = None,
    query_transport: httpx.AsyncBaseTransport | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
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
    model: LlmClient
    llm_http: httpx.AsyncClient | None = None
    if settings.llm_provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RagConfigError("RAG_LLM_PROVIDER is anthropic and ANTHROPIC_API_KEY is not set")
        # one connection for each answer that can be in progress. the read limit is the longest
        # wait between two pieces, the breaker around the model checks the same limit itself
        llm_http = httpx.AsyncClient(
            transport=llm_transport,
            timeout=httpx.Timeout(settings.llm_piece_gap_s, connect=settings.llm_connect_timeout_s),
            limits=httpx.Limits(max_connections=settings.max_inflight_requests),
        )
        model = AnthropicLlm(
            llm_http, api_key, settings.llm_model_id, settings.llm_max_output_tokens
        )
    else:
        log.warning("the model is the stand in, answers are canned text")
        model = StubLlm()
    llm = BreakerLlm(model, settings)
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
            if llm_http is not None:
                await llm_http.aclose()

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
