from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from qdrant_client import AsyncQdrantClient

from libs.embedding.collection import qdrant_probe, verify_collection
from libs.embedding.model import build_onnx_embedder
from libs.observability.logging import configure_logging
from libs.observability.metrics import QueryMetrics
from services.query.app import create_app
from services.query.encoder import OnnxQueryEncoder
from services.query.flow_chunks import ChunkFlow
from services.query.flow_search import SearchFlow
from services.query.relevance_client import RelevanceClient
from services.query.rerank_pool import build_rerank_pool
from services.query.search import QdrantSearch
from services.query.settings import QuerySettings


def build(settings: QuerySettings | None = None) -> FastAPI:
    settings = settings or QuerySettings()
    qdrant_client = AsyncQdrantClient(url=settings.qdrant_url, timeout=settings.qdrant_timeout_s)
    registry = CollectorRegistry()
    metrics = QueryMetrics(registry)
    embedder = build_onnx_embedder(
        settings,
        workers=settings.encode_workers,
        wait_observer=metrics.encode_wait_seconds.observe,
    )
    # read from the embedder at the moment of a scrape
    metrics.encode_queued.set_function(lambda: embedder.queued_jobs)
    encoder = OnnxQueryEncoder(embedder, settings.encode_timeout_s)
    search = QdrantSearch(qdrant_client, settings.qdrant_collection)
    # the relevance service (gpu) orders product search when its url is set, None keeps the fusion
    # order; the chunk flow always keeps the cpu cross encoder on the chunk text, None when none is
    # configured (rerank requests then fall back and say so)
    relevance_http = httpx.AsyncClient() if settings.relevance_url else None
    relevance = (
        RelevanceClient(relevance_http, settings.relevance_url, settings.relevance_timeout_s)
        if relevance_http is not None and settings.relevance_url
        else None
    )
    rerank_pool = build_rerank_pool(settings, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # a missing collection, or one built for another model than this process loaded, stops
        # the process here, before it answers a query with vectors that cannot be compared
        await verify_collection(qdrant_client, settings)
        # a model of the wrong size stops it here too
        await embedder.verify()
        # a model that cannot be loaded costs the rerank only, plain search must keep working
        if rerank_pool is not None:
            await rerank_pool.start()
        try:
            yield
        finally:
            if rerank_pool is not None:
                rerank_pool.close()
            if relevance_http is not None:
                await relevance_http.aclose()
            embedder.close()
            await qdrant_client.close()

    # readiness asks the one thing the service cannot work without, and never Postgres:
    # the query path does not depend on the metadata database
    return create_app(
        SearchFlow(encoder, search, settings, metrics, relevance),
        ChunkFlow(encoder, search, settings, metrics, rerank_pool),
        settings,
        metrics,
        registry,
        lifespan=lifespan,
        probes={"qdrant": qdrant_probe(qdrant_client, settings.qdrant_collection)},
    )


if __name__ == "__main__":
    configure_logging()
    config = QuerySettings()
    uvicorn.run(build(config), host=config.host, port=config.port)
