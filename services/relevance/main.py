from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from libs.observability.logging import configure_logging
from services.relevance.app import RelevanceMetrics, Scorer, create_app
from services.relevance.model import load_relevance_model
from services.relevance.settings import RelevanceSettings


def build(settings: RelevanceSettings | None = None) -> FastAPI:
    settings = settings or RelevanceSettings()
    registry = CollectorRegistry()
    scorer = Scorer(settings, RelevanceMetrics(registry))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # a model that cannot load stops the process: without it this service has nothing to do,
        # and the query service falls back to its fusion order while the platform restarts it
        await scorer.start(
            lambda: load_relevance_model(
                Path(settings.model_dir),
                Path(settings.products_path),
                settings.device,
                settings.batch_size,
                settings.runtime,
            )
        )
        try:
            yield
        finally:
            scorer.close()

    return create_app(scorer, settings, registry, lifespan=lifespan)


if __name__ == "__main__":
    configure_logging()
    config = RelevanceSettings()
    uvicorn.run(build(config), host=config.host, port=config.port)
