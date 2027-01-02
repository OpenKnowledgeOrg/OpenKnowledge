"""Private search service entry point."""

from fastapi import FastAPI

from services.http import api
from services.search.papers import Settings, routes


def create_app() -> FastAPI:
    config = Settings()
    ranker = config.reranker()

    app = api("ok-search", lifespan=ranker.lifespan if ranker else None)
    app.include_router(routes(config, ranker), prefix="/v1")
    return app
