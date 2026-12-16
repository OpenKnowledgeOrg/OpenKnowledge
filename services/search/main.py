"""Private search service entry point."""

from fastapi import FastAPI

from services.http import api
from services.search.papers import Settings, routes


def create_app() -> FastAPI:
    app = api("ok-search")
    app.include_router(routes(Settings()), prefix="/v1")
    return app
