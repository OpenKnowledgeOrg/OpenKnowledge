"""Same-origin web entry point."""

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from services.app import feedback, graph, library, papers
from services.app.ingress import require_edge
from services.app.limits import Limiter
from services.app.settings import Settings
from services.app.user.database import Connect
from services.app.user.sessions import Sessions
from services.app.zotero import routes as zotero
from services.http import api

_DIST = Path(__file__).resolve().parents[2] / "web"


class HashedAssets(StaticFiles):
    """The web build's content-hashed files. A new build uses new names."""

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def create_app(
    *,
    connect: Connect | None = None,
    dist: Path = _DIST,
) -> FastAPI:
    config = Settings()
    limiter = Limiter()
    sessions = Sessions(config, limiter, connect)
    store = feedback.FeedbackStore(sessions.engine) if sessions.engine else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        purge = asyncio.create_task(feedback.purge(store)) if store else None
        try:
            yield
        finally:
            if purge:
                purge.cancel()
                await asyncio.wait([purge])
            await sessions.close()

    app = api("ok-app", lifespan)
    app.middleware("http")(sessions.cookies.middleware)

    async def through_edge(request: Request) -> None:
        require_edge(request, config)

    # Every API route belongs in this router, where the check runs before anything else.
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(through_edge)])
    router.include_router(sessions.routes())
    router.include_router(papers.routes(config, sessions, limiter))
    router.include_router(graph.routes(config, sessions, limiter))
    router.include_router(library.routes(config, sessions, limiter))
    if config.ok_feedback and store:
        router.include_router(feedback.routes(config, sessions, store, limiter))
    if config.zotero:
        router.include_router(zotero.routes(config, sessions, limiter))
    app.include_router(router)
    if dist.is_dir():
        if (dist / "assets").is_dir():
            app.mount("/assets", HashedAssets(directory=dist / "assets"))
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
