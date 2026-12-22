"""Same-origin web entry point."""

from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.staticfiles import StaticFiles

from services.app import papers
from services.app.ingress import require_edge
from services.app.limits import Limiter
from services.app.settings import Settings
from services.app.user.identity import AccountLookup
from services.app.user.sessions import Sessions
from services.http import api

_DIST = Path(__file__).resolve().parents[2] / "web"


def create_app(
    *,
    account_lookup: AccountLookup | None = None,
    dist: Path = _DIST,
) -> FastAPI:
    app = api("ok-app")
    config = Settings()
    limiter = Limiter()
    sessions = Sessions(config, limiter, account_lookup)

    async def through_edge(request: Request) -> None:
        require_edge(request, config)

    # Every API route belongs in this router, where the check runs before anything else.
    router = APIRouter(prefix="/api/v1", dependencies=[Depends(through_edge)])
    router.include_router(sessions.routes())
    router.include_router(papers.routes(config, sessions, limiter))
    app.include_router(router)
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
