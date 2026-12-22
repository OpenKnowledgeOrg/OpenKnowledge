"""Same-origin web entry point."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from services.app import papers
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
    app.include_router(sessions.routes(), prefix="/api/v1")
    app.include_router(papers.routes(config, sessions, limiter), prefix="/api/v1")
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
