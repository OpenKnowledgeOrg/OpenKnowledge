"""Same-origin web entry point."""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from services.app import papers
from services.app.limits import Limiter
from services.app.settings import Settings
from services.app.user.identity import AccountLookup
from services.app.user.sessions import Sessions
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
        if (dist / "assets").is_dir():
            app.mount("/assets", HashedAssets(directory=dist / "assets"))
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
