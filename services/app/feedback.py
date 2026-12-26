"""The feedback form of every page. feedback-kit receives, limits and stores the entries."""

from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, Request
from feedback_kit import Store, router

from services.app.ingress import identify, require_origin
from services.app.limits import FEEDBACK, Limiter
from services.app.settings import Settings
from services.app.user.sessions import Sessions
from services.http import Problem

# The name the Web sends. Entries of other apps are refused.
APP = "openknowledge"


def routes(config: Settings, sessions: Sessions, store: Store, limiter: Limiter) -> APIRouter:
    # Wraps the whole request, so slow senders hold only these places.
    async def admitted(request: Request) -> AsyncGenerator[None]:
        # The web bundles the widget, so the kit's widget.js is not served here.
        if request.method == "GET":
            raise Problem(404, "not_found")
        require_origin(request, config)
        async with limiter.hold(identify(request, config), FEEDBACK):
            yield

    # Only for a person who ticks that we may contact them: the check of every account route, with
    # its own place and time, before the entry waits for the database.
    async def account(request: Request) -> str | None:
        try:
            async with sessions.account(request, sessions.grant(request, change=False)) as found:
                return str(found.id)
        except Problem as problem:
            if problem.status == 401:
                return None
            raise

    api = APIRouter(dependencies=[Depends(admitted)])
    kit = router(
        store, apps={APP}, client=lambda request: identify(request, config), account=account
    )
    # FastAPI refuses the kit's empty paths without a prefix here.
    api.include_router(kit, prefix="/feedback")
    return api
