"""The feedback form of every page. feedback-kit receives, limits and stores the entries."""

import asyncio
from collections.abc import AsyncGenerator
from contextvars import ContextVar

from fastapi import APIRouter, Depends, Request
from feedback_kit import Entry, Store, router

from services.app.ingress import identify, require_origin
from services.app.limits import FEEDBACK, Limiter
from services.app.settings import Settings
from services.app.user.library import unmigrated
from services.app.user.sessions import Sessions
from services.http import Problem
from services.observability import logger, record_error

# The name the Web sends. Entries of other apps are refused.
APP = "openknowledge"
PURGE_SECONDS = 24 * 3600

_request = ContextVar[Request]("feedback_request")


class FeedbackStore(Store):
    async def add(self, entry: Entry) -> bool:
        # The kit catches the failure and returns a 503 itself.
        try:
            return await super().add(entry)
        except Exception as error:
            record_error(_request.get(), error)
            raise


async def purge(store: Store) -> None:
    """Delete expired entries now and then once a day, whether or not the form is on."""
    while True:
        try:
            await store.purge()
        except Exception as error:
            if unmigrated(error):
                logger.info("feedback purge skipped: no table yet")
            else:
                logger.warning("feedback purge failed: %s", type(error).__name__)
        await asyncio.sleep(PURGE_SECONDS)


def routes(config: Settings, sessions: Sessions, store: Store, limiter: Limiter) -> APIRouter:
    # Wraps the whole request, so slow senders hold only these places.
    async def admitted(request: Request) -> AsyncGenerator[None]:
        # The web bundles the widget, so the kit's widget.js is not served here.
        if request.method == "GET":
            raise Problem(404, "not_found")
        require_origin(request, config)
        async with limiter.hold(identify(request, config), FEEDBACK):
            token = _request.set(request)
            try:
                yield
                # The kit turns callback exceptions into 503. Refuse before its answer is sent.
                if getattr(request.state, "feedback_denied", False):
                    raise Problem(403, "access_denied")
            finally:
                _request.reset(token)

    # Only for a person who ticks that we may contact them: the check of every account route, with
    # its own place and time, before the entry waits for the database.
    async def account(request: Request) -> str | None:
        try:
            async with sessions.account(request, sessions.grant(request, change=True)) as found:
                return str(found.id)
        except Problem as problem:
            if problem.status == 403:
                request.state.feedback_denied = True
                return None
            if problem.status == 401:
                return None
            raise

    api = APIRouter(dependencies=[Depends(admitted, scope="function")])
    kit = router(
        store, apps={APP}, client=lambda request: identify(request, config), account=account
    )
    # FastAPI refuses the kit's empty paths without a prefix here.
    api.include_router(kit, prefix="/feedback")
    return api
