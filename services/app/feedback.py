"""The feedback form of every page. feedback-kit receives, limits and stores the entries."""

from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, Request
from feedback_kit import Store, router

from services.app.ingress import identify, require_origin
from services.app.limits import FEEDBACK, Limiter
from services.app.settings import Settings

# The name the Web sends. Entries of other apps are refused.
APP = "openknowledge"


def routes(config: Settings, store: Store, limiter: Limiter) -> APIRouter:
    # Wraps the whole request, so slow senders hold only these places.
    async def admitted(request: Request) -> AsyncGenerator[None]:
        require_origin(request, config)
        async with limiter.hold(identify(request, config), FEEDBACK):
            yield

    api = APIRouter(dependencies=[Depends(admitted)])
    kit = router(store, apps={APP}, client=lambda request: identify(request, config))
    # FastAPI refuses the kit's empty paths without a prefix here.
    api.include_router(kit, prefix="/feedback")
    return api
