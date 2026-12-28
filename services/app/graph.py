"""Same-origin graph exploration proxy.

Enforces browser origin, account/public policy, per-client rate/concurrency limits (held through
off-loop validation and response delivery), per-visitor LLM naming budgets, and a 12 MiB upstream
response cap.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import HttpUrl, ValidationError
from starlette.types import Receive, Scope, Send

from openknowledge_contracts.graph import GraphExploreRequest, GraphExploreResponse
from services.app.ingress import Client, identify, require_origin
from services.app.limits import (
    GRAPH,
    GRAPH_NAMING,
    GRAPH_UPSTREAM_SECONDS,
    SEARCH_BODY,
    Limiter,
)
from services.app.settings import Settings
from services.app.user.sessions import Sessions
from services.http import Problem, RateLimited, connected, fetch, read_json, run_blocking
from services.service_auth import TOKEN_SECONDS

# Maximum-size GraphExploreResponse (4,096 nodes, 20,000 edges, 4 layers) is up to ~10 MiB JSON.
MAX_GRAPH_RESPONSE = 12 * 1024 * 1024
MAX_GRAPH_BODY = 16 * 1024
# Longest time to deliver a validated response body to the browser before freeing the slot.
SEND_SECONDS = 30
SEND_PIECE = 64 * 1024
GENERATE_LABELS_HEADER = "X-OK-Generate-Labels"
_METADATA = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)


async def _graph_authorization(config: Settings, origin: HttpUrl) -> str:
    if config.effective_graph_auth == "cloud_run":
        if config.ok_graph_audience != origin:
            raise Problem(503, "upstream_unavailable")
        request = httpx.Request(
            "GET",
            _METADATA,
            params={"audience": str(origin).rstrip("/")},
            headers={"Metadata-Flavor": "Google"},
        )
        body = await fetch(request, seconds=TOKEN_SECONDS)
        if len(body) > 8192 or not re.fullmatch(rb"[\w-]+\.[\w-]+\.[\w-]+", body):
            raise Problem(503, "upstream_unavailable")
        return f"Bearer {body.decode('ascii')}"
    if not config.ok_graph_token:
        raise Problem(503, "upstream_unavailable")
    return f"Bearer {config.ok_graph_token.get_secret_value()}"


def _validate_and_dump(payload: bytes) -> bytes:
    """Strictly validate the upstream response and re-serialize verified UTF-8 bytes."""
    model = GraphExploreResponse.model_validate_json(payload, strict=True)
    return model.model_dump_json().encode("utf-8")


class GraphResponse(StreamingResponse):
    """A validated graph JSON response sent in bounded chunks while holding its GRAPH slot."""

    def __init__(
        self,
        body: bytes,
        done: Callable[[], Awaitable[object]],
    ) -> None:
        super().__init__(
            iter(()),
            media_type="application/json",
            headers={"Content-Length": str(len(body))},
        )
        self._body = body
        self._done = done

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            async with asyncio.timeout(SEND_SECONDS):
                await send(
                    {"type": "http.response.start", "status": 200, "headers": self.raw_headers}
                )
                body = self._body
                self._body = b""
                for at in range(0, len(body), SEND_PIECE):
                    piece = body[at : at + SEND_PIECE]
                    await send({"type": "http.response.body", "body": piece, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        except TimeoutError:
            return
        finally:
            self._body = b""
            await self._done()


def routes(config: Settings, sessions: Sessions, limiter: Limiter) -> APIRouter:
    async def admitted(request: Request) -> Client:
        require_origin(request, config)
        client = identify(request, config)
        if not config.ok_public_search:
            await sessions.require_account(request)
        return client

    router = APIRouter(dependencies=[Depends(admitted)])

    @router.post("/graph/explore")
    async def explore(
        request: Request, client: Annotated[Client, Depends(admitted)]
    ) -> GraphResponse:
        if request.url.query:
            raise Problem(400, "invalid_parameter")
        async with limiter.admit(client, SEARCH_BODY):
            query = await read_json(request, GraphExploreRequest, limit=MAX_GRAPH_BODY)
        if not config.ok_graph_url:
            raise Problem(503, "upstream_unavailable")
        # Hold the GRAPH slot until validation finishes and the response body has been delivered,
        # cancelled, or timed out, bounding memory across slow browsers.
        sending = AsyncExitStack()
        await sending.enter_async_context(limiter.admit(client, GRAPH))
        try:
            async with connected(request):
                generate_labels = False
                if config.ok_graph_llm_labels and query.include_labels:
                    try:
                        limiter.spend(client, GRAPH_NAMING)
                        generate_labels = True
                    except RateLimited:
                        # Degrade gracefully to instant c-TF-IDF labels instead of failing.
                        generate_labels = False
                auth = await _graph_authorization(config, config.ok_graph_url)
                headers = {
                    "Authorization": auth,
                    "X-Request-ID": request.state.request_id,
                    GENERATE_LABELS_HEADER: "1" if generate_labels else "0",
                }
                if config.effective_graph_auth == "cloud_run":
                    headers["X-Serverless-Authorization"] = auth
                upstream = httpx.Request(
                    "POST",
                    f"{config.ok_graph_url}v1/explore",
                    json=query.model_dump(mode="json", exclude_none=True),
                    headers=headers,
                )
                payload = await fetch(
                    upstream,
                    seconds=GRAPH_UPSTREAM_SECONDS,
                    internal=True,
                    max_bytes=MAX_GRAPH_RESPONSE,
                )
                try:
                    validated = await run_blocking(_validate_and_dump, payload)
                except ValidationError:
                    raise Problem(503, "upstream_unavailable") from None
        except BaseException:
            await sending.aclose()
            raise
        return GraphResponse(validated, sending.aclose)

    return router
