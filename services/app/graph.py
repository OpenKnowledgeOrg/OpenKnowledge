"""Same-origin graph exploration proxy.

Enforces browser origin, account/public policy, per-client rate/concurrency limits (held through
the off-loop check and response delivery), per-visitor LLM naming budgets, and a 12 MiB upstream
response cap. ``ok-graph`` validates the response, and its bytes reach the browser unchanged.
"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Annotated, cast

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import HttpUrl
from pydantic_core import from_json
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
# Longest time to deliver a checked response body to the browser before freeing the slot.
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


_REQUIRED = {
    name for name, field in GraphExploreResponse.model_fields.items() if field.is_required()
}
# In valid JSON this matches keys only: no string value precedes a colon, and quotes inside a
# string are escaped.
_VERSION_KEY = re.compile(rb'"schema_version"\s*:')


def _check(payload: bytes) -> None:
    """Refuse what a browser could not read as version 1, with a ``ValueError``.

    ``ok-graph`` has validated the contents as ``GraphExploreResponse``, and building those models
    again took over 100 MiB for one large graph. A Pydantic model of the version alone does not do:
    it accepts NaN in the fields that it ignores, and ``true`` or ``1.0`` as the version.
    """
    parsed = from_json(payload, allow_inf_nan=False)
    if not isinstance(parsed, dict):
        raise ValueError("not an object")
    graph = cast(dict[str, object], parsed)
    version = graph.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("not version 1")
    # The parser keeps the last of several equal keys.
    if len(_VERSION_KEY.findall(payload)) != 1:
        raise ValueError("more than one version")
    if not graph.keys() >= _REQUIRED:
        raise ValueError("missing fields")


class GraphResponse(StreamingResponse):
    """A checked graph JSON response sent in bounded chunks while holding its GRAPH slot."""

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
        if not config.ok_public_graph:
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
        # Hold the GRAPH slot until the check finishes and the response body has been delivered,
        # cancelled, or timed out, bounding memory across slow browsers.
        sending = AsyncExitStack()
        await sending.enter_async_context(limiter.admit(client, GRAPH))
        try:
            async with connected(request):
                label_mode = "0"
                if config.ok_graph_llm_labels and query.include_labels:
                    try:
                        limiter.spend(client, GRAPH_NAMING)
                        label_mode = "1"
                    except RateLimited:
                        # Serve cached LLM labels on budget exhaustion; c-TF-IDF on miss.
                        label_mode = "cache"
                auth = await _graph_authorization(config, config.ok_graph_url)
                headers = {
                    "Authorization": auth,
                    "X-Request-ID": request.state.request_id,
                    GENERATE_LABELS_HEADER: label_mode,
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
                    require_json=True,
                )
                try:
                    await run_blocking(_check, payload)
                except ValueError:
                    raise Problem(503, "upstream_unavailable") from None
        except BaseException:
            await sending.aclose()
            raise
        return GraphResponse(payload, sending.aclose)

    return router
