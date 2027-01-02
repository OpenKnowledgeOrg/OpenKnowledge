"""Same-origin graph exploration proxy.

Enforces browser origin, account/public policy, per-client rate/concurrency limits (held through
the off-loop check and response delivery), per-visitor LLM naming budgets, and a 12 MiB upstream
response cap. ``ok-graph`` validates the response, and its bytes reach the browser unchanged.
"""

import asyncio
import json
import re
from codecs import getincrementaldecoder
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from math import isfinite
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import HttpUrl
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
# The parser keeps the values of an array until it ends, each at many times its size in the body.
# Bridges, the densest part that can fill a graph, take 17 bytes per value: 725,000 in 12 MiB.
MAX_VALUES = 1_000_000
# What the parser leaves of an object, and of the number 1.
_OBJECT = object()
_ONE = object()


def _number(text: str) -> None:
    if not isfinite(float(text)):
        raise ValueError("a browser would read this number as infinite")


def _integer(text: str) -> object:
    _number(text)
    return _ONE if text == "1" else None


def _constant(text: str) -> None:
    raise ValueError(f"{text} is not JSON")


def _too_many_values(payload: bytes) -> bool:
    """Count what starts a value, outside strings, without an object for each string."""
    count = in_string = 0
    rest = b""
    for at in range(0, len(payload), SEND_PIECE):
        piece = rest + payload[at : at + SEND_PIECE]
        # An escape can continue in the next piece.
        backslashes = len(piece) - len(piece.rstrip(b"\\"))
        rest = b"\\" * (backslashes % 2)
        piece = piece[: len(piece) - len(rest)]
        # Without escaped quotes, every quote starts or ends a string.
        parts = piece.replace(b"\\\\", b"").replace(b'\\"', b"").split(b'"')
        outside = b"".join(parts[in_string::2])
        in_string = (in_string + len(parts) - 1) % 2
        # Every value follows one of these or a colon. Those after a colon end with their object.
        count += outside.count(b",") + outside.count(b"[")
        if count > MAX_VALUES:
            return True
    return False


def _check(payload: bytes) -> bool:
    """Whether a browser could read this as version 1.

    ``ok-graph`` has validated the contents as ``GraphExploreResponse``, and building those models
    again took over 100 MiB for one large graph. So this reads the syntax of the whole body but
    drops each object as soon as it ends, and looks only at the top-level keys.

    No exception may leave this function for a bad body. Its traceback would keep the parsed keys
    and the body alive, over 100 MiB, until the garbage collector happens to run.
    """
    top: list[tuple[str, object]] = []

    def drop(pairs: list[tuple[str, object]]) -> object:
        nonlocal top
        top = pairs  # The top-level object ends last.
        return _OBJECT

    try:
        utf8 = getincrementaldecoder("utf-8")()
        for at in range(0, len(payload), SEND_PIECE):
            utf8.decode(payload[at : at + SEND_PIECE])
        utf8.decode(b"", final=True)
        if _too_many_values(payload):
            return False
        # As Latin-1, every character takes one byte. In UTF-8, one emoji in a title would make
        # that four for the whole text. Nothing here reads the strings that come out garbled.
        root = json.loads(
            payload.decode("latin-1"),
            object_pairs_hook=drop,
            parse_constant=_constant,
            parse_float=_number,
            parse_int=_integer,
        )
    except (ValueError, RecursionError):
        return False
    return (
        root is _OBJECT
        and [value for key, value in top if key == "schema_version"] == [_ONE]
        and {key for key, _ in top} >= _REQUIRED
    )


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
    # One check at a time, so that the memory of two never adds up. They would share a CPU anyway.
    checking = asyncio.Lock()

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
                async with checking:
                    readable = await run_blocking(_check, payload)
                if not readable:
                    raise Problem(503, "upstream_unavailable")
        except BaseException:
            await sending.aclose()
            raise
        return GraphResponse(payload, sending.aclose)

    return router
