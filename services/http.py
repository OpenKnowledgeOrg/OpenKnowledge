"""Shared HTTP boundaries. Never relay an upstream URL, exception or unchecked body.

The only body that reaches a browser as received is a successful graph answer, which
``services.app.graph`` checks first.
"""

import asyncio
import re
import ssl
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager, suppress
from secrets import compare_digest
from typing import Annotated

import anyio
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BaseModel, HttpUrl, SecretStr, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import Lifespan

from services.observability import configure_logging, failure, observe
from services.problem import Problem, RateLimited

# Longest wait for a whole request body.
BODY_SECONDS = 3
# Default limit for an uncompressed upstream response body.
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
# Upstream bytes gathered in one buffer before the next one starts.
PIECE_BYTES = 64 * 1024


def _origin(url: HttpUrl) -> HttpUrl:
    if (
        url.username
        or url.password
        or url.path != "/"
        or url.query is not None
        or url.fragment is not None
        or not url.port
        or (url.scheme != "https" and url.host not in {"localhost", "127.0.0.1", "[::1]"})
    ):
        raise ValueError("expected an HTTPS origin or loopback HTTP")
    return url


Origin = Annotated[HttpUrl, AfterValidator(_origin)]


def _token(secret: SecretStr) -> SecretStr:
    value = secret.get_secret_value()
    if not value.isascii() or not value.isprintable() or " " in value:
        raise ValueError("expected an ASCII token without whitespace")
    return secret


Token = Annotated[SecretStr, AfterValidator(_token)]


def matches(expected: SecretStr | None, supplied: str) -> bool:
    value = expected.get_secret_value() if expected else ""
    return bool(value.strip()) and compare_digest(value.encode(), supplied.encode())


def api(name: str, lifespan: Lifespan[FastAPI] | None = None) -> FastAPI:
    configure_logging()
    # Never reflect callback codes or private queries into slash-correction redirects.
    app = FastAPI(title=name, openapi_url=None, redirect_slashes=False, lifespan=lifespan)
    app.middleware("http")(observe)

    @app.exception_handler(Problem)
    @app.exception_handler(RequestValidationError)
    @app.exception_handler(HTTPException)
    async def error(request: Request, exc: Exception) -> Response:
        if isinstance(exc, Problem):
            response = failure(request, exc.status, exc.code, connection=exc.connection)
            if exc.retry_after is not None:
                response.headers["Retry-After"] = str(exc.retry_after)
            return response
        if isinstance(exc, HTTPException):
            return failure(
                request, exc.status_code, "not_found" if exc.status_code == 404 else "http_error"
            )
        return failure(request, 400, "invalid_parameter")

    return app


# JSON defines no parameters. Many clients still name the only charset that it allows.
_JSON = re.compile(
    r'application/json(?:[ \t]*;[ \t]*charset=(?:utf-8|"utf-8"))?', re.ASCII | re.IGNORECASE
)


def _is_json(content_types: list[str]) -> bool:
    """Whether there is exactly one Content-Type header, and all of it says JSON in UTF-8."""
    return len(content_types) == 1 and _JSON.fullmatch(content_types[0]) is not None


async def read_json[T: BaseModel](request: Request, model: type[T], *, limit: int) -> T:
    """Read only after authentication. Count streamed bytes even without Content-Length."""
    if not _is_json(request.headers.getlist("content-type")):
        raise Problem(400, "invalid_parameter")
    body = await read_body(request, limit=limit)
    try:
        return model.model_validate_json(body)
    except ValidationError:
        raise Problem(400, "invalid_parameter") from None


async def read_body(request: Request, *, limit: int) -> bytearray:
    body = bytearray()
    try:
        async with asyncio.timeout(BODY_SECONDS):
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise Problem(413, "payload_too_large")
                body.extend(chunk)
        return body
    except ClientDisconnect:
        raise Problem(400, "client_disconnected") from None
    except TimeoutError:
        raise Problem(408, "request_timeout") from None


@asynccontextmanager
async def connected(request: Request) -> AsyncGenerator[None]:
    """Cancel the block once the caller has gone. Read the body before: this discards the rest."""
    # A timeout without a limit. Only the watcher ends it.
    gone = asyncio.timeout(None)

    async def watch() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass
        gone.reschedule(asyncio.get_running_loop().time())

    try:
        async with gone:
            watcher = asyncio.create_task(watch())
            try:
                yield
            finally:
                watcher.cancel()
                await asyncio.wait((watcher,))
    except TimeoutError:
        if not gone.expired():
            raise
        raise Problem(400, "client_disconnected") from None


async def run_blocking[**P, T](work: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run CPU-bound work off the event loop and wait for it even if cancelled.

    Worker threads cannot be killed mid-flight, so waiting under a shielded cancel scope ensures
    caller concurrency slots stay held until the thread actually exits.
    """
    running = asyncio.ensure_future(run_in_threadpool(work, *args, **kwargs))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        with anyio.CancelScope(shield=True):
            while not running.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait([running])
        if not running.cancelled():
            running.exception()
        raise


def _retry_after(header: str | None) -> int:
    value = (header or "").strip()
    if value.isascii() and value.isdigit():
        trimmed = value.lstrip("0")
        if not trimmed:
            return 1
        if len(trimmed) > 4:
            return 3600
        return min(int(trimmed), 3600)
    return 1


async def fetch(
    request: httpx.Request,
    *,
    seconds: float,
    internal: bool = False,
    auth: httpx.Auth | None = None,
    tls: ssl.SSLContext | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    require_json: bool = False,
) -> bytes:
    """One attempt with a wall-clock deadline and bounded, uncompressed input.

    ``require_json`` refuses a successful answer that does not say it is JSON. It does not parse it.
    """
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    try:
        async with (
            asyncio.timeout(seconds),
            httpx.AsyncClient(trust_env=False, timeout=seconds, verify=tls or True) as client,
        ):
            request.headers["Accept-Encoding"] = "identity"
            response = await client.send(request, stream=True, auth=auth)
            if internal and response.status_code == 429:
                raise RateLimited(_retry_after(response.headers.get("retry-after")))
            if internal and response.status_code in (400, 504):
                code = {400: "invalid_identifier", 504: "upstream_timeout"}
                raise Problem(response.status_code, code[response.status_code])
            if (
                response.status_code != 200
                or response.headers.get("content-encoding", "identity") != "identity"
                or (require_json and not _is_json(response.headers.get_list("content-type")))
            ):
                raise Problem(503, "upstream_unavailable")
            # One buffer for a large body is reallocated as it grows, which raises peak memory. One
            # object per chunk costs far more than its bytes if the chunks are tiny.
            pieces = [bytearray()]
            size = 0
            async for chunk in response.aiter_raw():
                size += len(chunk)
                if size > max_bytes:
                    raise Problem(503, "upstream_unavailable")
                if len(pieces[-1]) >= PIECE_BYTES:
                    pieces.append(bytearray())
                pieces[-1].extend(chunk)
            return b"".join(pieces)
    except (TimeoutError, httpx.TimeoutException):
        raise Problem(504, "upstream_timeout") from None
    except httpx.HTTPError:
        raise Problem(503, "upstream_unavailable") from None
