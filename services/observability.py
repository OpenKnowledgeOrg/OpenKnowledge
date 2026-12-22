"""Only log the resolved route template and a server-generated correlation ID."""

import logging
from time import monotonic
from uuid import uuid4

from fastapi import Request, Response
from pydantic import BaseModel
from starlette.middleware.base import RequestResponseEndpoint

from openknowledge_contracts.api import ProblemDetail

logger = logging.getLogger("openknowledge.http")


class Event(BaseModel):
    service: str
    route: str
    request_id: str
    status: int
    elapsed_ms: int
    error: str | None
    exception: str | None


def failure(request: Request, status: int, code: str) -> Response:
    request.state.error = code
    problem = ProblemDetail(
        status=status,
        code=code,
        title=code.replace("_", " ").capitalize(),
        request_id=request.state.request_id,
    )
    return Response(problem.model_dump_json(), status, media_type="application/problem+json")


def configure_logging() -> None:
    # The standard access log includes the query string, including OAuth callbacks.
    for name in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        logger.propagate = False


async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
    service = request.app.title
    request.state.request_id = uuid4().hex
    start = monotonic()
    exception = None
    try:
        response = await call_next(request)
    except Exception as exc:
        exception = type(exc).__name__
        # Exception text and validation inputs can contain cookies, IDs or upstream bodies.
        response = failure(request, 500, "internal_error")
    # Only the web build's content-hashed files may be cached.
    hashed = request.url.path.startswith("/assets/") and response.status_code == 200
    response.headers.update(
        {
            "X-Request-ID": request.state.request_id,
            "Cache-Control": "public, max-age=31536000, immutable" if hashed else "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        }
    )
    event = Event(
        service=service,
        route=getattr(request.scope.get("route"), "path", "static_or_unknown"),
        request_id=request.state.request_id,
        status=response.status_code,
        elapsed_ms=round((monotonic() - start) * 1000),
        exception=exception,
        error=getattr(request.state, "error", None),
    )
    logger.log(
        logging.ERROR if response.status_code >= 500 else logging.INFO, event.model_dump_json()
    )
    return response
