"""Only log the resolved route template and a server-generated correlation ID."""

import logging
from time import monotonic
from uuid import UUID, uuid4

from fastapi import Request, Response
from fastapi.responses import JSONResponse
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
    sqlstate: str | None
    constraint: str | None
    # How a sign-in or sign-out ended, or which part of a library is full, and our own ID of the
    # account. Never an address or WorkOS ID.
    outcome: str | None
    account: UUID | None


def record_error(request: Request, error: Exception) -> None:
    # SQLAlchemy 2.1 exposes the original asyncpg error. A connection can also fail directly.
    driver = getattr(error, "driver_exception", error)
    request.state.trouble = type(driver).__name__
    request.state.sqlstate = getattr(driver, "sqlstate", None)
    request.state.constraint = getattr(driver, "constraint_name", None)


def failure(
    request: Request,
    status: int,
    code: str,
    *,
    connection: UUID | None = None,
    **extensions: str,
) -> Response:
    request.state.error = code
    problem = ProblemDetail(
        status=status,
        code=code,
        title=code.replace("_", " ").capitalize(),
        request_id=request.state.request_id,
        connection=connection,
    )
    return JSONResponse(
        problem.model_dump(mode="json", exclude_none=True) | extensions,
        status,
        media_type="application/problem+json",
    )


def configure_logging() -> None:
    # The standard access log includes the query string, including OAuth callbacks.
    for name in ("uvicorn.access", "httpx", "httpcore", "oauthlib"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        logger.propagate = False


async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
    service = request.app.title
    request.state.request_id = uuid4().hex
    start = monotonic()
    try:
        response = await call_next(request)
    except Exception as exc:
        record_error(request, exc)
        # Exception text and validation inputs can contain cookies, IDs or upstream bodies.
        response = failure(request, 500, "internal_error")
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.update(
        {
            "X-Request-ID": request.state.request_id,
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        }
    )
    # A route can answer although something it depends on failed, and then names it here.
    trouble: str | None = getattr(request.state, "trouble", None)
    # Included routes keep their original, sometimes empty path on scope["route"].
    route = request.scope.get("fastapi", {}).get("effective_route_context") or request.scope.get(
        "route"
    )
    event = Event(
        service=service,
        route=getattr(route, "path", "static_or_unknown"),
        request_id=request.state.request_id,
        status=response.status_code,
        elapsed_ms=round((monotonic() - start) * 1000),
        exception=trouble,
        sqlstate=getattr(request.state, "sqlstate", None),
        constraint=getattr(request.state, "constraint", None),
        error=getattr(request.state, "error", None),
        outcome=getattr(request.state, "outcome", None),
        account=None if response.status_code >= 500 else getattr(request.state, "account", None),
    )
    failed = response.status_code >= 500 or trouble
    # Something an operator should notice, although the request itself was handled.
    level = logging.WARNING if getattr(request.state, "warning", False) else logging.INFO
    logger.log(logging.ERROR if failed else level, event.model_dump_json())
    return response
