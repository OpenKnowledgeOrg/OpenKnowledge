"""Bounded server-side sessions for a single Alpha app process."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from secrets import compare_digest, token_urlsafe
from time import monotonic
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from openknowledge_contracts.api import (
    CallbackRequest,
    LoginRequest,
    LogoutRequest,
    LogoutResponse,
    SessionResponse,
)
from services.app.settings import Settings
from services.app.user.identity import Access, AccountLookup, Identity, Status
from services.app.user.workos import Grant, WorkOS
from services.http import Problem, read_json

_LIFETIME = 8 * 3600
_MAX_PENDING = 512
_MAX_SESSIONS = 1024
_STATE_COOKIE = "__Host-ok_login"
_DEV_USER = Identity(issuer="loopback", subject="development")


class _Pending(BaseModel):
    state: SecretStr
    verifier: SecretStr
    expires: float


class _Session(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    csrf: SecretStr = Field(default_factory=lambda: SecretStr(token_urlsafe()))
    grant: Grant | None
    expires: float
    lock: asyncio.Lock = Field(default_factory=asyncio.Lock, exclude=True)


@asynccontextmanager
async def _deadline() -> AsyncGenerator[None]:
    try:
        async with asyncio.timeout(7):
            yield
    except Problem:
        raise
    except Exception:
        raise Problem(503, "access_unavailable") from None


def _origin(request: Request, config: Settings) -> str:
    if config.ok_app_mode == "dev":
        server = request.scope.get("server")
        if (
            not server
            or server[0] not in ("127.0.0.1", "::1")
            or not request.client
            or request.client.host not in ("127.0.0.1", "::1")
            or request.url.scheme != "http"
            or any(
                k == "forwarded" or k == "x-real-ip" or k.startswith("x-forwarded-")
                for k in request.headers
            )
        ):
            raise Problem(403, "access_denied")
        address = "[::1]" if server[0] == "::1" else "127.0.0.1"
        origin = f"http://{address}:{server[1]}"
    elif config.ok_app_mode == "workos" and request.url.scheme == "https":
        origin = str(config.ok_app_origin).rstrip("/")
    else:
        raise Problem(403, "access_denied")
    if request.headers.getlist("host") != [origin.split("://")[1]] or request.headers.getlist(
        "origin"
    ) not in ([], [origin]):
        raise Problem(403, "access_denied")
    return origin


class Sessions:
    def __init__(self, config: Settings, lookup: AccountLookup | None = None) -> None:
        self.config = config
        self.provider = WorkOS(config) if config.ok_app_mode == "workos" else None
        self.cookie = "__Host-ok_session" if self.provider else "ok_dev_session"
        self.access = Access(lookup or self._status)
        self.pending: dict[str, _Pending] = {}
        self.sessions: dict[str, _Session] = {}

    async def _status(self, identity: Identity) -> Status | None:
        if self.config.ok_app_mode == "dev" and identity == _DEV_USER:
            return "active"
        if (
            self.provider
            and identity.issuer == self.provider.issuer
            and identity.subject in self.config.ok_allowed_users
        ):
            return "active"
        return None

    def _prune(self) -> None:
        now = monotonic()
        for records in (self.pending, self.sessions):
            for key in [k for k, v in records.items() if v.expires <= now]:
                del records[key]

    async def _current(self, request: Request) -> _Session | None:
        _origin(request, self.config)
        key = request.cookies.get(self.cookie, "")
        session = self.sessions.get(key)
        if session is None:
            return None
        try:
            async with _deadline(), session.lock:
                if session.expires <= monotonic():
                    raise Problem(403, "access_denied")
                if self.provider:
                    if not session.grant:
                        raise Problem(403, "access_denied")
                    # Refresh may rotate the token. Keep it even if the next lookup times out.
                    session.grant = await self.provider.refresh_if_needed(session.grant)
                    await self.provider.require_active(session.grant)
                    identity = session.grant.identity
                else:
                    identity = _DEV_USER
                await self.access.require_active(identity)
                if self.sessions.get(key) is session:
                    return session
        except Problem as error:
            if error.status != 403:
                raise
            self.sessions.pop(key, None)
        return None

    async def require_access(self, request: Request) -> None:
        if not await self._current(request):
            raise Problem(403, "access_denied")

    async def _start(self, request: Request, grant: Grant | None) -> RedirectResponse:
        async with _deadline():
            if self.provider and grant:
                grant = await self.provider.refresh_if_needed(grant)
                await self.provider.require_active(grant)
            await self.access.require_active(grant.identity if grant else _DEV_USER)
        self._prune()
        if len(self.sessions) >= _MAX_SESSIONS:
            raise Problem(429, "rate_limited")
        self.sessions.pop(request.cookies.get(self.cookie, ""), None)
        key = token_urlsafe()
        self.sessions[key] = _Session(grant=grant, expires=monotonic() + _LIFETIME)
        response = RedirectResponse("/", 303)
        response.set_cookie(
            self.cookie,
            key,
            max_age=_LIFETIME,
            secure=bool(self.provider),
            httponly=True,
            samesite="lax",
        )
        if self.provider:
            response.delete_cookie(_STATE_COOKIE, secure=True, httponly=True)
        return response

    def routes(self) -> APIRouter:
        router = APIRouter()

        @router.get("/session")
        async def session(request: Request) -> SessionResponse:
            mode = self.config.ok_app_mode
            current = await self._current(request) if mode != "disabled" else None
            return SessionResponse(
                mode=mode,
                authenticated=current is not None,
                csrf_token=current.csrf.get_secret_value() if current else None,
            )

        @router.get("/auth/login")
        async def login(
            request: Request, query: Annotated[LoginRequest, Query()]
        ) -> RedirectResponse:
            _origin(request, self.config)
            if not self.provider:
                if request.headers.get("sec-fetch-site") != "same-origin":
                    raise Problem(403, "access_denied")
                return await self._start(request, None)
            self._prune()
            self.pending.pop(request.cookies.get(_STATE_COOKIE, ""), None)
            if len(self.pending) >= _MAX_PENDING:
                # Retire only the oldest unfinished sign-in, never an active session.
                del self.pending[next(iter(self.pending))]
            key, state, verifier = token_urlsafe(), token_urlsafe(), token_urlsafe(48)
            self.pending[key] = _Pending(
                state=SecretStr(state), verifier=SecretStr(verifier), expires=monotonic() + 600
            )
            response = RedirectResponse(self.provider.login(state, verifier, query.screen), 303)
            response.set_cookie(
                _STATE_COOKIE, key, max_age=600, httponly=True, secure=True, samesite="lax"
            )
            return response

        @router.get("/auth/callback")
        async def callback(
            request: Request, query: Annotated[CallbackRequest, Query()]
        ) -> RedirectResponse:
            _origin(request, self.config)
            pending = self.pending.pop(request.cookies.get(_STATE_COOKIE, ""), None)
            if (
                not self.provider
                or not pending
                or pending.expires <= monotonic()
                or not compare_digest(query.state, pending.state.get_secret_value())
            ):
                raise Problem(403, "access_denied")
            async with _deadline():
                grant = await self.provider.exchange(
                    "authorization_code",
                    code=query.code,
                    code_verifier=pending.verifier.get_secret_value(),
                )
                return await self._start(request, grant)

        @router.post("/auth/logout")
        async def logout(request: Request, response: Response) -> LogoutResponse:
            origin = _origin(request, self.config)
            key = request.cookies.get(self.cookie, "")
            record = self.sessions.get(key)
            if (
                not record
                or request.headers.get("origin") != origin
                or not compare_digest(
                    request.headers.get("x-csrf-token", "").encode(),
                    record.csrf.get_secret_value().encode(),
                )
            ):
                raise Problem(403, "access_denied")
            await read_json(request, LogoutRequest, limit=64)
            # Another request may have ended the session while we read the body.
            if self.sessions.get(key) is not record:
                raise Problem(403, "access_denied")
            del self.sessions[key]
            response.delete_cookie(self.cookie, secure=bool(self.provider), httponly=True)
            redirect = "/"
            if self.provider and record.grant:
                redirect = self.provider.logout_url(record.grant)
                try:
                    async with _deadline():
                        await self.provider.revoke(record.grant)
                except Problem:
                    # The browser can still end the hosted session after local sign-out.
                    request.state.error = "provider_revoke_unavailable"
            return LogoutResponse(redirect_url=redirect)

        return router
