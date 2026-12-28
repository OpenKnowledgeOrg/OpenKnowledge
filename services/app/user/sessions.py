"""Sign-in, sign-out and the one check that every account route shares."""

import asyncio
from collections.abc import AsyncGenerator, Generator, Hashable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from secrets import compare_digest, token_urlsafe
from time import time
from typing import Annotated
from uuid import UUID

from cryptography.fernet import Fernet
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine

from openknowledge_contracts.api import (
    AccountState,
    LoginRequest,
    LogoutResponse,
    SessionResponse,
)
from services.app.ingress import identify, require_origin
from services.app.limits import ACCOUNT, CHECKS, LOGIN, RENEWALS, SIGN_INS, Limiter, Places
from services.app.settings import Settings
from services.app.user.accounts import Accounts
from services.app.user.cookies import LOGIN_COOKIE, Cookies
from services.app.user.database import CloudSQL, Connect, pool
from services.app.user.identity import Account, Grant
from services.app.user.workos import WorkOS
from services.app.zotero.client import sign_out
from services.http import Problem, RateLimited
from services.observability import record_error

# For everything one request needs from WorkOS and Postgres.
_CHECK_SECONDS = 6
# For each of the two, so that a sign-out still reaches WorkOS without Postgres.
_SIGN_OUT_SECONDS = 3
# The only places a sign-in can end, apart from the sign-out page of WorkOS. "retry": start again,
# "unavailable": try again later.
_HOME = "/"
_LIBRARY = "/library/"
_RETRY = "/?sign_in=retry"
_UNAVAILABLE = "/?sign_in=unavailable"

_DEV_ACCOUNT = Account(id=UUID(int=0), introduced=True)


@contextmanager
def _failure_logged(request: Request) -> Generator[None]:
    """Go on after a failure. Only the log tells, and it names the first one."""
    try:
        yield
    except Exception as error:
        if not hasattr(request.state, "trouble"):
            record_error(request, error)


@dataclass(frozen=True)
class _Hosted:
    workos: WorkOS
    accounts: Accounts
    sql: CloudSQL


class Sessions:
    def __init__(self, config: Settings, limiter: Limiter, connect: Connect | None = None) -> None:
        self._config = config
        self._limiter = limiter
        self._hosted: _Hosted | None = None
        # Shared with the library and feedback. None in dev, which has no database.
        self.engine: AsyncEngine | None = None
        if config.ok_app_mode == "workos":
            workos = WorkOS(config, limiter)
            sql = CloudSQL(config)
            self.engine = pool(connect or sql.connect)
            accounts = Accounts(self.engine, workos.issuer)
            self._hosted = _Hosted(workos, accounts, sql)
        key = config.ok_cookie_key or SecretStr(Fernet.generate_key().decode())
        self.cookies = Cookies(key, secure=config.ok_app_mode != "dev")

    async def close(self) -> None:
        if self._hosted:
            await self._hosted.workos.close()
            await self._hosted.accounts.close()
            await self._hosted.sql.close()

    def _origin(self, request: Request) -> str:
        # Public search accepts the app origin while login stays disabled.
        if self._config.ok_app_mode == "disabled":
            raise Problem(403, "access_denied")
        return require_origin(request, self._config)

    # A dependency, so that it runs before the parameters are validated.
    async def _admit_login(self, request: Request) -> None:
        self._origin(request)
        self._limiter.spend(identify(request, self._config), LOGIN)

    def _grant(self, request: Request) -> Grant:
        self._origin(request)
        grant = self.cookies.grant(request)
        if grant is None:
            raise Problem(401, "signed_out")
        return grant

    def _grant_to_change(self, request: Request) -> Grant:
        """Refuse a change that another site asked for."""
        grant = self._grant(request)
        supplied = request.headers.get("x-csrf-token", "")
        if not request.headers.get("origin") or not compare_digest(
            supplied.encode(), self.cookies.csrf(grant).encode()
        ):
            raise Problem(403, "access_denied")
        return grant

    @asynccontextmanager
    async def _checking(
        self, request: Request, places: Places, client: Hashable
    ) -> AsyncGenerator[None]:
        """Turn every kind of trouble, and too many requests, into one 503. The log tells which."""
        try:
            async with asyncio.timeout(_CHECK_SECONDS), self._limiter.hold(client, places):
                yield
        except Exception as error:
            if isinstance(error, Problem):
                if error.status not in (429, 503):
                    raise
                request.state.trouble = error.code
            else:
                record_error(request, error)
            raise Problem(503, "accounts_unavailable") from None

    @asynccontextmanager
    async def _account(self, request: Request, grant: Grant) -> AsyncGenerator[Account]:
        """Only a clear refusal drops the cookie. A renewed one is sent with every answer."""
        if not self._hosted:
            yield _DEV_ACCOUNT
            return
        workos = self._hosted.workos
        # Decided once. The check allows for the seconds that a token may then wait for its place.
        valid = grant.expires > time()
        try:
            async with self._checking(request, CHECKS if valid else RENEWALS, grant.subject):
                self._limiter.spend(grant.sid, ACCOUNT)
                if valid:
                    await workos.check(grant)
                else:
                    keep = partial(self.cookies.keep, request)
                    keep(await workos.renew(grant, keep))
                account = await self._hosted.accounts.find(grant)
                if account is None:
                    raise Problem(401, "signed_out")
                yield account
        except Problem as problem:
            if problem.status == 401:
                self.cookies.drop(request)
            raise

    def grant(self, request: Request, *, change: bool) -> Grant:
        """The session of a request, read without a call. A change must come from our own page."""
        return self._grant_to_change(request) if change else self._grant(request)

    def latest(self, request: Request, grant: Grant) -> Grant:
        """The session after a renewal earlier in this request. A refresh token works once."""
        return self.cookies.kept(request) or grant

    @asynccontextmanager
    async def account(self, request: Request, grant: Grant) -> AsyncGenerator[Account]:
        """The checked account. The block shares the check's place and time.

        A Problem from the block passes, but a 429 or 503 becomes accounts_unavailable.
        """
        async with self._account(request, grant) as account:
            yield account

    async def require_account(self, request: Request) -> None:
        async with self._account(request, self._grant(request)):
            pass

    async def _finish(self, request: Request, hosted: _Hosted, response: Response) -> str:
        """Complete a sign-in and return where to go. The request can only choose the library."""
        client = identify(request, self._config)
        try:
            self._limiter.spend(client, LOGIN)
        except RateLimited:
            return _UNAVAILABLE
        attempt = self.cookies.attempt(request)
        state = request.query_params.get("state", "")
        if (
            attempt is None
            or attempt.expires <= time()
            or not compare_digest(state.encode(), attempt.state.encode())
        ):
            # Often the Back button after a sign-in that worked.
            return _HOME if self.cookies.grant(request) else _RETRY
        self.cookies.clear(response, LOGIN_COOKIE)
        code = request.query_params.get("code", "")
        if "error" in request.query_params or not 0 < len(code) <= 2048:
            return _RETRY
        try:
            async with self._checking(request, SIGN_INS, client):
                grant = await hosted.workos.exchange(code, attempt)
                account = await hosted.accounts.sign_in(grant)
                if account is None:
                    # WorkOS missed the sign-out and goes on with that session. Its own page ends
                    # it, and the next sign-in then gets a new one.
                    request.state.outcome = "signed_out"
                    return hosted.workos.sign_out_url(grant)
                # Always a new cookie, so nobody continues in a session that was there before.
                self.cookies.keep(request, grant)
        except Problem as problem:
            if problem.status != 401:
                return _UNAVAILABLE
            request.state.outcome = "denied"
            return _RETRY
        request.state.outcome = "signed_in"
        request.state.account = account.id
        return _LIBRARY if attempt.library else _HOME

    async def _end(self, request: Request, hosted: _Hosted, grant: Grant) -> str:
        """End the session here and at WorkOS, or at least at one of them. Return where to go."""
        # First, because only this stops a copied cookie at once, even while it is being renewed. It
        # has no limit, because a refusal would leave that cookie alive.
        with _failure_logged(request):
            async with asyncio.timeout(_SIGN_OUT_SECONDS):
                await hosted.accounts.end_session(grant)
            request.state.outcome = "signed_out"
        with _failure_logged(request):
            async with (
                asyncio.timeout(_SIGN_OUT_SECONDS),
                self._limiter.hold(grant.subject, RENEWALS),
            ):
                if not await hosted.workos.end(grant):
                    # The sign-out page would stay blank for a session that WorkOS does not know.
                    return _HOME
        # That page ends the session at WorkOS as well, even if the call above failed.
        return hosted.workos.sign_out_url(grant)

    def routes(self) -> APIRouter:
        router = APIRouter()

        @router.get("/session")
        async def session(request: Request) -> SessionResponse:
            mode = self._config.ok_app_mode
            state: AccountState = "anonymous"
            csrf = None
            introduction = False
            try:
                if mode != "disabled":
                    grant = self._grant(request)
                    csrf = self.cookies.csrf(grant)
                    async with self._account(request, grant) as account:
                        state = "active"
                        introduction = not account.introduced
            except Problem as problem:
                if problem.status == 503:
                    state = "unavailable"
                elif problem.status != 401:
                    raise
            authenticated = state != "anonymous"
            return SessionResponse(
                mode=mode,
                zotero=self._config.zotero,
                public_search=self._config.ok_public_search,
                feedback=self._config.ok_feedback,
                authenticated=authenticated,
                account=state,
                introduction=introduction,
                csrf_token=csrf if authenticated else None,
            )

        @router.post("/introduction", status_code=204)
        async def introduction(request: Request) -> None:
            grant = self._grant_to_change(request)
            async with self._account(request, grant) as account:
                if self._hosted:
                    await self._hosted.accounts.close_introduction(account)

        @router.get("/auth/login", dependencies=[Depends(self._admit_login)])
        async def login(
            request: Request, query: Annotated[LoginRequest, Query()]
        ) -> RedirectResponse:
            if not self._hosted:
                if request.headers.get("sec-fetch-site") != "same-origin":
                    raise Problem(403, "access_denied")
                grant = Grant(
                    subject="development",
                    sid=token_urlsafe(),
                    expires=0,
                    access_token="",
                    refresh_token="",
                )
                self.cookies.keep(request, grant)
                return RedirectResponse(_LIBRARY if query.library else _HOME, 303)
            # Other sites may link here, but only our own page can ask to stay signed in.
            if request.headers.get("sec-fetch-site") != "same-origin":
                query = query.model_copy(update={"remember": False})
            url, attempt = await self._hosted.workos.begin(query)
            response = RedirectResponse(url, 303)
            self.cookies.begin(response, attempt)
            return response

        # Takes no declared parameters: a validation error would show JSON instead of the app.
        @router.get("/auth/callback")
        async def callback(request: Request) -> RedirectResponse:
            self._origin(request)
            if not self._hosted:
                raise Problem(403, "access_denied")
            response = RedirectResponse(_HOME, 303)
            response.headers["location"] = await self._finish(request, self._hosted, response)
            return response

        # Never reads the body, which says nothing, so that a slow sender cannot hold a request.
        @router.post("/auth/logout")
        async def logout(request: Request, response: Response) -> LogoutResponse:
            grant = self._grant_to_change(request)
            url = await self._end(request, self._hosted, grant) if self._hosted else _HOME
            self.cookies.drop(request)
            if self._config.zotero:
                with _failure_logged(request):
                    await sign_out(request, response, grant.sid, self._config)
            return LogoutResponse(redirect_url=url)

        return router
