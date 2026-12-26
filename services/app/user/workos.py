"""Sign-in and sessions at WorkOS. Anything but a clear refusal is raised as an outage."""

from collections.abc import Awaitable, Callable
from time import time
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError
from workos import AsyncWorkOSClient, BadRequestError, NotFoundError

# The package does not export it, although it documents these errors.
from workos._errors import AuthenticationFlowError  # pyright: ignore[reportPrivateUsage]

from openknowledge_contracts.api import LoginRequest
from services.app.limits import RENEWAL, SIGN_OUT, Limiter
from services.app.settings import Settings
from services.app.user.identity import ATTEMPT_SECONDS, SESSION_SECONDS, Attempt, Grant
from services.http import Problem
from services.signing import SigningKeys

_API = "https://api.workos.com/"
_REQUEST_SECONDS = 3
# For clocks that differ, in seconds.
_LEEWAY = 10
# Somebody removed at WorkOS stays in until their token runs out, so a longer one is refused.
_TOKEN_SECONDS = 300


class TokenTooLong(Exception):
    """The dashboard allows longer tokens, which says nothing about the person."""


class _Claims(BaseModel, strict=True):
    """A session token of a person. WorkOS signs other kinds of tokens with the same key."""

    sub: str = Field(pattern=r"^user_[a-zA-Z0-9]+$")
    sid: str = Field(pattern=r"^session_[a-zA-Z0-9]+$")
    client_id: str
    iat: int
    exp: int
    # Somebody else acting as this user.
    act: None = None
    sub_profile: Literal["user"] | None = None
    sub_type: None = None


class _User(BaseModel, strict=True, from_attributes=True):
    id: str
    email_verified: bool


class _Answer(BaseModel, strict=True, from_attributes=True):
    """The SDK does not check the types of what it returns."""

    access_token: str
    refresh_token: str
    user: _User
    impersonator: object | None


def _signed_out() -> Problem:
    return Problem(401, "signed_out")


def _grant(answer: _Answer, claims: _Claims, *, keep_until: int | None) -> Grant:
    return Grant(
        subject=claims.sub,
        sid=claims.sid,
        expires=claims.exp,
        access_token=answer.access_token,
        refresh_token=answer.refresh_token,
        keep_until=keep_until,
    )


class WorkOS:
    def __init__(self, config: Settings, limiter: Limiter) -> None:
        assert config.workos_client_id and config.workos_api_key and config.workos_issuer
        self._limiter = limiter
        self.issuer = config.workos_issuer
        self._client_id = config.workos_client_id
        self._origin = str(config.ok_app_origin)
        self._http = httpx.AsyncClient(trust_env=False, follow_redirects=False)
        # Named in full, because the SDK would otherwise read more environment variables.
        self._users = AsyncWorkOSClient(
            api_key=config.workos_api_key.get_secret_value(),
            client_id=config.workos_client_id,
            base_url=_API,
            request_timeout=_REQUEST_SECONDS,
            max_retries=0,
            http_client=self._http,
        ).user_management
        self._keys = SigningKeys(f"{_API}sso/jwks/{self._client_id}", leeway=_LEEWAY, max_age=3600)

    async def close(self) -> None:
        await self._http.aclose()

    async def begin(self, query: LoginRequest) -> tuple[str, Attempt]:
        """Return the address of the sign-in page and what has to come back from there."""
        started = await self._users.get_authorization_url_with_pkce(
            redirect_uri=self._origin + "api/v1/auth/callback",
            provider="authkit",
            screen_hint=query.screen,
            invitation_token=query.invitation_token,
        )
        attempt = Attempt(
            state=started["state"],
            verifier=started["code_verifier"],
            expires=int(time()) + ATTEMPT_SECONDS,
            remember=query.remember,
            library=query.library,
        )
        return started["url"], attempt

    async def exchange(self, code: str, attempt: Attempt) -> Grant:
        answer = await self._authenticate(
            self._users.authenticate_with_code_pkce(code=code, code_verifier=attempt.verifier)
        )
        claims = await self._verify(answer.access_token)
        if claims.sub != answer.user.id or not answer.user.email_verified:
            raise _signed_out()
        keep_until = int(time()) + SESSION_SECONDS if attempt.remember else None
        return _grant(answer, claims, keep_until=keep_until)

    async def check(self, grant: Grant) -> None:
        await self._verify(grant.access_token)

    async def renew(self, grant: Grant, keep: Callable[[Grant], None]) -> Grant:
        self._limiter.spend(grant.sid, RENEWAL)
        answer = await self._authenticate(
            self._users.authenticate_with_refresh_token(refresh_token=grant.refresh_token)
        )
        # First of all, because WorkOS may not take the old one again. The next request renews.
        keep(
            grant.model_copy(
                update=dict(expires=0, access_token="", refresh_token=answer.refresh_token)
            )
        )
        try:
            claims = await self._verify(answer.access_token)
        except Problem:
            # WorkOS renewed the session, so a token that we cannot use says nothing about it.
            raise Problem(503, "upstream_unavailable") from None
        if (claims.sub, claims.sid) != (grant.subject, grant.sid):
            raise _signed_out()
        return _grant(answer, claims, keep_until=grant.keep_until)

    async def end(self, grant: Grant) -> bool:
        """Return False if WorkOS does not know the session, for example after deleting the user.

        One that has already ended is still known.
        """
        self._limiter.spend(grant.sid, SIGN_OUT)
        try:
            await self._users.revoke_session(session_id=grant.sid)
        except NotFoundError:
            return False
        return True

    def sign_out_url(self, grant: Grant) -> str:
        """Return the page that ends the session at WorkOS and comes back to the app."""
        return self._users.get_logout_url(session_id=grant.sid, return_to=self._origin)

    async def _authenticate(self, call: Awaitable[object]) -> _Answer:
        try:
            answer = _Answer.model_validate(await call)
        except AuthenticationFlowError:
            # WorkOS wants another step, which only a new sign-in can do.
            raise _signed_out() from None
        except BadRequestError as error:
            if "invalid_grant" not in (error.error, error.code):
                # Our settings are wrong, which says nothing about the person.
                raise
            raise _signed_out() from None
        if answer.impersonator is not None:
            raise _signed_out()
        return answer

    async def _verify(self, token: str) -> _Claims:
        try:
            verified = await self._keys.verify(token, issuer=self.issuer, audience=None)
            claims = _Claims.model_validate(verified)
        except ValidationError:
            raise _signed_out() from None
        except Problem as problem:
            if problem.status == 403:
                raise _signed_out() from None
            raise
        if claims.client_id != self._client_id:
            raise _signed_out()
        if claims.exp - claims.iat > _TOKEN_SECONDS + _LEEWAY:
            raise TokenTooLong
        return claims
