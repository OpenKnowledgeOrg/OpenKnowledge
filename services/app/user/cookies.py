"""Sealed cookies. The browser keeps them but can neither read nor change them."""

import hmac
from hashlib import sha256
from time import time

from cryptography.fernet import InvalidToken
from fastapi import Request, Response
from pydantic import BaseModel, SecretStr
from starlette.middleware.base import RequestResponseEndpoint
from workos.session import seal_data, unseal_data

from services.app.user.identity import ATTEMPT_SECONDS, Attempt, Grant

LOGIN_COOKIE = "__Host-ok_login"
# Browsers silently drop a cookie above 4,096 bytes with its attributes.
_MAX_BYTES = 3936


class CookieTooLarge(Exception):
    pass


def read_cookie(request: Request, name: str) -> str:
    """Return the one cookie of exactly this name.

    Starlette strips more characters around a name than browsers do, so it takes other names for
    ours, which another subdomain can set.
    """
    pairs = ";".join(request.headers.getlist("cookie")).split(";")
    [value] = [
        value
        for key, _, value in (pair.strip(" \t").partition("=") for pair in pairs)
        if key == name
    ]
    # Written with quotes because of the "=" at its end.
    return value.strip('"')


class Cookies:
    def __init__(self, key: SecretStr, *, secure: bool) -> None:
        self._key = key.get_secret_value()
        self._secure = secure
        # The prefix makes browsers refuse a cookie planted by another subdomain or over HTTP.
        self.session = "__Host-ok_session" if secure else "ok_dev_session"

    def opened[T: BaseModel](self, request: Request, name: str, model: type[T]) -> T | None:
        try:
            return model.model_validate(unseal_data(read_cookie(request, name), self._key))
        except (InvalidToken, ValueError):
            return None

    def grant(self, request: Request) -> Grant | None:
        return self.opened(request, self.session, Grant)

    def attempt(self, request: Request) -> Attempt | None:
        return self.opened(request, LOGIN_COOKIE, Attempt)

    def seal(self, response: Response, name: str, data: BaseModel, seconds: int) -> None:
        value = seal_data(data.model_dump(mode="json"), self._key)
        if len(name) + len(value) > _MAX_BYTES:
            raise CookieTooLarge
        self._set(response, name, value, seconds)

    def begin(self, response: Response, attempt: Attempt) -> None:
        self.seal(response, LOGIN_COOKIE, attempt, ATTEMPT_SECONDS)

    def keep(self, request: Request, grant: Grant) -> None:
        """Send this session with the answer, whatever the answer will be."""
        value = seal_data(grant.model_dump(), self._key)
        if len(self.session) + len(value) > _MAX_BYTES:
            raise CookieTooLarge
        # A renewal does not extend it.
        seconds = None if grant.keep_until is None else max(0, grant.keep_until - int(time()))
        request.state.session_cookie = value, seconds

    def kept(self, request: Request) -> Grant | None:
        """The session that this answer sends, if this request renewed it."""
        kept: tuple[str, int | None] | None = getattr(request.state, "session_cookie", None)
        if kept is None:
            return None
        try:
            return Grant.model_validate(unseal_data(kept[0], self._key))
        except (InvalidToken, ValueError):
            return None

    def drop(self, request: Request) -> None:
        request.state.session_cookie = None

    def csrf(self, grant: Grant) -> str:
        """Stays the same for the whole session, also across renewals and restarts."""
        return hmac.new(self._key.encode(), b"ok-csrf:" + grant.sid.encode(), sha256).hexdigest()

    async def middleware(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        if hasattr(request.state, "session_cookie"):
            kept: tuple[str, int | None] | None = request.state.session_cookie
            if kept is None:
                self.clear(response, self.session)
            else:
                self._set(response, self.session, *kept)
        return response

    def _set(self, response: Response, name: str, value: str, seconds: int | None) -> None:
        """Without seconds, the cookie ends with the browser."""
        response.set_cookie(
            name, value, max_age=seconds, secure=self._secure, httponly=True, samesite="lax"
        )

    def clear(self, response: Response, name: str) -> None:
        response.delete_cookie(name, secure=self._secure, httponly=True, samesite="lax")
