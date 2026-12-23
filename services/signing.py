"""RS256 verification with issuer-specific, fixed key endpoints."""

import asyncio
from time import monotonic
from typing import Any

import httpx
import jwt

from services.http import Problem, fetch

# Load the keys again after this time, and after a shorter one for a key we do not know.
_REFRESH_SECONDS = 300
_UNKNOWN_SECONDS = 30


class SigningKeys:
    """One bounded key cache per verifier. Limit refreshes on unknown key IDs.

    `leeway` allows for clock differences, in seconds. With a `max_age` above the refresh time,
    the last keys stay in use while new ones cannot be loaded, and an unknown key is only refused
    once the keys were loaded again.
    """

    def __init__(self, url: str, *, leeway: int = 0, max_age: int = _REFRESH_SECONDS) -> None:
        self._url = url
        self._leeway = leeway
        self._max_age = max_age
        self._lock = asyncio.Lock()
        self._keys: dict[str, jwt.PyJWK] = {}
        self._loaded = float("-inf")
        self._retry = float("-inf")

    async def _load(self) -> None:
        if monotonic() < self._retry:
            raise Problem(503, "upstream_unavailable")
        self._retry = monotonic() + 5
        try:
            body = await fetch(httpx.Request("GET", self._url), seconds=2)
            keys = {
                k.key_id: k
                for k in jwt.PyJWKSet.from_json(body.decode()).keys
                if k.key_id and k.algorithm_name == "RS256" and k.public_key_use in (None, "sig")
            }
            if not keys:
                raise ValueError
        except (Problem, jwt.PyJWTError, ValueError, TypeError, AttributeError, RecursionError):
            raise Problem(503, "upstream_unavailable") from None
        self._keys = keys
        self._loaded = monotonic()

    async def _key(self, kid: str) -> jwt.PyJWK:
        # Nobody waits for keys that another request is loading while the known one is still good.
        if self._lock.locked() and kid in self._keys and monotonic() - self._loaded < self._max_age:
            return self._keys[kid]
        async with self._lock:
            age = monotonic() - self._loaded
            due = age >= (_REFRESH_SECONDS if kid in self._keys else _UNKNOWN_SECONDS)
            if due:
                try:
                    await self._load()
                except Problem:
                    if kid not in self._keys or age >= self._max_age:
                        raise
            if kid not in self._keys:
                if not due and self._max_age > _REFRESH_SECONDS:
                    raise Problem(503, "upstream_unavailable")
                raise Problem(403, "access_denied")
            return self._keys[kid]

    async def verify(
        self, token: str, *, issuer: str, audience: str | None, expected_type: str | None = None
    ) -> dict[str, Any]:
        try:
            if len(token) > 8192:
                raise Problem(403, "access_denied")
            header = jwt.get_unverified_header(token)
            if expected_type is not None and header.get("typ") != expected_type:
                raise Problem(403, "access_denied")
            kid = header.get("kid")
            if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
                raise Problem(403, "access_denied")
            async with asyncio.timeout(3):
                key = await self._key(kid)
            return jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                issuer=issuer,
                audience=audience,
                leeway=self._leeway,
                options={"require": ["sub", "iat", "exp"], "strict_aud": True},
            )
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):
            raise Problem(403, "access_denied") from None
        except TimeoutError:
            raise Problem(503, "upstream_unavailable") from None
