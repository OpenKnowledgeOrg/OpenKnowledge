"""RS256 verification with issuer-specific, fixed key endpoints."""

import asyncio
from time import monotonic
from typing import Any

import httpx
import jwt

from services.http import Problem, fetch


class SigningKeys:
    """One bounded key cache per verifier. Limit refreshes on unknown key IDs."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._lock = asyncio.Lock()
        self._keys: dict[str, jwt.PyJWK] = {}
        self._loaded = float("-inf")
        self._retry = float("-inf")

    async def _key(self, kid: str) -> jwt.PyJWK:
        async with self._lock:
            age = monotonic() - self._loaded
            if age >= 300 or (kid not in self._keys and age >= 30):
                if monotonic() < self._retry:
                    raise Problem(503, "upstream_unavailable")
                self._retry = monotonic() + 5
                try:
                    body = await fetch(httpx.Request("GET", self._url), seconds=2)
                    keys = jwt.PyJWKSet.from_json(body.decode())
                    self._keys = {
                        k.key_id: k
                        for k in keys.keys
                        if k.key_id
                        and k.algorithm_name == "RS256"
                        and k.public_key_use in (None, "sig")
                    }
                    if not self._keys:
                        raise ValueError
                except (
                    Problem,
                    jwt.PyJWTError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    RecursionError,
                ):
                    raise Problem(503, "upstream_unavailable") from None
                self._loaded = monotonic()
            if kid not in self._keys:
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
                options={"require": ["sub", "iat", "exp"], "strict_aud": True},
            )
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):
            raise Problem(403, "access_denied") from None
        except TimeoutError:
            raise Problem(503, "upstream_unavailable") from None
