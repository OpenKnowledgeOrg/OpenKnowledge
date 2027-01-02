"""Bearer authentication at the MCP boundary, independent of FastAPI dependencies."""

import asyncio
from secrets import compare_digest
from time import monotonic, time
from typing import Literal

import httpx
import jwt
from fastmcp.server.auth import AccessToken, TokenVerificationError, TokenVerifier
from mcp.server.auth.routes import cors_middleware
from pydantic import BaseModel, Field
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from ok_mcp.settings import Settings


class _Claims(BaseModel, strict=True):
    sub: str = Field(pattern=r"^user_[a-zA-Z0-9]+$", max_length=256)
    sid: str = Field(pattern=r"\S")
    client_id: str = Field(pattern=r"\S")
    sub_profile: Literal["user"] = "user"
    iat: int
    exp: int
    scope: str = ""


class _Unavailable:
    """Catch key outages inside the MCP app before Starlette starts a 500 response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.app(scope, receive, send)
        except TokenVerificationError:
            await JSONResponse({"code": "auth_unavailable"}, 503)(scope, receive, send)


class Bearer(TokenVerifier):
    def __init__(self, config: Settings) -> None:
        super().__init__(
            base_url=str(config.fastapi_public_url) if config.fastapi_public_url else None
        )
        self.config = config
        self._keys: dict[str, jwt.PyJWK] = {}
        self._lock = asyncio.Lock()
        self._loaded = self._retry = float("-inf")

    def get_middleware(self) -> list[Middleware]:
        # FastMCP types this hook as a bare list.
        return [Middleware(_Unavailable), *super().get_middleware()]  # pyright: ignore[reportUnknownMemberType]

    def get_routes(self, mcp_path: str | None = None) -> list[Route]:
        if self.config.ok_mcp_mode != "workos":
            return []
        self.set_mcp_path(mcp_path)

        async def metadata(_: Request) -> JSONResponse:
            # Keep the issuer byte-for-byte identical to AuthKit discovery (no added slash).
            return JSONResponse(
                {
                    "resource": str(self._get_resource_url(mcp_path)),
                    "authorization_servers": [self.config.workos_issuer],
                    "bearer_methods_supported": ["header"],
                    "scopes_supported": ["openid"],
                }
            )

        methods = ["GET", "OPTIONS"]
        return [
            Route(
                f"/.well-known/oauth-protected-resource{mcp_path}",
                cors_middleware(metadata, methods),
                methods=methods,
            )
        ]

    async def _refresh(self) -> None:
        if monotonic() < self._retry:
            raise TokenVerificationError
        self._retry = monotonic() + 5
        try:
            async with (
                asyncio.timeout(5),
                httpx.AsyncClient(trust_env=False) as client,
                client.stream(
                    "GET",
                    f"{self.config.workos_issuer}/oauth2/jwks",
                    headers={"Accept-Encoding": "identity"},
                ) as response,
            ):
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_raw():
                    if len(body) + len(chunk) > 512 * 1024:
                        raise TokenVerificationError
                    body.extend(chunk)
            keys = {
                k.key_id: k
                for k in jwt.PyJWKSet.from_json(body.decode()).keys
                if k.key_id and k.algorithm_name == "RS256" and k.public_key_use in (None, "sig")
            }
            if not keys:
                raise TokenVerificationError
        except (
            TimeoutError,
            httpx.HTTPError,
            jwt.PyJWTError,
            ValueError,
            TypeError,
            AttributeError,
            RecursionError,
        ):
            raise TokenVerificationError from None
        self._keys = keys
        self._loaded = monotonic()

    async def _key(self, kid: str) -> jwt.PyJWK | None:
        # Refresh after five minutes, sooner for a rotation. Bound stale use during outages.
        async with self._lock:
            age = monotonic() - self._loaded
            if age >= (300 if kid in self._keys else 30):
                try:
                    await self._refresh()
                except TokenVerificationError:
                    if kid not in self._keys or age >= 3600:
                        raise
            elif kid not in self._keys:
                raise TokenVerificationError
            return self._keys.get(kid)

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token or len(token) > 8192 or self.config.ok_mcp_mode == "disabled":
            return None
        if self.config.ok_mcp_mode == "dev":
            secret = self.config.ok_mcp_dev_token
            if secret and compare_digest(secret.get_secret_value().encode(), token.encode()):
                return AccessToken(token=token, client_id="dev", subject="dev", scopes=[])
            return None

        audience = str(self._get_resource_url("/mcp"))
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "RS256" or not isinstance(kid, str) or not kid:
                return None
            if "typ" in header and str(header["typ"]).lower() not in (
                "at+jwt",
                "application/at+jwt",
            ):
                return None
            key = await self._key(kid)
            if key is None:
                return None
            raw = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                issuer=self.config.workos_issuer,
                audience=audience,
                leeway=10,
                options={"strict_aud": True},
            )
            claims = _Claims.model_validate(raw)
            if "act" in raw or not 0 < claims.exp - claims.iat <= 310 or time() - claims.iat > 300:
                return None
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):
            return None
        return AccessToken(
            token=token,
            subject=claims.sub,
            claims={"sid": claims.sid},
            client_id=claims.client_id,
            scopes=claims.scope.split(),
            expires_at=claims.exp,
            resource=audience,
        )
