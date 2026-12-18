"""AuthKit authorization-code flow. Tokens never reach the browser."""

from base64 import urlsafe_b64encode
from hashlib import sha256
from time import time
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, Field, SecretStr

from services.app.settings import Settings
from services.app.user.identity import Identity
from services.http import Problem, Token
from services.signing import SigningKeys

_API = "https://api.workos.com/user_management"


class Grant(BaseModel, frozen=True):
    identity: Identity
    sid: str
    expires: int
    refresh: SecretStr


class _Claims(BaseModel, strict=True):
    iss: str
    sub: str = Field(pattern=r"^user_[a-zA-Z0-9]+$")
    sid: str = Field(pattern=r"^session_[a-zA-Z0-9]+$")
    client_id: str
    exp: int


class _Tokens(BaseModel):
    access_token: Token
    refresh_token: Token


class _Session(BaseModel):
    id: str
    user_id: str
    status: str
    impersonator: object | None = None


class _Sessions(BaseModel):
    data: list[_Session]


class WorkOS:
    def __init__(self, config: Settings) -> None:
        assert config.workos_client_id and config.workos_api_key and config.workos_issuer
        self.client = config.workos_client_id
        self.secret = config.workos_api_key
        self.issuer = config.workos_issuer
        self.origin = str(config.ok_app_origin)
        self.keys = SigningKeys(f"https://api.workos.com/sso/jwks/{self.client}")

    def login(self, state: str, verifier: str, screen: str) -> str:
        digest = sha256(verifier.encode()).digest()
        query = urlencode(
            dict(
                client_id=self.client,
                provider="authkit",
                response_type="code",
                redirect_uri=self.origin + "api/v1/auth/callback",
                screen_hint=screen,
                state=state,
                code_challenge_method="S256",
                code_challenge=urlsafe_b64encode(digest).decode().rstrip("="),
            )
        )
        return f"{_API}/authorize?{query}"

    async def _request(self, path: str, body: dict[str, str] | None = None) -> bytes:
        headers = {"Accept-Encoding": "identity"}
        if path != "/authenticate":
            headers["Authorization"] = f"Bearer {self.secret.get_secret_value()}"
        async with (
            httpx.AsyncClient(trust_env=False, timeout=3) as client,
            client.stream("POST" if body else "GET", _API + path, json=body, headers=headers) as r,
        ):
            if r.status_code in (400, 404) and path != "/sessions/revoke":
                raise Problem(403, "access_denied")
            if r.status_code not in (200, 201, 204):
                raise Problem(503, "access_unavailable")
            data = bytearray()
            async for chunk in r.aiter_raw():
                if len(data) + len(chunk) > 256 * 1024:
                    raise Problem(503, "access_unavailable")
                data.extend(chunk)
            return bytes(data)

    async def exchange(self, grant_type: str, **params: str) -> Grant:
        raw = await self._request(
            "/authenticate",
            dict(
                grant_type=grant_type,
                client_id=self.client,
                client_secret=self.secret.get_secret_value(),
                **params,
            ),
        )
        tokens = _Tokens.model_validate_json(raw)
        verified = await self.keys.verify(
            tokens.access_token.get_secret_value(), issuer=self.issuer, audience=None
        )
        claims = _Claims.model_validate(verified)
        if claims.client_id != self.client or verified.get("act") is not None:
            raise Problem(403, "access_denied")
        return Grant(
            identity=Identity(issuer=claims.iss, subject=claims.sub),
            sid=claims.sid,
            expires=claims.exp,
            refresh=tokens.refresh_token,
        )

    async def refresh_if_needed(self, grant: Grant) -> Grant:
        if grant.expires <= time() + 10:
            updated = await self.exchange(
                "refresh_token", refresh_token=grant.refresh.get_secret_value()
            )
            if (updated.identity, updated.sid) != (grant.identity, grant.sid):
                raise Problem(403, "access_denied")
            return updated
        return grant

    async def require_active(self, grant: Grant) -> None:
        # A signed token may outlive its session. Absence (including a truncated list) denies.
        subject = grant.identity.subject
        raw = await self._request(f"/users/{subject}/sessions?limit=100")
        sessions = _Sessions.model_validate_json(raw)
        if not any(
            s.id == grant.sid
            and s.user_id == subject
            and s.status == "active"
            and s.impersonator is None
            for s in sessions.data
        ):
            raise Problem(403, "access_denied")

    async def revoke(self, grant: Grant) -> None:
        await self._request("/sessions/revoke", {"session_id": grant.sid})

    def logout_url(self, grant: Grant) -> str:
        return (
            _API
            + "/sessions/logout?"
            + urlencode(dict(session_id=grant.sid, return_to=self.origin))
        )
