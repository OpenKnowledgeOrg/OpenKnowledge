"""Fixed Zotero endpoints. Never put a key into a URL or propagate upstream error text."""

import asyncio
import json
from typing import Annotated, cast
from urllib.parse import parse_qsl
from uuid import UUID

import anyio
import httpx
from cryptography.fernet import InvalidToken, MultiFernet
from fastapi import Request, Response
from oauthlib.oauth1 import SIGNATURE_TYPE_BODY, Client  # pyright: ignore[reportMissingTypeStubs]
from pydantic import BaseModel, Field, SecretStr

from services.app.settings import Settings
from services.app.user.cookies import read_cookie
from services.problem import Problem

OAUTH = "https://www.zotero.org/oauth/"
API = "https://api.zotero.org"
type Key = Annotated[str, Field(pattern=r"^[2-9A-NP-Z]{8}$")]


class Credentials(BaseModel):
    user: int = Field(gt=0, le=2**63 - 1)
    key: SecretStr = Field(min_length=1, max_length=256)


class Zotero:
    def __init__(self, http: httpx.AsyncClient, deadline: asyncio.Timeout | None = None) -> None:
        self.http = http
        self.credentials: Credentials | None = None
        self.wait = 0

        self.deadline = deadline
        self.notes = False

    async def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: object = None,
        *,
        form: str | None = None,
    ) -> bytes:
        timeout = 10.0
        if body is not None:
            assert self.deadline
            end = self.deadline.when()
            assert end is not None
            timeout = end - asyncio.get_running_loop().time() - 3
            if timeout <= 0:
                raise TimeoutError
        async with (
            asyncio.timeout(timeout),
            self.http.stream(
                method, url, headers=headers, json=body, content=form, timeout=timeout
            ) as response,
        ):
            status = response.status_code
            for name in ("Backoff", "Retry-After"):
                seconds = response.headers.get(name, "")
                if seconds.isascii() and seconds.isdigit():
                    self.wait = max(self.wait, min(3600, int(seconds.lstrip("0")[:5] or "0")))
            errors = {
                400: "invalid",
                413: "too_large",
                401: "denied",
                403: "denied",
                404: "missing",
                409: "locked",
                412: "conflict",
                429: "rate_limited",
                503: "unavailable",
            }
            if status == 404 and url == API + "/keys/current":
                raise Problem(403, "zotero_denied")
            if status in errors:
                raise Problem(
                    403 if status == 401 else status,
                    "zotero_" + errors[status],
                    retry_after=self.wait or (1 if status == 429 else None),
                )
            if (
                status != (204 if method == "DELETE" else 200)
                or response.headers.get("content-encoding", "identity") != "identity"
            ):
                raise Problem(502, "zotero_bad_response")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                if len(data) + len(chunk) > 8 * 2**20:
                    raise Problem(502, "zotero_response_too_large")
                data.extend(chunk)
            return bytes(data)

    async def exchange(
        self,
        config: Settings,
        token: str | None = None,
        secret: str | None = None,
        verifier: str | None = None,
    ) -> dict[str, str]:
        assert config.ok_zotero_client_key and config.ok_zotero_client_secret
        url = OAUTH + ("access" if token else "request")
        signer = Client(
            config.ok_zotero_client_key.get_secret_value(),
            client_secret=config.ok_zotero_client_secret.get_secret_value(),
            resource_owner_key=token,
            resource_owner_secret=secret,
            callback_uri=None if token else f"{config.ok_app_origin}api/v1/zotero/callback",
            verifier=verifier,
            signature_type=SIGNATURE_TYPE_BODY,
        )
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        form = cast(str, signer.sign(url, http_method="POST", body="", headers=headers)[2])  # pyright: ignore[reportUnknownMemberType]
        raw = await self.request("POST", url, headers, form=form)
        tokens = dict(parse_qsl(raw.decode(), max_num_fields=16))
        if not tokens.get("oauth_token_secret") or (not token and not tokens.get("oauth_token")):
            raise Problem(502, "zotero_bad_response")
        return tokens

    async def api(
        self,
        path: str,
        body: object = None,
    ) -> object:
        assert self.credentials
        url = API + ("" if path == "/keys/current" else f"/users/{self.credentials.user}") + path
        headers = {
            "Zotero-API-Key": self.credentials.key.get_secret_value(),
            "Zotero-API-Version": "3",
        }
        method = "GET" if body is None else "POST"
        data = await self.request(method, url, headers, body)
        return json.loads(data)

    async def check(self) -> str:
        assert self.credentials
        info = cast(dict[str, object], await self.api("/keys/current"))
        try:
            access = cast(dict[str, object], info.get("access", {}))
            rights = cast(dict[str, object], access.get("user", {}))
            # Zotero derives file access from library access. Never request files.
            if (
                str(info.get("userID")) != str(self.credentials.user)
                or set(access) - {"user", "groups"}
                or access.get("groups", {}) != {}
                or set(rights) - {"library", "write", "notes", "files"}
                or not all(rights.get(k) is True for k in ("library", "write"))
            ):
                raise Problem(403, "zotero_permissions")
            self.username = str(info["username"])
            self.notes = rights.get("notes") is True
        except (KeyError, TypeError, AttributeError):
            raise Problem(502, "zotero_bad_response") from None
        return self.username


TEMP = "__Host-ok_zotero_temp"


class Temporary(BaseModel):
    sid: str
    generation: UUID
    user: int
    key: str = Field(repr=False)

    def keep(self, response: Response, cipher: MultiFernet) -> None:
        token = cipher.encrypt(self.model_dump_json().encode()).decode()
        response.set_cookie(TEMP, token, max_age=3600, secure=True, httponly=True, samesite="lax")


def temporary(request: Request, sid: str, cipher: MultiFernet) -> Temporary | None:
    try:
        raw = cipher.decrypt(read_cookie(request, TEMP), ttl=3600)
        data = Temporary.model_validate_json(raw)
        return data if data.sid == sid else None
    except (ValueError, InvalidToken):
        return None


async def revoke(client: Zotero, key: str) -> bool:
    # No user ID or prior rights check is needed to revoke a newly issued key.
    async def remove() -> bool:
        try:
            async with asyncio.timeout(5):
                await client.request(
                    "DELETE",
                    API + "/keys/current",
                    {"Zotero-API-Key": key, "Zotero-API-Version": "3"},
                )
                return True
        except (Problem, TimeoutError, httpx.HTTPError, ValueError):
            return False

    revoked = False
    with anyio.CancelScope(shield=True):
        task = asyncio.create_task(remove())
        try:
            revoked = await asyncio.shield(task)
        except asyncio.CancelledError:
            if await task:
                raise
    return revoked


async def sign_out(request: Request, response: Response, sid: str, config: Settings) -> None:
    response.delete_cookie(TEMP, secure=True, httponly=True, samesite="lax")
    data = temporary(request, sid, config.zotero_cipher)
    if data:
        async with httpx.AsyncClient(
            trust_env=False, headers={"Accept-Encoding": "identity"}
        ) as http:
            client = Zotero(http)
            if not await revoke(client, data.key):
                request.state.trouble = "zotero_revoke_failed"
