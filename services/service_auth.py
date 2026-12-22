"""Credentials for private search requests, separate from end-user sessions."""

import re
from functools import cached_property
from typing import Annotated, Literal, Self

import httpx
from fastapi import Request
from pydantic import Field, HttpUrl, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from services.http import Origin, Problem, Token, fetch, matches
from services.signing import SigningKeys

_METADATA = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)
# Longest wait for a service token.
TOKEN_SECONDS = 2
GOOGLE_KEYS = "https://www.googleapis.com/oauth2/v3/certs"
_GOOGLE_ISSUER = "https://accounts.google.com"


class CallerSettings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)
    k_service: str | None = None
    ok_search_auth: Literal["bearer", "cloud_run"] = "bearer"
    ok_search_token: Token | None = None
    ok_search_audience: Origin | None = None
    ok_search_caller_ids: frozenset[Annotated[str, Field(pattern=r"^[0-9]{1,32}$")]] = frozenset()

    @cached_property
    def google_keys(self) -> SigningKeys:
        return SigningKeys(GOOGLE_KEYS)

    @model_validator(mode="after")
    def credentials(self) -> Self:
        audience = self.ok_search_audience
        if self.k_service is not None and self.ok_search_auth != "cloud_run":
            raise ValueError("Cloud Run services require OK_SEARCH_AUTH=cloud_run")
        if self.ok_search_auth == "cloud_run":
            if (
                self.ok_search_token is not None
                or not audience
                or audience.scheme != "https"
                or audience.port != 443
                or not (audience.host or "").endswith(".run.app")
            ):
                raise ValueError("Cloud Run requires the HTTPS service origin and no shared token")
        elif audience or self.ok_search_caller_ids:
            raise ValueError("Cloud Run settings require cloud_run authentication")
        elif self.ok_search_token is not None:
            if not 32 <= len(self.ok_search_token.get_secret_value()) <= 8192:
                raise ValueError("the shared service token must contain 32 to 8192 characters")
        return self


async def authorization(config: CallerSettings, origin: HttpUrl) -> str:
    if config.ok_search_auth == "cloud_run":
        if config.ok_search_audience != origin:
            raise Problem(503, "upstream_unavailable")
        request = httpx.Request(
            "GET",
            _METADATA,
            params={"audience": str(origin).rstrip("/")},
            headers={"Metadata-Flavor": "Google"},
        )
        body = await fetch(request, seconds=TOKEN_SECONDS)
        if len(body) > 8192 or not re.fullmatch(rb"[\w-]+\.[\w-]+\.[\w-]+", body):
            raise Problem(503, "upstream_unavailable")
        return f"Bearer {body.decode('ascii')}"
    if not config.ok_search_token:
        raise Problem(503, "upstream_unavailable")
    return f"Bearer {config.ok_search_token.get_secret_value()}"


def _bearer(request: Request) -> str:
    headers = request.headers.getlist("authorization")
    scheme, _, token = (headers[0] if len(headers) == 1 else "").partition(" ")
    if scheme.lower() != "bearer" or not token or len(token) > 8192:
        raise Problem(403, "access_denied")
    return token


async def require_google_caller(
    request: Request, keys: SigningKeys, audience: HttpUrl | None, caller_ids: frozenset[str]
) -> None:
    if not audience or not caller_ids:
        raise Problem(403, "access_denied")
    claims = await keys.verify(
        _bearer(request),
        issuer=_GOOGLE_ISSUER,
        audience=str(audience).rstrip("/"),
        expected_type="JWT",
    )
    if claims["sub"] not in caller_ids or claims.get("azp") != claims["sub"]:
        raise Problem(403, "access_denied")


async def require_caller(config: CallerSettings, request: Request) -> None:
    if config.ok_search_auth == "cloud_run":
        await require_google_caller(
            request, config.google_keys, config.ok_search_audience, config.ok_search_caller_ids
        )
    elif not matches(config.ok_search_token, _bearer(request)):
        raise Problem(403, "access_denied")
