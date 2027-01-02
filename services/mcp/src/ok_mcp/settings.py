"""Deployment settings for the independent MCP service."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, HttpUrl, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from openknowledge_contracts.api import AuthorId

_LOOPBACK = {"127.0.0.1", "[::1]"}


def _origin(url: HttpUrl) -> HttpUrl:
    if (
        url.username
        or url.password
        or url.path != "/"
        or url.query is not None
        or url.fragment is not None
        or not url.port
        or (url.scheme != "https" and url.host not in _LOOPBACK)
    ):
        raise ValueError("expected an HTTPS origin or numeric loopback HTTP")
    return url


def _token(secret: SecretStr) -> SecretStr:
    value = secret.get_secret_value()
    if not (
        32 <= len(value) <= 8192 and value.isascii() and value.isprintable() and " " not in value
    ):
        raise ValueError("expected 32 to 8192 printable ASCII characters without spaces")
    return secret


Origin = Annotated[HttpUrl, AfterValidator(_origin)]
Token = Annotated[SecretStr, AfterValidator(_token)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    k_service: str | None = None
    ok_mcp_mode: Literal["disabled", "dev", "workos"] = "disabled"
    fastapi_public_url: Origin | None = None
    workos_issuer: str | None = Field(default=None, pattern=r"^https://[a-zA-Z0-9.-]+$")
    ok_mcp_dev_token: Token | None = None
    ok_search_url: Origin | None = None
    ok_search_auth: Literal["bearer", "cloud_run"] = "bearer"
    ok_search_token: Token | None = None
    ok_graph_url: Origin | None = None
    ok_graph_token: Token | None = None
    ok_hidden_author_ids: frozenset[AuthorId] | None = None
    ok_mcp_max_response_bytes: int = Field(default=32768, ge=4096, le=262144)

    @model_validator(mode="after")
    def validate_deployment(self) -> Self:
        if self.ok_mcp_mode == "dev":
            if (
                self.k_service is not None
                or self.fastapi_public_url
                or self.workos_issuer
                or self.ok_search_auth != "bearer"
                or (self.ok_graph_url and self.ok_graph_url.host not in _LOOPBACK)
                or (self.ok_search_url and self.ok_search_url.host not in _LOOPBACK)
            ):
                raise ValueError("dev requires isolated loopback settings")
            if not self.ok_mcp_dev_token:
                raise ValueError("dev requires OK_MCP_DEV_TOKEN")
        else:
            if self.ok_mcp_dev_token is not None:
                raise ValueError("OK_MCP_DEV_TOKEN is only allowed in dev")
            if self.ok_hidden_author_ids is None:
                raise ValueError("set OK_HIDDEN_AUTHOR_IDS explicitly (use [] if empty)")
        if self.ok_mcp_mode == "workos":
            if not (
                self.workos_issuer
                and self.fastapi_public_url
                and self.fastapi_public_url.scheme == "https"
            ):
                raise ValueError("workos requires WORKOS_ISSUER and HTTPS FASTAPI_PUBLIC_URL")
            if self.ok_search_auth != "cloud_run":
                raise ValueError("workos requires OK_SEARCH_AUTH=cloud_run")
        if self.ok_graph_token and not self.ok_graph_url:
            raise ValueError("OK_GRAPH_TOKEN requires OK_GRAPH_URL")
        if self.ok_mcp_mode != "disabled":
            url = self.ok_search_url
            if not url:
                raise ValueError("set OK_SEARCH_URL")
            services = [("SEARCH", url, self.ok_search_token)]
            if self.ok_graph_url:
                services.append(("GRAPH", self.ok_graph_url, self.ok_graph_token))
            for name, origin, token in services:
                if self.ok_search_auth == "cloud_run":
                    if (
                        token
                        or origin.scheme != "https"
                        or origin.port != 443
                        or not (origin.host or "").endswith(".run.app")
                    ):
                        raise ValueError(f"expected a Cloud Run {name} origin and no shared token")
                elif not token:
                    raise ValueError(f"set OK_{name}_TOKEN")
        return self
