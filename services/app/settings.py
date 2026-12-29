from typing import Annotated, Literal, Self

from cryptography.fernet import Fernet, MultiFernet
from pydantic import AfterValidator, Field, SecretStr, model_validator

from openknowledge_contracts.api import AuthorId, LoginMode
from openknowledge_contracts.library import MAX_FOLDERS, MAX_SAVED_PAPERS, MAX_SAVED_SEARCHES
from services.http import Origin, Token
from services.service_auth import CallerSettings


def _cookie_key(secret: SecretStr) -> SecretStr:
    try:
        Fernet(secret.get_secret_value())
    except ValueError:
        raise ValueError("expected a key made by Fernet.generate_key()") from None
    return secret


class Settings(CallerSettings):
    ok_app_mode: LoginMode = "disabled"
    ok_app_origin: Origin | None = None
    # Cloudflare adds it to every request, so nobody else reaches a hosted app.
    ok_edge_secret: Annotated[Token, Field(min_length=32)] | None = None
    ok_search_url: Origin | None = None
    ok_graph_url: Origin | None = None
    ok_graph_auth: Literal["bearer", "cloud_run"] | None = None
    ok_graph_token: Token | None = None
    ok_graph_audience: Origin | None = None
    # Server-side switch for LLM cluster labels; kept off unless explicitly enabled.
    ok_graph_llm_labels: bool = False
    ok_hidden_author_ids: frozenset[AuthorId] = frozenset()
    ok_public_search: bool = False
    ok_public_abstracts: bool = False
    # Opens graph exploration without login. Costs far more per request than a search.
    ok_public_graph: bool = False
    workos_client_id: str | None = Field(default=None, pattern=r"^client_[A-Za-z0-9]+$")
    workos_issuer: str | None = Field(
        default=None, pattern=r"^https://[a-zA-Z0-9.-]+(/[a-zA-Z0-9_/-]*)?$"
    )
    workos_api_key: Token | None = None
    # Seals the cookies. A new key signs everybody out.
    ok_cookie_key: Annotated[SecretStr, AfterValidator(_cookie_key)] | None = None
    ok_zotero_client_key: Token | None = None
    ok_zotero_client_secret: Token | None = None
    ok_zotero_key_secret: SecretStr | None = None

    @property
    def zotero_cipher(self) -> MultiFernet:
        assert self.ok_zotero_key_secret
        keys = self.ok_zotero_key_secret.get_secret_value().split(",")
        if self.ok_cookie_key and self.ok_cookie_key.get_secret_value() in keys:
            raise ValueError("Use separate encryption keys for Zotero")
        return MultiFernet([Fernet(k) for k in keys])

    @property
    def zotero(self) -> bool:
        return self.ok_zotero_key_secret is not None

    # The Cloud SQL instance as project:region:name, and the IAM database user of this service.
    ok_database_instance: str | None = Field(
        default=None, pattern=r"^[a-z0-9.:-]+:[a-z0-9-]+:[a-z0-9-]+$"
    )
    ok_database_user: str | None = Field(default=None, min_length=1)
    ok_database_name: str = Field(default="openknowledge", min_length=1)
    # Most items of each kind in one account's library.
    ok_library_papers: int = Field(default=5_000, ge=1, le=MAX_SAVED_PAPERS)
    ok_library_folders: int = Field(default=100, ge=1, le=MAX_FOLDERS)
    ok_library_searches: int = Field(default=100, ge=1, le=MAX_SAVED_SEARCHES)
    # Needs the table of migration 00005, so it stays off until that has run.
    ok_feedback: bool = False

    @property
    def hosted(self) -> bool:
        return self.ok_app_mode == "workos" or self.ok_public_search

    @property
    def effective_graph_auth(self) -> Literal["bearer", "cloud_run"]:
        return self.ok_graph_auth if self.ok_graph_auth is not None else self.ok_search_auth

    @model_validator(mode="after")
    def deployment(self) -> Self:
        if self.zotero or self.ok_zotero_client_key or self.ok_zotero_client_secret:
            if not (
                self.ok_app_mode == "workos"
                and self.zotero
                and self.ok_zotero_client_key
                and self.ok_zotero_client_secret
            ):
                raise ValueError(
                    "Zotero requires WorkOS, client key, client secret and encryption keys"
                )
            _ = self.zotero_cipher
        if self.ok_search_auth == "cloud_run" and self.ok_search_audience != self.ok_search_url:
            raise ValueError("Cloud Run search URL must match its audience")
        graph_configured = any(
            (self.ok_graph_url, self.ok_graph_auth, self.ok_graph_token, self.ok_graph_audience)
        )
        if graph_configured:
            graph_auth = self.effective_graph_auth
            if self.k_service is not None and graph_auth != "cloud_run":
                raise ValueError("Cloud Run services require OK_GRAPH_AUTH=cloud_run")
            if graph_auth == "cloud_run":
                aud = self.ok_graph_audience
                if (
                    self.ok_graph_token is not None
                    or not aud
                    or aud.scheme != "https"
                    or aud.port != 443
                    or not (aud.host or "").endswith(".run.app")
                    or (self.ok_graph_url is not None and aud != self.ok_graph_url)
                ):
                    raise ValueError(
                        "Cloud Run graph requires matching HTTPS OK_GRAPH_AUDIENCE and no token"
                    )
            else:
                if self.ok_graph_audience is not None:
                    raise ValueError("OK_GRAPH_AUDIENCE requires OK_GRAPH_AUTH=cloud_run")
                if self.ok_graph_token is not None and not (
                    32 <= len(self.ok_graph_token.get_secret_value()) <= 8192
                ):
                    raise ValueError("OK_GRAPH_TOKEN must contain 32 to 8192 characters")
        if self.ok_public_search:
            if self.ok_app_mode == "dev":
                raise ValueError("OK_PUBLIC_SEARCH needs a deployment, not OK_APP_MODE=dev")
            if not self.ok_app_origin or self.ok_app_origin.scheme != "https":
                raise ValueError("OK_PUBLIC_SEARCH requires an HTTPS OK_APP_ORIGIN")
        elif self.ok_public_graph:
            raise ValueError("OK_PUBLIC_GRAPH requires OK_PUBLIC_SEARCH")
        if self.ok_app_mode == "workos":
            if not (
                self.ok_app_origin
                and self.ok_app_origin.scheme == "https"
                and self.workos_client_id
                and self.workos_issuer
                and self.workos_api_key
            ):
                raise ValueError(
                    "WorkOS requires an HTTPS app origin, client ID, issuer and API key"
                )
            if not (self.ok_cookie_key and self.ok_database_instance and self.ok_database_user):
                raise ValueError(
                    "WorkOS mode requires OK_COOKIE_KEY, OK_DATABASE_INSTANCE and OK_DATABASE_USER"
                )
            if self.ok_search_url and self.ok_search_url.scheme != "https":
                raise ValueError("WorkOS mode requires HTTPS search")
            if self.ok_graph_url and self.ok_graph_url.scheme != "https":
                raise ValueError("WorkOS mode requires HTTPS graph")
        if self.ok_feedback and self.ok_app_mode != "workos":
            raise ValueError("OK_FEEDBACK needs the database of OK_APP_MODE=workos")
        if self.hosted and not self.ok_edge_secret:
            raise ValueError("Login and public search require OK_EDGE_SECRET")
        if self.ok_app_mode == "dev":
            if (
                self.ok_app_origin
                or self.ok_edge_secret
                or self.workos_client_id
                or self.workos_issuer
                or self.workos_api_key
                or self.ok_cookie_key
                or self.ok_database_instance
                or self.ok_database_user
                or self.ok_search_auth != "bearer"
                or (self.ok_search_url and self.ok_search_url.host not in {"127.0.0.1", "[::1]"})
                or (graph_configured and self.effective_graph_auth != "bearer")
                or (self.ok_graph_url and self.ok_graph_url.host not in {"127.0.0.1", "[::1]"})
            ):
                raise ValueError(
                    "dev requires isolated loopback settings and no provider credentials"
                )
        return self
