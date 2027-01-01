"""Qdrant HTTP adapter configuration, rejecting credentials in the URL."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, HttpUrl, PositiveFloat, SecretStr, field_validator


class QdrantConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    url: HttpUrl
    api_key: SecretStr | None = None
    timeout_seconds: PositiveFloat = 15.0
    """Read, query, and metadata call timeout."""
    upsert_timeout_seconds: PositiveFloat = 120.0
    """Write call timeout (collection creation, payload index creation, batch upserts)."""
    snapshot_timeout_seconds: PositiveFloat = 1800.0
    """Dedicated timeout for node-local snapshot creation."""
    rescore_oversampling: PositiveFloat = 4.0
    """Quantization oversampling factor on retrieval queries."""

    @field_validator("url")
    @classmethod
    def _without_credentials(cls, url: HttpUrl) -> HttpUrl:
        if url.username is not None or url.password is not None:
            raise ValueError("the Qdrant URL must not carry a user or password")
        return url
