"""Qdrant HTTP adapter configuration, rejecting credentials in the URL."""

from __future__ import annotations

import ssl

from pydantic import (
    BaseModel,
    ConfigDict,
    HttpUrl,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    field_validator,
)

from openknowledge_core.vectors.errors import VectorRejected


class QdrantConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    url: HttpUrl
    api_key: SecretStr | None = None
    ca_cert: SecretStr | None = None
    timeout_seconds: PositiveFloat = 15.0
    """Read, query, and metadata call timeout."""
    upsert_timeout_seconds: PositiveFloat = 120.0
    """Write call timeout (collection creation, payload index creation, batch upserts)."""
    snapshot_timeout_seconds: PositiveFloat = 1800.0
    """Dedicated timeout for node-local snapshot creation."""
    hnsw_ef: PositiveInt | None = None
    """Query breadth. Omit to use the server default."""
    rescore_oversampling: PositiveFloat = 4.0
    """Quantization oversampling factor on retrieval queries."""

    @field_validator("url")
    @classmethod
    def _without_credentials(cls, url: HttpUrl) -> HttpUrl:
        if url.username is not None or url.password is not None:
            raise ValueError("the Qdrant URL must not carry a user or password")
        if url.scheme == "http" and url.host not in ("localhost", "127.0.0.1", "[::1]"):
            raise ValueError("Qdrant requires HTTPS outside localhost")
        return url

    def tls_context(self) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if self.url.scheme == "https":
            if self.ca_cert is None:
                raise VectorRejected("HTTPS requires OKP_QDRANT_CA_CERT")
            try:
                context.load_verify_locations(cadata=self.ca_cert.get_secret_value())
            except (TypeError, ValueError, ssl.SSLError):
                raise VectorRejected("OKP_QDRANT_CA_CERT must be a PEM CA certificate") from None
            if not context.cert_store_stats()["x509_ca"]:
                raise VectorRejected("OKP_QDRANT_CA_CERT has no CA certificate")
        return context
