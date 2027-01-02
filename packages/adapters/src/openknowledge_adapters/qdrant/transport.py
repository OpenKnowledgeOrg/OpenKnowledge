"""JSON HTTP transport to Qdrant with strict error sanitization and API-key redaction."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self, cast

import httpx
from pydantic import BaseModel, ValidationError

from openknowledge_adapters.qdrant.config import QdrantConfig
from openknowledge_core.ingestion.errors import TRANSIENT_STATUSES
from openknowledge_core.vectors.errors import VectorRejected, VectorUnavailable

NOT_QDRANT = "an answer that is not Qdrant's"
_REASON_LIMIT = 300


class _QdrantErrorStatus(BaseModel):
    error: str


class _QdrantFailureBody(BaseModel):
    status: _QdrantErrorStatus


class QdrantHttpError(VectorRejected):
    """Qdrant refused a request with a non-transient status."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class HttpxQdrantTransport:
    """Async HTTP connection pool for Qdrant; never follows redirects or leaks API keys."""

    def __init__(
        self,
        config: QdrantConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._key = config.api_key.get_secret_value() if config.api_key else ""
        self._default_timeout = config.timeout_seconds
        self._upsert_timeout = config.upsert_timeout_seconds
        self._snapshot_timeout = config.snapshot_timeout_seconds
        self._http = httpx.AsyncClient(
            base_url=str(config.url).rstrip("/"),
            headers={"api-key": self._key} if self._key else {},
            timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
            verify=config.tls_context(),
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def get_json(self, path: str) -> dict[str, Any]:
        return await self._send(self._http.build_request("GET", path))

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        read_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        # Always pass an explicit finite timeout; httpx treats timeout=None as unlimited.
        effective = (
            read_timeout_seconds if read_timeout_seconds is not None else self._default_timeout
        )
        request = self._http.build_request(
            "POST",
            path,
            json=payload if payload is not None else {},
            timeout=effective,
        )
        return await self._send(request)

    async def put_json(
        self,
        path: str,
        payload: dict[str, Any] | bytes,
        *,
        read_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        effective = (
            read_timeout_seconds if read_timeout_seconds is not None else self._upsert_timeout
        )
        if isinstance(payload, bytes):
            request = self._http.build_request(
                "PUT",
                path,
                content=payload,
                headers={"Content-Type": "application/json"},
                timeout=effective,
            )
        else:
            request = self._http.build_request("PUT", path, json=payload, timeout=effective)
        return await self._send(request)

    async def patch_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        read_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        effective = (
            read_timeout_seconds if read_timeout_seconds is not None else self._upsert_timeout
        )
        request = self._http.build_request("PATCH", path, json=payload, timeout=effective)
        return await self._send(request)

    @property
    def snapshot_timeout_seconds(self) -> float:
        return self._snapshot_timeout

    async def _send(self, request: httpx.Request) -> dict[str, Any]:
        call = f"Qdrant {request.method} {request.url.path}"
        error: Exception | None = None
        response: httpx.Response | None = None
        try:
            response = await self._http.send(request)
        except httpx.TransportError as exc:
            hint = "rerun"
            if isinstance(exc, httpx.ConnectError) and request.url.scheme == "https":
                hint = "check connectivity, the CA certificate and the server hostname"
            error = VectorUnavailable(f"{call} failed ({type(exc).__name__}); {hint}")
        if error is not None:
            raise error from None
        assert response is not None
        status = response.status_code
        if not response.is_success:
            reason = self._reason(response)
            if status in TRANSIENT_STATUSES:
                raise VectorUnavailable(f"{call} failed with status {status}: {reason}; rerun")
            raise QdrantHttpError(f"{call} failed with status {status}: {reason}", status=status)
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise QdrantHttpError(f"{call} gave no JSON object: {NOT_QDRANT}", status=status)
        return cast(dict[str, Any], body)

    def _reason(self, response: httpx.Response) -> str:
        """Return Qdrant's own error string only, with API key redacted and length bounded."""
        try:
            reason = _QdrantFailureBody.model_validate_json(response.content).status.error
        except ValidationError:
            return NOT_QDRANT
        sanitized = reason.replace(self._key, "***") if self._key else reason
        first_line = (sanitized.strip().splitlines() or [""])[0]
        return first_line[:_REASON_LIMIT]
