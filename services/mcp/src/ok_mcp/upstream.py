"""Only the private search service receives our service credential."""

import asyncio
import re
from uuid import uuid4

import httpx
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from ok_mcp.settings import Settings
from openknowledge_contracts.api import READ_SECONDS

_METADATA = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)


async def _read(response: httpx.Response, limit: int) -> bytes:
    if (
        response.status_code != 200
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        raise ToolError("upstream_unavailable: unexpected service response.")
    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > limit:
            raise ToolError("upstream_unavailable: service response too large.")
        body.extend(chunk)
    return bytes(body)


async def search[T: BaseModel](
    config: Settings, path: str, model: type[T], body: BaseModel | None = None
) -> T:
    origin = config.ok_search_url
    assert origin is not None
    headers = {"Accept-Encoding": "identity", "X-Request-ID": uuid4().hex}
    try:
        async with (
            asyncio.timeout(READ_SECONDS + 4),
            httpx.AsyncClient(trust_env=False, timeout=READ_SECONDS + 2) as client,
        ):
            if config.ok_search_auth == "cloud_run":
                async with (
                    asyncio.timeout(2),
                    client.stream(
                        "GET",
                        _METADATA,
                        params={"audience": str(origin).rstrip("/")},
                        headers={"Metadata-Flavor": "Google", "Accept-Encoding": "identity"},
                    ) as response,
                ):
                    token = await _read(response, 8192)
                if not re.fullmatch(rb"[\w-]+\.[\w-]+\.[\w-]+", token):
                    raise ToolError("upstream_unavailable: missing service credentials.")
                headers["Authorization"] = headers["X-Serverless-Authorization"] = (
                    f"Bearer {token.decode('ascii')}"
                )
            else:
                assert config.ok_search_token
                headers["Authorization"] = f"Bearer {config.ok_search_token.get_secret_value()}"
            async with client.stream(
                "POST" if body else "GET",
                f"{origin}v1/papers{path}",
                headers=headers,
                json=body.model_dump(mode="json", exclude_none=True) if body else None,
            ) as response:
                if response.status_code == 429:
                    raise ToolError("rate_limited: search busy, retry later.")
                if response.status_code == 400:
                    raise ToolError("invalid_parameter: check search terms or identifier.")
                if response.status_code == 504:
                    raise TimeoutError
                raw = await _read(response, 2 * 1024 * 1024)
        return await run_in_threadpool(model.model_validate_json, raw, strict=True)
    except (TimeoutError, httpx.TimeoutException):
        raise ToolError("upstream_timeout: search timed out.") from None
    except (httpx.HTTPError, ValidationError):
        raise ToolError("upstream_unavailable: search could not answer.") from None
