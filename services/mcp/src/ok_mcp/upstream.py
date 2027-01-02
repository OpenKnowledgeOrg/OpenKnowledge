"""Use a separate service credential for each private origin."""

import asyncio
import re
from uuid import uuid4

import httpx
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from ok_mcp.settings import Settings
from openknowledge_contracts.api import READ_SECONDS
from openknowledge_contracts.graph import GraphExploreRequest, GraphExploreResponse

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
    return await _request(config, "papers" + path, model, body)


async def explore(config: Settings, body: GraphExploreRequest) -> GraphExploreResponse:
    return await _request(config, "explore", GraphExploreResponse, body)


async def _request[T: BaseModel](
    config: Settings, path: str, model: type[T], body: BaseModel | None
) -> T:
    graph = path == "explore"
    origin = config.ok_graph_url if graph else config.ok_search_url
    secret = config.ok_graph_token if graph else config.ok_search_token
    service = "graph" if graph else "search"
    seconds = 27 if graph else READ_SECONDS + 2
    limit = (12 if graph else 2) * 1024 * 1024
    assert origin is not None
    headers = {"Accept-Encoding": "identity", "X-Request-ID": uuid4().hex}
    try:
        async with (
            asyncio.timeout(seconds + 2),
            httpx.AsyncClient(trust_env=False, timeout=seconds) as client,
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
                assert secret
                headers["Authorization"] = f"Bearer {secret.get_secret_value()}"
            async with client.stream(
                "POST" if body else "GET",
                f"{origin}v1/{path}",
                headers=headers,
                json=body.model_dump(mode="json", exclude_none=True) if body else None,
            ) as response:
                if response.status_code == 429:
                    raise ToolError(f"rate_limited: {service} busy, retry later.")
                if response.status_code == 400:
                    raise ToolError("invalid_parameter: check request parameters.")
                if response.status_code == 504:
                    raise TimeoutError
                raw = await _read(response, limit)
        return await run_in_threadpool(model.model_validate_json, raw, strict=True)
    except (TimeoutError, httpx.TimeoutException):
        raise ToolError(f"upstream_timeout: {service} timed out.") from None
    except (httpx.HTTPError, ValidationError):
        raise ToolError(f"upstream_unavailable: {service} could not answer.") from None
