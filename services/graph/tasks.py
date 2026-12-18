"""Cloud Tasks v2 REST calls for the graph queue. The caller injects the access token."""

import asyncio
import base64
import re
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from services.graph.dispatch import CreateTask, Receipt

API = "https://cloudtasks.googleapis.com/v2/"
LIMIT = 64 * 1024
_QUEUE = (
    r"projects/[a-z][a-z0-9-]{4,28}[a-z0-9]/locations/(?P<region>[a-z]+-[a-z]+[0-9]+)"
    r"/queues/ok-graph"
)
TASK = re.compile(rf"^(?P<queue>{_QUEUE})/tasks/graph-[0-9a-f]{{32}}-[1-9][0-9]{{0,18}}$")
_TOKEN = re.compile(r"^[A-Za-z0-9._~+/=-]{1,4096}$")
_CODE = re.compile(r"^[A-Z_]{1,40}$")


class AccessToken(Protocol):
    async def bearer(self, *, seconds: float) -> str:
        """Return an OAuth access token for Cloud Tasks, or raise."""
        ...


class TaskError(Exception):
    """A rejected call. Carries the HTTP status and Google status code, never the body."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(f"cloud tasks {status} {code}")
        self.status = status
        self.code = code


class _Named(BaseModel, frozen=True):
    name: str


class _Status(BaseModel, frozen=True):
    status: str


class _Error(BaseModel, frozen=True):
    error: _Status


def _name(body: bytes) -> str | None:
    try:
        return _Named.model_validate_json(body).name
    except ValidationError:
        return None


def _code(body: bytes) -> str:
    try:
        code = _Error.model_validate_json(body).error.status
    except ValidationError:
        return "unexpected_response"
    return code if _CODE.fullmatch(code) else "unexpected_response"


class CloudTasks:
    """One HTTP attempt per call. Retries and backoff belong to the sweep."""

    def __init__(
        self, token: AccessToken, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._token = token
        self._transport = transport

    async def _call(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        seconds: float,
        json: dict[str, object] | None = None,
    ) -> tuple[int, bytes]:
        token = await self._token.bearer(seconds=seconds)
        if not _TOKEN.fullmatch(token):
            raise TaskError(0, "invalid_token")
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        }
        async with (
            httpx.AsyncClient(
                transport=self._transport, trust_env=False, timeout=seconds, follow_redirects=False
            ) as client,
            client.stream(method, API + path, headers=headers, json=json) as response,
        ):
            body = bytearray()
            async for chunk in response.aiter_raw():
                body += chunk
                if len(body) > LIMIT:
                    raise TaskError(response.status_code, "oversized_response")
            return response.status_code, bytes(body)

    async def create_task(self, request: CreateTask, *, seconds: float) -> Receipt:
        match = TASK.fullmatch(request.name)
        if (
            match is None
            or match["queue"] != request.parent
            or not re.fullmatch(
                rf"https://ok-graph-[1-9][0-9]{{0,19}}\.{match['region']}\.run\.app/v1/tasks/graph",
                request.url,
            )
        ):
            raise ValueError("unexpected graph task request")
        task = {
            "name": request.name,
            "dispatchDeadline": f"{request.dispatch_deadline_seconds}s",
            "httpRequest": {
                "url": request.url,
                "httpMethod": request.http_method,
                "headers": {"Content-Type": request.content_type},
                "body": base64.b64encode(request.body).decode(),
            },
        }
        status, body, failure = 0, b"", None
        try:
            async with asyncio.timeout(seconds):
                status, body = await self._call(
                    "POST", f"{request.parent}/tasks", seconds=seconds, json={"task": task}
                )
        except TaskError:
            raise
        except TimeoutError:
            failure = TimeoutError("cloud tasks deadline")
        except Exception:
            failure = TaskError(0, "request_failed")
        # Raise outside the handler: the original may hold the token, headers or body.
        if failure is not None:
            raise failure
        if status == 200 and _name(body) == request.name:
            return Receipt(name=request.name, outcome="created")
        # 409 also carries ABORTED. Only ALREADY_EXISTS means this exact name is taken.
        if status == 409 and _code(body) == "ALREADY_EXISTS":
            return Receipt(name=request.name, outcome="already_exists")
        raise TaskError(status, _code(body))

    async def presence(
        self, name: str, *, seconds: float
    ) -> Literal["present", "missing", "unknown"]:
        """A task NOT_FOUND counts as missing only once its queue reads back by exact name."""
        match = TASK.fullmatch(name)
        if match is None:
            return "unknown"
        try:
            async with asyncio.timeout(seconds):
                status, body = await self._call(
                    "GET", f"{name}?responseView=BASIC", seconds=seconds
                )
                if status == 200:
                    return "present" if _name(body) == name else "unknown"
                if status != 404 or _code(body) != "NOT_FOUND":
                    return "unknown"
                status, body = await self._call("GET", match["queue"], seconds=seconds)
        # Cancellation is a BaseException and propagates. Any other failure proves nothing.
        except Exception:
            return "unknown"
        return "missing" if status == 200 and _name(body) == match["queue"] else "unknown"
