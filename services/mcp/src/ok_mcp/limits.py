"""One request per private service at a time, with a weighted budget per user."""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from math import ceil
from time import monotonic

from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken
from fastmcp.server.dependencies import get_access_token

# 45 units/minute, burst of 25. One user shares their budget across OAuth clients.
_INTERVAL = 60 / 45
_BURST = 25


class ToolLimiter:
    def __init__(self) -> None:
        self._full_at: OrderedDict[str, float] = OrderedDict()
        self._busy: set[str] = set()
        self._pages = asyncio.Lock()

    def _charge(self, cost: int) -> AccessToken:
        token = get_access_token()
        if token is None or not token.subject:
            raise ToolError("unauthorized: authentication required.")
        user = token.subject
        now = monotonic()
        full_at = max(now, self._full_at.get(user, now)) + cost * _INTERVAL
        wait = full_at - now - _BURST * _INTERVAL
        if wait > 0:
            raise ToolError(f"rate_limited: retry in {ceil(wait)}s.")
        self._full_at[user] = full_at
        self._full_at.move_to_end(user)
        if len(self._full_at) > 4096:
            self._full_at.popitem(last=False)
        return token

    @contextmanager
    def hold(self, cost: int, *, graph: bool = False) -> Generator[AccessToken]:
        # All tools run on the same event loop. No await between admission and charge.
        service = "graph" if graph else "search"
        if service in self._busy:
            raise ToolError(f"rate_limited: {service} busy, retry in 1s.")
        token = self._charge(cost)
        self._busy.add(service)
        try:
            yield token
        finally:
            self._busy.remove(service)

    @asynccontextmanager
    async def page(self) -> AsyncGenerator[AccessToken]:
        # Bound concurrent snapshot decoding independently of slow graph requests.
        try:
            await asyncio.wait_for(self._pages.acquire(), timeout=1)
        except TimeoutError:
            raise ToolError("rate_limited: cluster reads busy, retry in 1s.") from None
        try:
            yield self._charge(1)
        finally:
            self._pages.release()
