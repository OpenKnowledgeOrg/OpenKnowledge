"""One private search request at a time, with a weighted budget per user."""

from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from math import ceil
from time import monotonic

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_access_token

# 45 units/minute, burst of 25. One user shares their budget across OAuth clients.
_INTERVAL = 60 / 45
_BURST = 25


class ToolLimiter:
    def __init__(self) -> None:
        self._full_at: OrderedDict[str, float] = OrderedDict()
        self._busy = False

    @contextmanager
    def hold(self, cost: int) -> Generator[None]:
        token = get_access_token()
        if token is None or not token.subject:
            raise ToolError("unauthorized: authentication required.")
        user = token.subject
        # All tools run on the same event loop. No await between admission and charge.
        if self._busy:
            raise ToolError("rate_limited: search busy, retry in 1s.")
        now = monotonic()
        full_at = max(now, self._full_at.get(user, now)) + cost * _INTERVAL
        wait = full_at - now - _BURST * _INTERVAL
        if wait > 0:
            raise ToolError(f"rate_limited: retry in {ceil(wait)}s.")
        self._full_at[user] = full_at
        self._full_at.move_to_end(user)
        if len(self._full_at) > 4096:
            self._full_at.popitem(last=False)
        self._busy = True
        try:
            yield
        finally:
            self._busy = False
