"""Failures a client may see. Free of any web framework."""

from uuid import UUID


class Problem(Exception):
    def __init__(self, status: int, code: str, *, retry_after: int | None = None) -> None:
        self.status = status
        self.code = code
        self.retry_after = retry_after
        self.connection: UUID | None = None


class RateLimited(Problem):
    """The only 429, so every one of them says when to come back, in seconds."""

    def __init__(self, retry_after: int = 1) -> None:
        super().__init__(429, "rate_limited", retry_after=retry_after)
