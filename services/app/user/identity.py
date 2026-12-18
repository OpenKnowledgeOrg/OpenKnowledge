"""Identity comes from the provider. Access comes from a separate account decision."""

from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import BaseModel, Field

from services.http import Problem


class Identity(BaseModel, frozen=True):
    issuer: str = Field(pattern=r"\S")
    subject: str = Field(pattern=r"\S")


type Status = Literal["pending", "active", "revoked"]
type AccountLookup = Callable[[Identity], Awaitable[Status | None]]


class Access:
    def __init__(self, lookup: AccountLookup) -> None:
        self.lookup = lookup

    async def require_active(self, identity: Identity) -> None:
        if await self.lookup(identity) != "active":
            raise Problem(403, "access_denied")
