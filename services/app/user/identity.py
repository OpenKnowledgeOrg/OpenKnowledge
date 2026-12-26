"""Who somebody is and whether they have an account comes from WorkOS."""

from uuid import UUID

from pydantic import BaseModel

# How long somebody may take to sign in.
ATTEMPT_SECONDS = 600
# WorkOS ends every session this long after the sign-in.
SESSION_SECONDS = 14 * 24 * 3600


class Account(BaseModel, frozen=True):
    id: UUID
    introduced: bool


class Grant(BaseModel, strict=True, frozen=True, extra="forbid"):
    """A session at WorkOS, as the browser keeps it. Only read back from a sealed cookie."""

    subject: str
    sid: str
    expires: int
    access_token: str
    refresh_token: str
    # When a cookie that outlives the browser ends. None: with the browser.
    keep_until: int | None = None


class Attempt(BaseModel, strict=True, frozen=True, extra="forbid"):
    """A sign-in that has not come back from WorkOS yet."""

    state: str
    verifier: str
    expires: int
    remember: bool = False
    library: bool = False
