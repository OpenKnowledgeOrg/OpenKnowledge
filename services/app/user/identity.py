"""Who somebody is and whether they have an account comes from WorkOS."""

from uuid import UUID

from pydantic import BaseModel

# How long somebody may take to sign in.
ATTEMPT_SECONDS = 600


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
    # The cookie outlives the browser window, which only the person can ask for.
    remember: bool = False


class Attempt(BaseModel, strict=True, frozen=True, extra="forbid"):
    """A sign-in that has not come back from WorkOS yet."""

    state: str
    verifier: str
    expires: int
    remember: bool = False
