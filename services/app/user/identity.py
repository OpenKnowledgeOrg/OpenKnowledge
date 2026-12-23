"""Who somebody is comes from WorkOS. What they may do comes from our own account."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel

# How long somebody may take to sign in.
ATTEMPT_SECONDS = 600

type Status = Literal["pending", "active", "revoked"]


class Person(BaseModel, frozen=True):
    """Somebody who has just signed in at WorkOS."""

    subject: str
    email: str
    email_verified: bool


class Account(BaseModel, frozen=True):
    id: UUID
    status: Status
    introduced: bool


class Grant(BaseModel, strict=True, frozen=True, extra="forbid"):
    """A session at WorkOS, as the browser keeps it. Only read back from a sealed cookie."""

    subject: str
    sid: str
    expires: int
    access_token: str
    refresh_token: str


class Attempt(BaseModel, strict=True, frozen=True, extra="forbid"):
    """A sign-in that has not come back from WorkOS yet."""

    state: str
    verifier: str
    expires: int
