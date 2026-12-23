"""A WorkOS that answers over HTTP, and the accounts schema in a real, disposable Postgres."""

import asyncio
import json
import secrets
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Any, cast

import asyncpg  # pyright: ignore[reportMissingTypeStubs]
import httpx
import jwt
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from sqlalchemy import text
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from services.app.user.database import Connect
from tests.test_graph_postgres import connect, run_script, socket_directory

ORIGIN = "https://app.example"
CLIENT = "client_Test"
ISSUER = f"https://api.workos.com/user_management/{CLIENT}"
# The package has no types.
_open = cast(Connect, asyncpg.connect)  # pyright: ignore[reportUnknownMemberType]
MIGRATIONS = sorted((Path(__file__).parents[1] / "migrations/postgres").glob("*.sql"))
RUNTIME = "app_runtime_login"
OPERATOR = "app_operator_login"


def login_settings() -> dict[str, str]:
    return dict(
        OK_APP_MODE="workos",
        OK_APP_ORIGIN=ORIGIN,
        OK_COOKIE_KEY=Fernet.generate_key().decode(),
        OK_DATABASE_INSTANCE="example:europe-west4:main",
        OK_DATABASE_USER="ok-app@example.iam",
        WORKOS_CLIENT_ID=CLIENT,
        WORKOS_ISSUER=ISSUER,
        WORKOS_API_KEY=secrets.token_urlsafe(),
    )


async def _apply(connection: AsyncConnection, paths: list[Path], direction: str) -> None:
    await connection.execute(text("SET LOCAL ROLE app_owner"))
    for path in paths:
        up, _, down = path.read_text().partition("-- +goose Down\n")
        await run_script(connection, up if direction == "Up" else down)
    await connection.execute(text("RESET ROLE"))


class Database:
    def __init__(self, admin: AsyncEngine) -> None:
        self._admin = admin

    async def run(self, sql: str, **values: object) -> list[Any]:
        """Run as superuser, past every right that the app or an operator has."""
        async with self._admin.begin() as connection:
            result = await connection.execute(text(sql), values)
            return list(result) if result.returns_rows else []

    async def status(self, subject: str) -> str | None:
        rows = await self.run("SELECT status FROM app.accounts WHERE subject = :s", s=subject)
        return rows[0].status if rows else None

    async def set_status(self, subject: str, status: str) -> None:
        await self.run(
            "UPDATE app.accounts SET status = :status WHERE subject = :subject",
            subject=subject,
            status=status,
        )

    async def invite(self, email: str, *, days: int = 7, withdrawn: bool = False) -> None:
        await self.run(
            """INSERT INTO app.invites (email, workos_id, expires_at, withdrawn_at)
            VALUES (:email, :id, now() + make_interval(days => :days),
                    CASE WHEN :withdrawn THEN now() END)""",
            email=email,
            id=secrets.token_hex(),
            days=days,
            withdrawn=withdrawn,
        )

    async def reachable(self, up: bool) -> None:
        await self.run(f"ALTER ROLE {RUNTIME} {'LOGIN' if up else 'NOLOGIN'}")
        await self.run(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = :user",
            user=RUNTIME,
        )

    async def connect(self, **options: object) -> DBAPIConnection:
        """What the app uses in place of the connection to Cloud SQL."""
        return await _open(
            user=RUNTIME,
            database="ok_graph_test",
            ssl=False,
            password="",
            **{"host": socket_directory(), **options},
        )


@asynccontextmanager
async def accounts_database() -> AsyncGenerator[Database]:
    admin = connect()
    try:
        async with admin.begin() as connection:
            # What an administrator does once, before the first migration.
            for role in ("app_owner", "app_runtime", "app_operator"):
                await connection.execute(text(f"CREATE ROLE {role} NOLOGIN"))
            await connection.execute(text("CREATE SCHEMA app AUTHORIZATION app_owner"))
            await connection.execute(text(f"CREATE ROLE {RUNTIME} LOGIN IN ROLE app_runtime"))
            await connection.execute(text(f"CREATE ROLE {OPERATOR} LOGIN IN ROLE app_operator"))
            await _apply(connection, MIGRATIONS, "Up")
        try:
            yield Database(admin)
        finally:
            async with admin.begin() as connection:
                await _apply(connection, MIGRATIONS[::-1], "Down")
                await connection.execute(text("DROP SCHEMA app"))
                await connection.execute(
                    text(f"DROP ROLE {RUNTIME}, {OPERATOR}, app_runtime, app_operator, app_owner")
                )
    finally:
        await admin.dispose()


@dataclass
class FakeWorkOS:
    """Patched in as the transport of every HTTP client of the app."""

    api_key: str
    subject: str = "user_Invited"
    email: str = "invited@example.org"
    email_verified: bool = True
    impersonator: object = None
    # Seconds until a new token runs out. At 0 the next account request renews it.
    lifetime: int = 300
    # Overrides for the claims of new tokens.
    claims: dict[str, object] = field(default_factory=dict[str, object])
    # By the last part of the path: what to answer, or raise, instead.
    trouble: dict[str, httpx.Response | Exception] = field(
        default_factory=dict[str, httpx.Response | Exception]
    )
    # Every answer waits for this.
    reachable: asyncio.Event = field(default_factory=asyncio.Event)
    # Give out a new refresh token with each renewal, and accept only the newest.
    rotates: bool = False
    calls: list[str] = field(default_factory=list[str])
    ended: list[str] = field(default_factory=list[str])
    kid: str = "first"
    _key: rsa.RSAPrivateKey = field(
        default_factory=lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048)
    )
    # The PKCE challenge of each code that was not used yet.
    _codes: dict[str, str] = field(default_factory=dict[str, str])
    _count: int = 0
    _refresh: str = ""

    def __post_init__(self) -> None:
        self.reachable.set()

    def sign_in(self, challenge: str) -> str:
        """The person signs in at WorkOS, which sends this code to the callback."""
        code = f"private-{secrets.token_urlsafe()}"
        self._codes[code] = challenge
        return code

    def _token(self) -> str:
        now = int(time())
        claims = {
            "iss": ISSUER,
            "sub": self.subject,
            "sid": f"session_{self._count}",
            "client_id": CLIENT,
            "iat": now,
            "exp": now + self.lifetime,
            **self.claims,
        }
        return jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": self.kid})

    def _authenticate(self, body: dict[str, str]) -> httpx.Response:
        assert body["client_id"] == CLIENT and body["client_secret"] == self.api_key
        if body["grant_type"] == "authorization_code":
            digest = sha256(body["code_verifier"].encode()).digest()
            expected = urlsafe_b64encode(digest).decode().rstrip("=")
            if self._codes.pop(body["code"], None) != expected:
                return httpx.Response(400, json={"error": "invalid_grant"})
            self._count += 1
            self._refresh = f"refresh-{self._count}"
        else:
            assert body["refresh_token"] == self._refresh
            if self.rotates:
                self._refresh += "x"
        user = dict(
            id=self.subject,
            email=self.email,
            email_verified=self.email_verified,
            first_name="Private",
            last_name=None,
            profile_picture_url=None,
            external_id=None,
            last_sign_in_at=None,
            created_at="2026-12-01T00:00:00Z",
            updated_at="2026-12-01T00:00:00Z",
        )
        return httpx.Response(
            200,
            json=dict(
                user=user,
                access_token=self._token(),
                refresh_token=self._refresh,
                impersonator=self.impersonator,
            ),
        )

    async def answer(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.workos.com"
        step = request.url.path.split("/")[-1]
        self.calls.append(step)
        await self.reachable.wait()
        prepared = self.trouble.get(step)
        if isinstance(prepared, Exception):
            raise prepared
        if prepared:
            return httpx.Response(prepared.status_code, stream=httpx.ByteStream(prepared.content))
        if step == CLIENT:
            public = RSAAlgorithm.to_jwk(self._key.public_key(), as_dict=True)
            answer = httpx.Response(200, json={"keys": [{**public, "kid": self.kid}]})
        elif step == "authenticate":
            answer = self._authenticate(json.loads(request.content))
        else:
            assert request.url.path == "/user_management/sessions/revoke"
            assert request.headers["authorization"] == f"Bearer {self.api_key}"
            self.ended.append(json.loads(request.content)["session_id"])
            answer = httpx.Response(204)
        return httpx.Response(answer.status_code, stream=httpx.ByteStream(answer.content))
