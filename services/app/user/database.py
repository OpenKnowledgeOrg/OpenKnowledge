"""The connection to Postgres. Nothing connects before the first query."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, Self, cast

import google.auth
from google.auth.credentials import Credentials, Scoped, TokenState
from google.auth.transport.requests import Request
from google.cloud.sql.connector import Connector
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from services.app.settings import Settings

type Connect = Callable[..., Awaitable[DBAPIConnection]]

# In milliseconds, kept by the server.
_LIMITS = {
    "statement_timeout": "2000",
    "lock_timeout": "1000",
    "idle_in_transaction_session_timeout": "5000",
}
# For a server that no longer answers, so a little longer than its own limit. SQLAlchemy finishes
# its cleanup even when the request is cancelled, and only this ends a rollback that hangs.
_ANSWER_SECONDS = 2.5


def pool(connect: Connect) -> AsyncEngine:
    async def limited() -> DBAPIConnection:
        return await connect(timeout=3, command_timeout=_ANSWER_SECONDS, server_settings=_LIMITS)

    return create_async_engine(
        "postgresql+asyncpg://",
        async_creator=limited,
        pool_size=3,
        max_overflow=2,
        # As long as a new connection may take, so that others opening theirs refuse nobody.
        pool_timeout=3,
        # An idle instance can lose its connections without noticing.
        pool_pre_ping=True,
        hide_parameters=True,
    )


# Only partly typed in the package.
_find_credentials = cast(
    Callable[..., tuple[Credentials, str | None]],
    google.auth.default,  # pyright: ignore[reportUnknownMemberType]
)
# The connector asks the Admin API with the first and logs in to Postgres with the second.
_ADMIN = "https://www.googleapis.com/auth/sqlservice.admin"
_LOGIN = "https://www.googleapis.com/auth/sqlservice.login"


def _fetch(scope: str) -> Credentials:
    """Ask the metadata server. Blocks, for up to a minute if it does not answer."""
    credentials = _find_credentials(scopes=[scope])[0]
    credentials.refresh(Request())  # pyright: ignore[reportUnknownMemberType]
    return credentials


class _Identity(Credentials, Scoped):
    """What the connector takes for the service's credentials.

    It refreshes them on the event loop, where a slow metadata server would stop every request.
    Here a refresh only takes over the token that was fetched in a thread before.
    """

    def __init__(self, fetched: dict[str, Credentials], scope: str = _ADMIN) -> None:
        super().__init__()
        self._fetched = fetched
        self._scope = scope

    @property
    def requires_scopes(self) -> Literal[False]:
        return False

    def with_scopes(
        self, scopes: Sequence[str], default_scopes: Sequence[str] | None = None
    ) -> Self:
        [scope] = scopes
        return type(self)(self._fetched, scope)

    def refresh(self, request: object) -> None:
        source = self._fetched[self._scope]
        self.token, self.expiry = source.token, source.expiry


class CloudSQL:
    """Over the private address, with the service's IAM identity instead of a password."""

    def __init__(self, config: Settings) -> None:
        assert config.ok_database_instance and config.ok_database_user
        self._instance = config.ok_database_instance
        self._login = {"user": config.ok_database_user, "database": config.ok_database_name}
        self._tokens: dict[str, Credentials] = {}
        self._fetching: asyncio.Task[None] | None = None
        self._connector: Connector | None = None

    async def _fetch_tokens(self) -> None:
        for scope in (_ADMIN, _LOGIN):
            self._tokens[scope] = await asyncio.to_thread(_fetch, scope)

    async def _identify(self) -> None:
        """Return with two tokens that are good for some minutes. They last about an hour."""
        fresh = [token.token_state is TokenState.FRESH for token in self._tokens.values()]
        if len(fresh) == 2 and all(fresh):
            return
        if self._fetching is None or self._fetching.done():
            self._fetching = asyncio.create_task(self._fetch_tokens())
        # Shared and not cancelled with one request, so that at most one thread hangs.
        await asyncio.shield(self._fetching)

    async def connect(self, **options: object) -> DBAPIConnection:
        await self._identify()
        if self._connector is None:
            self._connector = Connector(
                ip_type="private",
                enable_iam_auth=True,
                credentials=_Identity(self._tokens),
                refresh_strategy="lazy",
                loop=asyncio.get_running_loop(),
            )
        connection: DBAPIConnection = await self._connector.connect_async(
            self._instance, "asyncpg", **self._login, **options
        )
        return connection

    async def close(self) -> None:
        if self._connector:
            await self._connector.close_async()
