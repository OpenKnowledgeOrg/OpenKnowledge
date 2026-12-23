"""The connection to Postgres. Nothing connects before the first query."""

import asyncio
from collections.abc import Awaitable, Callable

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


def pool(connect: Connect) -> AsyncEngine:
    async def limited() -> DBAPIConnection:
        return await connect(timeout=3, server_settings=_LIMITS)

    return create_async_engine(
        "postgresql+asyncpg://",
        async_creator=limited,
        pool_size=3,
        max_overflow=2,
        pool_timeout=1,
        # An idle instance can lose its connections without noticing.
        pool_pre_ping=True,
        hide_parameters=True,
    )


class CloudSQL:
    """Over the private address, with the service's IAM identity instead of a password."""

    def __init__(self, config: Settings) -> None:
        assert config.ok_database_instance and config.ok_database_user
        self._instance = config.ok_database_instance
        self._login = {"user": config.ok_database_user, "database": config.ok_database_name}
        self._starting = asyncio.Lock()
        self._connector: Connector | None = None

    async def connect(self, **options: object) -> DBAPIConnection:
        async with self._starting:
            if self._connector is None:
                # In a thread, because looking up the identity of the service blocks.
                self._connector = await asyncio.to_thread(
                    Connector,
                    ip_type="private",
                    enable_iam_auth=True,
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
