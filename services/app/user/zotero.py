"""Short transactions. A lease outlives the request deadline, including across instances."""

import secrets
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from uuid import UUID, uuid4

from cryptography.fernet import InvalidToken, MultiFernet
from pydantic import SecretStr
from sqlalchemy import Row, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from services.app.zotero.client import Credentials, Temporary, Zotero
from services.problem import Problem


@contextmanager
def database_errors() -> Generator[None]:
    try:
        yield
    except SQLAlchemyError:
        raise Problem(503, "accounts_unavailable") from None


class Store:
    def __init__(self, engine: AsyncEngine, account: UUID, cipher: MultiFernet) -> None:
        self.engine = engine
        self.account = account
        self.cipher = cipher
        self.lease = uuid4()
        self.temp: Temporary | None = None
        self.persistent = False
        self.remaining = False

    async def _one(self, sql: str, **params: object) -> Row[Any] | None:
        async with self.engine.begin() as c:
            return (await c.execute(text(sql), dict(a=self.account, **params))).one_or_none()

    async def disconnect(self, connection: UUID | None) -> Credentials | None:
        temp = self.temp
        if temp and connection is not None and temp.generation != connection:
            temp = None
        row = await self._one(
            """
            DELETE FROM app.zotero_connections WHERE account_id=:a
            AND (CAST(:generation AS uuid) IS NULL OR generation=:generation) RETURNING *
            """,
            generation=temp.generation if temp else connection,
        )
        if connection is not None and not row and not temp:
            raise Problem(409, "zotero_connection_changed")
        if temp:
            if not row:
                self.remaining = bool(
                    await self._one("""
                    SELECT 1 FROM app.zotero_connections WHERE account_id=:a AND sealed IS NOT NULL
                    """)
                )
            return Credentials(user=temp.user, key=SecretStr(temp.key))
        if row and row.sealed:
            try:
                return self.open(row)
            except Problem:
                # A damaged or copied row must be removable too.
                pass
        return None

    async def start(self, attempt: UUID) -> None:
        row = await self._one(
            """
            INSERT INTO app.zotero_connections AS z (account_id, attempt) VALUES (:a,:id)
            ON CONFLICT (account_id) DO UPDATE SET attempt=:id WHERE z.sealed IS NULL
            RETURNING account_id""",
            id=attempt,
        )
        if not row:
            raise Problem(409, "zotero_connected")

    async def consume(self, attempt: UUID) -> None:
        row = await self._one(
            """
            UPDATE app.zotero_connections SET attempt=:id WHERE account_id=:a
            AND attempt=:attempt AND sealed IS NULL RETURNING account_id""",
            id=self.lease,
            attempt=attempt,
        )
        if not row:
            raise Problem(409, "zotero_expired")

    def seal(self, credentials: Credentials) -> bytes:
        return self.cipher.encrypt(
            self.account.bytes
            + credentials.user.to_bytes(8)
            + credentials.key.get_secret_value().encode()
        )

    def open(self, row: Row[Any]) -> Credentials:
        try:
            raw = self.cipher.decrypt(row.sealed)
            if raw[:24] == self.account.bytes + row.user_id.to_bytes(8):
                return Credentials(user=row.user_id, key=SecretStr(raw[24:].decode()))
        except (InvalidToken, ValueError, OverflowError):
            pass
        raise Problem(409, "zotero_reconnect")

    async def finish(self, credentials: Credentials | None, wait: int) -> None:
        row = await self._one(
            """
            UPDATE app.zotero_connections SET user_id=:u,sealed=:key,
            attempt=NULL,generation=:id,retry_at=now()+:wait * interval '1 second'
            WHERE account_id=:a AND attempt=:id AND coalesce(busy_until,now())<=now()
            RETURNING account_id""",
            u=credentials.user if credentials else None,
            key=self.seal(credentials) if credentials else None,
            id=self.lease,
            wait=wait,
        )
        if not row:
            raise Problem(409, "zotero_expired")

    @asynccontextmanager
    async def connected(self, client: Zotero) -> AsyncGenerator[tuple[int, UUID]]:
        row = await self._one(
            """
            UPDATE app.zotero_connections SET lease=:id,busy_until=now()+interval '45 seconds'
            WHERE account_id=:a AND generation IS NOT NULL AND COALESCE(busy_until,now())<=now()
            RETURNING *,ceil(extract(epoch FROM retry_at-now())) AS delay""",
            id=self.lease,
        )
        if not row:
            if await self._one(
                "SELECT 1 FROM app.zotero_connections WHERE account_id=:a AND busy_until>now()"
            ):
                raise Problem(409, "zotero_busy")
            if self.temp:
                error = Problem(409, "zotero_reconnect")
                error.connection = self.temp.generation
                raise error
            raise Problem(409, "zotero_disconnected")
        try:
            if row.delay and row.delay > 0:
                raise Problem(429, "zotero_backoff", retry_after=int(row.delay))
            if row.sealed and not self.temp:
                self.persistent = True
                client.credentials = self.open(row)
            elif not row.sealed and self.temp and self.temp.generation == row.generation:
                client.credentials = Credentials(user=self.temp.user, key=SecretStr(self.temp.key))
            else:
                raise Problem(409, "zotero_reconnect" if self.temp else "zotero_disconnected")
            await client.check()
            yield client.credentials.user, row.generation
        except Problem as error:
            if error.code in {"zotero_reconnect", "zotero_denied", "zotero_permissions"}:
                # A stale cookie must never offer to disconnect its replacement.
                error.connection = self.temp.generation if self.temp else row.generation
            raise
        finally:
            await self._one(
                """
                UPDATE app.zotero_connections SET lease=NULL,busy_until=NULL,
                retry_at=greatest(retry_at,now()+:wait * interval '1 second'),
                sealed=coalesce(:key,sealed)
                WHERE account_id=:a AND lease=:id RETURNING account_id""",
                wait=client.wait,
                id=self.lease,
                key=self.seal(client.credentials) if row.sealed and client.credentials else None,
            )

    async def reserve(self, user: int, papers: list[str], note: bool) -> list[Row[Any]]:
        keys = [
            "".join(secrets.choice("23456789ABCDEFGHIJKLMNPQRSTUVWXYZ") for _ in range(8))
            for _ in papers
        ]
        params = dict(a=self.account, u=user, papers=papers, note=note, keys=keys)
        async with self.engine.begin() as c:
            await c.execute(
                text("""
                INSERT INTO app.zotero_objects(account_id,user_id,paper_id,note,object_key)
                SELECT :a,:u,p,:note,k
                FROM unnest(CAST(:papers AS text[]),CAST(:keys AS text[])) t(p,k)
                ON CONFLICT (account_id,user_id,paper_id,note) DO NOTHING"""),
                params,
            )
            return list(
                await c.execute(
                    text("""
                SELECT paper_id,object_key,state FROM app.zotero_objects
                WHERE account_id=:a AND user_id=:u AND note=:note AND paper_id=ANY(:papers)
                """),
                    params,
                )
            )

    async def mark(self, user: int, keys: list[str], state: str) -> None:
        async with self.engine.begin() as c:
            if not await c.scalar(
                text("""
                SELECT 1 FROM app.zotero_connections WHERE account_id=:a AND lease=:id
                AND busy_until>now() FOR UPDATE"""),
                dict(a=self.account, id=self.lease),
            ):
                raise Problem(409, "zotero_disconnected")
            if keys:
                await c.execute(
                    text("""
                    UPDATE app.zotero_objects SET state=:state
                    WHERE account_id=:a AND user_id=:u AND object_key=ANY(:keys)
                    """),
                    dict(a=self.account, u=user, keys=keys, state=state),
                )
