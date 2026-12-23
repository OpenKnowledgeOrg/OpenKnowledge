"""Our own accounts. Schema and rights are in migrations/postgres."""

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from services.app.user.identity import Account, Grant

_ACCOUNT = "id, introduced_at IS NOT NULL AS introduced"
_NOT_ENDED = """
    NOT EXISTS (SELECT 1 FROM app.ended_sessions WHERE issuer = :issuer AND sid = :sid)
"""


class Accounts:
    def __init__(self, engine: AsyncEngine, issuer: str) -> None:
        self._engine = engine
        self._issuer = issuer

    async def _account(self, sql: str, grant: Grant) -> Account | None:
        async with self._engine.begin() as connection:
            result = await connection.execute(
                text(sql), {"issuer": self._issuer, "subject": grant.subject, "sid": grant.sid}
            )
            row = result.one_or_none()
        return None if row is None else Account.model_validate(row, from_attributes=True)

    async def find(self, grant: Grant) -> Account | None:
        """Return the account, or None as well if this session was signed out."""
        return await self._account(
            f"""
                SELECT {_ACCOUNT} FROM app.accounts
                WHERE issuer = :issuer AND subject = :subject AND {_NOT_ENDED}
            """,
            grant,
        )

    async def sign_in(self, grant: Grant) -> Account | None:
        """Create or update the account.

        Changes nothing and returns None if this session was signed out.
        """
        return await self._account(
            f"""
                INSERT INTO app.accounts (issuer, subject)
                SELECT :issuer, :subject WHERE {_NOT_ENDED}
                ON CONFLICT (issuer, subject) DO UPDATE SET signed_in_at = now()
                RETURNING {_ACCOUNT}
            """,
            grant,
        )

    async def end_session(self, grant: Grant) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                text("SELECT app.end_session(:issuer, :sid)"),
                {"issuer": self._issuer, "sid": grant.sid},
            )

    async def close_introduction(self, account: Account) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                text("""
                    UPDATE app.accounts SET introduced_at = now()
                    WHERE id = :id AND introduced_at IS NULL
                """),
                {"id": account.id},
            )

    async def close(self) -> None:
        await self._engine.dispose()
