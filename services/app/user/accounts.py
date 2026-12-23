"""Our own accounts. Schema and rights are in migrations/postgres."""

from sqlalchemy import Row, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from services.app.user.identity import Account, Grant, Person
from services.problem import Problem

_ACCOUNT = "id, status, introduced_at IS NOT NULL AS introduced"
# Lowers only A to Z. Other rules turn some foreign letters into plain ones, so that one person's
# address matches another's.
_ADDRESS = 'lower(btrim(:email) COLLATE "C")'
_NOT_ENDED = """
    NOT EXISTS (SELECT 1 FROM app.ended_sessions WHERE issuer = :issuer AND sid = :sid)
"""


def _account(row: Row[*tuple[object, ...]]) -> Account:
    return Account.model_validate(row, from_attributes=True)


class Accounts:
    def __init__(self, engine: AsyncEngine, issuer: str) -> None:
        self._engine = engine
        self._issuer = issuer

    async def find(self, grant: Grant) -> Account | None:
        """Return the account, or None as well if this session was signed out."""
        async with self._engine.connect() as connection:
            found = await connection.execute(
                text(f"""
                    SELECT {_ACCOUNT} FROM app.accounts
                    WHERE issuer = :issuer AND subject = :subject AND {_NOT_ENDED}
                """),
                {"issuer": self._issuer, "subject": grant.subject, "sid": grant.sid},
            )
            row = found.one_or_none()
        return None if row is None else _account(row)

    async def end_session(self, grant: Grant) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                text("SELECT app.end_session(:issuer, :sid)"),
                {"issuer": self._issuer, "sid": grant.sid},
            )

    async def sign_in(self, person: Person, sid: str) -> Account | None:
        """Create or update the account, and activate it if this address was invited.

        Changes nothing and returns None if this session was signed out.
        """
        async with self._engine.begin() as connection:
            # Also locks the row, so that a decision about the account waits or came first.
            try:
                signed_in = await connection.execute(
                    text(f"""
                        INSERT INTO app.accounts AS known (issuer, subject, email, email_verified)
                        SELECT :issuer, :subject, {_ADDRESS}, :verified WHERE {_NOT_ENDED}
                        ON CONFLICT (issuer, subject) DO UPDATE SET
                            signed_in_at = now(),
                            -- An address that is not verified never replaces one that is.
                            email = CASE WHEN known.email_verified AND NOT excluded.email_verified
                                THEN known.email ELSE excluded.email END,
                            email_verified = known.email_verified OR excluded.email_verified
                        RETURNING {_ACCOUNT}
                    """),
                    {
                        "issuer": self._issuer,
                        "subject": person.subject,
                        "email": person.email,
                        "verified": person.email_verified,
                        "sid": sid,
                    },
                )
            except IntegrityError:
                # Only the form of app.address can refuse this row.
                raise Problem(401, "signed_out") from None
            row = signed_in.one_or_none()
            if row is None:
                return None
            account = _account(row)
            if account.status != "pending" or not person.email_verified:
                return account
            accepted = await connection.execute(
                text("SELECT app.accept_invite(:id)"), {"id": account.id}
            )
            if accepted.scalar_one():
                return account.model_copy(update={"status": "active"})
            return account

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
