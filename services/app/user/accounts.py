"""Our own accounts. Schema and rights are in migrations/postgres."""

from sqlalchemy import Row, text
from sqlalchemy.ext.asyncio import AsyncEngine

from services.app.user.identity import Account, Person

_ACCOUNT = "id, status, introduced_at IS NOT NULL AS introduced"


def _account(row: Row[*tuple[object, ...]]) -> Account:
    return Account.model_validate(row, from_attributes=True)


class Accounts:
    def __init__(self, engine: AsyncEngine, issuer: str) -> None:
        self._engine = engine
        self._issuer = issuer

    async def find(self, subject: str) -> Account | None:
        async with self._engine.connect() as connection:
            found = await connection.execute(
                text(f"""
                    SELECT {_ACCOUNT} FROM app.accounts
                    WHERE issuer = :issuer AND subject = :subject
                """),
                {"issuer": self._issuer, "subject": subject},
            )
            row = found.one_or_none()
        return None if row is None else _account(row)

    async def sign_in(self, person: Person) -> Account:
        """Create or update the account, and activate it if this address was invited."""
        async with self._engine.begin() as connection:
            # Also locks the row, so that a decision about the account waits or came first.
            signed_in = await connection.execute(
                text(f"""
                    INSERT INTO app.accounts (issuer, subject, email)
                    VALUES (:issuer, :subject, lower(btrim(:email)))
                    ON CONFLICT (issuer, subject)
                    DO UPDATE SET email = excluded.email, signed_in_at = now()
                    RETURNING {_ACCOUNT}
                """),
                {"issuer": self._issuer, "subject": person.subject, "email": person.email},
            )
            account = _account(signed_in.one())
            if account.status != "pending" or not person.email_verified:
                return account
            accepted = await connection.execute(
                text("""
                    UPDATE app.invites SET accepted_at = now(), account_id = :id
                    WHERE email = lower(btrim(:email)) AND expires_at > now()
                      AND accepted_at IS NULL AND withdrawn_at IS NULL
                    RETURNING id
                """),
                {"id": account.id, "email": person.email},
            )
            if accepted.one_or_none() is None:
                return account
            activated = await connection.execute(
                text(f"""
                    UPDATE app.accounts
                    SET status = 'active', status_at = now(), status_by = 'invite'
                    WHERE id = :id RETURNING {_ACCOUNT}
                """),
                {"id": account.id},
            )
            return _account(activated.one())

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
