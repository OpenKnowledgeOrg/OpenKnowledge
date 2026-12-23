"""Our own accounts. Schema and rights are in migrations/postgres."""

from sqlalchemy import Row, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from services.app.user.identity import Account, Person
from services.problem import Problem

_ACCOUNT = "id, status, introduced_at IS NOT NULL AS introduced"
# Lowers only A to Z. Other rules turn some foreign letters into plain ones, so that one person's
# address matches another's.
_ADDRESS = 'lower(btrim(:email) COLLATE "C")'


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
            try:
                signed_in = await connection.execute(
                    text(f"""
                        INSERT INTO app.accounts AS known (issuer, subject, email, email_verified)
                        VALUES (:issuer, :subject, {_ADDRESS}, :verified)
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
                    },
                )
            except IntegrityError:
                # Only the form of app.address can refuse this row.
                raise Problem(401, "signed_out") from None
            account = _account(signed_in.one())
            if account.status != "pending" or not person.email_verified:
                return account
            accepted = await connection.execute(
                text(f"""
                    UPDATE app.invites SET accepted_at = now(), account_id = :id
                    WHERE email = {_ADDRESS} AND expires_at > now()
                      AND accepted_at IS NULL AND withdrawn_at IS NULL
                    RETURNING id
                """),
                {"id": account.id, "email": person.email},
            )
            if accepted.one_or_none() is None:
                return account
            activated = await connection.execute(
                text(f"""
                    UPDATE app.accounts SET status = 'active', status_by = 'invite'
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
