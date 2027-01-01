"""Delete everything about one person, see "Who has an account" in services/README.md.

Run by the team, never by the app: python -m services.app.user.remove_account person@example.org
"""

import argparse
import asyncio
import re
import sys
from asyncio import sleep
from collections.abc import Callable
from typing import cast

import asyncpg  # pyright: ignore[reportMissingTypeStubs]
import httpx
from sqlalchemy import NullPool, text
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from workos import AsyncWorkOSClient, BadRequestError, NotFoundError, WorkOSError
from workos.user_management import AsyncUserManagement

from services.app.settings import Settings
from services.app.user.database import Connect

# A sign-in that is still running could create the account row again.
_WAIT_SECONDS = 30
# The role that may delete from it, and the rows of one person.
_ACCOUNT = ("app_operator", "app.accounts WHERE subject = :value")
_FEEDBACK = ("feedback_reader", "feedback.entries WHERE lower(email) = lower(:value)")

# The package has no types.
_open = cast(Connect, asyncpg.connect)  # pyright: ignore[reportUnknownMemberType]


async def _connect() -> DBAPIConnection:
    # Takes the rest from the PG* variables.
    return await _open(timeout=10, command_timeout=30, server_settings={"lock_timeout": "10000"})


async def _run(engine: AsyncEngine, role: str, sql: str, value: str) -> int:
    async with engine.begin() as connection:
        await connection.execute(text(f"SET LOCAL ROLE {role}"))
        return (await connection.execute(text(sql), {"value": value})).scalar_one()


async def _count(engine: AsyncEngine, rows: tuple[str, str], value: str) -> int:
    return await _run(engine, rows[0], f"SELECT count(*) FROM {rows[1]}", value)


async def _delete(engine: AsyncEngine, rows: tuple[str, str], value: str) -> int:
    sql = f"WITH gone AS (DELETE FROM {rows[1]} RETURNING 1) SELECT count(*) FROM gone"
    return await _run(engine, rows[0], sql, value)


async def _users(users: AsyncUserManagement, address: str, user_id: str | None) -> dict[str, str]:
    """Return the ID and address of every user with this address or ID."""
    page = await users.list_users(email=address, limit=100)
    found = {user.id: user.email async for user in page.auto_paging_iter()}
    if user_id:
        try:
            found[user_id] = (await users.get_user(user_id)).email
        except NotFoundError:
            pass
    return found


async def _find_user(users: AsyncUserManagement, address: str, user_id: str | None) -> str | None:
    """Return the ID of the only user with this address, if there is one."""
    found = await _users(users, address, user_id)
    if not found:
        return None
    [(known, email), *others] = found.items()
    if others or email.lower() != address or known != (user_id or known):
        sys.exit(f"Stopped. Not exactly one matching WorkOS user: {', '.join(found)}")
    return known


async def _open_invitations(users: AsyncUserManagement, address: str) -> list[str]:
    # Compared here, because WorkOS does not say whether its own filter ignores case.
    page = await users.list_invitations(limit=100)
    return [
        invitation.id
        async for invitation in page.auto_paging_iter()
        if invitation.state == "pending" and invitation.email.lower() == address
    ]


async def _remove(
    users: AsyncUserManagement,
    engine: AsyncEngine,
    client_id: str,
    address: str,
    user_id: str | None,
    ask: Callable[[str], str],
) -> None:
    # Reads everything once, so that a wrong key, password or role fails before any change.
    known = await _find_user(users, address, user_id)
    subject = user_id or known
    invitations = await _open_invitations(users, address)
    accounts = await _count(engine, _ACCOUNT, subject or "")
    await _count(engine, _FEEDBACK, address)
    async with engine.connect() as connection:
        sql = "SELECT current_database(), coalesce(host(inet_server_addr()), 'local socket')"
        database, server = (await connection.execute(text(sql))).one()

    print(f"Address:          {address}")
    print(f"WorkOS user:      {subject or 'none'}{'' if known else ' (not in WorkOS)'}")
    print(f"Open invitations: {len(invitations)}")
    print(f"Account row:      {'yes' if accounts else 'none'}")
    print(f"WorkOS client:    {client_id}")
    print(f"Database:         {database} on {server}")
    if user_id and not known:
        print("WorkOS has no user with this ID, so nothing shows that it belongs to the address.")
        if ask("Type the user ID again to delete all of this: ").strip() != user_id:
            sys.exit("The user ID is different. Nothing was changed.")
    elif ask("Type the address again to delete all of this: ").strip().lower() != address:
        sys.exit("The address is different. Nothing was changed.")

    withdrawn = 0
    for invitation in invitations:
        try:
            await users.revoke_invitation(invitation)
            withdrawn += 1
        except (BadRequestError, NotFoundError):
            pass  # No longer pending. The check at the end finds it otherwise.
    if known:
        print(f"If this stops from here on, run it again with --user-id {known}")
        try:
            await users.delete_user(known)
        except NotFoundError:
            pass
    if subject:
        print(f"Waiting {_WAIT_SECONDS} seconds for sign-ins that are still running ...")
        await sleep(_WAIT_SECONDS)
        accounts = await _delete(engine, _ACCOUNT, subject)
    feedback = await _delete(engine, _FEEDBACK, address)

    left = {
        # Before the user, because an invitation that is accepted in between creates one.
        "open invitations": len(await _open_invitations(users, address)),
        "WorkOS user": len(await _users(users, address, subject)),
        "account row": await _count(engine, _ACCOUNT, subject or ""),
        "feedback with this address": await _count(engine, _FEEDBACK, address),
    }
    print("Deleted:")
    print(f"  WorkOS users: {int(known is not None)}")
    print(f"  Account rows: {accounts} (with library, Zotero connection and linked feedback)")
    print(f"  Feedback with this address: {feedback}")
    print(f"Invitations withdrawn: {withdrawn}")
    print("Expires by itself: database backups after about 8 days, logs after up to 31 days.")
    problems: list[str] = []
    if not subject:
        problems.append(
            "NOT CHECKED: the account row, because WorkOS has no user with this address.\n"
            "  If there was one, run it again with --user-id."
        )
    if any(left.values()):
        found = ", ".join(f"{count} {what}" for what, count in left.items() if count)
        problems.append(f"NOT FINISHED, still there: {found}. Run it again.")
    if problems:
        sys.exit("\n".join(problems))


async def remove(address: str, user_id: str | None, ask: Callable[[str], str] = input) -> None:
    """Exit with a message if anything fails or is left."""
    address = address.strip().lower()
    engine = create_async_engine(
        "postgresql+asyncpg://", async_creator=_connect, poolclass=NullPool, hide_parameters=True
    )
    try:
        config = Settings()
        if not (config.workos_client_id and config.workos_api_key):
            sys.exit("Set WORKOS_CLIENT_ID and WORKOS_API_KEY.")
        # The key alone decides the environment.
        if config.workos_api_key.get_secret_value().startswith("sk_test_"):
            sys.exit("WORKOS_API_KEY is for WorkOS Staging, not for the live app.")
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as http:
            # Named in full, because the SDK would otherwise read more environment variables.
            users = AsyncWorkOSClient(
                api_key=config.workos_api_key.get_secret_value(),
                client_id=config.workos_client_id,
                base_url="https://api.workos.com/",
                request_timeout=3,
                max_retries=0,
                http_client=http,
            ).user_management
            await _remove(users, engine, config.workos_client_id, address, user_id, ask)
    except Exception as error:
        # What WorkOS answers is not ours to print.
        detail = "" if isinstance(error, WorkOSError) else f": {error}"
        sys.exit(f"NOT FINISHED, {type(error).__name__}{detail}")
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete everything about one person.")
    parser.add_argument("address", help="the person's email address")
    parser.add_argument("--user-id", help="user_..., if WorkOS no longer has the user")
    options = parser.parse_args()
    if options.user_id is not None and not re.fullmatch(r"user_[a-zA-Z0-9]+", options.user_id):
        parser.error("--user-id must look like user_...")
    asyncio.run(remove(options.address, options.user_id))


if __name__ == "__main__":
    main()
