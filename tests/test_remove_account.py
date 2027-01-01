"""Removing a person, with a fake WorkOS and the real roles in a real Postgres."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from uuid import uuid4

import httpx
import pytest

from services.app.settings import Settings
from services.app.user import remove_account
from services.app.user.remove_account import remove
from tests.accounts import CLIENT, Database, accounts_database
from tests.test_graph_postgres import socket_directory

LOGIN = "remove_account_login"
KEY = "private-key"
ADDRESS = "person@example.org"
PERSON = "user_Person"
OTHER = "user_Other"
TIME = "2026-12-01T00:00:00Z"
FOLDER = uuid4()


@dataclass
class FakeWorkOS:
    users: dict[str, str] = field(
        default_factory=lambda: {PERSON: ADDRESS, OTHER: "other@example.org"}
    )
    # Address and state. The last one is used by somebody just before we withdraw it.
    invitations: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {
            "invitation_1": ("other@example.org", "pending"),
            "invitation_2": (ADDRESS, "accepted"),
            "invitation_3": ("Person@Example.org", "pending"),
            "invitation_used": (ADDRESS, "pending"),
        }
    )
    down: bool = False
    # Somebody accepts an invitation while the check at the end lists them.
    accepted_late: bool = False

    def _user(self, key: str) -> dict[str, object]:
        unused = ("first_name", "last_name", "profile_picture_url", "external_id")
        return {
            **dict.fromkeys((*unused, "last_sign_in_at")),
            **dict(id=key, email=self.users[key], email_verified=True),
            **dict(created_at=TIME, updated_at=TIME),
        }

    def _invitation(self, key: str) -> dict[str, object]:
        email, state = self.invitations[key]
        unused = ("accepted_at", "revoked_at", "organization_id", "inviter_user_id")
        return {
            **dict.fromkeys((*unused, "accepted_user_id", "role_slug")),
            **dict(object="invitation", id=key, email=email, state=state, token="private"),
            **dict(accept_invitation_url="private", expires_at=TIME),
            **dict(created_at=TIME, updated_at=TIME),
        }

    def _answer(self, request: httpx.Request) -> tuple[int, object]:
        query = request.url.params
        match request.method, request.url.path.split("/")[2:]:
            case "GET", ["users"]:
                found = [self._user(key) for key in self.users if self.users[key] == query["email"]]
                return 200, {"data": found, "list_metadata": {"before": None, "after": None}}
            case "GET", ["users", key] if key in self.users:
                return 200, self._user(key)
            case "DELETE", ["users", key] if key in self.users:
                del self.users[key]
                return 204, None
            case "GET", ["invitations"]:
                if self.accepted_late and PERSON not in self.users:
                    self.users["user_Late"] = ADDRESS
                # One on each page.
                keys = list(self.invitations)
                at = keys.index(query["after"]) + 1 if "after" in query else 0
                after = keys[at] if at + 1 < len(keys) else None
                page = {"before": None, "after": after}
                return 200, {"data": [self._invitation(keys[at])], "list_metadata": page}
            case "POST", ["invitations", key, "revoke"]:
                email, state = self.invitations[key]
                assert state == "pending"
                used = key == "invitation_used"
                self.invitations[key] = (email, "accepted" if used else "revoked")
                return (400, {"message": "used"}) if used else (200, self._invitation(key))
            case _:
                return 404, {"message": "Not found"}

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("down")
        assert request.url.host == "api.workos.com"
        assert request.headers["authorization"] == f"Bearer {KEY}"
        status, body = self._answer(request)
        content = b"" if body is None else httpx.Response(200, json=body).content
        return httpx.Response(status, stream=httpx.ByteStream(content))


async def everything(database: Database) -> dict[str, list[str]]:
    """Return every row of every table."""
    tables = await database.run("""
        SELECT format('%I.%I', schemaname, tablename) FROM pg_tables
        WHERE schemaname IN ('app', 'feedback')
    """)
    return {
        table: [row for (row,) in await database.run(f"SELECT t::text FROM {table} t ORDER BY 1")]
        for (table,) in tables
    }


async def add_person(database: Database, subject: str, address: str) -> None:
    await database.run(
        "INSERT INTO app.accounts (issuer, subject) VALUES ('issuer', :subject)", subject=subject
    )
    for sql in (
        "app.saved_papers (account_id, paper_id, citation) SELECT id, '7', '{}'",
        "app.library_folders (account_id, id, name, colour) SELECT id, :id, 'Folder', 'red'",
        "app.folder_papers (account_id, folder_id, paper_id) SELECT id, :id, '7'",
        "app.saved_searches (account_id, id, name, request) SELECT id, :id, 'Search', '{}'",
        "app.zotero_connections (account_id) SELECT id",
        "app.zotero_objects (account_id, user_id, paper_id, note, object_key)"
        " SELECT id, 42, '7', false, 'ABCD2345'",
        "feedback.entries (id, app, kind, message, account) SELECT :id, 'a', 'k', 'linked', id",
    ):
        values: dict[str, object] = {"subject": subject}
        if ":id" in sql:
            # One folder for the first two, and a new entry for the last.
            values["id"] = uuid4() if "feedback" in sql else FOLDER
        await database.run(
            f"INSERT INTO {sql} FROM app.accounts WHERE subject = :subject", **values
        )
    await database.run(
        "INSERT INTO feedback.entries (id, app, kind, message, email)"
        " VALUES (:id, 'a', 'k', 'typed', :address)",
        id=uuid4(),
        address=address,
    )


@dataclass
class World:
    workos: FakeWorkOS
    database: Database
    # Every row before the person came, and with them.
    without: dict[str, list[str]]
    full: dict[str, list[str]]


@pytest.fixture
async def world(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[World]:
    for name in (*(name.upper() for name in Settings.model_fields), "PGPORT", "PGSSLMODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in dict(
        PGHOST=socket_directory(),
        PGDATABASE="ok_graph_test",
        PGUSER=LOGIN,
        PGPASSWORD="private-password",
        WORKOS_CLIENT_ID=CLIENT,
        WORKOS_API_KEY=KEY,
    ).items():
        monkeypatch.setenv(name, value)
    workos = FakeWorkOS()

    async def answer(_: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        return await workos.handle(request)

    async def no_wait(_: float) -> None:
        assert PERSON not in workos.users

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    monkeypatch.setattr(remove_account, "sleep", no_wait)
    async with accounts_database() as database:
        await database.run(f"CREATE ROLE {LOGIN} LOGIN IN ROLE app_operator, feedback_reader")
        try:
            await add_person(database, OTHER, "other@example.org")
            without = await everything(database)
            # A new table needs a row above, which proves that it goes with the person. Ended
            # sessions name nobody.
            assert {table for table in without if not without[table]} == {"app.ended_sessions"}
            await add_person(database, PERSON, "Person@Example.ORG")
            yield World(workos, database, without, await everything(database))
        finally:
            await database.run(f"DROP ROLE {LOGIN}")


def confirm(_: str) -> str:
    return ADDRESS


async def test_removes_one_person_and_nobody_else(
    world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    await remove("Person@example.org", None, confirm)
    assert await everything(world.database) == world.without
    assert world.workos.users == {OTHER: "other@example.org"}
    states = [state for _, state in world.workos.invitations.values()]
    assert states == ["pending", "accepted", "revoked", "accepted"]
    printed = capsys.readouterr().out
    assert PERSON in printed and "withdrawn: 1\n" in printed and "private" not in printed
    # Again, for somebody who is gone.
    await remove(ADDRESS, PERSON, lambda _: PERSON)


@pytest.mark.parametrize(
    "trouble", ["confirmation", "WorkOS", "role", "user ID", "unknown ID", "Staging"]
)
async def test_stops_before_any_change(
    world: World, trouble: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if trouble == "role":
        await world.database.run(f"REVOKE feedback_reader FROM {LOGIN}")
    if trouble == "Staging":
        monkeypatch.setenv("WORKOS_API_KEY", "sk_test_private")
    if trouble == "unknown ID":
        # The address says nothing about an ID that WorkOS no longer has.
        world.workos.users.clear()
    # A Staging key is refused before any request.
    world.workos.down = trouble in ("WorkOS", "Staging")
    users, invitations = dict(world.workos.users), dict(world.workos.invitations)
    answer = "other@example.org" if trouble == "confirmation" else ADDRESS
    with pytest.raises(SystemExit) as stopped:
        await remove(ADDRESS, OTHER if "ID" in trouble else None, lambda _: answer)
    expected = {
        "confirmation": "Nothing was changed",
        "WorkOS": "WorkOSConnectionError",
        "role": "permission denied to set role",
        "user ID": "Not exactly one",
        "unknown ID": "The user ID is different. Nothing was changed",
        "Staging": "for WorkOS Staging",
    }
    assert expected[trouble] in str(stopped.value)
    assert await everything(world.database) == world.full
    assert (world.workos.users, world.workos.invitations) == (users, invitations)


async def test_notices_an_invitation_accepted_during_the_run(world: World) -> None:
    world.workos.accepted_late = True
    with pytest.raises(SystemExit, match="NOT FINISHED, still there: 1 WorkOS user"):
        await remove(ADDRESS, None, confirm)


async def test_a_second_run_finishes(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def lose_database(_: float) -> None:
        await world.database.run(f"ALTER ROLE {LOGIN} NOLOGIN")

    with monkeypatch.context() as patch:
        patch.setattr(remove_account, "sleep", lose_database)
        with pytest.raises(SystemExit, match="NOT FINISHED"):
            await remove(ADDRESS, None, confirm)
    assert f"--user-id {PERSON}" in capsys.readouterr().out
    assert PERSON not in world.workos.users
    assert await everything(world.database) == world.full

    await world.database.run(f"ALTER ROLE {LOGIN} LOGIN")
    # Without the ID it can only delete the feedback with the address.
    with pytest.raises(SystemExit, match="NOT CHECKED: the account row"):
        await remove(ADDRESS, None, confirm)
    assert len((await everything(world.database))["app.accounts"]) == 2
    await remove(ADDRESS, PERSON, lambda _: PERSON)
    assert await everything(world.database) == world.without
