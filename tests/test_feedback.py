"""Feedback from any visitor, with migration 00005 in a real Postgres."""

import asyncio
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from services.app import feedback
from services.app.ingress import CLIENT_IP_HEADER, EDGE_SECRET_HEADER
from services.app.main import create_app
from services.app.settings import Settings
from services.app.user.database import pool
from services.observability import logger
from tests import test_user_access as access
from tests.accounts import ORIGIN, Database, accounts_database, login_settings
from tests.test_graph_postgres import connect
from tests.test_user_access import LOGOUT, SESSION_COOKIE, Hosted

FEEDBACK = "/api/v1/feedback"
EDGE_SECRET = secrets.token_urlsafe(32)
ENTRY = {
    "app": "openknowledge",
    "kind": "paper_data",
    "message": "private-message",
    "page": "/",
    "context": {"Paper ID": "42", "title": "private-title"},
    "email": "private@example.org",
}
ENTRIES = "SELECT message FROM feedback.entries ORDER BY created_at"


# The app with login, a fake WorkOS and a real Postgres.
hosted = access.hosted


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    for name, value in login_settings().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)


@pytest.fixture
async def database(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[FastAPI, Database]]:
    monkeypatch.setenv("OK_FEEDBACK", "true")
    async with accounts_database() as database:
        app = create_app(connect=database.connect)
        async with app.router.lifespan_context(app):
            yield app, database


def visitor(app: FastAPI, origin: str = ORIGIN) -> httpx.AsyncClient:
    """A browser without a session, through the edge."""
    headers = {CLIENT_IP_HEADER: "192.0.2.1", EDGE_SECRET_HEADER: EDGE_SECRET, "Origin": origin}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers=headers
    )


async def until(check: Callable[[], Awaitable[bool]]) -> None:
    """Wait for something that happens in the background."""
    for _ in range(200):
        if await check():
            return
        await asyncio.sleep(0.05)
    pytest.fail("did not happen within 10 seconds")


async def test_anyone_sends_feedback_that_the_app_cannot_read_back(
    database: tuple[FastAPI, Database],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, db = database
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    entry = {"id": str(uuid4()), **ENTRY}
    async with visitor(app) as browser:
        assert (await browser.get("/api/v1/session")).json()["feedback"] is True
        for _ in range(2):
            sent = await browser.post(FEEDBACK, json=entry)
            assert sent.status_code == 201
            assert sent.json() == {"id": entry["id"]}
        assert (await browser.get(f"{FEEDBACK}/widget.js")).status_code == 404
        elsewhere = visitor(app, "https://elsewhere.example")
        async with elsewhere:
            refused = await elsewhere.post(FEEDBACK, json={**ENTRY, "message": "elsewhere"})
            assert refused.status_code == 403
    rows = await db.run("SELECT kind, message, page, context, email FROM feedback.entries")
    assert [tuple(row) for row in rows] == [
        ("paper_data", "private-message", "/", ENTRY["context"], "private@example.org")
    ]
    runtime = pool(db.connect)
    try:
        for sql in (
            "SELECT message FROM feedback.entries",
            "UPDATE feedback.entries SET kind = 'x'",
        ):
            with pytest.raises(DBAPIError, match="permission denied"):
                async with runtime.begin() as connection:
                    await connection.execute(text(sql))
    finally:
        await runtime.dispose()
    # One line per request, with its status but nothing of what was sent.
    assert [json.loads(line)["status"] for line in caplog.messages] == [200, 201, 201, 404, 403]
    assert "private" not in caplog.text


async def test_rejected_feedback_logs_only_the_constraint_and_code(
    database: tuple[FastAPI, Database],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, db = database
    await db.run("ALTER TABLE feedback.entries ADD CONSTRAINT reject_entry CHECK (false)")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with visitor(app) as browser:
        refused = await browser.post(FEEDBACK, json=ENTRY)
    assert refused.status_code == 503
    [event] = [json.loads(r.getMessage()) for r in caplog.records if r.name == logger.name]
    assert event["route"] == FEEDBACK and event["request_id"] == refused.headers["X-Request-ID"]
    assert event["sqlstate"] == "23514" and event["constraint"] == "reject_entry"
    assert "private" not in caplog.text + refused.text


async def test_feedback_is_off_by_default() -> None:
    async with visitor(create_app()) as browser:
        assert (await browser.get("/api/v1/session")).json()["feedback"] is False
        assert (await browser.post(FEEDBACK, json=ENTRY)).status_code == 404


async def test_expired_entries_go_without_new_feedback_while_the_form_is_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with accounts_database() as db:

        async def store(message: str, days: int) -> None:
            await db.run(
                "INSERT INTO feedback.entries (id, app, kind, message, email, created_at) VALUES"
                " (gen_random_uuid(), 'openknowledge', 'idea', :message, 'private@example.org',"
                " now() - make_interval(days => :days))",
                message=message,
                days=days,
            )

        async def purged() -> bool:
            return [row.message for row in await db.run(ENTRIES)] == ["new"]

        async def failed() -> bool:
            return "feedback purge failed" in caplog.text

        await store("private-400-days", 400)
        await store("private-366-days", 366)
        await store("new", 364)
        # One run at the start deletes them all. The next would be a day later.
        app = create_app(connect=db.connect)
        async with app.router.lifespan_context(app):
            await until(purged)
        assert "feedback purge" not in caplog.text

        # The app starts without its database, and a later run deletes what has expired since.
        monkeypatch.setattr(feedback, "PURGE_SECONDS", 0.05)
        await db.reachable(False)
        await store("private-later", 366)
        app = create_app(connect=db.connect)
        async with app.router.lifespan_context(app):
            await until(failed)
            assert not await purged()
            await db.reachable(True)
            await until(purged)
        assert "private" not in caplog.text


@pytest.mark.parametrize(
    ("change", "undo", "level"),
    [
        (
            "ALTER SCHEMA feedback RENAME TO elsewhere",
            "ALTER SCHEMA elsewhere RENAME TO feedback",
            "INFO",
        ),
        (
            "REVOKE feedback_writer FROM app_runtime",
            "GRANT feedback_writer TO app_runtime",
            "WARNING",
        ),
    ],
)
async def test_the_app_runs_before_feedback_is_set_up(
    change: str,
    undo: str,
    level: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    caplog.set_level("INFO", logger.name)

    async def logged() -> bool:
        return "feedback purge" in caplog.text

    async with accounts_database() as db:
        await db.run(change)
        app = create_app(connect=db.connect)
        async with app.router.lifespan_context(app), visitor(app) as browser:
            assert (await browser.get("/api/v1/session")).status_code == 200
            await until(logged)
        await db.run(undo)
    lines = [record for record in caplog.records if "feedback purge" in record.getMessage()]
    assert [record.levelname for record in lines] == [level]


def test_feedback_needs_the_database_of_workos_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_FEEDBACK", "true")
    monkeypatch.setenv("OK_APP_MODE", "disabled")
    with pytest.raises(ValidationError, match="OK_FEEDBACK needs"):
        create_app()


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_FEEDBACK", "true")


async def test_contact_requires_the_session_that_opened_the_form(on: None, hosted: Hosted) -> None:
    assert await hosted.sign_in() == "/"
    previous = await hosted.csrf()
    hosted.workos.subject = "user_B"
    assert await hosted.sign_in() == "/"
    assert await hosted.csrf() != previous
    entry = {key: value for key, value in ENTRY.items() if key != "email"}
    for headers in (previous, {}):
        refused = await hosted.browser.post(
            FEEDBACK, json={**entry, "contact": True}, headers=headers
        )
        assert refused.status_code == 403 and refused.json()["code"] == "access_denied"
    assert not await hosted.database.run(ENTRIES)


async def test_a_person_who_ticks_it_is_linked_by_account_until_the_account_goes(
    on: None, hosted: Hosted, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    browser, database = hosted.browser, hosted.database
    # The next check renews the session, whose cookie must reach the browser.
    hosted.workos.lifetime = 0
    assert await hosted.sign_in() == "/"
    # The sign-in itself logs the account. Feedback never does.
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    caplog.clear()
    unticked = {key: value for key, value in ENTRY.items() if key != "email"}
    ticked = {**unticked, "id": str(uuid4()), "message": "private-ticked", "contact": True}
    csrf = await hosted.csrf()
    old = browser.cookies[SESSION_COOKIE]
    sent = await browser.post(FEEDBACK, json=ticked, headers=csrf)
    assert sent.status_code == 201
    assert browser.cookies[SESSION_COOKIE] != old
    assert (await browser.post(FEEDBACK, json=ticked, headers=csrf)).status_code == 201
    assert (await browser.post(FEEDBACK, json=unticked)).status_code == 201
    [[account]] = await database.run("SELECT id FROM app.accounts")
    forged = await browser.post(FEEDBACK, json={**unticked, "account": str(account)})
    assert forged.json() == {"error": "body"}

    # A session that is over stores nothing, and the form keeps the text.
    copied = browser.cookies[SESSION_COOKIE]
    assert (await browser.post(LOGOUT, headers=csrf)).status_code == 200
    browser.cookies.set(SESSION_COOKIE, copied, domain="app.example")
    over = await browser.post(
        FEEDBACK, headers=csrf, json={**ticked, "id": str(uuid4()), "message": "over"}
    )
    assert (over.status_code, over.json()) == (401, {"error": "signed_out"})
    assert SESSION_COOKIE not in browser.cookies

    rows = await database.run("SELECT message, account FROM feedback.entries ORDER BY created_at")
    assert [tuple(row) for row in rows] == [("private-ticked", account), ("private-message", None)]
    assert str(account) not in caplog.text and "private" not in caplog.text

    engine = connect()
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SET LOCAL ROLE feedback_reader"))
            found = await connection.execute(
                text("""
                    SELECT subject FROM feedback.entries JOIN app.accounts ON accounts.id = account
                    WHERE message = 'private-ticked'
                """)
            )
            assert found.scalar_one() == hosted.workos.subject
            with pytest.raises(DBAPIError, match="permission denied"):
                async with connection.begin_nested():
                    await connection.execute(text("SELECT issuer FROM app.accounts"))
        async with engine.begin() as connection:
            await connection.execute(text("SET LOCAL ROLE app_operator"))
            await connection.execute(text("DELETE FROM app.accounts"))
    finally:
        await engine.dispose()
    rows = await database.run("SELECT message FROM feedback.entries")
    assert [tuple(row) for row in rows] == [("private-message",)]
