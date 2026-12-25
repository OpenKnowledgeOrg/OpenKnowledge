"""Feedback from any visitor, with migration 00005 in a real Postgres."""

import json
import secrets
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from services.app.ingress import CLIENT_IP_HEADER, EDGE_SECRET_HEADER
from services.app.main import create_app
from services.app.settings import Settings
from services.app.user.database import pool
from services.observability import logger
from tests.accounts import ORIGIN, Database, accounts_database, login_settings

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


@pytest.fixture(autouse=True)
def hosted(monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert [json.loads(line)["status"] for line in caplog.messages] == [200, 201, 201, 403]
    assert "private" not in caplog.text


async def test_feedback_is_off_by_default() -> None:
    async with visitor(create_app()) as browser:
        assert (await browser.get("/api/v1/session")).json()["feedback"] is False
        assert (await browser.post(FEEDBACK, json=ENTRY)).status_code == 404


def test_feedback_needs_the_database_of_workos_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_FEEDBACK", "true")
    monkeypatch.setenv("OK_APP_MODE", "disabled")
    with pytest.raises(ValidationError, match="OK_FEEDBACK needs"):
        create_app()
