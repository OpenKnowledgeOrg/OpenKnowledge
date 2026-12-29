"""Sign-in, sessions and accounts, with a fake WorkOS and a real Postgres."""

import asyncio
import json
import os
import re
import secrets
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from time import monotonic, time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiohttp
import httpx
import pytest
from fastapi import FastAPI
from google.oauth2.credentials import Credentials as GoogleCredentials
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.exc import DBAPIError
from workos.session import seal_data

from openknowledge_contracts.api import PaperLookup
from services.app.ingress import CLIENT_IP_HEADER, EDGE_SECRET_HEADER
from services.app.limits import RENEWAL, RENEWALS, SIGN_INS, SIGN_OUT, Limiter, Places
from services.app.main import create_app
from services.app.settings import Settings
from services.app.user.database import CloudSQL, pool
from services.app.user.identity import Grant
from services.http import api
from services.observability import logger
from tests.accounts import (
    CLIENT,
    ORIGIN,
    RUNTIME,
    Database,
    FakeWorkOS,
    accounts_database,
    login_settings,
)
from tests.test_alpha_search import serving
from tests.test_graph_postgres import connect, socket_directory

LOGIN = "/api/v1/auth/login"
CALLBACK = "/api/v1/auth/callback"
LOGOUT = "/api/v1/auth/logout"
SESSION = "/api/v1/session"
INTRODUCTION = "/api/v1/introduction"
PAPERS = "/api/v1/papers"
PAPER = f"{PAPERS}/42"
GRAPH = "/api/v1/graph/explore"
QUERY = {"q": "private-query"}
SESSION_COOKIE = "__Host-ok_session"
LOGIN_COOKIE = "__Host-ok_login"
EDGE_SECRET = secrets.token_urlsafe(32)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


def test_cloud_run_rejects_wrong_search_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_SEARCH_AUTH", "cloud_run")
    monkeypatch.setenv("OK_SEARCH_AUDIENCE", "https://search.run.app")
    monkeypatch.setenv("OK_SEARCH_URL", "https://other.run.app")
    with pytest.raises(ValidationError, match="must match its audience"):
        create_app()


async def test_https_ingress_preserves_browser_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in login_settings().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)
    async with (
        serving(create_app(), proxy=True) as url,
        httpx.AsyncClient(
            base_url=url,
            headers={"Host": "app.example", EDGE_SECRET_HEADER: EDGE_SECRET},
            trust_env=False,
        ) as c,
    ):
        # The visitor check comes before validation: a bad request without an address is still 403.
        for path in (LOGIN + "?screen=wrong", CALLBACK + "?code="):
            unknown = await c.get(path, headers={"X-Forwarded-Proto": "https"})
            assert unknown.status_code == 403, path
        c.headers[CLIENT_IP_HEADER] = "192.0.2.1"
        assert (await c.get(LOGIN)).status_code == 403
        c.headers["X-Forwarded-Proto"] = "https"
        assert (await c.get(LOGIN, headers={"Host": "other.test"})).status_code == 403
        response = await c.get(LOGIN)
        assert response.status_code == 303
        params = parse_qs(urlsplit(response.headers["location"]).query)
        assert params["redirect_uri"] == [ORIGIN + CALLBACK]
        malformed = await c.get(CALLBACK + "/", params={"code": "private-code"})
        assert malformed.status_code == 404 and "location" not in malformed.headers


async def test_explicit_dev_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_SESSION", secrets.token_urlsafe())
    async with serving(create_app()) as url, httpx.AsyncClient(base_url=url, trust_env=False) as c:
        session = (await c.get(SESSION)).json()
        assert session["mode"] == "disabled" and session["public_search"] is False
        assert (await c.get(LOGIN)).status_code == 403
    monkeypatch.setenv("OK_APP_MODE", "dev")
    browser = {"Sec-Fetch-Site": "same-origin"}
    async with serving(create_app()) as url, httpx.AsyncClient(base_url=url, trust_env=False) as c:
        for headers in (
            {"Host": "wrong.test"},
            {"X-Forwarded-For": "127.0.0.1"},
            {"Origin": "https://invalid.test"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            assert (await c.get(LOGIN, headers={**browser, **headers})).status_code == 403
        for query, target in (("?library=true", "/library/"), ("", "/")):
            login = await c.get(LOGIN + query, headers=browser)
            assert (login.status_code, login.headers["location"]) == (303, target)
        session = (await c.get(SESSION)).json()
        assert session["authenticated"] and session["mode"] == "dev"
        # Authorized, but no search is configured.
        assert (await c.post(PAPERS, json=QUERY)).status_code == 503
        assert (await c.post(LOGOUT, json={}, headers={"Origin": url})).status_code == 403
        csrf = {"X-CSRF-Token": session["csrf_token"]}
        assert (
            await c.post(LOGOUT, json={}, headers={**csrf, "Origin": "https://invalid.test"})
        ).status_code == 403
        # Browsers name the origin of every POST.
        assert (await c.post(LOGOUT, json={}, headers=csrf)).status_code == 403
        assert (await c.post(LOGOUT, json={}, headers={**csrf, "Origin": url})).status_code == 200
        assert not (await c.get(SESSION)).json()["authenticated"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(), client=("192.0.2.7", 9000)),
        base_url="http://127.0.0.1:8110",
    ) as c:
        assert (await c.get(LOGIN, headers=browser)).status_code == 403
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    with pytest.raises(ValidationError):
        create_app()


async def test_logout_never_waits_for_a_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_MODE", "dev")
    origin = "http://127.0.0.1:8110"
    headers = {"Origin": origin, "Content-Type": "application/json"}
    chunks = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal chunks
        for chunk in (b"{", b" " * 65536, b"}"):
            chunks += 1
            yield chunk

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url=origin
    ) as c:
        anonymous = await c.post(LOGOUT, headers=headers, content=body())
        assert anonymous.status_code == 401 and chunks == 0
        await c.get(LOGIN, headers={"Sec-Fetch-Site": "same-origin"})
        token = (await c.get(SESSION)).json()["csrf_token"]
        denied = await c.post(LOGOUT, headers=headers, content=body())
        assert denied.status_code == 403 and chunks == 0
        headers["X-CSRF-Token"] = token
        signed_out = await c.post(LOGOUT, headers=headers, content=body())
        assert signed_out.status_code == 200 and chunks == 0


def client(app: FastAPI) -> httpx.AsyncClient:
    headers = {CLIENT_IP_HEADER: "192.0.2.1", EDGE_SECRET_HEADER: EDGE_SECRET, "Origin": ORIGIN}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers=headers
    )


@dataclass
class Hosted:
    app: FastAPI
    # One browser. Others come from `client`.
    browser: httpx.AsyncClient
    workos: FakeWorkOS
    database: Database

    async def start(self, login: str = LOGIN) -> dict[str, str]:
        """Go to WorkOS and sign in there. Return what the callback then gets."""
        response = await self.browser.get(login)
        query = parse_qs(urlsplit(response.headers["location"]).query)
        return {
            "code": self.workos.sign_in(query["code_challenge"][0]),
            "state": query["state"][0],
        }

    async def sign_in(self) -> str:
        """Return where the browser lands."""
        return await self.finish(await self.start())

    async def finish(self, params: dict[str, str]) -> str:
        response = await self.browser.get(CALLBACK, params=params)
        assert response.status_code == 303
        return response.headers["location"]

    async def session(self) -> dict[str, Any]:
        response = await self.browser.get(SESSION)
        assert response.status_code == 200
        return response.json()

    async def csrf(self) -> dict[str, str]:
        return {"X-CSRF-Token": (await self.session())["csrf_token"]}


def assert_hosted_sign_out(target: str, sid: str) -> None:
    url = httpx.URL(target)
    assert url.copy_with(query=None) == "https://api.workos.com/user_management/sessions/logout"
    assert dict(url.params) == {"session_id": sid, "return_to": f"{ORIGIN}/"}


@pytest.fixture
async def hosted(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Hosted]:
    """The app with login and a search service that knows no paper."""
    settings = login_settings()
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    workos = FakeWorkOS(settings["WORKOS_API_KEY"])

    async def answer(_: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        return await workos.answer(request)

    async def no_paper(*_: object, **__: object) -> bytes:
        return PaperLookup(data=None).model_dump_json().encode()

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    monkeypatch.setattr("services.app.papers.fetch", no_paper)
    async with accounts_database() as database:
        app = create_app(connect=database.connect)
        async with app.router.lifespan_context(app), client(app) as browser:
            yield Hosted(app, browser, workos, database)


async def test_a_person_signs_in_and_out(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    browser, workos = hosted.browser, hosted.workos
    assert await hosted.session() == dict(
        mode="workos",
        zotero=False,
        public_search=False,
        feedback=False,
        authenticated=False,
        account="anonymous",
        introduction=False,
        csrf_token=None,
    )
    assert (await browser.post("/api/v1/zotero/start")).status_code == 404
    assert (await browser.get(PAPER)).status_code == 401
    params = await hosted.start()
    signed_in = await browser.get(CALLBACK, params=params)
    assert signed_in.headers["location"] == "/"
    cookies = signed_in.headers.get_list("set-cookie")
    kept = next(cookie for cookie in cookies if cookie.startswith(SESSION_COOKIE))
    assert all(flag in kept for flag in ("Secure", "HttpOnly", "SameSite=lax", "Path=/"))
    assert "Domain" not in kept
    session = await hosted.session()
    assert session["account"] == "active" and session["introduction"]
    assert (await browser.get(PAPER)).status_code == 404

    # A change needs our own page: its token and its origin.
    csrf = {"X-CSRF-Token": session["csrf_token"]}
    for path in (INTRODUCTION, LOGOUT):
        for headers in ({}, {"X-CSRF-Token": "wrong"}, {**csrf, "Origin": "https://evil.example"}):
            assert (await browser.post(path, json={}, headers=headers)).status_code == 403
    assert (await browser.post(INTRODUCTION, headers=csrf)).status_code == 204
    assert not (await hosted.session())["introduction"]

    # Again with the old cookie, as if the answer was lost, then without WorkOS.
    old = browser.cookies[SESSION_COOKIE]
    for trouble, logged in (
        (None, "null"),
        (httpx.Response(404, json={}), "null"),
        (httpx.Response(400, json={"message": old}), '"BadRequestError"'),
        (httpx.ReadTimeout(old), "timeout"),
    ):
        browser.cookies.set(SESSION_COOKIE, old, domain="app.example")
        if trouble:
            workos.trouble["revoke"] = trouble
        signed_out = await browser.post(LOGOUT, json={}, headers=csrf)
        target = signed_out.json()["redirect_url"]
        if isinstance(trouble, httpx.Response) and trouble.status_code == 404:
            assert target == "/"
        else:
            assert_hosted_sign_out(target, "session_1")
        assert SESSION_COOKIE not in browser.cookies
        last = caplog.messages[-1]
        assert "/auth/logout" in last and logged.lower() in last.partition("exception")[2].lower()
        assert '"outcome":"signed_out"' in last
    assert workos.ended == ["session_1"]
    assert (await browser.get(PAPER)).status_code == 401

    logs = caplog.text
    assert '"outcome":"signed_in"' in logs
    private = [old, *params.values(), *csrf.values(), workos.api_key, EDGE_SECRET]
    private += [workos.subject, workos.email, "refresh-1", "session_1"]
    assert not [value for value in private if value in logs]


@pytest.mark.parametrize("lifetime", [300, 0], ids=["valid", "renewed"])
async def test_a_copied_cookie_ends_with_the_sign_out(hosted: Hosted, lifetime: int) -> None:
    browser, workos, database = hosted.browser, hosted.workos, hosted.database
    workos.lifetime = lifetime
    # WorkOS keeps renewing this session, because it never hears of the sign-out.
    workos.trouble["revoke"] = httpx.Response(500)
    await hosted.sign_in()
    csrf = await hosted.csrf()
    copied = browser.cookies[SESSION_COOKIE]
    assert (await browser.post(LOGOUT, headers=csrf)).status_code == 200
    for path, status in ((PAPER, 401), (SESSION, 200)):
        browser.cookies.set(SESSION_COOKIE, copied, domain="app.example")
        answer = await browser.get(path)
        assert answer.status_code == status and SESSION_COOKIE not in browser.cookies
    assert answer.json()["account"] == "anonymous"

    # Other sessions of this person go on. The next sign-out deletes what is no longer needed.
    await hosted.sign_in()
    csrf = await hosted.csrf()
    kept = "SELECT sid FROM app.ended_sessions WHERE keep_until > now() + interval '14 days'"
    assert await database.run(kept) == [("session_1",)]
    await database.run("UPDATE app.ended_sessions SET keep_until = now() - interval '1 second'")
    await browser.post(LOGOUT, headers=csrf)
    assert await database.run("SELECT sid FROM app.ended_sessions") == [("session_2",)]


async def test_a_sign_in_never_continues_a_session_that_was_signed_out(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    browser, workos, database = hosted.browser, hosted.workos, hosted.database
    await hosted.sign_in()
    workos.trouble["revoke"] = httpx.ReadTimeout("slow")
    assert (await browser.post(LOGOUT, headers=await hosted.csrf())).status_code == 200
    before = await database.run("TABLE app.accounts")
    # WorkOS never heard of the sign-out, so it goes on with the same session.
    workos.claims = {"sid": "session_1"}
    assert_hosted_sign_out(await hosted.sign_in(), "session_1")
    assert SESSION_COOKIE not in browser.cookies and LOGIN_COOKIE not in browser.cookies
    assert await database.run("TABLE app.accounts") == before
    assert '"outcome":"signed_out","account":null' in caplog.messages[-1]

    # That page ended it.
    workos.claims = {}
    assert await hosted.sign_in() == "/"
    assert (await hosted.session())["account"] == "active"
    (account,) = await database.run("TABLE app.accounts")
    assert account.signed_in_at > before[0].signed_in_at


async def test_a_renewal_that_ends_after_the_sign_out_gives_no_access(hosted: Hosted) -> None:
    browser, workos = hosted.browser, hosted.workos
    workos.lifetime = 0
    await hosted.sign_in()
    csrf = await hosted.csrf()
    workos.reachable.clear()
    workos.calls.clear()

    async with client(hosted.app) as tab:
        tab.cookies.set(SESSION_COOKIE, browser.cookies[SESSION_COOKIE], domain="app.example")
        renewing = asyncio.create_task(tab.get(PAPER))
        await asyncio.wait({renewing}, timeout=0.2)
        assert workos.calls == ["authenticate"]
        signing_out = asyncio.create_task(browser.post(LOGOUT, headers=csrf))
        await asyncio.wait({signing_out}, timeout=0.2)
        # Recorded here before WorkOS answers.
        assert workos.calls == ["authenticate", "revoke"]
        ended = await hosted.database.run("SELECT sid FROM app.ended_sessions")
        assert ended == [("session_1",)]
        workos.reachable.set()
        assert (await signing_out).status_code == 200
        assert (await renewing).status_code == 401 and SESSION_COOKIE not in tab.cookies


async def test_an_expired_session_can_be_signed_out(hosted: Hosted) -> None:
    hosted.workos.lifetime = 0
    await hosted.sign_in()
    hosted.workos.trouble["authenticate"] = httpx.Response(500)
    csrf = await hosted.csrf()
    assert (await hosted.browser.post(LOGOUT, json={}, headers=csrf)).status_code == 200
    assert hosted.workos.ended == ["session_1"]
    assert SESSION_COOKIE not in hosted.browser.cookies


async def test_the_callback_only_completes_the_sign_in_of_this_browser(hosted: Hosted) -> None:
    browser, workos = hosted.browser, hosted.workos
    # Somebody else's sign-in, sent to this browser as a link.
    foreign = await hosted.start()
    browser.cookies.clear()
    assert await hosted.finish(foreign) == "/?sign_in=retry"
    own = await hosted.start()
    assert await hosted.finish(foreign) == "/?sign_in=retry"
    assert await hosted.finish({**own, "state": ""}) == "/?sign_in=retry"
    assert workos.calls == [] and SESSION_COOKIE not in browser.cookies
    # That did not end the browser's own sign-in. What else is in the address has no effect.
    login = browser.cookies[LOGIN_COOKIE]
    noise = {"next": "https://evil.example", "return_to": "//evil.example"}
    assert await hosted.finish({**own, **noise}) == "/"
    assert LOGIN_COOKIE not in browser.cookies
    first = browser.cookies[SESSION_COOKIE]

    # The Back button, and a replay with the login cookie.
    calls = len(workos.calls)
    assert await hosted.finish(own) == "/"
    assert len(workos.calls) == calls and browser.cookies[SESSION_COOKIE] == first
    browser.cookies.set(LOGIN_COOKIE, login, domain="app.example")
    assert await hosted.finish(own) == "/?sign_in=retry"

    refused = {**await hosted.start(), "error": "access_denied"}
    refused["error_description"] = "https://evil.example"
    assert await hosted.finish(refused) == "/?sign_in=retry"


async def test_a_late_callback_starts_again(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = await hosted.start()
    monkeypatch.setattr("services.app.user.sessions.time", lambda: time() + 601)
    assert await hosted.finish(params) == "/?sign_in=retry"
    assert hosted.workos.calls == []


async def test_a_planted_session_is_replaced(hosted: Hosted) -> None:
    await hosted.sign_in()
    planted = hosted.browser.cookies[SESSION_COOKIE]
    csrf = await hosted.csrf()
    # Tells the two accounts apart: only the planted one has closed its introduction.
    assert (await hosted.browser.post(INTRODUCTION, headers=csrf)).status_code == 204
    hosted.workos.subject = "user_Victim"
    await hosted.sign_in()
    assert hosted.browser.cookies[SESSION_COOKIE] != planted
    assert await hosted.csrf() != csrf
    assert (await hosted.session())["introduction"]


async def test_a_cookie_only_works_unchanged_and_in_its_place(hosted: Hosted) -> None:
    browser = hosted.browser
    params = await hosted.start()
    login = browser.cookies[LOGIN_COOKIE]
    await hosted.finish(params)
    session = browser.cookies[SESSION_COOKIE]
    hosted.workos.calls.clear()
    middle = len(session) // 2
    changed = session[:middle] + ("A" if session[middle] != "A" else "B") + session[middle + 1 :]
    for value in (login, changed, session[:-8], "x"):
        browser.cookies.set(SESSION_COOKIE, value, domain="app.example")
        assert (await browser.get(PAPER)).status_code == 401
        assert (await hosted.session())["account"] == "anonymous"
    browser.cookies.clear()
    # Browsers let another subdomain set the second name, and servers often strip it.
    for second, status in ((f"\xa0{SESSION_COOKIE}", 404), (SESSION_COOKIE, 401)):
        cookies = f"{SESSION_COOKIE}={session}; {second}={login}".encode("latin-1")
        assert (await browser.get(PAPER, headers={b"Cookie": cookies})).status_code == status
    browser.cookies.set(LOGIN_COOKIE, session, domain="app.example")
    assert await hosted.finish(params) == "/?sign_in=retry"
    assert hosted.workos.calls == []


@pytest.mark.parametrize(
    "claims",
    [
        {"client_id": "client_Other"},
        {"iss": "https://api.workos.com/user_management/client_Other"},
        {"act": {"sub": "user_Admin"}},
        {"sub": "user_Other"},
        {"sub_profile": "agent"},
        # WorkOS names the impersonator beside the token as well.
        {},
    ],
)
async def test_a_token_that_is_not_for_this_person_and_app_is_refused(
    hosted: Hosted, claims: dict[str, object]
) -> None:
    hosted.workos.claims = claims
    if not claims:
        hosted.workos.impersonator = {"email": "admin@example.org", "reason": "support"}
    assert await hosted.sign_in() == "/?sign_in=retry"
    assert SESSION_COOKIE not in hosted.browser.cookies
    assert await hosted.database.run("SELECT 1 FROM app.accounts") == []


async def test_a_sign_in_needs_a_verified_address(hosted: Hosted) -> None:
    hosted.workos.email_verified = False
    assert await hosted.sign_in() == "/?sign_in=retry"
    assert SESSION_COOKIE not in hosted.browser.cookies
    assert await hosted.database.run("SELECT 1 FROM app.accounts") == []


async def test_a_token_that_is_valid_for_too_long_is_an_outage(hosted: Hosted) -> None:
    workos = hosted.workos
    workos.lifetime = 3600
    assert await hosted.sign_in() == "/?sign_in=unavailable"
    assert SESSION_COOKIE not in hosted.browser.cookies
    assert await hosted.database.run("SELECT 1 FROM app.accounts") == []
    # The same after a renewal. The session goes on once the setting is right again.
    workos.lifetime = 0
    await hosted.sign_in()
    for lifetime, status in ((3600, 503), (300, 404)):
        workos.lifetime = lifetime
        assert (await hosted.browser.get(PAPER)).status_code == status


async def test_a_session_too_large_for_a_cookie_is_an_outage(hosted: Hosted) -> None:
    hosted.workos.claims = {"extra": "x" * 3000}
    assert await hosted.sign_in() == "/?sign_in=unavailable"
    assert SESSION_COOKIE not in hosted.browser.cookies


async def test_deadlock_is_logged_under_the_clients_reference(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = api("test")
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    engine = connect()
    ready = asyncio.Barrier(2)

    @app.get("/lock/{first}")
    async def lock(first: int) -> None:
        async with engine.begin() as connection:
            await connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": first})
            await ready.wait()
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(:key), 'private-statement'"), {"key": 3 - first}
            )

    try:
        async with client(app) as browser, asyncio.timeout(10):
            answers = await asyncio.gather(browser.get("/lock/1"), browser.get("/lock/2"))
    finally:
        await engine.dispose()
    assert sorted(r.status_code for r in answers) == [200, 500]
    [failed] = [r for r in answers if r.status_code == 500]
    [event] = [json.loads(r.getMessage()) for r in caplog.records if r.levelname == "ERROR"]
    assert event["request_id"] == failed.headers["X-Request-ID"] == failed.json()["request_id"]
    assert event["route"] == "/lock/{first}" and event["sqlstate"] == "40P01"
    assert "private-statement" not in caplog.text + failed.text


async def test_without_the_database_nobody_gets_in_or_loses_the_session(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    browser = hosted.browser
    await hosted.sign_in()
    session = browser.cookies[SESSION_COOKIE]
    csrf = await hosted.csrf()
    await hosted.database.reachable(False)
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    refused = await browser.get(PAPER)
    assert refused.status_code == 503 and refused.json()["code"] == "accounts_unavailable"
    event = json.loads(caplog.messages[-1])
    assert (
        event["sqlstate"] == "28000"
        and event["exception"] == "InvalidAuthorizationSpecificationError"
    )
    assert all(
        value not in caplog.text + refused.text
        for value in (RUNTIME, "postgresql", "private-password")
    )
    state = await hosted.session()
    assert state["account"] == "unavailable" and state["authenticated"]
    assert (await browser.post(INTRODUCTION, headers=csrf)).status_code == 503
    assert await hosted.sign_in() == "/?sign_in=unavailable"
    assert browser.cookies[SESSION_COOKIE] == session
    # A sign-out then ends the session at WorkOS only.
    assert (await browser.post(LOGOUT, headers=csrf)).status_code == 200
    assert hosted.workos.ended == ["session_1"] and SESSION_COOKIE not in browser.cookies
    browser.cookies.set(SESSION_COOKIE, session, domain="app.example")
    await hosted.database.reachable(True)
    assert (await browser.get(PAPER)).status_code == 404

    async def never(**_: object) -> DBAPIConnection:
        await asyncio.sleep(60)
        raise AssertionError("waited for a database that does not answer")

    monkeypatch.setattr("services.app.user.sessions._CHECK_SECONDS", 0.2)
    async with client(create_app(connect=never)) as other:
        other.cookies.set(SESSION_COOKIE, session, domain="app.example")
        async with asyncio.timeout(2):
            assert (await other.get(PAPER)).status_code == 503
        assert SESSION_COOKIE in other.cookies


async def test_a_broken_connection_is_given_up(hosted: Hosted, tmp_path: Path) -> None:
    broken = asyncio.Event()
    over = asyncio.Event()

    async def copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while data := await reader.read(65536):
            if broken.is_set():
                await over.wait()
            writer.write(data)
        writer.close()

    async def forward(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up, down = await asyncio.open_unix_connection(f"{socket_directory()}/.s.PGSQL.5432")
        await asyncio.gather(copy(reader, down), copy(up, writer))

    engine = pool(partial(hosted.database.connect, host=str(tmp_path)))

    async def look_up() -> None:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
            broken.set()

    async with await asyncio.start_unix_server(forward, tmp_path / ".s.PGSQL.5432"):
        looking_up = asyncio.create_task(look_up())
        # No deadline ends the rollback, because SQLAlchemy shields it.
        await asyncio.wait({looking_up}, timeout=6)
        given_up = looking_up.done()
        over.set()
        with pytest.raises(TimeoutError):
            await looking_up
        await engine.dispose()
    assert given_up


async def test_a_slow_identity_service_does_not_stop_the_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in login_settings().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)
    answers = threading.Event()
    asked: list[str] = []
    lifetime = timedelta(minutes=1)

    def fetch(scope: str) -> GoogleCredentials:
        asked.append(scope.rpartition(".")[2])
        answers.wait(5)
        # The package expects UTC without saying so.
        expiry = datetime.now(UTC).replace(tzinfo=None) + lifetime
        return GoogleCredentials(f"{asked[-1]}-{len(asked)}", expiry=expiry)

    sent: list[str] = []

    async def admin_api(
        *_: object, headers: dict[str, str], json: dict[str, str] | None = None, **__: object
    ) -> None:
        sent.append(headers["Authorization"])
        if json:
            sent.append(json["access_token"])
        else:
            await asyncio.sleep(0.05)
        raise aiohttp.ClientError

    monkeypatch.setattr("services.app.user.database._fetch", fetch)
    monkeypatch.setattr(aiohttp.ClientSession, "_request", admin_api)
    sql = CloudSQL(Settings())
    for _ in range(2):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await asyncio.gather(sql.connect(), sql.connect())
    assert asked == ["admin"]
    answers.set()
    # Only tokens that are about to run out are fetched again.
    for admin, login in ((1, 2), (3, 4), (3, 4)):
        with pytest.raises(aiohttp.ClientError):
            await sql.connect()
        assert sent == [f"Bearer admin-{admin}"] * 2 + [f"login-{login}"]
        sent.clear()
        lifetime = timedelta(hours=1)
    await sql.close()


async def test_the_app_has_only_its_rights_in_the_database(hosted: Hosted) -> None:
    await hosted.sign_in()
    engine = connect(RUNTIME)
    try:
        for sql in (
            "DELETE FROM app.accounts",
            "UPDATE app.accounts SET subject = 'user_Other'",
            "UPDATE app.accounts SET created_at = now()",
            "INSERT INTO app.accounts (issuer, subject, introduced_at) VALUES ('i', 's', now())",
            "INSERT INTO app.ended_sessions (issuer, sid) VALUES ('i', 's')",
            "DELETE FROM app.ended_sessions",
            "TRUNCATE app.accounts",
            "UPDATE app.saved_papers SET citation = '{}', saved_at = now()",
            "UPDATE app.library_folders SET account_id = gen_random_uuid()",
            "UPDATE app.folder_papers SET paper_id = '1'",
            "UPDATE app.saved_searches SET request = '{}'",
            "TRUNCATE app.saved_papers",
            "CREATE TABLE app.shadow (id int)",
            "SET ROLE app_owner",
        ):
            with pytest.raises(DBAPIError, match="permission denied"):
                async with engine.begin() as connection:
                    await connection.execute(text(sql))
    finally:
        await engine.dispose()


async def test_renewal_keeps_the_session(hosted: Hosted) -> None:
    browser, workos, database = hosted.browser, hosted.workos, hosted.database
    # Every request has to renew this session.
    workos.lifetime = 0
    workos.rotates = True
    await hosted.sign_in()
    csrf = await hosted.csrf()

    async def renewed(status: int) -> None:
        before = browser.cookies[SESSION_COOKIE]
        assert (await browser.get(PAPER)).status_code == status
        assert browser.cookies[SESSION_COOKIE] != before

    await renewed(404)
    # An outage must carry the renewed session too.
    await database.reachable(False)
    await renewed(503)
    await database.reachable(True)
    assert await hosted.csrf() == csrf

    session = browser.cookies[SESSION_COOKIE]
    for trouble in (
        httpx.Response(401, json={"message": "wrong key"}),
        httpx.Response(429, headers={"retry-after": "60"}),
        httpx.Response(400, json={"error": "invalid_client"}),
        httpx.Response(200, json={"access_token": 1}),
        httpx.Response(500),
        httpx.ReadTimeout("slow"),
    ):
        workos.trouble["authenticate"] = trouble
        assert (await browser.get(PAPER)).status_code == 503
        assert browser.cookies[SESSION_COOKIE] == session
    # Renewed, but with a token that we cannot use. WorkOS only takes the new refresh token then.
    workos.trouble.clear()
    workos.claims = {"iss": "https://other.example"}
    await renewed(503)
    workos.claims = {}
    await renewed(404)
    workos.trouble["authenticate"] = httpx.Response(403, json={"code": "mfa_challenge"})
    assert (await browser.get(PAPER)).status_code == 401
    assert SESSION_COOKIE not in browser.cookies


@pytest.mark.parametrize(
    ("login", "site", "remember"),
    [
        (LOGIN, "same-origin", False),
        (f"{LOGIN}?remember=true", "same-origin", True),
        # A link on another site cannot choose this for somebody.
        (f"{LOGIN}?remember=true", "cross-site", False),
    ],
)
async def test_only_a_remembered_session_outlives_the_browser(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, login: str, site: str, remember: bool
) -> None:
    def lifetime(response: httpx.Response) -> int | None:
        cookies = response.headers.get_list("set-cookie")
        [kept] = [cookie for cookie in cookies if cookie.startswith(SESSION_COOKIE)]
        assert "expires=" not in kept.lower()
        age = re.search(r"Max-Age=(\d+)", kept)
        return int(age[1]) if age else None

    # Every request has to renew this session.
    hosted.workos.lifetime = 0
    hosted.browser.headers["sec-fetch-site"] = site
    params = await hosted.start(login)
    first = lifetime(await hosted.browser.get(CALLBACK, params=params))
    day = 24 * 3600
    monkeypatch.setattr("services.app.user.cookies.time", lambda: time() + day)
    renewed = lifetime(await hosted.browser.get(PAPER))
    if remember:
        assert first == pytest.approx(14 * day, abs=60)
        assert renewed == pytest.approx(13 * day, abs=60)
    else:
        assert first is None and renewed is None


@pytest.mark.parametrize(
    ("query", "status", "target"),
    [
        ("?library=true", 303, "/library/"),
        ("?library=false", 303, "/"),
        # An address is not a choice.
        ("?library=https://other.example/", 400, None),
    ],
)
async def test_a_sign_in_can_only_come_back_to_the_home_page_or_the_library(
    hosted: Hosted, query: str, status: int, target: str | None
) -> None:
    started = await hosted.browser.get(LOGIN + query)
    assert started.status_code == status
    if target:
        assert await hosted.finish(await hosted.start(LOGIN + query)) == target


async def test_a_person_deleted_at_workos_is_signed_out(hosted: Hosted) -> None:
    browser, workos = hosted.browser, hosted.workos
    workos.lifetime = 0
    await hosted.sign_in()
    session = browser.cookies[SESSION_COOKIE]
    workos.trouble["authenticate"] = httpx.Response(400, json={"error": "invalid_grant"})
    workos.calls.clear()
    refused = await browser.get(PAPER)
    assert refused.status_code == 401 and refused.json()["code"] == "signed_out"
    assert SESSION_COOKIE not in browser.cookies
    # The web client asks for the session first.
    browser.cookies.set(SESSION_COOKIE, session, domain="app.example")
    for _ in range(2):
        state = await hosted.session()
        assert state["account"] == "anonymous" and not state["authenticated"]
        assert SESSION_COOKIE not in browser.cookies
    # Without the cookie nothing is renewed again.
    assert workos.calls == ["authenticate"] * 2


async def test_an_operator_can_only_delete_accounts(hosted: Hosted) -> None:
    await hosted.sign_in()
    engine = connect()

    async def operate(sql: str) -> int:
        async with engine.begin() as connection:
            await connection.execute(text("SET LOCAL ROLE app_operator"))
            return (await connection.execute(text(sql))).rowcount

    try:
        for sql in (
            "TABLE app.accounts",
            "UPDATE app.accounts SET subject = 'user_Other'",
            "INSERT INTO app.accounts (issuer, subject) VALUES ('i', 's')",
            "TRUNCATE app.accounts",
            "TABLE app.ended_sessions",
            "DELETE FROM app.ended_sessions",
            "SELECT app.end_session('i', 's')",
            "CREATE TABLE app.shadow (id int)",
        ):
            with pytest.raises(DBAPIError, match="permission denied"):
                await operate(sql)
        assert await operate("DELETE FROM app.accounts WHERE subject = 'user_Invited'") == 1
    finally:
        await engine.dispose()
    # The token is still valid.
    assert (await hosted.browser.get(PAPER)).status_code == 401
    assert SESSION_COOKIE not in hosted.browser.cookies


async def test_calls_to_workos_are_limited_per_session(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    workos = hosted.workos
    workos.lifetime = 0
    # The clock stands still, so budgets do not refill.
    monkeypatch.setattr("services.app.main.Limiter", partial(Limiter, clock=lambda: 0))
    await hosted.sign_in()
    cookie = hosted.browser.cookies[SESSION_COOKIE]
    async with client(create_app(connect=hosted.database.connect)) as browser:

        async def session() -> dict[str, Any]:
            return (await browser.get(SESSION)).json()

        browser.cookies.set(SESSION_COOKIE, cookie, domain="app.example")
        # Ten tabs that were opened at once after the token ran out.
        tabs = await asyncio.gather(*(session() for _ in range(10)))
        assert [tab["account"] for tab in tabs] == ["active"] * 10
        for _ in range(RENEWAL.burst - 10):
            assert (await session())["account"] == "active"
        spent = await session()
        assert spent["account"] == "unavailable" and SESSION_COOKIE in browser.cookies

        # Renewals never use up what ends the session at WorkOS. After that, it still ends here.
        csrf = {"X-CSRF-Token": spent["csrf_token"]}
        for _ in range(SIGN_OUT.burst + 1):
            await hosted.database.run("DELETE FROM app.ended_sessions")
            browser.cookies.set(SESSION_COOKIE, cookie, domain="app.example")
            signed_out = await browser.post(LOGOUT, json={}, headers=csrf)
            assert "logout" in signed_out.json()["redirect_url"]
            assert SESSION_COOKIE not in browser.cookies
    assert workos.ended == ["session_1"] * SIGN_OUT.burst
    assert await hosted.database.run("SELECT sid FROM app.ended_sessions") == [("session_1",)]


def expired(subject: str, session: int) -> dict[str, str]:
    """The cookie of a session that needs a renewal."""
    grant = Grant(
        subject=subject,
        sid=f"session_{session}",
        expires=0,
        access_token="",
        refresh_token="refresh-1",
    )
    return {
        "Cookie": f"{SESSION_COOKIE}={seal_data(grant.model_dump(), os.environ['OK_COOKIE_KEY'])}"
    }


@pytest.mark.parametrize("places", [SIGN_INS, RENEWALS], ids=["callbacks", "renewals"])
async def test_waiting_for_workos_stops_neither_signed_in_people_nor_search(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, places: Places
) -> None:
    await hosted.sign_in()
    params = await hosted.start()
    login = {"Cookie": f"{LOGIN_COOKIE}={hosted.browser.cookies[LOGIN_COOKIE]}"}
    monkeypatch.setenv("OK_PUBLIC_SEARCH", "true")
    async with client(create_app(connect=hosted.database.connect)) as browser:
        browser.cookies = hosted.browser.cookies
        assert (await browser.get(SESSION)).json()["account"] == "active"
        hosted.workos.reachable.clear()
        if places is SIGN_INS:
            # Anyone can replay one login cookie from many networks.
            flood = [
                browser.get(
                    CALLBACK,
                    params=params,
                    headers={**login, CLIENT_IP_HEADER: f"2001:db8:0:{n:x}::1"},
                )
                for n in range(40)
            ]
        else:
            flood = [browser.get(SESSION, headers=expired(f"user_{n}", n)) for n in range(40)]
        held = {asyncio.create_task(request) for request in flood}
        # Until all others are refused, however slow the machine is.
        async with asyncio.timeout(places.wait_seconds):
            while len(held) > places.slots + places.waiting:
                _, held = await asyncio.wait(held, return_when=asyncio.FIRST_COMPLETED)
        assert len(held) == places.slots + places.waiting
        async with asyncio.timeout(1):
            # Several tabs, whose token is still valid.
            tabs = await asyncio.gather(*(browser.get(SESSION) for _ in range(10)))
            assert {tab.json()["account"] for tab in tabs} == {"active"}
            assert (await browser.get(PAPER)).status_code == 404
        assert not any(task.done() for task in held)
        hosted.workos.trouble["authenticate"] = httpx.Response(500)
        hosted.workos.reachable.set()
        await asyncio.gather(*held)


async def test_a_hanging_workos_is_given_up(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    hosted.workos.lifetime = 0
    await hosted.sign_in()
    csrf = await hosted.csrf()
    monkeypatch.setattr("services.app.user.sessions._CHECK_SECONDS", 0.2)
    monkeypatch.setattr("services.app.user.sessions._SIGN_OUT_SECONDS", 0.2)
    hosted.workos.reachable.clear()
    async with asyncio.timeout(2):
        assert (await hosted.browser.get(PAPER)).status_code == 503
        assert (await hosted.browser.post(LOGOUT, headers=csrf)).status_code == 200
    assert SESSION_COOKIE not in hosted.browser.cookies


async def test_one_person_with_many_sessions_keeps_nobody_out(hosted: Hosted) -> None:
    browser, workos = hosted.browser, hosted.workos
    workos.reachable.clear()

    def check(subject: str, session: int) -> asyncio.Task[httpx.Response]:
        return asyncio.create_task(browser.get(SESSION, headers=expired(subject, session)))

    greedy = [check("user_Greedy", n) for n in range(16)]
    held = set(greedy)
    # Until all others are refused, however slow the machine is.
    async with asyncio.timeout(RENEWALS.wait_seconds):
        while len(held) > RENEWALS.slots + RENEWALS.waiting:
            _, held = await asyncio.wait(held, return_when=asyncio.FIRST_COMPLETED)
    refused = set(greedy) - held
    answers = [task.result().json() for task in refused]
    assert {answer["account"] for answer in answers} == {"unavailable"}
    # A sign-out that gets no place for WorkOS still ends the session here.
    n = greedy.index(next(iter(refused)))
    csrf = {"X-CSRF-Token": greedy[n].result().json()["csrf_token"]}
    async with asyncio.timeout(1):
        signed_out = await browser.post(LOGOUT, headers={**expired("user_Greedy", n), **csrf})
    assert signed_out.status_code == 200 and "Max-Age=0" in signed_out.headers["set-cookie"]
    ended = await hosted.database.run("SELECT sid FROM app.ended_sessions")
    assert ended == [(f"session_{n}",)] and "revoke" not in workos.calls
    # Somebody else takes the place of the greedy person's newest request.
    other = check("user_Other", 99)
    done, _ = await asyncio.wait(
        [other, *held], timeout=RENEWALS.wait_seconds, return_when=asyncio.FIRST_COMPLETED
    )
    assert len(done) == 1 and other not in done
    workos.trouble["authenticate"] = httpx.Response(500)
    workos.reachable.set()
    await asyncio.gather(other, *held)


async def test_a_renewal_for_another_person_or_session_is_refused(hosted: Hosted) -> None:
    browser, workos = hosted.browser, hosted.workos
    workos.lifetime = 0
    await hosted.sign_in()
    session = browser.cookies[SESSION_COOKIE]
    workos.claims = {"sid": "session_Other"}
    assert (await browser.get(PAPER)).status_code == 401
    # The other account may do everything, so only the mismatch can refuse it.
    await hosted.database.run("UPDATE app.accounts SET subject = 'user_Other'")
    workos.claims, workos.subject = {}, "user_Other"
    browser.cookies.set(SESSION_COOKIE, session, domain="app.example")
    assert (await browser.get(PAPER)).status_code == 401


@pytest.mark.parametrize("seconds", [-5, 5])
async def test_the_clock_may_be_off(hosted: Hosted, seconds: int) -> None:
    now = int(time()) + seconds
    hosted.workos.claims = {"iat": now, "exp": now + 300}
    assert await hosted.sign_in() == "/"
    assert (await hosted.browser.get(PAPER)).status_code == 404


def later(seconds: int) -> float:
    return monotonic() + seconds


async def test_a_new_signing_key_signs_nobody_out(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    hosted.workos.lifetime = 0
    await hosted.sign_in()
    hosted.workos.kid = "second"
    # The key list was loaded a moment ago and is not loaded again yet.
    assert (await hosted.browser.get(PAPER)).status_code == 503
    monkeypatch.setattr("services.signing.monotonic", partial(later, 31))
    assert (await hosted.browser.get(PAPER)).status_code == 404


async def test_known_keys_outlive_an_outage_of_the_key_list(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, workos = hosted.browser, hosted.workos
    await hosted.sign_in()
    workos.trouble[CLIENT] = httpx.Response(500)
    workos.calls.clear()
    workos.reachable.clear()
    monkeypatch.setattr("services.signing.monotonic", partial(later, 400))
    async with asyncio.timeout(1):
        loading = asyncio.create_task(browser.get(PAPER))
        await asyncio.wait({loading}, timeout=0.2)
        assert workos.calls == [CLIENT]
        # Only the request that loads the keys waits for WorkOS.
        assert (await browser.get(PAPER)).status_code == 404
        workos.reachable.set()
        assert (await loading).status_code == 404
    monkeypatch.setattr("services.signing.monotonic", partial(later, 4000))
    assert (await browser.get(PAPER)).status_code == 503
    assert SESSION_COOKIE in browser.cookies


async def test_public_search_leaves_accounts_alone(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    hosted.workos.lifetime = 0
    await hosted.sign_in()
    expired = hosted.browser.cookies[SESSION_COOKIE]
    hosted.workos.lifetime = 300
    await hosted.sign_in()
    valid = hosted.browser.cookies[SESSION_COOKIE]
    hosted.workos.calls.clear()

    async def no_database(**_: object) -> DBAPIConnection:
        raise AssertionError("public search used the database")

    monkeypatch.setenv("OK_PUBLIC_SEARCH", "true")
    async with client(create_app(connect=no_database)) as visitor:
        for cookie in (valid, expired, "broken"):
            visitor.cookies.set(SESSION_COOKIE, cookie, domain="app.example")
            answer = await visitor.get(PAPER)
            assert answer.status_code == 404 and "set-cookie" not in answer.headers
    assert hosted.workos.calls == []


async def test_public_search_leaves_the_graph_to_accounts(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    await hosted.sign_in()

    async def explore(browser: httpx.AsyncClient) -> tuple[int, str]:
        answer = await browser.post(GRAPH, json={"seeds": ["42"]})
        return answer.status_code, answer.json()["code"]

    # Admitted, but no graph worker is configured.
    admitted = (503, "upstream_unavailable")
    monkeypatch.setenv("OK_PUBLIC_SEARCH", "true")
    async with client(create_app(connect=hosted.database.connect)) as browser:
        assert (await browser.get(PAPER)).status_code == 404
        assert await explore(browser) == (401, "signed_out")
        browser.cookies = hosted.browser.cookies
        assert await explore(browser) == admitted
    monkeypatch.setenv("OK_PUBLIC_GRAPH", "true")
    async with client(create_app(connect=hosted.database.connect)) as browser:
        assert await explore(browser) == admitted
