"""A real session and Postgres, with only the provider transports replaced."""

import asyncio
import json
import secrets
from dataclasses import replace
from time import time
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.fernet import Fernet

from services.app.main import create_app
from services.app.settings import Settings
from services.app.zotero.client import TEMP
from services.observability import logger
from tests import test_user_access as access
from tests.test_library import LIBRARY, person
from tests.test_library import search as search_fixture
from tests.test_user_access import Hosted

hosted = access.hosted
search = search_fixture
Z = "/api/v1/zotero/"
BATCH = Z + "batch"
DEST = "ABCD2345"


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_ZOTERO_CLIENT_KEY", "test-client")
    monkeypatch.setenv("OK_ZOTERO_CLIENT_SECRET", secrets.token_urlsafe())
    monkeypatch.setenv("OK_ZOTERO_KEY_SECRET", Fernet.generate_key().decode())


class Fake:
    def __init__(self) -> None:
        self.keys: list[str] = []
        self.items: dict[str, dict[str, Any]] = {}
        self.access: dict[str, object] = {
            "user": dict(library=True, files=True, write=True, notes=True)
        }
        self.revoked: set[str] = set()
        self.down = False
        self.lost = False
        self.user = "42"
        self.check_status = 200
        self.backoff = 0
        self.slow = False
        # A call to this path waits like a write, until ready.
        self.gate = ""
        self.posted = asyncio.Event()
        self.ready = asyncio.Event()
        self.ready.set()
        self.error: httpx.Response | None = None
        self.fail: dict[str, int] = {}

    @property
    def key(self) -> str:
        return self.keys[-1]

    async def answer(self, r: httpx.Request) -> httpx.Response:
        assert all(key not in str(r.url) for key in self.keys)
        path = r.url.path
        if path == self.gate:
            self.posted.set()
            await self.ready.wait()
        if r.url.host == "www.zotero.org":
            form = parse_qs(r.content.decode())
            assert form["oauth_signature"] and form["oauth_consumer_key"] == ["test-client"]
            if path == "/oauth/request":
                assert form["oauth_callback"] == ["https://app.example" + Z + "callback"]
                return httpx.Response(200, text="oauth_token=temp&oauth_token_secret=private")
            assert path == "/oauth/access" and form["oauth_verifier"] == ["verified"]
            self.keys.append(secrets.token_urlsafe())
            return httpx.Response(
                200, text=f"oauth_token=token&oauth_token_secret={self.key}&userID={self.user}"
            )
        access_key = r.headers["Zotero-API-Key"]
        assert r.url.host == "api.zotero.org" and access_key in self.keys
        assert access_key not in self.revoked
        if self.down:
            raise httpx.ReadTimeout(access_key)
        if path == "/keys/current":
            if r.method == "DELETE":
                self.revoked.add(access_key)
                return httpx.Response(204)
            if self.slow:
                await asyncio.sleep(3)
            return httpx.Response(
                self.check_status,
                headers={"Backoff": str(self.backoff)},
                json=dict(key=access_key, userID=42, username="reader", access=self.access),
            )
        if path.startswith("/users/42/collections"):
            target = dict(data=dict(key=DEST, name="Science"))
            return httpx.Response(200, json=target if path.endswith(DEST) else [target])
        assert path == "/users/42/items"
        if r.method == "GET":
            assert r.url.params["includeTrashed"] == "1"
            keys = r.url.params["itemKey"].split(",")
            return httpx.Response(
                200, json=[{"data": self.items[k]} for k in keys if k in self.items]
            )
        if self.error:
            return self.error
        self.posted.set()
        await self.ready.wait()
        successful: dict[str, object] = {}
        failed: dict[str, object] = {}
        payload = json.loads(r.content)
        assert 1 <= len(payload) <= 50
        for i, obj in enumerate(payload):
            key = obj["key"]
            old = self.items.get(key, {})
            if str(i) in self.fail:
                failed[str(i)] = dict(code=self.fail[str(i)], message=access_key)
                continue
            assert obj["version"] == old.get("version", 0)
            if old:
                assert set(obj) == {"key", "version", "collections"}
            self.items[key] = dict(old | obj, version=obj["version"] + 1)
            successful[str(i)] = {"data": self.items[key]}
        if self.lost:
            self.lost = False
            raise httpx.ReadTimeout(access_key)
        return httpx.Response(200, json=dict(successful=successful, unchanged={}, failed=failed))


@pytest.fixture
async def fake(hosted: Hosted, monkeypatch: pytest.MonkeyPatch, search: list[list[str]]) -> Fake:
    fake = Fake()

    async def answer(_: httpx.AsyncHTTPTransport, r: httpx.Request) -> httpx.Response:
        if r.url.host == "api.workos.com":
            return await hosted.workos.answer(r)
        return await fake.answer(r)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", answer)
    await hosted.sign_in()
    hosted.browser.headers.update(await hosted.csrf())
    assert (await hosted.browser.put(LIBRARY + "/papers/1")).is_success
    return fake


async def connect(
    c: httpx.AsyncClient, *, stay: bool = False, notes: bool = False
) -> httpx.Response:
    start = await c.post(
        Z + "start", json={"stay_connected": stay, "notes": notes} if stay or notes else {}
    )
    assert f"notes_access={int(notes)}" in start.json()["url"]
    assert "all_groups=none" in start.json()["url"]
    callback = await c.get(Z + "callback?oauth_token=temp&oauth_verifier=verified&stay_connected=1")
    assert callback.headers["location"] == "/library/?zotero=finish"
    return await c.post(Z + "finish")


@pytest.mark.parametrize(
    ("route", "gate", "body"),
    [
        ("start", "/oauth/request", {}),
        ("finish", "/oauth/access", None),
        ("disconnect", "/keys/current", {"connection": None}),
    ],
)
async def test_one_request_per_person_waits_for_zotero(
    hosted: Hosted, fake: Fake, route: str, gate: str, body: dict[str, None] | None
) -> None:
    c = hosted.browser
    if route == "finish":
        assert (await c.post(Z + "start", json={})).is_success
        await c.get(Z + "callback?oauth_token=temp&oauth_verifier=verified")
    elif route == "disconnect":
        assert (await connect(c)).is_success
    fake.gate = gate
    fake.ready.clear()
    async with asyncio.timeout(10):
        first = asyncio.create_task(c.post(Z + route, json=body))
        await fake.posted.wait()
        fake.gate = ""
        second = await c.post(Z + route, json=body)
        assert second.status_code == 429 and second.json()["code"] == "rate_limited"
        async with person(hosted, "user_other") as other:
            assert (await connect(other)).is_success
            assert (await other.post(Z + "disconnect")).json()["revoked"]
        fake.ready.set()
        assert (await first).is_success


async def test_sign_out_ends_the_key_during_a_batch(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    assert (await connect(c)).is_success
    fake.ready.clear()
    async with asyncio.timeout(10):
        batch = asyncio.create_task(c.post(BATCH, json={"user": 42}))
        await fake.posted.wait()
        # Refused before anything changed, so the key can still be ended.
        assert (await c.post(Z + "disconnect")).status_code == 429
        assert TEMP in c.cookies and not fake.revoked
        assert (await c.post(access.LOGOUT)).is_success
        assert fake.key in fake.revoked and TEMP not in c.cookies
        fake.ready.set()
        assert (await batch).is_success


@pytest.mark.parametrize("failure", ["signed_out", "other_account", "server"])
async def test_failed_callback(
    hosted: Hosted, fake: Fake, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    c = hosted.browser
    assert (await c.post(Z + "start", json={"stay_connected": True})).is_success
    if failure == "signed_out":
        del c.cookies[access.SESSION_COOKIE]
    elif failure == "other_account":
        hosted.workos.subject = "user_other"
        await hosted.sign_in()
    else:

        def fail(*args: object) -> None:
            raise RuntimeError

        monkeypatch.setattr("services.app.user.cookies.Cookies.seal", fail)

    assert "__Host-ok_zotero" in c.cookies
    response = await c.get(Z + "callback?oauth_token=temp&oauth_verifier=verified&next=//evil.test")
    assert response.status_code == 303
    assert response.headers["location"] == "/library/?zotero=cancelled"
    assert "__Host-ok_zotero" not in c.cookies and TEMP not in c.cookies
    assert not await hosted.database.run(
        "SELECT 1 FROM app.zotero_connections WHERE sealed IS NOT NULL OR user_id IS NOT NULL"
    )


async def test_unrelated_callback_preserves_pending_attempt(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    assert (await c.post(Z + "start", json={})).is_success
    refused = await c.get(Z + "callback?oauth_token=temp&denied=1")
    assert refused.headers["location"] == "/library/?zotero=cancelled"
    assert "__Host-ok_zotero" not in c.cookies

    assert (await c.post(Z + "start", json={})).is_success
    for query in ("oauth_token=old&oauth_verifier=verified", "denied=old"):
        stale = await c.get(Z + "callback?" + query)
        assert stale.headers["location"] == "/library/?zotero=cancelled"
        assert "set-cookie" not in stale.headers
    current = await c.get(Z + "callback?oauth_token=temp&oauth_verifier=verified")
    assert current.headers["location"] == "/library/?zotero=finish"
    assert (await c.post(Z + "finish")).is_success


async def test_temporary_consent_rights_notes_and_logout(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    fake.access["groups"] = {"all": {"library": True}}
    assert (await connect(c)).status_code == 403 and fake.key in fake.revoked
    del fake.access["groups"]
    response = await connect(c, notes=True)
    assert response.json()["notes"]
    assert response.json()["stay_connected"] is False
    assert "Max-Age=3600" in response.headers["set-cookie"] and fake.key not in str(c.cookies)
    assert (await c.post(Z + "finish")).status_code == 409
    assert (await c.get(Z + "collections")).json()["stay_connected"] is False
    await c.put(LIBRARY + "/papers/1/note", json={"note": "<secret>"})
    assert (await c.post(BATCH, json={"user": 42})).is_success
    assert len(fake.items) == 1 and "secret" not in str(fake.items)
    assert (await c.post(BATCH, json={"user": 42, "notes": True})).is_success
    assert len(fake.items) == 2 and "&lt;secret&gt;" in str(fake.items)
    assert not await hosted.database.run(
        "SELECT 1 FROM app.zotero_connections WHERE sealed IS NOT NULL OR user_id IS NOT NULL"
    )
    cipher = Settings().zotero_cipher
    value = c.cookies[TEMP].strip('"')
    expired = cipher.encrypt_at_time(cipher.decrypt(value), int(time()) - 3601).decode()
    c.cookies.set(TEMP, expired, domain="app.example", path="/")
    assert (await c.get(Z + "collections")).json()["code"] == "zotero_disconnected"
    c.cookies.set(TEMP, value, domain="app.example", path="/")
    assert (
        (await c.post(access.LOGOUT)).is_success
        and fake.key in fake.revoked
        and TEMP not in c.cookies
    )


async def test_lost_reply_parallel_sends_and_edits(
    hosted: Hosted, fake: Fake, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    c = hosted.browser
    assert (await connect(c, stay=True)).json()["stay_connected"]
    fake.ready.clear()
    fake.lost = True
    first = asyncio.create_task(c.post(BATCH, json={"user": 42}))
    await asyncio.wait_for(fake.posted.wait(), 5)
    second = create_app(connect=hosted.database.connect)
    async with second.router.lifespan_context(second), access.client(second) as tab:
        tab.headers.update(await hosted.csrf())
        tab.cookies.update(c.cookies)
        assert (await tab.post(BATCH, json={"user": 42})).json()["code"] == "zotero_busy"
    fake.ready.set()
    assert (await first).status_code == 504
    [key] = fake.items
    [item] = (await c.post(BATCH, json={"user": 42})).json()["data"]
    assert item["state"] == "uncertain" and item["key"] == key
    approve = dict(key=key, version=1, action="adopt")
    page = dict(user=42, collection=DEST, approve=[approve])
    assert (await c.post(BATCH, json=page)).json()["data"][0]["state"] == "ask_add"
    fake.items[key].update(title="Edited", collections=["ZZZZ2222"])
    approve["action"] = "add"
    fake.fail = {"0": 412}
    assert (await c.post(BATCH, json=page)).json()["data"][0]["state"] == "conflict"
    fake.fail = {}
    assert (await c.post(BATCH, json=page)).json()["data"][0]["state"] == "confirmed"
    assert (
        fake.items[key]["collections"] == ["ZZZZ2222", DEST]
        and fake.items[key]["title"] == "Edited"
    )
    fake.items[key]["deleted"] = 1
    assert (await c.post(BATCH, json=page)).json()["data"][0]["state"] == "trashed"
    del fake.items[key]
    assert (await c.post(BATCH, json=page)).json()["data"][0]["state"] == "missing"
    assert not fake.items
    async with person(hosted, "user_other") as other:
        await hosted.database.run("""
            INSERT INTO app.zotero_connections(account_id,generation,user_id,sealed)
            SELECT a.id,z.generation,z.user_id,z.sealed FROM app.accounts a
            JOIN app.zotero_connections z ON a.id<>z.account_id""")
        assert (await other.get(Z + "collections")).json()["code"] == "zotero_reconnect"
        assert not (await other.post(Z + "disconnect")).json()["revoked"] and not fake.revoked
    fake.down = True
    assert (await c.post(Z + "disconnect")).json() == {"revoked": False, "remaining": False}
    assert not await hosted.database.run("SELECT 1 FROM app.zotero_connections")
    assert fake.key not in caplog.text and "verified" not in caplog.text


async def test_mixed_results_and_wait(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    await connect(c)
    await c.put(LIBRARY + "/papers/2")
    fake.fail = {"1": 400}
    page = await c.post(BATCH, json={"user": 42})
    assert {r["state"] for r in page.json()["data"]} == {"confirmed", "invalid"}
    fake.fail = {}
    for status in (400, 403, 409, 413, 429):
        fake.error = httpx.Response(status, text=fake.key)
        error = await c.post(BATCH, json={"user": 42})
        assert error.status_code == status and fake.key not in error.text
        assert not await hosted.database.run(
            "SELECT 1 FROM app.zotero_objects WHERE state='pending'"
        )
    fake.error = httpx.Response(429, headers={"Retry-After": "15", "Backoff": "20"})
    assert (await c.post(BATCH, json={"user": 42})).headers["Retry-After"] == "20"
    fake.error = None
    assert (await c.post(BATCH, json={"user": 42})).json()["code"] == "zotero_backoff"
    assert (await c.post(Z + "disconnect")).json()["revoked"]
    await hosted.database.run("DELETE FROM app.accounts")
    assert not await hosted.database.run("SELECT 1 FROM app.zotero_objects")


async def test_full_library(hosted: Hosted, fake: Fake, monkeypatch: pytest.MonkeyPatch) -> None:
    # Raise the burst limit without waiting in real time.
    from services.app.limits import ACCOUNT
    from services.app.limits import LIBRARY as changes

    monkeypatch.setattr("services.app.user.sessions.ACCOUNT", replace(ACCOUNT, burst=120))

    monkeypatch.setattr("services.app.zotero.routes.LIBRARY", replace(changes, burst=120))
    c = hosted.browser
    await connect(c)
    await hosted.database.run("""
        INSERT INTO app.saved_papers (account_id,paper_id,citation)
        SELECT account_id,g::text,citation || jsonb_build_object('id',g::text)
        FROM app.saved_papers, generate_series(2,5000) g""")
    seen: set[str] = set()
    after = None
    for _ in range(101):
        response = await c.post(BATCH, json=dict(user=42, after=after))
        page = response.json()
        assert len(page["data"]) <= 50
        for item in page["data"]:
            assert item["state"] == "confirmed" and item["paper"] not in seen
            seen.add(item["paper"])
        fake.items.clear()
        after = page["after"]
        if not after:
            break
    assert len(seen) == 5000 and after is None


async def test_failed_connection_cleanup(
    hosted: Hosted, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = hosted.browser
    fake.backoff = 20
    fake.check_status = 429
    assert (await connect(c)).status_code == 429 and fake.key in fake.revoked
    fake.user = "bad"
    assert (await connect(c)).status_code == 502 and fake.key in fake.revoked
    fake.user = "42"
    fake.down = True
    assert (await connect(c)).json()["code"] == "zotero_key_may_remain"
    fake.down = False
    fake.slow = True
    monkeypatch.setattr("services.app.zotero.routes.REQUEST_SECONDS", 1)
    assert (await connect(c)).status_code == 504 and fake.key in fake.revoked


async def test_backoff_after_success_and_notes_right(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    fake.access["user"] = dict(library=True, write=True)
    assert not (await connect(c)).json()["notes"]
    assert not (await c.get(Z + "collections")).json()["notes"]
    assert (await c.post(BATCH, json=dict(user=42, notes=True))).json()[
        "code"
    ] == "zotero_permissions"
    fake.backoff = 10000
    page = (await c.post(BATCH, json=dict(user=42))).json()
    assert page["retry_after"] == 3600 and page["data"][0]["state"] == "confirmed"
    assert (await c.post(BATCH, json=dict(user=42))).json()["code"] == "zotero_backoff"


async def test_temporary_disconnect_reports_another_stored_connection(
    hosted: Hosted, fake: Fake
) -> None:
    c = hosted.browser
    temporary = (await connect(c)).json()["connection"]
    assert (await c.get(Z + "collections")).json()["connection"] == temporary
    async with person(hosted, hosted.workos.subject) as other:
        stored = (await connect(other, stay=True)).json()["connection"]
        broken = (await c.get(Z + "collections")).json()
        assert broken["code"] == "zotero_reconnect" and broken["connection"] == temporary
        end = await c.post(Z + "disconnect", json={"connection": broken["connection"]})
        assert end.json() == {"revoked": True, "remaining": True}
        assert TEMP not in c.cookies and fake.revoked == {fake.keys[0]}
        assert "__Host-ok_zotero=" in end.headers["set-cookie"]
        stale = await c.post(Z + "disconnect", json={"connection": temporary})
        assert stale.status_code == 409 and stale.json()["code"] == "zotero_connection_changed"
        assert fake.revoked == {fake.keys[0]} and "set-cookie" not in stale.headers
        assert (await other.get(Z + "collections")).json()["connection"] == stored
        fake.check_status = 403
        denied = (await other.get(Z + "collections")).json()
        assert denied["code"] == "zotero_denied" and denied["connection"] == stored
        assert (await other.post(Z + "disconnect", json={"connection": stored})).json()["revoked"]


async def test_temporary_key_outlives_replacement(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    temporary = (await connect(c)).json()["connection"]
    first = fake.key
    async with person(hosted, hosted.workos.subject) as other:
        stored = (await connect(other, stay=True)).json()["connection"]
        assert (await other.post(Z + "disconnect", json={"connection": stored})).is_success
        assert fake.revoked == {fake.key} and first not in fake.revoked

    broken = (await c.get(Z + "collections")).json()
    assert broken["code"] == "zotero_reconnect" and broken["connection"] == temporary
    end = await c.post(Z + "disconnect", json={"connection": broken["connection"]})
    assert end.json() == {"revoked": True, "remaining": False}
    assert first in fake.revoked and TEMP not in c.cookies
    assert (await c.post(Z + "start", json={})).is_success


async def test_disconnect_after_temporary_cookie_expires(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    first = (await connect(c)).json()["connection"]
    del c.cookies[TEMP]
    lost = (await c.get(Z + "collections")).json()
    assert lost["code"] == "zotero_disconnected" and "connection" not in lost
    end = await c.post(Z + "disconnect", json={"connection": first})
    assert end.json() == {"revoked": False, "remaining": False}
    assert not await hosted.database.run("SELECT 1 FROM app.zotero_connections")

    second = (await connect(c)).json()["connection"]
    stale = await c.post(Z + "disconnect", json={"connection": first})
    assert stale.status_code == 409 and "set-cookie" not in stale.headers
    assert (await c.get(Z + "collections")).json()["connection"] == second
    assert not fake.revoked
    assert (await c.post(Z + "disconnect", json={"connection": None})).json()["revoked"]


async def test_disconnect_validates_after_csrf(hosted: Hosted, fake: Fake) -> None:
    c = hosted.browser
    await connect(c)
    url = Z + "disconnect"
    assert (await c.post(url, content=b"{", headers={"X-CSRF-Token": "bad"})).status_code == 403
    assert (await c.post(url, content=b"{")).status_code == 422
    assert (await c.post(url, json={"connection": "bad"})).status_code == 422
    assert TEMP in c.cookies and not fake.revoked
    assert (await c.post(url)).json()["revoked"]
