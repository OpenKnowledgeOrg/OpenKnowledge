"""Anonymous search behind Cloudflare's client header."""

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date
from functools import partial
from logging.handlers import QueueHandler

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import JsonValue, ValidationError

from openknowledge_contracts.api import (
    CONCURRENT_READS,
    MAX_SEARCH_BODY,
    READ_SECONDS,
    Citation,
    Paper,
    PaperDetail,
    PaperIds,
    PaperLookup,
    SearchMeta,
    SearchResponse,
)
from openknowledge_contracts.resolve import Resolution, ResolveResponse
from services.app.limits import (
    DETAIL,
    LOGIN,
    SEARCH,
    SEARCH_BODY,
    UPSTREAM_SECONDS,
    Limiter,
    Work,
)
from services.app.main import create_app as web
from services.app.settings import Settings as AppSettings
from services.app.user.sessions import Sessions
from services.observability import logger
from services.search.main import create_app as search
from services.search.papers import Settings as SearchSettings
from tests.accounts import login_settings
from tests.test_alpha_search import serving

PAPERS = "/api/v1/papers"
SIGN_IN = "/api/v1/auth/login"
SENDER = "CF-Connecting-IP"
EDGE = "X-OK-Edge-Secret"
EDGE_SECRET = secrets.token_urlsafe(32)
# The store's answer when no paper matches.
NOTHING: dict[str, JsonValue] = {
    "timed_out": False,
    "_shards": {"total": 1, "successful": 1, "failed": 0},
    "hits": {"total": {"relation": "eq", "value": 0}, "hits": []},
}


@pytest.fixture(autouse=True)
def public(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in AppSettings.model_fields | SearchSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("OK_PUBLIC_SEARCH", "true")
    monkeypatch.setenv("OK_APP_ORIGIN", "https://app.example")
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)


def with_login(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in login_settings().items():
        monkeypatch.setenv(name, value)


@asynccontextmanager
async def browser() -> AsyncGenerator[httpx.AsyncClient]:
    headers = {"Host": "app.example", "X-Forwarded-Proto": "https", EDGE: EDGE_SECRET}
    async with (
        serving(web(), proxy=True) as url,
        httpx.AsyncClient(base_url=url, headers=headers, trust_env=False) as client,
    ):
        yield client


@asynccontextmanager
async def private(
    monkeypatch: pytest.MonkeyPatch, store: FastAPI
) -> AsyncGenerator[httpx.AsyncClient]:
    """The app's place in front of the search service and the given store."""
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_SEARCH_TOKEN", token)
    monkeypatch.setenv("OPENSEARCH_USERNAME", "test-reader")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    async with serving(store) as origin:
        monkeypatch.setenv("OPENSEARCH_URL", origin)
        async with (
            serving(search()) as url,
            httpx.AsyncClient(base_url=url, headers=headers, trust_env=False) as client,
        ):
            yield client


@asynccontextmanager
async def chain(
    monkeypatch: pytest.MonkeyPatch, store: FastAPI
) -> AsyncGenerator[httpx.AsyncClient]:
    """A browser in front of the app, the search service and the given store."""
    async with private(monkeypatch, store) as service:
        monkeypatch.setenv("OK_SEARCH_URL", str(service.base_url))
        async with browser() as client:
            yield client


def sender(address: str) -> dict[str, str]:
    return {SENDER: address}


def test_unsafe_settings_stop_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_ORIGIN", "http://127.0.0.1:8110")
    with pytest.raises(ValidationError, match="requires an HTTPS OK_APP_ORIGIN"):
        web()
    monkeypatch.delenv("OK_APP_ORIGIN")
    with pytest.raises(ValidationError, match="requires an HTTPS OK_APP_ORIGIN"):
        web()
    monkeypatch.setenv("OK_APP_MODE", "dev")
    with pytest.raises(ValidationError, match="not OK_APP_MODE=dev"):
        web()
    monkeypatch.delenv("OK_PUBLIC_SEARCH")
    with pytest.raises(ValidationError, match="dev requires isolated"):
        web()
    monkeypatch.setenv("OK_PUBLIC_GRAPH", "true")
    with pytest.raises(ValidationError, match="requires OK_PUBLIC_SEARCH"):
        web()


@pytest.mark.parametrize("login", [False, True])
def test_a_hosted_app_needs_a_long_edge_secret(
    monkeypatch: pytest.MonkeyPatch, login: bool
) -> None:
    if login:
        monkeypatch.delenv("OK_PUBLIC_SEARCH")
        with_login(monkeypatch)
    short = EDGE_SECRET[:31]
    monkeypatch.setenv("OK_EDGE_SECRET", short)
    with pytest.raises(ValidationError, match="at least 32") as refused:
        web()
    assert short not in str(refused.value) + repr(refused.value)
    monkeypatch.delenv("OK_EDGE_SECRET")
    with pytest.raises(ValidationError, match="require OK_EDGE_SECRET"):
        web()


async def test_every_api_route_needs_the_edge_secret(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def too_early(*_: object) -> None:
        raise AssertionError("a request passed without the secret")

    for step in ("papers.require_origin", "papers.identify"):
        monkeypatch.setattr(f"services.app.{step}", too_early)
    monkeypatch.setattr(Sessions, "_origin", too_early)
    with_login(monkeypatch)
    app = web()
    # Only now, because the app sets the log level if nothing handles its log yet.
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    routes = [
        (method, path.replace("{paper_id}", "42"))
        for path, methods in app.openapi()["paths"].items()
        for method in methods
    ]
    assert len(routes) >= 6
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="https://app.example"
    ) as c:
        for method, path in routes:
            for headers in ([], [(EDGE, "wrong")], [(EDGE, EDGE_SECRET)] * 2):
                refused = await c.request(method, path, headers=headers)
                assert refused.status_code == 403, path
                assert refused.json()["code"] == "access_denied"
    assert caplog.text and EDGE_SECRET not in caplog.text


async def test_session_tells_whether_search_is_public() -> None:
    async with browser() as c:
        session = (await c.get("/api/v1/session")).json()
    assert session["public_search"] and session["mode"] == "disabled"


async def test_slow_bodies_hold_few_places_and_no_search() -> None:
    async with asyncio.timeout(10), browser() as c:

        async def stall(address: str) -> int:
            """Announce a body, never finish it and return the status, if there is one."""
            reader, writer = await asyncio.open_connection(c.base_url.host, c.base_url.port)
            fields = {**c.headers, **sender(address), "Content-Type": "application/json"}
            head = "".join(f"{name}: {value}\r\n" for name, value in fields.items())
            writer.write(f"POST {PAPERS} HTTP/1.1\r\n{head}Content-Length: 9\r\n\r\n{{".encode())
            try:
                return int((await reader.readline()).split()[1])
            finally:
                writer.close()

        async def find(address: str) -> int:
            answer = await c.post(PAPERS, json={"q": "x"}, headers=sender(address))
            return answer.status_code

        stalled = [asyncio.create_task(stall("192.0.2.1")) for _ in range(20)]
        places = SEARCH_BODY.slots_per_client + SEARCH_BODY.waiting_per_client
        answers = asyncio.as_completed(stalled)
        assert [await next(answers) for _ in range(20 - places)] == [429] * (20 - places)
        # Without a search service, an admitted request ends in 503.
        assert await find("192.0.2.2") == 503
        assert sum(not task.done() for task in stalled) == places
        for task in stalled:
            task.cancel()
        await asyncio.gather(*stalled, return_exceptions=True)
        assert await find("192.0.2.1") == 503


@pytest.mark.parametrize("reason", ["timeout", "unavailable"])
async def test_public_author_page(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    store = FastAPI()
    monkeypatch.setenv("OK_HIDDEN_AUTHOR_IDS", '["bad"]')
    with pytest.raises(ValidationError):
        web()
    monkeypatch.setenv("OK_HIDDEN_AUTHOR_IDS", '["456"]')
    monkeypatch.setattr("services.app.papers.SEARCH", replace(SEARCH, burst=1, per_minute=1))
    summary_requests = 0
    overlap = asyncio.Barrier(2)

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        nonlocal summary_requests
        body = await request.json()
        if not body.get("from"):
            await asyncio.wait_for(overlap.wait(), 2)
        if "citations" in body["aggs"]:
            summary_requests += 1
            if reason == "timeout":
                return JSONResponse({**NOTHING, "timed_out": True})
            return JSONResponse({}, 503)
        source = {
            "corpusid": "42",
            "authors": ["A", "B"],
            "author_ids": ["123", "456"],
            "author_name": "A",
            "abstract_source": "s2",
            "abstract": "private",
            "tldr": "private",
        }
        hit = {"_index": "papers-test", "fields": {"paper": [source]}}
        return JSONResponse(
            {
                **NOTHING,
                "hits": {"total": {"relation": "eq", "value": 201}, "hits": [hit]},
                "aggregations": {"names": {"hits": {"hits": [hit]}}},
            }
        )

    async with chain(monkeypatch, store) as c:
        monkeypatch.setattr(logger, "handlers", [caplog.handler])
        path = "/api/v1/authors/123?limit=1"
        c.headers.update(sender("192.0.2.1"))
        hidden = await c.get("/api/v1/authors/456")
        assert hidden.status_code == 404 and hidden.json()["code"] == "author_not_found"
        page = (await c.get(path)).raise_for_status().json()
        assert any(
            r.levelno == logging.WARNING and f"author_summary_upstream_{reason}" in r.getMessage()
            for r in caplog.records
        )
        assert page["citation_count"] is None and page["paper_count"] == 201
        paper = page["papers"][0]
        assert paper["text_hidden"] and paper["abstract"] is paper["tldr"] is None
        assert paper["matched_author_name"] == "A" and paper["author_ids"] == ["123", None]
        assert (await c.post(PAPERS, json={"q": "x"})).status_code == 429
        c.headers.update(sender("192.0.2.2"))
        assert (await c.get(path + "&offset=200")).status_code == 400
        last = (await c.get(path + "&offset=199")).raise_for_status().json()
        assert last["meta"]["next_offset"] is None and summary_requests == 1


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        (JSONResponse({}, 503), 503),
        (JSONResponse({}), 503),
        (JSONResponse({**NOTHING, "aggregations": {"names": {"hits": {"hits": []}}}}), 200),
    ],
)
async def test_unusable_author_page_stops_summary(
    monkeypatch: pytest.MonkeyPatch, reply: JSONResponse, status: int
) -> None:
    store = FastAPI()
    started, disconnected = asyncio.Event(), asyncio.Event()

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        if "citations" in (await request.json())["aggs"]:
            started.set()
            assert (await request.receive())["type"] == "http.disconnect"
            disconnected.set()
            return JSONResponse({})
        await asyncio.wait_for(started.wait(), 1)
        return reply

    monkeypatch.setattr("services.search.papers.CONCURRENT_READS", 1)
    async with private(monkeypatch, store) as c:
        response = await c.get("/v1/authors/123")
        assert response.status_code == status
        await asyncio.wait_for(disconnected.wait(), 1)


@pytest.mark.parametrize("required", ["paper", "resolve"])
async def test_author_summaries_leave_room_for_required_searches(
    monkeypatch: pytest.MonkeyPatch, required: str
) -> None:
    store = FastAPI()
    busy, release = asyncio.Event(), asyncio.Event()
    active = peak = summaries = 0

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        nonlocal active, peak, summaries
        body = await request.json()
        active += 1
        peak = max(peak, active)
        try:
            if "aggs" not in body:
                # Keep the first reference in flight while a parallel call reaches the store.
                await asyncio.sleep(0.05)
                return JSONResponse(NOTHING)
            summary = "citations" in body["aggs"]
            summaries += summary
            if active == CONCURRENT_READS:
                busy.set()
            await release.wait()
            hit = {"_index": "papers-test", "fields": {"paper": [{"corpusid": "42"}]}}
            stats: dict[str, JsonValue] = {
                k: {"buckets": []} for k in ("years", "fields", "venues")
            }
            return JSONResponse(
                {
                    **NOTHING,
                    "hits": {"total": {"relation": "eq", "value": 1}, "hits": [hit]},
                    "aggregations": {**stats, "citations": {"value": 12}}
                    if summary
                    else {"names": {"hits": {"hits": [hit]}}},
                }
            )
        finally:
            active -= 1

    async with private(monkeypatch, store) as c, asyncio.TaskGroup() as group:
        authors = [
            group.create_task(c.get(f"/v1/authors/{i + 1}")) for i in range(CONCURRENT_READS - 1)
        ]
        try:
            # Three pages and one summary stay blocked until the last request finishes.
            async with asyncio.timeout(2):
                await busy.wait()
                if required == "paper":
                    response = await c.get("/v1/papers/42")
                else:
                    refs = [{"doi": "10.1000/a"}, {"doi": "10.1000/b"}]
                    response = await c.post("/v1/papers/resolve", json={"references": refs})
                assert response.status_code == 200
                assert summaries == 1
        finally:
            release.set()
    assert peak == CONCURRENT_READS + 1
    assert all(t.result().json()["data"]["citation_count"] == 12 for t in authors)


async def test_one_client_cannot_starve_another(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FastAPI()
    arrived = asyncio.Queue[None]()
    finish = asyncio.Event()

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        body = await request.json()
        if "slow" in str(body["query"]):
            arrived.put_nowait(None)
            await finish.wait()
            return JSONResponse({}, 500)
        hit = {"_index": "papers-test", "fields": {"paper": [{"corpusid": "42"}]}}
        hits = {"total": {"relation": "gte", "value": 1000}, "hits": [hit] * body["size"]}
        shards = {"total": 1, "successful": 1, "failed": 0}
        return JSONResponse({"timed_out": False, "_shards": shards, "hits": hits})

    monkeypatch.setattr("services.app.papers.SEARCH", replace(SEARCH, wait_seconds=0.2))
    async with asyncio.timeout(10), chain(monkeypatch, store) as c:

        async def find(address: str, q: str = "x", offset: int = 0) -> httpx.Response:
            query = {"q": q, "offset": offset}
            return await c.post(PAPERS, json=query, headers=sender(address))

        greedy = [asyncio.create_task(find("2001:db8:1:1::1", "slow")) for _ in range(2)]
        for _ in greedy:
            await arrived.get()
        refused = await find("2001:db8:1:1:ffff::2")
        assert refused.status_code == 429 and refused.headers["retry-after"] == "1"
        for address in ("2001:db8:1:2::1", "::ffff:198.51.100.7"):
            assert (await find(address)).status_code == 200
        # Once the store has failed them, the slots are free again.
        finish.set()
        assert [(await task).status_code for task in greedy] == [503, 503]
        assert (await find("2001:db8:1:1::1")).json()["meta"]["next_offset"] == 10

        last = await find("198.51.100.7", offset=190)
        assert last.json()["meta"]["next_offset"] is None
        assert (await find("198.51.100.7", offset=191)).status_code == 400
        # Public search must not open a development session on a deployment.
        sign_in = await c.get(
            SIGN_IN, headers={**sender("198.51.100.7"), "Sec-Fetch-Site": "same-origin"}
        )
        assert sign_in.status_code == 403 and "set-cookie" not in sign_in.headers


@pytest.mark.parametrize(
    ("kind", "work", "found"), [("SEARCH", SEARCH, 200), ("DETAIL", DETAIL, 404)]
)
async def test_a_request_ends_with_its_browser(
    monkeypatch: pytest.MonkeyPatch, kind: str, work: Work, found: int
) -> None:
    store = FastAPI()
    arrived, left = asyncio.Queue[None](), asyncio.Queue[None]()
    logged = asyncio.Queue[logging.LogRecord]()
    slow = True

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        await request.body()
        arrived.put_nowait(None)
        if slow:
            assert (await request.receive())["type"] == "http.disconnect"
            left.put_nowait(None)
        return JSONResponse(NOTHING)

    async def abandon(*requests: asyncio.Task[httpx.Response]) -> None:
        for request in requests:
            request.cancel()
        # The app logs each of them once it has let go of it.
        ended = 0
        while ended < len(requests):
            record = await logged.get()
            assert record.levelno == logging.INFO
            event = json.loads(record.getMessage())
            ended += (event["service"], event["error"]) == ("ok-app", "client_disconnected")

    # One client fills search, and one more of its requests can wait.
    monkeypatch.setattr(f"services.app.papers.{kind}", replace(work, waiting_per_client=1))
    monkeypatch.setattr("services.search.papers.CONCURRENT_READS", work.slots_per_client)
    async with asyncio.timeout(10), chain(monkeypatch, store) as c:
        monkeypatch.setattr(logger, "handlers", [QueueHandler(logged)])
        c.headers.update(sender("192.0.2.1"))

        def ask() -> asyncio.Task[httpx.Response]:
            if kind == "SEARCH":
                return asyncio.create_task(c.post(PAPERS, json={"q": "x"}))
            return asyncio.create_task(c.get(PAPERS + "/42"))

        running = [ask() for _ in range(work.slots_per_client)]
        for _ in running:
            await arrived.get()
        for _ in range(2):
            # The second round fails if the request abandoned in the first one kept its place.
            [refused], [waiting] = await asyncio.wait((ask(), ask()), return_when="FIRST_COMPLETED")
            assert (await refused).status_code == 429
            await abandon(waiting)
        assert arrived.empty()

        slow = False
        await abandon(*running)
        assert (await ask()).status_code == found
        for _ in running:
            await left.get()


async def test_sessions_and_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    # The clock stands still, so budgets do not refill.
    monkeypatch.setattr("services.app.main.Limiter", partial(Limiter, clock=lambda: 0))
    with_login(monkeypatch)
    query = {"q": "x"}
    async with browser() as c:
        for method, path in (
            ("POST", PAPERS),
            ("GET", PAPERS + "/42"),
            ("GET", PAPERS + "/bad"),
            ("GET", SIGN_IN),
        ):
            for headers in (
                [],
                [(SENDER, "192.0.2.1")] * 2,
                [(SENDER, "192.0.2.1, 192.0.2.2")],
                [(SENDER, "fe80::1%eth0")],
                [("X-Forwarded-For", "192.0.2.1")],
                [(SENDER, "192.0.2.1"), ("Host", "other.example")],
            ):
                assert (await c.request(method, path, headers=headers)).status_code == 403
        # Without a search service, an admitted request ends in 503.
        for _ in range(SEARCH.burst):
            allowed = await c.post(PAPERS, json=query, headers=sender("192.0.2.1"))
            assert allowed.status_code == 503
        limited = await c.post(PAPERS, json=query, headers=sender("192.0.2.1"))
        assert limited.status_code == 429 and limited.headers["retry-after"] == "1"
        mapped = await c.post(PAPERS, json=query, headers=sender("::ffff:192.0.2.1"))
        assert mapped.status_code == 429
        long = {"q": "x" * MAX_SEARCH_BODY}
        large = await c.post(PAPERS, json=long, headers=sender("192.0.2.2"))
        assert large.status_code == 413

        for _ in range(LOGIN.burst - 1):
            assert (await c.get(SIGN_IN, headers=sender("192.0.2.1"))).status_code == 303
        callback = "/api/v1/auth/callback"
        answer = {"code": "x", "state": "x" * 43}
        for target in ("retry", "unavailable"):
            late = await c.get(callback, params=answer, headers=sender("192.0.2.1"))
            assert late.status_code == 303
            assert late.headers["location"] == f"/?sign_in={target}"
        assert (await c.get(SIGN_IN, headers=sender("192.0.2.2"))).status_code == 303


async def test_a_waiting_lookup_gets_its_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    arrived = asyncio.Queue[None]()
    finish = asyncio.Event()
    limits: list[float] = []

    async def upstream(_: httpx.Request, *, seconds: float, internal: bool) -> bytes:
        limits.append(seconds)
        arrived.put_nowait(None)
        await finish.wait()
        return PaperLookup(data=None).model_dump_json().encode()

    monkeypatch.setattr("services.app.papers.fetch", upstream)
    monkeypatch.setattr("services.app.papers.SEARCH", replace(SEARCH, wait_seconds=0.1))
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    async with asyncio.timeout(10), browser() as c:

        def look_up(address: str) -> asyncio.Task[httpx.Response]:
            return asyncio.create_task(c.get(PAPERS + "/42", headers=sender(address)))

        first = look_up("192.0.2.1")
        await arrived.get()
        second = look_up("192.0.2.2")
        # Longer than a search waits here. The one slot stays taken meanwhile.
        done, _ = await asyncio.wait((second,), timeout=0.5)
        assert not done and arrived.empty()
        finish.set()
        assert [(await task).status_code for task in (first, second)] == [404, 404]
    assert limits == [UPSTREAM_SECONDS] * 2
    assert DETAIL.wait_seconds >= UPSTREAM_SECONDS > READ_SECONDS


async def test_search_ends_before_the_app_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FastAPI()
    left = asyncio.Event()

    @store.post("/papers/_search")
    async def hang(request: Request) -> None:
        await request.body()
        assert (await request.receive())["type"] == "http.disconnect"
        left.set()

    async def stalled() -> AsyncGenerator[bytes]:
        yield b"{"
        await asyncio.sleep(5)

    monkeypatch.setattr("services.search.papers.READ_SECONDS", 0.2)
    monkeypatch.setattr("services.search.papers._SHORTEST_SECONDS", 0)
    async with asyncio.timeout(10), private(monkeypatch, store) as c:
        # The deadline covers more than the store: here the body never ends.
        assert (await c.post("/v1/papers", content=stalled())).status_code == 504
        assert (await c.get("/v1/papers/42")).status_code == 504
        async with asyncio.timeout(1):
            await left.wait()


@pytest.mark.parametrize(
    ("found", "sort", "status"),
    [(["42"], "relevance", 200), ([], "relevance", 504), ([], "year_desc", 504)],
)
async def test_a_second_search_gets_the_time_left(
    monkeypatch: pytest.MonkeyPatch, found: list[str], sort: str, status: int
) -> None:
    store = FastAPI()
    hits = [{"_index": "papers-test", "fields": {"paper": [{"corpusid": i}]}} for i in found]
    option = {"text": "test", "score": 0.8}
    first_reply: dict[str, object] = {
        **NOTHING,
        "hits": {"total": {"relation": "eq", "value": len(hits)}, "hits": [*hits]},
        "suggest": {"spelling": [{"text": "tset", "options": [option]}]},
    }
    allowed: list[int] = []
    again = asyncio.Event()

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        body = await request.json()
        allowed.append(int(body["timeout"].removesuffix("ms")))
        if "suggest" in body:
            await asyncio.sleep(0.3)
        else:  # The second search never ends.
            again.set()
            assert (await request.receive())["type"] == "http.disconnect"
        return JSONResponse(first_reply if "tset" in str(body) else NOTHING)

    monkeypatch.setattr("services.search.papers.CONCURRENT_READS", 1)
    monkeypatch.setattr("services.search.papers.READ_SECONDS", 2)
    async with asyncio.timeout(10), private(monkeypatch, store) as c:
        for shortest, searches in ((1.8, 1), (0, 2)):
            monkeypatch.setattr("services.search.papers._SHORTEST_SECONDS", shortest)
            allowed.clear()
            late = await c.post("/v1/papers", json={"q": "tset", "sort": sort})
            assert late.status_code == status
            assert [paper["id"] for paper in late.json().get("data", [])] == found
            assert len(allowed) == searches
        first, second = allowed
        assert 0 < second <= first - 240 and first <= 1600
        # The only slot is free again, also once the caller leaves during the second search.
        monkeypatch.setattr("services.search.papers.READ_SECONDS", READ_SECONDS)
        again.clear()
        abandoned = asyncio.create_task(c.post("/v1/papers", json={"q": "tset"}))
        await again.wait()
        abandoned.cancel()
        # A whole title is searched once.
        title = await c.post("/v1/papers", json={"q": "one two three four five six seven eight"})
        assert title.status_code == 200


@pytest.mark.parametrize("shown", [False, True])
async def test_public_text_needs_its_own_switch(
    monkeypatch: pytest.MonkeyPatch, shown: bool
) -> None:
    detail = PaperDetail(
        id="42",
        ids=PaperIds(doi="10.1000/x", arxiv=None, pmid=None),
        title="Title",
        abstract="withheld",
        abstract_source="s2",
        abstract_truncated=True,
        tldr="withheld",
        tldr_truncated=True,
        reference_count=1,
        authors=["A. Doe"],
        author_ids=["123"],
        author_count=1,
        venue="Venue",
        year=2026,
        citation_count=1,
        open_access=True,
        retracted=False,
        source="s2",
        release="2026-11-01",
        licence="CC-BY",
        citation=Citation(
            authors=["A. Doe"],
            journal="Journal",
            volume="3",
            pages="1-9",
            publication_date=date(2026, 1, 2),
            publication_types=["JournalArticle"],
        ),
        snapshot="papers-test",
    )
    meta = SearchMeta(
        flow="paper",
        interpretation="paper",
        total=1,
        total_relation="eq",
        limit=10,
        offset=0,
        next_offset=None,
        snapshot="papers-test",
    )
    page = SearchResponse(data=[Paper.model_validate(detail.model_dump())], meta=meta)

    async def upstream(request: httpx.Request, **_: object) -> bytes:
        found = PaperLookup(data=detail) if request.url.path.endswith("/42") else page
        return found.model_dump_json().encode()

    monkeypatch.setattr("services.app.papers.fetch", upstream)
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    if shown:
        monkeypatch.setenv("OK_PUBLIC_ABSTRACTS", "true")
    no_text = {
        "abstract": None,
        "abstract_source": None,
        "abstract_truncated": False,
        "tldr": None,
        "tldr_truncated": False,
        "text_hidden": True,
    }
    async with browser() as c:
        c.headers.update(sender("192.0.2.1"))
        found = (await c.post(PAPERS, json={"q": "x"})).json()["data"][0]
        opened = (await c.get(PAPERS + "/42")).json()
    for answer, original in ((found, page.data[0]), (opened, detail)):
        expected = original.model_dump(mode="json")
        if not shown:
            expected |= {name: value for name, value in no_text.items() if name in expected}
        assert answer == expected

    # A search service older than the app sends no citation, and the paper page still opens.
    async def older(request: httpx.Request, **_: object) -> bytes:
        old = detail.model_dump(mode="json", exclude={"citation", "author_ids"})
        return json.dumps({"data": old}).encode()

    monkeypatch.setattr("services.app.papers.fetch", older)
    async with browser() as c:
        c.headers.update(sender("192.0.2.2"))
        opened = await c.get(PAPERS + "/42")
        for path in ("1234567890123", "１", "123?offset=191", "123?q=name", "123?sort=name"):
            refused = await c.get(f"/api/v1/authors/{path}")
            assert refused.status_code == 400 and refused.json()["code"] == "invalid_parameter"
    assert opened.status_code == 200 and opened.json()["citation"] is None
    assert opened.json()["author_ids"] == [None]


async def test_resolve_route(monkeypatch: pytest.MonkeyPatch) -> None:
    paper = Paper(
        id="42",
        ids=PaperIds(doi="10.1000/x", arxiv=None, pmid=None),
        title="Title",
        abstract="withheld",
        abstract_source="s2",
        tldr="withheld",
        reference_count=1,
        authors=["A. Doe"],
        author_count=1,
        venue="Venue",
        year=2026,
        citation_count=1,
        open_access=True,
        retracted=False,
        source="s2",
        release="2026-11-01",
        licence="CC-BY",
    )
    answers = [Resolution(status="matched", by="doi", papers=[paper])]
    entered, release = asyncio.Event(), asyncio.Event()
    release.set()

    async def upstream(request: httpx.Request, **_: object) -> bytes:
        assert request.url.path.endswith("/papers/resolve")
        entered.set()
        await release.wait()
        return ResolveResponse(data=answers, snapshot="papers-test").model_dump_json().encode()

    monkeypatch.setattr("services.app.papers.fetch", upstream)
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    body = {"references": [{"doi": "10.1000/x"}]}
    async with browser() as c:
        c.headers.update(sender("192.0.2.1"))
        found = (await c.post(PAPERS + "/resolve", json=body)).raise_for_status().json()
        # Public mode hides the abstract and TLDR of candidates too.
        candidate = found["data"][0]["papers"][0]
        assert candidate["text_hidden"] and candidate["abstract"] is candidate["tldr"] is None
        assert "withheld" not in json.dumps(found)
        # An answer that does not fit the request is an upstream failure.
        two = {"references": [{"doi": "10.1000/x"}, {"doi": "10.1000/y"}]}
        assert (await c.post(PAPERS + "/resolve", json=two)).status_code == 503
        # One list is matched at a time, of all clients. One request of another client waits and
        # goes before the next part of the first list; any more are refused at once.
        entered.clear()
        release.clear()
        first = asyncio.create_task(c.post(PAPERS + "/resolve", json=body))
        await entered.wait()
        waiting = asyncio.create_task(
            c.post(PAPERS + "/resolve", json=body, headers=sender("192.0.2.2"))
        )
        await asyncio.sleep(0.2)
        third = await c.post(PAPERS + "/resolve", json=body, headers=sender("192.0.2.3"))
        assert third.status_code == 429 and third.headers["retry-after"]
        entered.clear()
        release.set()
        assert (await first).status_code == 200
        assert (await waiting).status_code == 200
