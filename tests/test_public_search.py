"""Anonymous search behind Cloudflare's client header."""

import asyncio
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from openknowledge_contracts.api import (
    READ_SECONDS,
    Paper,
    PaperDetail,
    PaperIds,
    PaperLookup,
    SearchMeta,
    SearchResponse,
)
from services.app.limits import DETAIL, LOGIN, SEARCH, UPSTREAM_SECONDS, Limiter
from services.app.main import create_app as web
from services.app.settings import Settings as AppSettings
from services.app.user.sessions import Sessions
from services.search.main import create_app as search
from services.search.papers import Settings as SearchSettings
from tests.test_alpha_search import serving

PAPERS = "/api/v1/papers"
SIGN_IN = "/api/v1/auth/login"
SENDER = "CF-Connecting-IP"


@pytest.fixture(autouse=True)
def public(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in AppSettings.model_fields | SearchSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("OK_PUBLIC_SEARCH", "true")
    monkeypatch.setenv("OK_APP_ORIGIN", "https://app.example")


@asynccontextmanager
async def browser() -> AsyncGenerator[httpx.AsyncClient]:
    headers = {"Host": "app.example", "X-Forwarded-Proto": "https"}
    async with (
        serving(web(), proxy=True) as url,
        httpx.AsyncClient(base_url=url, headers=headers, trust_env=False) as client,
    ):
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

    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    monkeypatch.setenv("OPENSEARCH_USERNAME", "test-reader")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
    async with asyncio.timeout(10), serving(store) as origin:
        monkeypatch.setenv("OPENSEARCH_URL", origin)
        async with serving(search()) as private:
            monkeypatch.setenv("OK_SEARCH_URL", private)
            async with browser() as c:

                async def get(address: str, q: str = "x", offset: int = 0) -> httpx.Response:
                    params = {"q": q, "offset": offset}
                    return await c.get(PAPERS, params=params, headers=sender(address))

                greedy = [asyncio.create_task(get("2001:db8:1:1::1", "slow")) for _ in range(2)]
                for _ in greedy:
                    await arrived.get()
                # The browser leaves, but the store still works on both searches.
                for task in greedy:
                    task.cancel()
                await asyncio.gather(*greedy, return_exceptions=True)
                refused = await get("2001:db8:1:1:ffff::2")
                assert refused.status_code == 429 and refused.headers["retry-after"] == "2"
                for address in ("2001:db8:1:2::1", "::ffff:198.51.100.7"):
                    assert (await get(address)).status_code == 200
                # Once the store has failed them, the slots are free again.
                finish.set()
                assert (await get("2001:db8:1:1::1", "slow")).status_code == 503
                assert (await get("2001:db8:1:1::1")).json()["meta"]["next_offset"] == 10

                assert (await get("198.51.100.7", offset=190)).json()["meta"]["next_offset"] is None
                assert (await get("198.51.100.7", offset=191)).status_code == 400
                # Public search must not open a development session on a deployment.
                sign_in = await c.get(
                    SIGN_IN, headers={**sender("198.51.100.7"), "Sec-Fetch-Site": "same-origin"}
                )
                assert sign_in.status_code == 403 and "set-cookie" not in sign_in.headers


async def test_sessions_and_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_session(*_: object) -> None:
        raise AssertionError("public search read a session")

    monkeypatch.setattr(Sessions, "_current", no_session)
    # The clock stands still, so budgets do not refill.
    monkeypatch.setattr("services.app.main.Limiter", partial(Limiter, clock=lambda: 0))
    for name, value in dict(
        OK_APP_MODE="workos",
        WORKOS_CLIENT_ID="client_Test",
        WORKOS_ISSUER="https://api.workos.com",
        WORKOS_API_KEY=secrets.token_urlsafe(),
    ).items():
        monkeypatch.setenv(name, value)
    query = {"q": "x"}
    async with browser() as c:
        for path in (PAPERS + "?q=x", PAPERS + "?bad", PAPERS + "/42", PAPERS + "/bad", SIGN_IN):
            for headers in (
                [],
                [(SENDER, "192.0.2.1")] * 2,
                [(SENDER, "192.0.2.1, 192.0.2.2")],
                [(SENDER, "fe80::1%eth0")],
                [("X-Forwarded-For", "192.0.2.1")],
                [(SENDER, "192.0.2.1"), ("Host", "other.example")],
            ):
                assert (await c.get(path, headers=headers)).status_code == 403
        # Without a search service, an admitted request ends in 503.
        for _ in range(SEARCH.burst):
            allowed = await c.get(PAPERS, params=query, headers=sender("192.0.2.1"))
            assert allowed.status_code == 503
        limited = await c.get(PAPERS, params=query, headers=sender("192.0.2.1"))
        assert limited.status_code == 429 and limited.headers["retry-after"] == "1"
        mapped = await c.get(PAPERS, params=query, headers=sender("::ffff:192.0.2.1"))
        assert mapped.status_code == 429

        for _ in range(LOGIN.burst - 1):
            assert (await c.get(SIGN_IN, headers=sender("192.0.2.1"))).status_code == 303
        callback = "/api/v1/auth/callback"
        answer = {"code": "x", "state": "x" * 43}
        for status in (403, 429):
            late = await c.get(callback, params=answer, headers=sender("192.0.2.1"))
            assert late.status_code == status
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
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    async with asyncio.timeout(10), browser() as c:

        def look_up(address: str) -> asyncio.Task[httpx.Response]:
            return asyncio.create_task(c.get(PAPERS + "/42", headers=sender(address)))

        first = look_up("192.0.2.1")
        await arrived.get()
        second = look_up("192.0.2.2")
        # Longer than a search waits. The one slot stays taken meanwhile.
        done, _ = await asyncio.wait((second,), timeout=SEARCH.wait_seconds + 0.5)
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
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_SEARCH_TOKEN", token)
    monkeypatch.setenv("OPENSEARCH_USERNAME", "test-reader")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    async with asyncio.timeout(10), serving(store) as origin:
        monkeypatch.setenv("OPENSEARCH_URL", origin)
        async with (
            serving(search()) as url,
            httpx.AsyncClient(base_url=url, headers=headers, trust_env=False) as c,
        ):
            # The deadline covers more than the store: here the body never ends.
            assert (await c.post("/v1/papers", content=stalled())).status_code == 504
            assert (await c.get("/v1/papers/42")).status_code == 504
            async with asyncio.timeout(1):
                await left.wait()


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
        author_count=1,
        venue="Venue",
        year=2026,
        citation_count=1,
        open_access=True,
        retracted=False,
        source="s2",
        release="2026-11-01",
        licence="CC-BY",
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
        found = (await c.get(PAPERS, params={"q": "x"})).json()["data"][0]
        opened = (await c.get(PAPERS + "/42")).json()
    for answer, original in ((found, page.data[0]), (opened, detail)):
        expected = original.model_dump()
        if not shown:
            expected |= {name: value for name, value in no_text.items() if name in expected}
        assert answer == expected
