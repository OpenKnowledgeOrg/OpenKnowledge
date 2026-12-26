"""The library, with a fake WorkOS and search and a real Postgres."""

import asyncio
import json
import re
import socket
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date
from functools import partial
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from openknowledge_contracts.api import Citation, CitedPaper, PaperBatch, PaperIds
from openknowledge_contracts.library import (
    MAX_NOTE,
    MAX_SAVED_LOOKUP,
    NewFolder,
    Reference,
)
from services.app.export import Entry, Writing
from services.app.library import _encoded  # pyright: ignore[reportPrivateUsage]
from services.app.main import create_app
from services.app.user.database import pool
from services.app.user.library import Library, LibraryFull, Maxima
from services.observability import logger
from tests import test_user_access as access
from tests.test_alpha_search import serving
from tests.test_graph_postgres import connect
from tests.test_user_access import Hosted, client

# The same app with login, a fake WorkOS and a real Postgres.
hosted = access.hosted
LIBRARY = "/api/v1/library"
PRIVATE = ["private note\nline two", "Private folder", "private saved query"]


def cited(paper_id: str) -> CitedPaper:
    return CitedPaper(
        id=paper_id,
        ids=PaperIds(doi=f"10.1000/{paper_id}", arxiv=None, pmid=None),
        title=f"Paper {paper_id}",
        abstract="Not kept",
        abstract_source="s2",
        tldr=None,
        reference_count=1,
        authors=["A. Doe"],
        author_count=6,
        venue="Venue",
        year=2026,
        citation_count=1,
        open_access=True,
        retracted=None,
        source="s2",
        release=None,
        licence=None,
        citation=Citation(
            authors=[f"Author {i}" for i in range(6)],
            author_ids=["123", None, None, None, None, "456"],
            journal="Journal",
            volume="1",
            pages="1-2",
            publication_date=date(2026, 1, 2),
            publication_types=["JournalArticle"],
        ),
    )


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """A search service that knows every paper but 404. Returns the IDs it was asked for."""
    asked: list[list[str]] = []

    async def answer(request: httpx.Request, **_: object) -> bytes:
        assert request.url.path == "/v1/papers/batch"
        ids: list[str] = json.loads(request.content)["ids"]
        asked.append(ids)
        found = [cited(i) for i in ids if i != "404"]
        return PaperBatch(data=found).model_dump_json().encode()

    monkeypatch.setattr("services.app.papers.fetch", answer)
    return asked


def new(name: str, **values: object) -> dict[str, object]:
    """A folder or saved search, with an ID of the client's choosing."""
    return {"id": str(uuid4()), "name": name, **values}


@asynccontextmanager
async def person(hosted: Hosted, subject: str) -> AsyncGenerator[httpx.AsyncClient]:
    """Another browser, signed in as somebody else."""
    hosted.workos.subject = subject
    async with client(hosted.app) as browser:
        other = Hosted(hosted.app, browser, hosted.workos, hosted.database)
        assert await other.sign_in() == "/"
        browser.headers.update(await other.csrf())
        yield browser


@pytest.fixture
def hidden_author(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_HIDDEN_AUTHOR_IDS", '["456"]')


async def test_hidden_author_links(
    hidden_author: None, hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with person(hosted, "user_A") as client:
        saved = (await client.put(f"{LIBRARY}/papers/7")).raise_for_status().json()
        assert saved["paper"]["author_ids"] == ["123", None, None, None, None, None]
        [(stored,)] = await hosted.database.run(
            "SELECT citation->'author_ids'->>5 FROM app.saved_papers"
        )
        assert stored is None
        await hosted.database.run(
            """UPDATE app.saved_papers SET citation =
               jsonb_set(citation, '{author_ids,5}', '"456"')"""
        )
        page = (await client.get(f"{LIBRARY}/papers")).raise_for_status().json()
        assert page["data"][0]["paper"] == saved["paper"]
        again = await client.put(f"{LIBRARY}/papers/7")
        assert again.raise_for_status().json()["paper"] == saved["paper"]
        changed = await client.put(f"{LIBRARY}/papers/7/note", json={"note": "Read"})
        assert changed.raise_for_status().json()["paper"] == saved["paper"]

        paper = cited("7").model_dump(mode="json")
        paper["author_ids"] = ["456"]
        meta = dict(
            flow="paper",
            interpretation="paper",
            limit=10,
            offset=0,
            total=1,
            total_relation="eq",
            next_offset=None,
            snapshot="papers-test",
        )

        async def answer(request: httpx.Request, **_: object) -> bytes:
            if request.url.path.endswith("/resolve"):
                match = dict(status="matched", by="doi", papers=[paper])
                return json.dumps(dict(data=[match], snapshot="papers-test")).encode()
            if request.url.path.endswith("/7"):
                detail = dict(
                    paper, snapshot="papers-test", abstract_truncated=False, tldr_truncated=False
                )
                return json.dumps(dict(data=detail)).encode()
            return json.dumps(dict(data=[paper], meta=meta)).encode()

        monkeypatch.setattr("services.app.papers.fetch", answer)
        papers = "/api/v1/papers"
        found = await client.post(papers, json={"q": "Paper"})
        assert found.raise_for_status().json()["data"][0]["author_ids"] == [None]
        detail = (await client.get(f"{papers}/7")).raise_for_status().json()
        assert detail["citation"]["author_ids"] == saved["paper"]["author_ids"]
        refs = {"references": [{"doi": "10.1000/7"}]}
        resolved = await client.post(f"{papers}/resolve", json=refs)
        assert resolved.raise_for_status().json()["data"][0]["papers"][0]["author_ids"] == [None]


async def test_two_people_never_see_each_others_library(
    hosted: Hosted,
    search: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with person(hosted, "user_A") as a, person(hosted, "user_B") as b:
        saved = (await a.put(f"{LIBRARY}/papers/7")).raise_for_status().json()
        assert saved["paper"]["authors"] == [f"Author {i}" for i in range(6)]
        assert saved["paper"]["author_ids"] == ["123", None, None, None, None, "456"]
        assert "abstract" not in saved["paper"] and saved["note"] == ""
        # Saving again changes nothing and asks search no more.
        assert (await a.put(f"{LIBRARY}/papers/7")).json() == saved and search == [["7"]]
        missing = await a.put(f"{LIBRARY}/papers/404")
        assert missing.status_code == 404 and missing.json()["code"] == "paper_not_found"
        note = {"note": PRIVATE[0]}
        assert (await a.put(f"{LIBRARY}/papers/7/note", json=note)).json()["note"] == PRIVATE[0]
        folder = (await a.post(f"{LIBRARY}/folders", json=new(PRIVATE[1]))).json()
        assert folder["colour"] == "accent" and folder["paper_count"] == 0
        # A folder name once per account, trimmed and ignoring case, also on a rename.
        again = await a.post(f"{LIBRARY}/folders", json=new(" PRIVATE folder "))
        assert (again.status_code, again.json()["code"]) == (409, "folder_exists")
        other = (await a.post(f"{LIBRARY}/folders", json=new("Other"))).json()
        renamed = await a.patch(f"{LIBRARY}/folders/{other['id']}", json={"name": PRIVATE[1]})
        assert (renamed.status_code, renamed.json()["code"]) == (409, "folder_exists")
        assert (await a.delete(f"{LIBRARY}/folders/{other['id']}")).status_code == 204
        inside = f"{LIBRARY}/folders/{folder['id']}/papers/7"
        assert (await a.put(inside)).status_code == 204
        query = new("Query", request={"q": PRIVATE[2], "year_from": 2020})
        assert (await a.post(f"{LIBRARY}/searches", json=query)).status_code == 201

        # Filtered by title, author names and the note, without LIKE wildcards of its own.
        await a.put(f"{LIBRARY}/papers/8")
        for q, found in (
            ("LINE two", ["7"]),
            ("paper 8", ["8"]),
            ("author 5", ["8", "7"]),
            ("%", []),
            ("_", []),
            ("paper%", []),
        ):
            page = (await a.post(f"{LIBRARY}/papers/query", json={"q": q})).json()
            assert [p["paper"]["id"] for p in page["data"]] == found, q
            assert page["meta"]["total"] == len(found)
        page = await a.post(
            f"{LIBRARY}/papers/query", json={"q": "author", "folder": folder["id"], "limit": 1}
        )
        assert page.json()["meta"] == {"total": 1, "limit": 1, "offset": 0, "next_offset": None}
        saved_ids = await a.post(f"{LIBRARY}/saved", json={"ids": ["9", "8", "7"]})
        assert saved_ids.json() == {"ids": ["8", "7"]}
        assert (await a.delete(f"{LIBRARY}/papers/8")).status_code == 204
        assert (await a.post(f"{LIBRARY}/saved", json={"ids": ["8"]})).json() == {"ids": []}

        # The other person's items look missing to B, and stay as they are.
        listed = (await b.get(f"{LIBRARY}/papers")).json()
        assert listed["data"] == [] and listed["meta"]["total"] == 0
        assert (await b.post(f"{LIBRARY}/saved", json={"ids": ["7"]})).json() == {"ids": []}
        page = (await b.post(f"{LIBRARY}/papers/query", json={"q": "line two"})).json()
        assert page["data"] == [] and page["meta"]["total"] == 0
        # Folder names are only compared within one account.
        mine = await b.post(f"{LIBRARY}/folders", json=new(PRIVATE[1]))
        assert mine.status_code == 201
        assert (await b.delete(f"{LIBRARY}/folders/{mine.json()['id']}")).status_code == 204
        for request, code in (
            (b.get(f"{LIBRARY}/papers", params={"folder": folder["id"]}), "folder_not_found"),
            (b.put(f"{LIBRARY}/papers/7/note", json={"note": "x"}), "paper_not_saved"),
            (b.patch(f"{LIBRARY}/folders/{folder['id']}", json={"name": "x"}), "folder_not_found"),
            (b.put(inside), "not_found"),
            (b.delete(inside), "not_found"),
            (
                b.get(f"{LIBRARY}/export", params={"format": "ris", "folder": folder["id"]}),
                "folder_not_found",
            ),
        ):
            refused = await request
            assert (refused.status_code, refused.json()["code"]) == (404, code)
        searches = (await a.get(f"{LIBRARY}/searches")).json()["data"]
        for path in (f"folders/{folder['id']}", "papers/7", f"searches/{searches[0]['id']}"):
            assert (await b.delete(f"{LIBRARY}/{path}")).status_code == 204
        assert (await b.get(f"{LIBRARY}/folders")).json() == {"data": []}
        assert (await b.get(f"{LIBRARY}/searches")).json() == {"data": []}

        listed = (await a.get(f"{LIBRARY}/papers", params={"folder": folder["id"]})).json()
        assert [(p["note"], p["folders"]) for p in listed["data"]] == [(PRIVATE[0], [folder["id"]])]
        assert searches[0]["request"]["q"] == PRIVATE[2]
        exported = await a.get(f"{LIBRARY}/export", params={"format": "bibtex"})
        assert exported.headers["content-disposition"].endswith('library.bib"')
        assert exported.text.count("@article{") == 1 and "0, Author and 1, Author" in exported.text
        assert "private note" not in exported.text
        # Notes only when asked for.
        exported = await a.get(f"{LIBRARY}/export", params={"format": "ris", "notes": "true"})
        assert "N1  - private note line two\r\n" in exported.text

        # A deleted folder keeps its papers.
        assert (await a.delete(f"{LIBRARY}/folders/{folder['id']}")).status_code == 204
        listed = (await a.get(f"{LIBRARY}/papers")).json()
        assert listed["meta"]["total"] == 1 and listed["data"][0]["folders"] == []

        # Changes need our own page.
        a.headers.pop("X-CSRF-Token")
        assert (await a.delete(f"{LIBRARY}/papers/7")).status_code == 403
    assert not [value for value in PRIVATE if value in caplog.text]
    assert "line two" not in caplog.text.lower()


async def test_bad_input_is_refused(hosted: Hosted, search: list[list[str]]) -> None:
    async with person(hosted, "user_A") as a:
        await a.put(f"{LIBRARY}/papers/7")
        for path, body in (
            ("papers/7/note", {"note": "x" * (MAX_NOTE + 1)}),
            ("papers/7/note", {"note": "\x00"}),
            ("papers/7/note", {"note": "x", "other": 1}),
        ):
            assert (await a.put(f"{LIBRARY}/{path}", json=body)).status_code == 400
        for body in (new(" "), new("x" * 101), new("x", colour="#fff"), {"name": "x"}):
            assert (await a.post(f"{LIBRARY}/folders", json=body)).status_code == 400
        query = new("x", request={"q": "x", "limit": 1000})
        assert (await a.post(f"{LIBRARY}/searches", json=query)).status_code == 400
        assert (await a.get(f"{LIBRARY}/papers", params={"limit": 101})).status_code == 400
        for body in ({"q": ""}, {"q": "x" * 101}, {"q": "\x00"}, {"q": "x", "other": 1}):
            assert (await a.post(f"{LIBRARY}/papers/query", json=body)).status_code == 400
        for ids in ([], ["7", "7"], [str(i) for i in range(MAX_SAVED_LOOKUP + 1)], ["01"]):
            assert (await a.post(f"{LIBRARY}/saved", json={"ids": ids})).status_code == 400
        assert (await a.get(f"{LIBRARY}/export", params={"format": "docx"})).status_code == 400
        assert (await a.put(f"{LIBRARY}/papers/01")).status_code == 400
    assert search == [["7"]]


async def test_deleting_the_account_deletes_its_library(
    hosted: Hosted, search: list[list[str]]
) -> None:
    async with person(hosted, "user_A") as a:
        await a.put(f"{LIBRARY}/papers/7")
        folder = (await a.post(f"{LIBRARY}/folders", json=new("F"))).json()
        await a.put(f"{LIBRARY}/folders/{folder['id']}/papers/7")
        await a.post(f"{LIBRARY}/searches", json=new("S", request={"q": "x"}))
    tables = ("saved_papers", "library_folders", "folder_papers", "saved_searches")
    count = " + ".join(f"(SELECT count(*) FROM app.{table})" for table in tables)
    assert await hosted.database.run(f"SELECT {count}") == [(4,)]
    engine = connect()
    try:
        async with engine.begin() as connection:
            await connection.execute(text("SET LOCAL ROLE app_operator"))
            for table in tables:
                with pytest.raises(Exception, match="permission denied"):
                    async with connection.begin_nested():
                        await connection.execute(text(f"TABLE app.{table}"))
            deleted = await connection.execute(
                text("DELETE FROM app.accounts WHERE subject = 'user_A'")
            )
            assert deleted.rowcount == 1
    finally:
        await engine.dispose()
    assert await hosted.database.run(f"SELECT {count}") == [(0,)]


async def unlocked[T](write: Callable[[], Awaitable[T]]) -> T:
    """The write, repeated while a busy machine lets it wait too long for the account row."""
    for _ in range(10):
        try:
            return await write()
        except OperationalError as error:
            if "lock timeout" not in str(error):
                raise
    return await write()


async def test_limits_hold_in_parallel(hosted: Hosted) -> None:
    await hosted.sign_in()
    [(account,)] = await hosted.database.run("SELECT id FROM app.accounts")
    engine = pool(hosted.database.connect)
    library = Library(engine, Maxima(papers=3, folders=3, searches=3))

    try:
        tries = [
            *(partial(library.save, account, Reference.of(cited(str(i)))) for i in range(5)),
            *(
                partial(library.create_folder, account, NewFolder(id=uuid4(), name=f"F{i}"))
                for i in range(5)
            ),
        ]
        results = await asyncio.gather(*map(unlocked, tries), return_exceptions=True)
        refused = [r for r in results if isinstance(r, Exception)]
        assert len(refused) == 4 and all(isinstance(r, LibraryFull) for r in refused)
        assert sorted(r.kind for r in refused if isinstance(r, LibraryFull)) == [
            "folders",
            "folders",
            "saved_papers",
            "saved_papers",
        ]
        assert len(await library.folders(account)) == 3
        assert await hosted.database.run("SELECT count(*) FROM app.saved_papers") == [(3,)]
        # Saving a paper again is no new paper, also when the library is full.
        read = await library.references(account, None, notes=False, after=None, limit=1)
        assert read is not None
        [(kept, _)], _ = read
        assert (await library.save(account, kept)).paper == kept

        # The same new name at once: one folder, the others are told it exists.
        await hosted.database.run("DELETE FROM app.library_folders")
        names = ("Same", " same", "SAME")
        same = (
            partial(library.create_folder, account, NewFolder(id=uuid4(), name=n)) for n in names
        )
        results = await asyncio.gather(*map(unlocked, same), return_exceptions=True)
        codes = sorted(getattr(r, "code", "created") for r in results)
        assert codes == ["created", "folder_exists", "folder_exists"]
    finally:
        await engine.dispose()


@pytest.fixture
def one_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Room for one folder only, in an app made after this."""
    monkeypatch.setenv("OK_LIBRARY_FOLDERS", "1")


async def test_a_full_library_is_a_warning(
    one_folder: None,
    hosted: Hosted,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    small = hosted
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with person(small, "user_A") as a:
        assert (await a.post(f"{LIBRARY}/folders", json=new("One"))).status_code == 201
        full = await a.post(f"{LIBRARY}/folders", json=new("Two"))
        assert (full.status_code, full.json()["code"]) == (409, "limit_reached")
    [(account,)] = await small.database.run("SELECT id FROM app.accounts")
    [warning] = [r for r in caplog.records if r.levelname == "WARNING"]
    event = json.loads(warning.getMessage())
    assert (event["error"], event["outcome"]) == ("limit_reached", "folders_full")
    assert event["account"] == str(account) and "Two" not in caplog.text


async def test_dev_has_no_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_MODE", "dev")
    origin = "http://127.0.0.1:8110"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url=origin
    ) as c:
        assert (await c.get(f"{LIBRARY}/papers")).status_code == 401
        await c.get("/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"})
        refused = await c.get(f"{LIBRARY}/papers")
        assert (refused.status_code, refused.json()["code"]) == (503, "library_unavailable")


def sender(
    browser: httpx.AsyncClient, method: str, path: str, body: object = None
) -> Callable[[], Awaitable[httpx.Response]]:
    return lambda: browser.request(method, f"{LIBRARY}/{path}", json=body)


async def confirmed(send: Callable[[], Awaitable[httpx.Response]]) -> httpx.Response:
    """Send until there is an answer other than 429, as the web client does."""
    for _ in range(50):
        answer = await send()
        if answer.status_code != 429:
            return answer
        assert int(answer.headers["Retry-After"]) >= 1
        await asyncio.sleep(0.02)
    raise AssertionError("never confirmed")


async def test_a_change_whose_answer_got_lost_can_be_repeated(
    hosted: Hosted, search: list[list[str]]
) -> None:
    async with person(hosted, "user_A") as a, person(hosted, "user_B") as b:
        folder = new("Reading", colour="green")
        made = [await a.post(f"{LIBRARY}/folders", json=folder) for _ in range(2)]
        assert [r.status_code for r in made] == [201, 201] and made[0].json() == made[1].json()
        changed = await a.post(f"{LIBRARY}/folders", json=folder | {"colour": "red"})
        assert (changed.status_code, changed.json()["code"]) == (409, "id_conflict")
        # Another account may use the same ID, and neither of them notices.
        theirs = await b.post(f"{LIBRARY}/folders", json=folder | {"name": "Theirs"})
        assert theirs.status_code == 201 and theirs.json()["id"] == folder["id"]
        [mine] = (await a.get(f"{LIBRARY}/folders")).json()["data"]
        assert (mine["name"], mine["colour"]) == ("Reading", "green")

        query = new("Query", request={"q": "x"})
        made = [await a.post(f"{LIBRARY}/searches", json=query) for _ in range(2)]
        assert [r.status_code for r in made] == [201, 201] and made[0].json() == made[1].json()
        changed = await a.post(f"{LIBRARY}/searches", json=query | {"request": {"q": "y"}})
        assert (changed.status_code, changed.json()["code"]) == (409, "id_conflict")
        assert len((await a.get(f"{LIBRARY}/searches")).json()["data"]) == 1

        inside = f"{LIBRARY}/folders/{folder['id']}/papers/7"
        for send in (
            lambda: a.put(f"{LIBRARY}/papers/7"),
            lambda: a.put(f"{LIBRARY}/papers/7/note", json={"note": "Read again"}),
            lambda: a.put(inside),
            lambda: a.delete(inside),
            lambda: a.delete(f"{LIBRARY}/papers/7?discard_note=true"),
        ):
            first, again = await send(), await send()
            assert first.is_success and (first.status_code, first.text) == (
                again.status_code,
                again.text,
            )
        assert search == [["7"]]


async def test_concurrent_note_edits_and_removal(
    hosted: Hosted,
    search: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    paper = f"{LIBRARY}/papers/7"
    async with person(hosted, "user_A") as a:
        (await a.put(paper)).raise_for_status()
        original = {"note": PRIVATE[0]}
        (await a.put(f"{paper}/note", json=original)).raise_for_status()
        edits = [{"previous": PRIVATE[0], "note": f"private draft {i}"} for i in range(2)]
        answers = await asyncio.gather(
            *(confirmed(sender(a, "PUT", "papers/7/note", edit)) for edit in edits)
        )
        saved, conflict = sorted(answers, key=lambda answer: answer.status_code)
        assert (saved.status_code, conflict.status_code) == (200, 409)
        stored = saved.json()["note"]
        assert stored in {edit["note"] for edit in edits}
        assert conflict.json()["code"] == "note_changed" and conflict.json()["note"] == stored
        late = await a.put(f"{paper}/note", json=original)
        assert late.status_code == 409 and late.json()["note"] == stored
        refused = await a.delete(paper)
        assert (refused.status_code, refused.json()["code"]) == (409, "has_note")
        assert (await a.put(paper)).json()["note"] == stored
        assert (await a.delete(paper, params={"discard_note": True})).status_code == 204
        assert (await a.delete(paper)).status_code == 204
        assert "private note" not in caplog.text and "private draft" not in caplog.text


async def test_two_people_writing_in_a_burst_get_everything_stored(
    hosted: Hosted, search: list[list[str]]
) -> None:
    async with person(hosted, "user_A") as a, person(hosted, "user_B") as b:
        writes: list[Callable[[], Awaitable[httpx.Response]]] = []
        for browser, first in ((a, 0), (b, 10)):
            folders = [new(f"F{i}") for i in range(2)]
            searches = [new(f"S{i}", request={"q": str(i)}) for i in range(2)]
            for i in range(2):
                writes += [
                    sender(browser, "PUT", f"papers/{first + i}"),
                    sender(browser, "POST", "folders", folders[i]),
                    sender(browser, "POST", "searches", searches[i]),
                ]
        answers = await asyncio.gather(*(confirmed(write) for write in writes))
        assert all(answer.is_success for answer in answers)
        for browser in (a, b):
            assert (await browser.get(f"{LIBRARY}/papers")).json()["meta"]["total"] == 2
            assert len((await browser.get(f"{LIBRARY}/folders")).json()["data"]) == 2
            assert len((await browser.get(f"{LIBRARY}/searches")).json()["data"]) == 2


async def test_one_save_at_a_time_per_account(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()

    async def slow(request: httpx.Request, **_: object) -> bytes:
        await gate.wait()
        ids: list[str] = json.loads(request.content)["ids"]
        return PaperBatch(data=[cited(i) for i in ids]).model_dump_json().encode()

    monkeypatch.setattr("services.app.papers.fetch", slow)
    async with person(hosted, "user_A") as a, person(hosted, "user_B") as b:
        first = asyncio.create_task(a.put(f"{LIBRARY}/papers/1"))
        theirs = asyncio.create_task(b.put(f"{LIBRARY}/papers/2"))
        await asyncio.sleep(0.1)
        second = await a.put(f"{LIBRARY}/papers/3")
        assert (second.status_code, second.headers["Retry-After"]) == (429, "1")
        gate.set()
        assert [(await task).status_code for task in (first, theirs)] == [200, 200]
        assert (await a.put(f"{LIBRARY}/papers/3")).status_code == 200


async def test_a_save_that_renews_the_session_keeps_it(
    hosted: Hosted, search: list[list[str]]
) -> None:
    # Tokens run out at once, so both checks of a save renew. Each refresh token works once.
    hosted.workos.lifetime = 0
    hosted.workos.rotates = True
    async with person(hosted, "user_A") as a:
        assert (await a.put(f"{LIBRARY}/papers/7")).status_code == 200
        assert (await a.get(f"{LIBRARY}/papers")).json()["meta"]["total"] == 1
    assert hosted.workos.calls.count("authenticate") >= 3


async def test_a_burst_past_the_account_places_is_told_to_come_back(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()

    async def held(*_: object, discard_note: bool) -> None:
        await gate.wait()

    monkeypatch.setattr(Library, "remove", held)
    async with person(hosted, "user_A") as a:
        # Three run and seven wait for the places of account checks.
        burst = [asyncio.create_task(a.delete(f"{LIBRARY}/papers/{i}")) for i in range(10)]
        await asyncio.sleep(0.2)
        refused = await a.delete(f"{LIBRARY}/papers/99")
        assert (refused.status_code, refused.headers["Retry-After"]) == (429, "1")
        gate.set()
        assert {(await deletion).status_code for deletion in burst} == {204}


async def test_a_note_of_the_longest_characters_fits(
    hosted: Hosted, search: list[list[str]]
) -> None:
    note = "\U0001f9ec" * MAX_NOTE
    async with person(hosted, "user_A") as a:
        await a.put(f"{LIBRARY}/papers/7")
        # As a browser sends it, and with every character escaped as a surrogate pair.
        for ascii in (False, True):
            body = json.dumps({"note": note, "previous": note if ascii else ""}, ensure_ascii=ascii)
            headers = {"Content-Type": "application/json"}
            changed = await a.put(f"{LIBRARY}/papers/7/note", content=body, headers=headers)
            assert changed.status_code == 200 and changed.json()["note"] == note


async def test_an_export_is_written_in_pages_and_refused_beyond_its_size(
    hosted: Hosted,
    search: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    monkeypatch.setattr("services.app.library.EXPORT_PAGE", 2)
    async with person(hosted, "user_A") as a:
        for paper in ("3", "1", "2", "5", "4"):
            await a.put(f"{LIBRARY}/papers/{paper}")
            await a.put(f"{LIBRARY}/papers/{paper}/note", json={"note": PRIVATE[0]})
        for kind, notes in (("bibtex", "false"), ("ris", "true"), ("csl-json", "true")):
            exported = await a.get(f"{LIBRARY}/export", params={"format": kind, "notes": notes})
            assert int(exported.headers["content-length"]) == len(exported.content)
            if kind == "csl-json":
                items = exported.json()
                assert [i["DOI"] for i in items] == [f"10.1000/{p}" for p in "31254"]
                # One key each, also across pages.
                assert len({i["id"] for i in items}) == 5
                assert {i["note"] for i in items} == {PRIVATE[0]}
        assert exported.text.endswith("\n]\n")
        monkeypatch.setattr("services.app.library.MAX_EXPORT_BYTES", len(exported.content) - 1)
        refused = await a.get(f"{LIBRARY}/export", params={"format": "csl-json", "notes": "true"})
        assert (refused.status_code, refused.json()["code"]) == (422, "export_too_large")
        # Without notes it fits again.
        assert (await a.get(f"{LIBRARY}/export", params={"format": "csl-json"})).is_success
    warned = [json.loads(r.getMessage()) for r in caplog.records if r.levelname == "WARNING"]
    assert [e["outcome"] for e in warned] == ["export_too_large"]
    assert PRIVATE[0] not in caplog.text


def gated(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Exports that wait for the event before their first query."""
    gate = asyncio.Event()
    references = Library.references

    async def held(*args: object, **kwargs: object) -> object:
        await gate.wait()
        return await references(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(Library, "references", held)
    return gate


async def test_three_exports_at_most_one_each(
    hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = gated(monkeypatch)
    params = {"format": "ris"}
    async with (
        person(hosted, "user_A") as a,
        person(hosted, "user_B") as b,
        person(hosted, "user_C") as c,
        person(hosted, "user_D") as d,
    ):
        running: list[asyncio.Task[httpx.Response]] = []
        for browser in (a, b, c):
            running.append(asyncio.create_task(browser.get(f"{LIBRARY}/export", params=params)))
            await asyncio.sleep(0.1)
        for browser in (a, d):
            refused = await browser.get(f"{LIBRARY}/export", params=params)
            assert (refused.status_code, refused.headers["Retry-After"]) == (429, "5")
        gate.set()
        assert [(await t).status_code for t in running] == [200, 200, 200]


@asynccontextmanager
async def raw(url: str, browser: httpx.AsyncClient) -> AsyncGenerator[asyncio.StreamReader]:
    """An export over a socket that reads only when the test does."""
    host, port = url.removeprefix("http://").split(":")
    sock = socket.socket()
    # A small window, so that the server soon has to wait.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.connect((host, int(port)))
    reader, writer = await asyncio.open_connection(sock=sock)
    cookies = "; ".join(f"{name}={value}" for name, value in browser.cookies.items())
    lines = [
        f"GET {LIBRARY}/export?format=bibtex&notes=true HTTP/1.1",
        f"Host: {browser.base_url.host}",
        "X-Forwarded-Proto: https",
        f"Cookie: {cookies}",
        *(f"{name}: {value}" for name, value in browser.headers.items()),
    ]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
    await writer.drain()
    try:
        yield reader
    finally:
        writer.close()


async def test_a_download_that_stalls_is_cut_off_and_frees_its_place(
    hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.app.library.SEND_SECONDS", 1)
    async with person(hosted, "user_A") as a, serving(hosted.app, proxy=True) as url:
        await a.put(f"{LIBRARY}/papers/7")
        # Some 23 MiB of BibTeX, more than the buffers of a connection hold.
        await hosted.database.run("""
            INSERT INTO app.saved_papers (account_id, paper_id, citation, note)
            SELECT account_id, (1000 + g)::text,
                citation || jsonb_build_object('id', (1000 + g)::text), repeat('\\', 20000)
            FROM app.saved_papers, generate_series(1, 74) g
        """)
        async with raw(url, a) as stalled:
            ris = {"format": "ris"}
            await asyncio.sleep(0.5)
            assert (await a.get(f"{LIBRARY}/export", params=ris)).status_code == 429
            await asyncio.sleep(2)
            # Its place is free while it still holds the connection.
            assert (await a.get(f"{LIBRARY}/export", params=ris)).is_success
            async with asyncio.timeout(20):
                head = await stalled.readuntil(b"\r\n\r\n")
                length = re.search(rb"content-length: (\d+)", head, re.I)
                assert length
                body = await stalled.read()
            assert head.startswith(b"HTTP/1.1 200") and 0 < len(body) < int(length[1])


async def test_a_client_that_leaves_while_its_export_is_built_frees_its_place(
    hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = gated(monkeypatch)
    async with person(hosted, "user_A") as a, serving(hosted.app, proxy=True) as url:
        async with raw(url, a):
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.2)
        gate.set()
        assert (await a.get(f"{LIBRARY}/export", params={"format": "ris"})).is_success


async def test_a_paper_saved_again_during_its_export_is_written_once(
    hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.app.library.EXPORT_PAGE", 2)
    references = Library.references
    again: list[httpx.Response] = []
    async with person(hosted, "user_A") as a:

        async def resaved(*args: object, **kwargs: object) -> object:
            # Between the first page and the second.
            if kwargs["after"] is not None and not again:
                again.append(await a.delete(f"{LIBRARY}/papers/3"))
                again.append(await a.put(f"{LIBRARY}/papers/3"))
            return await references(*args, **kwargs)  # pyright: ignore[reportArgumentType]

        for paper in ("3", "1", "2"):
            await a.put(f"{LIBRARY}/papers/{paper}")
        monkeypatch.setattr(Library, "references", resaved)
        exported = await a.get(f"{LIBRARY}/export", params={"format": "csl-json"})
        assert [r.is_success for r in again] == [True, True]
        assert [i["DOI"] for i in exported.json()] == ["10.1000/3", "10.1000/1", "10.1000/2"]


async def test_an_export_keeps_its_place_until_its_worker_thread_is_done(
    hosted: Hosted, search: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("services.app.library.EXPORT_SECONDS", 0.3)
    started, working = threading.Event(), threading.Event()
    encoded = _encoded

    def slow(writing: Writing, entries: list[Entry], *, done: bool) -> bytes:
        started.set()
        working.wait(10)
        return encoded(writing, entries, done=done)

    monkeypatch.setattr("services.app.library._encoded", slow)
    async with person(hosted, "user_A") as a:
        await a.put(f"{LIBRARY}/papers/7")
        ris = {"format": "ris"}
        late = asyncio.create_task(a.get(f"{LIBRARY}/export", params=ris))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            await asyncio.sleep(0.5)
            # Past its time, but the thread still writes: the place stays taken.
            assert (await a.get(f"{LIBRARY}/export", params=ris)).status_code == 429
        finally:
            working.set()
        assert ((await late).status_code, (await late).json()["code"]) == (503, "export_timeout")
        assert (await a.get(f"{LIBRARY}/export", params=ris)).is_success


async def test_outdated_rows_stay_visible_and_deletable(
    hosted: Hosted,
    search: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with person(hosted, "user_A") as a:
        for paper in ("7", "8"):
            await a.put(f"{LIBRARY}/papers/{paper}")
        folder, query = new("F"), new("Q", request={"q": "x"})
        await a.post(f"{LIBRARY}/folders", json=folder)
        await a.post(f"{LIBRARY}/searches", json=query)
        for change in (
            """UPDATE app.saved_papers SET citation = '{"title": "secret", "authors": null}'
            WHERE paper_id = '7'""",
            "UPDATE app.library_folders SET colour = 'teal'",
            """UPDATE app.saved_searches SET request = '{"q": "secret", "limit": 100000}'""",
        ):
            await hosted.database.run(change)
        listed = (await a.get(f"{LIBRARY}/papers")).json()["data"]
        assert {p["paper"]["id"]: (p["outdated"], p["paper"]["title"]) for p in listed} == {
            "7": (True, None),
            "8": (False, "Paper 8"),
        }
        filtered = await a.post(f"{LIBRARY}/papers/query", json={"q": "paper"})
        assert filtered.json()["meta"]["total"] == 1
        assert (await a.get(f"{LIBRARY}/folders")).json()["data"][0]["colour"] == "accent"
        assert (await a.get(f"{LIBRARY}/searches")).json()["data"][0]["request"] is None
        exported = await a.get(f"{LIBRARY}/export", params={"format": "csl-json"})
        assert len(exported.json()) == 2
        for path in ("papers/7", f"folders/{folder['id']}", f"searches/{query['id']}"):
            assert (await a.delete(f"{LIBRARY}/{path}")).status_code == 204
    events = [json.loads(r.getMessage()) for r in caplog.records if r.levelname == "WARNING"]
    assert {(e["kind"], e["id"]) for e in events} == {
        ("saved_paper", "7"),
        ("folder", folder["id"]),
        ("saved_search", query["id"]),
    }
    assert "secret" not in caplog.text


async def test_a_database_without_the_library_is_named_in_the_log(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(logger, "handlers", [caplog.handler])
    async with person(hosted, "user_A") as a:
        await hosted.database.run("DROP TABLE app.saved_searches")
        refused = await a.get(f"{LIBRARY}/searches")
    assert refused.status_code == 503
    [event] = [json.loads(r.getMessage()) for r in caplog.records if r.levelname == "ERROR"]
    assert event["exception"] == "library_not_migrated"
    assert event["sqlstate"] == "42P01" and event["account"] is None
