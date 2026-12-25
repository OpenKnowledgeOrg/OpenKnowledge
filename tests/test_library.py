"""The library, with a fake WorkOS and search and a real Postgres."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date

import httpx
import pytest
from sqlalchemy import text

from openknowledge_contracts.api import Citation, CitedPaper, PaperBatch, PaperIds
from openknowledge_contracts.library import (
    MAX_NOTE,
    MAX_SAVED_LOOKUP,
    NewFolder,
    Reference,
)
from services.app.main import create_app
from services.app.user.database import pool
from services.app.user.library import Library, LibraryFull, Maxima
from services.observability import logger
from tests import test_user_access as access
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


@asynccontextmanager
async def person(hosted: Hosted, subject: str) -> AsyncGenerator[httpx.AsyncClient]:
    """Another browser, signed in as somebody else."""
    hosted.workos.subject = subject
    async with client(hosted.app) as browser:
        other = Hosted(hosted.app, browser, hosted.workos, hosted.database)
        assert await other.sign_in() == "/"
        browser.headers.update(await other.csrf())
        yield browser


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
        assert "abstract" not in saved["paper"] and saved["note"] == ""
        # Saving again changes nothing and asks search no more.
        assert (await a.put(f"{LIBRARY}/papers/7")).json() == saved and search == [["7"]]
        missing = await a.put(f"{LIBRARY}/papers/404")
        assert missing.status_code == 404 and missing.json()["code"] == "paper_not_found"
        note = {"note": PRIVATE[0]}
        assert (await a.put(f"{LIBRARY}/papers/7/note", json=note)).json()["note"] == PRIVATE[0]
        folder = (await a.post(f"{LIBRARY}/folders", json={"name": PRIVATE[1]})).json()
        assert folder["colour"] == "accent" and folder["paper_count"] == 0
        # A folder name once per account, trimmed and ignoring case, also on a rename.
        again = await a.post(f"{LIBRARY}/folders", json={"name": " PRIVATE folder "})
        assert (again.status_code, again.json()["code"]) == (409, "folder_exists")
        other = (await a.post(f"{LIBRARY}/folders", json={"name": "Other"})).json()
        renamed = await a.patch(f"{LIBRARY}/folders/{other['id']}", json={"name": PRIVATE[1]})
        assert (renamed.status_code, renamed.json()["code"]) == (409, "folder_exists")
        assert (await a.delete(f"{LIBRARY}/folders/{other['id']}")).status_code == 204
        inside = f"{LIBRARY}/folders/{folder['id']}/papers/7"
        assert (await a.put(inside)).status_code == 204
        query = {"name": "Query", "request": {"q": PRIVATE[2], "year_from": 2020}}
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
        mine = await b.post(f"{LIBRARY}/folders", json={"name": PRIVATE[1]})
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
        for body in ({"name": " "}, {"name": "x" * 101}, {"name": "x", "colour": "#fff"}):
            assert (await a.post(f"{LIBRARY}/folders", json=body)).status_code == 400
        query = {"name": "x", "request": {"q": "x", "limit": 1000}}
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
        folder = (await a.post(f"{LIBRARY}/folders", json={"name": "F"})).json()
        await a.put(f"{LIBRARY}/folders/{folder['id']}/papers/7")
        await a.post(f"{LIBRARY}/searches", json={"name": "S", "request": {"q": "x"}})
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


async def test_limits_hold_in_parallel(hosted: Hosted) -> None:
    await hosted.sign_in()
    [(account,)] = await hosted.database.run("SELECT id FROM app.accounts")
    engine = pool(hosted.database.connect)
    library = Library(engine, Maxima(papers=3, folders=3, searches=3))

    try:
        tries = [
            *(library.save(account, Reference.of(cited(str(i)))) for i in range(5)),
            *(library.create_folder(account, NewFolder(name=f"F{i}")) for i in range(5)),
        ]
        results = await asyncio.gather(*tries, return_exceptions=True)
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
        [(kept, _), *_] = await library.references(account, None) or []
        assert (await library.save(account, kept)).paper == kept

        # The same new name at once: one folder, the others are told it exists.
        await hosted.database.run("DELETE FROM app.library_folders")
        names = ("Same", " same", "SAME")
        same = (library.create_folder(account, NewFolder(name=n)) for n in names)
        results = await asyncio.gather(*same, return_exceptions=True)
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
        assert (await a.post(f"{LIBRARY}/folders", json={"name": "One"})).status_code == 201
        full = await a.post(f"{LIBRARY}/folders", json={"name": "Two"})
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
