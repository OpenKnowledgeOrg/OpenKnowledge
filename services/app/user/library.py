"""The library of each account. Schema and rights are in migrations/postgres."""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import Row, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from openknowledge_contracts.api import PaperIds, SearchRequest
from openknowledge_contracts.library import (
    Colour,
    Folder,
    LibraryFilter,
    LibraryMeta,
    NewFolder,
    NewSavedSearch,
    NoteChange,
    Reference,
    SavedPaper,
    SavedPapers,
    SavedSearch,
)
from services.http import Problem
from services.observability import logger

# Where a page of saved papers ended: when and which was saved last.
type Mark = tuple[datetime, str]

_PAPER = """
    p.account_id, p.paper_id, p.citation, p.note, p.saved_at, ARRAY(
        SELECT f.folder_id FROM app.folder_papers f
        WHERE f.account_id = p.account_id AND f.paper_id = p.paper_id ORDER BY f.folder_id
    ) AS folders
"""
_FOLDER = """
    id, account_id, name, colour, created_at, (
        SELECT count(*) FROM app.folder_papers f
        WHERE f.account_id = d.account_id AND f.folder_id = d.id
    ) AS paper_count
"""
# Saved papers in one folder, or whose title, author names or note contain the filter.
_WITHIN = """
    AND (CAST(:folder AS uuid) IS NULL OR EXISTS (
        SELECT 1 FROM app.folder_papers f WHERE f.folder_id = :folder
        AND f.account_id = p.account_id AND f.paper_id = p.paper_id
    ))
    AND (CAST(:pattern AS text) IS NULL
        OR p.citation ->> 'title' ILIKE :pattern ESCAPE '\\'
        OR p.note ILIKE :pattern ESCAPE '\\'
        OR EXISTS (
            -- An outdated row may hold something else than a list.
            SELECT 1 FROM jsonb_array_elements_text(CASE
                WHEN jsonb_typeof(p.citation -> 'authors') = 'array' THEN p.citation -> 'authors'
            END) AS a (name)
            WHERE a.name ILIKE :pattern ESCAPE '\\'
        ))
"""


# A repeated creation whose ID this account already uses for something else.
def _conflict() -> Problem:
    return Problem(409, "id_conflict")


# The unique index on each account's folder names, compared trimmed and ignoring case.
_FOLDER_NAME = "library_folders_name"

type Kind = Literal["saved_papers", "folders", "saved_searches"]


class LibraryFull(Problem):
    """One kind of item has reached its maximum. The kind goes to the log, never to the client."""

    def __init__(self, kind: Kind) -> None:
        super().__init__(409, "limit_reached")
        self.kind = kind


@dataclass(frozen=True)
class Maxima:
    papers: int
    folders: int
    searches: int


def unmigrated(error: Exception) -> bool:
    """Whether a table is missing: an app that runs before its migration, such as 00004."""
    return isinstance(error, ProgrammingError) and getattr(error.orig, "sqlstate", None) == "42P01"


def _pattern(q: str | None) -> str | None:
    """The filter as a LIKE pattern, with its own wildcards taken literally."""
    if q is None:
        return None
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _named(error: IntegrityError) -> Problem:
    """A folder name that the account already has, or else the error itself."""
    if _FOLDER_NAME in str(error.orig):
        return Problem(409, "folder_exists")
    raise error


def _outdated(kind: str, row: Row[Any], item: object) -> None:
    """A stored item that the contracts no longer accept. Its content stays out of the log."""
    event = {"library": "outdated", "kind": kind, "account": str(row.account_id), "id": str(item)}
    logger.warning(json.dumps(event))


def _reference(row: Row[Any]) -> tuple[Reference, bool]:
    """The stored reference, or only its ID if it no longer fits. True when outdated."""
    try:
        return Reference.model_validate(row.citation), False
    except ValidationError:
        _outdated("saved_paper", row, row.paper_id)
    none = PaperIds(doi=None, arxiv=None, pmid=None)
    return Reference(
        id=row.paper_id,
        ids=none,
        title=None,
        author_count=None,
        venue=None,
        year=None,
        authors=[],
        journal=None,
        volume=None,
        pages=None,
        publication_date=None,
        publication_types=[],
    ), True


def _paper(row: Row[Any]) -> SavedPaper:
    reference, outdated = _reference(row)
    return SavedPaper(
        paper=reference,
        note=row.note,
        folders=row.folders,
        saved_at=row.saved_at,
        outdated=outdated,
    )


def _folder(row: Row[Any]) -> Folder:
    try:
        return Folder.model_validate(row, from_attributes=True)
    except ValidationError:
        # Only its colour can be out of date, and the folder stays usable in the default one.
        _outdated("folder", row, row.id)
        return Folder(
            id=row.id,
            name=row.name,
            colour="accent",
            paper_count=row.paper_count,
            created_at=row.created_at,
        )


def _search(row: Row[Any]) -> SavedSearch:
    try:
        request = SearchRequest.model_validate(row.request)
    except ValidationError:
        # Shown and deletable, but no longer runnable.
        _outdated("saved_search", row, row.id)
        request = None
    return SavedSearch(id=row.id, name=row.name, request=request, created_at=row.created_at)


async def _one(connection: AsyncConnection, sql: str, **values: object) -> Row[Any] | None:
    return (await connection.execute(text(sql), values)).one_or_none()


async def _lock(connection: AsyncConnection, account: UUID) -> None:
    """Hold the account until the end of the transaction, so that its counts stay true."""
    sql = "SELECT 1 FROM app.accounts WHERE id = :account FOR NO KEY UPDATE"
    if await _one(connection, sql, account=account) is None:
        raise Problem(401, "signed_out")


class Library:
    """Every method takes the account, and another account's items look missing."""

    def __init__(self, engine: AsyncEngine, maxima: Maxima) -> None:
        self._engine = engine
        self._maxima = maxima

    async def find(self, account: UUID, paper: str) -> SavedPaper | None:
        async with self._engine.begin() as c:
            row = await _one(
                c,
                f"SELECT {_PAPER} FROM app.saved_papers p WHERE account_id = :a AND paper_id = :p",
                a=account,
                p=paper,
            )
        return None if row is None else _paper(row)

    async def save(self, account: UUID, reference: Reference) -> SavedPaper:
        """Save the paper, or return it as it was saved before."""
        async with self._engine.begin() as c:
            await _lock(c, account)
            await c.execute(
                text("""
                    INSERT INTO app.saved_papers (account_id, paper_id, citation)
                    SELECT CAST(:a AS uuid), :p, CAST(:citation AS jsonb)
                    WHERE (SELECT count(*) FROM app.saved_papers WHERE account_id = :a) < :most
                    ON CONFLICT DO NOTHING
                """),
                dict(
                    a=account,
                    p=reference.id,
                    citation=reference.model_dump_json(),
                    most=self._maxima.papers,
                ),
            )
            row = await _one(
                c,
                f"SELECT {_PAPER} FROM app.saved_papers p WHERE account_id = :a AND paper_id = :p",
                a=account,
                p=reference.id,
            )
        if row is None:
            raise LibraryFull("saved_papers")
        return _paper(row)

    async def remove(self, account: UUID, paper: str, *, discard_note: bool) -> None:
        async with self._engine.begin() as c:
            removed = await _one(
                c,
                """
                    DELETE FROM app.saved_papers WHERE account_id = :a AND paper_id = :p
                    AND (:discard OR note = '') RETURNING 1
                """,
                a=account,
                p=paper,
                discard=discard_note,
            )
            if removed is None and not discard_note:
                sql = "SELECT 1 FROM app.saved_papers WHERE account_id = :a AND paper_id = :p"
                if await _one(c, sql, a=account, p=paper):
                    raise Problem(409, "has_note")

    async def note(self, account: UUID, paper: str, change: NoteChange) -> SavedPaper | None:
        async with self._engine.begin() as c:
            row = await _one(
                c,
                f"""
                    UPDATE app.saved_papers p SET note = :note
                    WHERE account_id = :a AND paper_id = :p AND note = :previous
                    RETURNING {_PAPER}
                """,
                a=account,
                p=paper,
                note=change.note,
                previous=change.previous,
            )
        # A miss can be a retry, a conflict or a removal. Never write based on this read.
        return await self.find(account, paper) if row is None else _paper(row)

    async def papers(self, account: UUID, query: LibraryFilter) -> SavedPapers | None:
        """A page of saved papers, in one folder if one is given. None if it is missing."""
        values = dict(a=account, folder=query.folder, pattern=_pattern(query.q))
        async with self._engine.begin() as c:
            if query.folder and not await self._has_folder(c, account, query.folder):
                return None
            count = f"SELECT count(*) FROM app.saved_papers p WHERE account_id = :a {_WITHIN}"
            total: int = (await c.execute(text(count), values)).scalar_one()
            rows = await c.execute(
                text(f"""
                    SELECT {_PAPER} FROM app.saved_papers p WHERE account_id = :a {_WITHIN}
                    ORDER BY saved_at DESC, paper_id LIMIT :limit OFFSET :offset
                """),
                values | dict(limit=query.limit, offset=query.offset),
            )
            data = [_paper(row) for row in rows]
        end = query.offset + len(data)
        return SavedPapers(
            data=data,
            meta=LibraryMeta(
                total=total,
                limit=query.limit,
                offset=query.offset,
                next_offset=end if end < total and len(data) == query.limit else None,
            ),
        )

    async def saved(self, account: UUID, papers: list[str]) -> list[str]:
        """Those of the papers that are saved, in the order given."""
        async with self._engine.begin() as c:
            rows = await c.execute(
                text("""
                    SELECT paper_id FROM app.saved_papers
                    WHERE account_id = :a AND paper_id = ANY(CAST(:papers AS text[]))
                """),
                dict(a=account, papers=papers),
            )
            found = {row.paper_id for row in rows}
        return [paper for paper in papers if paper in found]

    async def references(
        self, account: UUID, folder: UUID | None, *, notes: bool, after: Mark | None, limit: int
    ) -> tuple[list[tuple[Reference, str]], Mark | None] | None:
        """Saved papers, oldest first, or those of one folder, and where the next page begins.

        One short query each time, so that no connection waits while the caller writes them. Notes
        are read only if asked. None if the folder is missing, also when it went away in between.
        """
        async with self._engine.begin() as c:
            if folder and not await self._has_folder(c, account, folder):
                return None
            # Backwards along the index of the newest.
            rows = (
                await c.execute(
                    text(f"""
                        SELECT account_id, paper_id, citation, saved_at,
                            {"note" if notes else "'' AS note"}
                        FROM app.saved_papers p WHERE account_id = :a {_WITHIN}
                        AND (CAST(:at AS timestamptz) IS NULL OR saved_at > :at
                            OR (saved_at = :at AND paper_id < :paper))
                        ORDER BY saved_at, paper_id DESC LIMIT :limit
                    """),
                    dict(
                        a=account,
                        folder=folder,
                        pattern=None,
                        at=after[0] if after else None,
                        paper=after[1] if after else None,
                        limit=limit,
                    ),
                )
            ).all()
        mark = (rows[-1].saved_at, rows[-1].paper_id) if len(rows) == limit else None
        return [(_reference(row)[0], row.note) for row in rows], mark

    async def _has_folder(self, c: AsyncConnection, account: UUID, folder: UUID) -> bool:
        sql = "SELECT 1 FROM app.library_folders WHERE account_id = :a AND id = :folder"
        return await _one(c, sql, a=account, folder=folder) is not None

    async def folders(self, account: UUID) -> list[Folder]:
        async with self._engine.begin() as c:
            rows = await c.execute(
                text(f"""
                    SELECT {_FOLDER} FROM app.library_folders d
                    WHERE account_id = :a ORDER BY created_at, id
                """),
                dict(a=account),
            )
            return [_folder(row) for row in rows]

    async def create_folder(self, account: UUID, folder: NewFolder) -> Folder:
        """A folder, or the same one again if it exists with this content.

        A name that the account already has is refused, also when two arrive together.
        """
        try:
            async with self._engine.begin() as c:
                await _lock(c, account)
                sql = (
                    f"SELECT {_FOLDER} FROM app.library_folders d WHERE account_id = :a AND id = :i"
                )
                if before := await _one(c, sql, a=account, i=folder.id):
                    if (before.name, before.colour) != (folder.name, folder.colour):
                        raise _conflict()
                    return _folder(before)
                row = await _one(
                    c,
                    f"""
                        INSERT INTO app.library_folders AS d (account_id, id, name, colour)
                        SELECT CAST(:a AS uuid), :id, :name, :colour
                        WHERE (SELECT count(*) FROM app.library_folders WHERE account_id = :a)
                            < :most
                        RETURNING {_FOLDER}
                    """,
                    a=account,
                    id=folder.id,
                    name=folder.name,
                    colour=folder.colour,
                    most=self._maxima.folders,
                )
        except IntegrityError as error:
            raise _named(error) from None
        if row is None:
            raise LibraryFull("folders")
        return _folder(row)

    async def change_folder(
        self, account: UUID, folder: UUID, name: str | None, colour: Colour | None
    ) -> Folder | None:
        try:
            async with self._engine.begin() as c:
                row = await _one(
                    c,
                    f"""
                        UPDATE app.library_folders d
                        SET name = coalesce(:name, name), colour = coalesce(:colour, colour)
                        WHERE account_id = :a AND id = :folder RETURNING {_FOLDER}
                    """,
                    a=account,
                    folder=folder,
                    name=name,
                    colour=colour,
                )
        except IntegrityError as error:
            raise _named(error) from None
        return None if row is None else _folder(row)

    async def delete_folder(self, account: UUID, folder: UUID) -> None:
        """Its papers stay in the library."""
        async with self._engine.begin() as c:
            await c.execute(
                text("DELETE FROM app.library_folders WHERE account_id = :a AND id = :folder"),
                dict(a=account, folder=folder),
            )

    async def file(self, account: UUID, folder: UUID, paper: str, inside: bool) -> bool:
        """Put a saved paper into a folder or take it out. False if either is missing."""
        async with self._engine.begin() as c:
            if not await self._has_folder(c, account, folder):
                return False
            sql = "SELECT 1 FROM app.saved_papers WHERE account_id = :a AND paper_id = :p"
            if await _one(c, sql, a=account, p=paper) is None:
                return False
            change = (
                """
                    INSERT INTO app.folder_papers (account_id, folder_id, paper_id)
                    VALUES (:a, :folder, :p) ON CONFLICT DO NOTHING
                """
                if inside
                else """
                    DELETE FROM app.folder_papers
                    WHERE account_id = :a AND folder_id = :folder AND paper_id = :p
                """
            )
            try:
                async with c.begin_nested():
                    await c.execute(text(change), dict(a=account, folder=folder, p=paper))
            except IntegrityError:
                # The folder or paper was deleted after the checks above.
                return False
        return True

    async def searches(self, account: UUID) -> list[SavedSearch]:
        async with self._engine.begin() as c:
            rows = await c.execute(
                text("""
                    SELECT id, account_id, name, request, created_at FROM app.saved_searches
                    WHERE account_id = :a ORDER BY created_at DESC, id
                """),
                dict(a=account),
            )
            return [_search(row) for row in rows]

    async def save_search(self, account: UUID, search: NewSavedSearch) -> SavedSearch:
        """A saved search, or the same one again if it exists with this content."""
        returned = "id, account_id, name, request, created_at"
        async with self._engine.begin() as c:
            await _lock(c, account)
            sql = f"SELECT {returned} FROM app.saved_searches WHERE account_id = :a AND id = :id"
            if before := await _one(c, sql, a=account, id=search.id):
                kept = _search(before)
                if (kept.name, kept.request) != (search.name, search.request):
                    raise _conflict()
                return kept
            row = await _one(
                c,
                f"""
                    INSERT INTO app.saved_searches (account_id, id, name, request)
                    SELECT CAST(:a AS uuid), :id, :name, CAST(:request AS jsonb)
                    WHERE (SELECT count(*) FROM app.saved_searches WHERE account_id = :a) < :most
                    RETURNING {returned}
                """,
                a=account,
                id=search.id,
                name=search.name,
                request=search.request.model_dump_json(exclude_defaults=True),
                most=self._maxima.searches,
            )
        if row is None:
            raise LibraryFull("saved_searches")
        return _search(row)

    async def delete_search(self, account: UUID, search: UUID) -> None:
        async with self._engine.begin() as c:
            await c.execute(
                text("DELETE FROM app.saved_searches WHERE account_id = :a AND id = :search"),
                dict(a=account, search=search),
            )
