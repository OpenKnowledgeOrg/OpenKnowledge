"""The library of each account. Schema and rights are in migrations/postgres."""

from typing import Any
from uuid import UUID

from sqlalchemy import Row, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from openknowledge_contracts.api import SearchRequest
from openknowledge_contracts.library import (
    MAX_FOLDERS,
    MAX_SAVED_PAPERS,
    MAX_SAVED_SEARCHES,
    Colour,
    Folder,
    LibraryMeta,
    LibraryQuery,
    NewFolder,
    NewSavedSearch,
    Reference,
    SavedPaper,
    SavedPapers,
    SavedSearch,
)
from services.http import Problem

_PAPER = """
    p.citation, p.note, p.saved_at, ARRAY(
        SELECT f.folder_id FROM app.folder_papers f
        WHERE f.account_id = p.account_id AND f.paper_id = p.paper_id ORDER BY f.folder_id
    ) AS folders
"""
_FOLDER = """
    id, name, colour, created_at, (
        SELECT count(*) FROM app.folder_papers f WHERE f.folder_id = d.id
    ) AS paper_count
"""
_FULL = Problem(409, "limit_reached")


def _paper(row: Row[Any]) -> SavedPaper:
    return SavedPaper(
        paper=Reference.model_validate(row.citation),
        note=row.note,
        folders=row.folders,
        saved_at=row.saved_at,
    )


def _search(row: Row[Any]) -> SavedSearch:
    return SavedSearch(
        id=row.id,
        name=row.name,
        request=SearchRequest.model_validate(row.request),
        created_at=row.created_at,
    )


async def _one(connection: AsyncConnection, sql: str, **values: object) -> Row[Any] | None:
    return (await connection.execute(text(sql), values)).one_or_none()


async def _lock(connection: AsyncConnection, account: UUID) -> None:
    """Hold the account until the end of the transaction, so that its counts stay true."""
    sql = "SELECT 1 FROM app.accounts WHERE id = :account FOR NO KEY UPDATE"
    if await _one(connection, sql, account=account) is None:
        raise Problem(401, "signed_out")


class Library:
    """Every method takes the account, and another account's items look missing."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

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
                    most=MAX_SAVED_PAPERS,
                ),
            )
            row = await _one(
                c,
                f"SELECT {_PAPER} FROM app.saved_papers p WHERE account_id = :a AND paper_id = :p",
                a=account,
                p=reference.id,
            )
        if row is None:
            raise _FULL
        return _paper(row)

    async def remove(self, account: UUID, paper: str) -> None:
        async with self._engine.begin() as c:
            await c.execute(
                text("DELETE FROM app.saved_papers WHERE account_id = :a AND paper_id = :p"),
                dict(a=account, p=paper),
            )

    async def note(self, account: UUID, paper: str, note: str) -> SavedPaper | None:
        async with self._engine.begin() as c:
            row = await _one(
                c,
                f"""
                    UPDATE app.saved_papers p SET note = :note
                    WHERE account_id = :a AND paper_id = :p RETURNING {_PAPER}
                """,
                a=account,
                p=paper,
                note=note,
            )
        return None if row is None else _paper(row)

    async def papers(self, account: UUID, query: LibraryQuery) -> SavedPapers | None:
        """A page of saved papers, in one folder if one is given. None if it is missing."""
        values = dict(a=account, folder=query.folder)
        within = """
            AND (CAST(:folder AS uuid) IS NULL OR EXISTS (
                SELECT 1 FROM app.folder_papers f WHERE f.folder_id = :folder
                AND f.account_id = p.account_id AND f.paper_id = p.paper_id
            ))
        """
        async with self._engine.begin() as c:
            if query.folder and not await self._has_folder(c, account, query.folder):
                return None
            total: int = (
                await c.execute(
                    text(f"SELECT count(*) FROM app.saved_papers p WHERE account_id = :a {within}"),
                    values,
                )
            ).scalar_one()
            rows = await c.execute(
                text(f"""
                    SELECT {_PAPER} FROM app.saved_papers p WHERE account_id = :a {within}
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

    async def references(self, account: UUID, folder: UUID | None) -> list[Reference] | None:
        """Every saved paper, oldest first, or those of one folder. None if it is missing."""
        async with self._engine.begin() as c:
            if folder and not await self._has_folder(c, account, folder):
                return None
            rows = await c.execute(
                text("""
                    SELECT citation FROM app.saved_papers p
                    WHERE account_id = :a AND (CAST(:folder AS uuid) IS NULL OR EXISTS (
                        SELECT 1 FROM app.folder_papers f WHERE f.folder_id = :folder
                        AND f.account_id = p.account_id AND f.paper_id = p.paper_id
                    ))
                    ORDER BY saved_at, paper_id
                """),
                dict(a=account, folder=folder),
            )
            return [Reference.model_validate(row.citation) for row in rows]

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
            return [Folder.model_validate(row, from_attributes=True) for row in rows]

    async def create_folder(self, account: UUID, folder: NewFolder) -> Folder:
        async with self._engine.begin() as c:
            await _lock(c, account)
            row = await _one(
                c,
                f"""
                    INSERT INTO app.library_folders AS d (account_id, name, colour)
                    SELECT CAST(:a AS uuid), :name, :colour
                    WHERE (SELECT count(*) FROM app.library_folders WHERE account_id = :a) < :most
                    RETURNING {_FOLDER}
                """,
                a=account,
                name=folder.name,
                colour=folder.colour,
                most=MAX_FOLDERS,
            )
        if row is None:
            raise _FULL
        return Folder.model_validate(row, from_attributes=True)

    async def change_folder(
        self, account: UUID, folder: UUID, name: str | None, colour: Colour | None
    ) -> Folder | None:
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
        return None if row is None else Folder.model_validate(row, from_attributes=True)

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
            await c.execute(text(change), dict(a=account, folder=folder, p=paper))
        return True

    async def searches(self, account: UUID) -> list[SavedSearch]:
        async with self._engine.begin() as c:
            rows = await c.execute(
                text("""
                    SELECT id, name, request, created_at FROM app.saved_searches
                    WHERE account_id = :a ORDER BY created_at DESC, id
                """),
                dict(a=account),
            )
            return [_search(row) for row in rows]

    async def save_search(self, account: UUID, search: NewSavedSearch) -> SavedSearch:
        async with self._engine.begin() as c:
            await _lock(c, account)
            row = await _one(
                c,
                """
                    INSERT INTO app.saved_searches (account_id, name, request)
                    SELECT CAST(:a AS uuid), :name, CAST(:request AS jsonb)
                    WHERE (SELECT count(*) FROM app.saved_searches WHERE account_id = :a) < :most
                    RETURNING id, name, request, created_at
                """,
                a=account,
                name=search.name,
                request=search.request.model_dump_json(exclude_defaults=True),
                most=MAX_SAVED_SEARCHES,
            )
        if row is None:
            raise _FULL
        return _search(row)

    async def delete_search(self, account: UUID, search: UUID) -> None:
        async with self._engine.begin() as c:
            await c.execute(
                text("DELETE FROM app.saved_searches WHERE account_id = :a AND id = :search"),
                dict(a=account, search=search),
            )
