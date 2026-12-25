"""The library of the signed-in account, at /api/v1/library."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel

from openknowledge_contracts.api import CorpusId, PaperBatch, PaperBatchRequest
from openknowledge_contracts.library import (
    MAX_LIBRARY_BODY,
    ExportQuery,
    Folder,
    FolderChange,
    Folders,
    LibraryQuery,
    NewFolder,
    NewSavedSearch,
    NoteChange,
    Reference,
    SavedPaper,
    SavedPapers,
    SavedSearch,
    SavedSearches,
)
from services.app.export import WRITERS
from services.app.ingress import identify
from services.app.limits import DETAIL, LIBRARY, Limiter
from services.app.papers import search
from services.app.settings import Settings
from services.app.user.identity import Grant
from services.app.user.library import Library
from services.app.user.sessions import Sessions
from services.http import Problem, connected, read_json


def routes(config: Settings, sessions: Sessions, limiter: Limiter) -> APIRouter:
    library = Library(sessions.engine) if sessions.engine else None

    # A dependency, so that it runs before the parameters are validated.
    async def granted(request: Request) -> Grant:
        return sessions.grant(request, change=request.method != "GET")

    def opened() -> Library:
        # Dev has an account but no database to keep its library in.
        if library is None:
            raise Problem(503, "library_unavailable")
        return library

    router = APIRouter(prefix="/library", dependencies=[Depends(granted)])

    async def body[T: BaseModel](request: Request, grant: Grant, model: type[T]) -> T:
        async with limiter.admit(grant.subject, LIBRARY):
            return await read_json(request, model, limit=MAX_LIBRARY_BODY)

    @router.get("/papers")
    async def papers(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        query: Annotated[LibraryQuery, Query()],
    ) -> SavedPapers:
        store = opened()
        async with sessions.account(request, grant) as account:
            page = await store.papers(account.id, query)
        if page is None:
            raise Problem(404, "folder_not_found")
        return page

    @router.put("/papers/{paper_id}")
    async def save(
        request: Request, grant: Annotated[Grant, Depends(granted)], paper_id: CorpusId
    ) -> SavedPaper:
        """Save a paper with what search knows about it now. Saving it again changes nothing."""
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            saved = await store.find(account.id, paper_id)
        if saved:
            return saved
        lookup = PaperBatchRequest(ids=[paper_id])
        async with connected(request), limiter.admit(identify(request, config), DETAIL):
            found = await search(config, request, "papers/batch", PaperBatch, lookup)
        if [paper.id for paper in found.data] != [paper_id]:
            raise Problem(404, "paper_not_found")
        async with sessions.account(request, grant) as account:
            return await store.save(account.id, Reference.of(found.data[0]))

    @router.delete("/papers/{paper_id}", status_code=204)
    async def remove(
        request: Request, grant: Annotated[Grant, Depends(granted)], paper_id: CorpusId
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            await store.remove(account.id, paper_id)

    @router.put("/papers/{paper_id}/note")
    async def note(
        request: Request, grant: Annotated[Grant, Depends(granted)], paper_id: CorpusId
    ) -> SavedPaper:
        store = opened()
        change = await body(request, grant, NoteChange)
        async with sessions.account(request, grant) as account:
            saved = await store.note(account.id, paper_id, change.note)
        if saved is None:
            raise Problem(404, "paper_not_saved")
        return saved

    @router.get("/folders")
    async def folders(request: Request, grant: Annotated[Grant, Depends(granted)]) -> Folders:
        store = opened()
        async with sessions.account(request, grant) as account:
            return Folders(data=await store.folders(account.id))

    @router.post("/folders", status_code=201)
    async def create_folder(request: Request, grant: Annotated[Grant, Depends(granted)]) -> Folder:
        store = opened()
        folder = await body(request, grant, NewFolder)
        async with sessions.account(request, grant) as account:
            return await store.create_folder(account.id, folder)

    @router.patch("/folders/{folder_id}")
    async def change_folder(
        request: Request, grant: Annotated[Grant, Depends(granted)], folder_id: UUID
    ) -> Folder:
        store = opened()
        change = await body(request, grant, FolderChange)
        async with sessions.account(request, grant) as account:
            folder = await store.change_folder(account.id, folder_id, change.name, change.colour)
        if folder is None:
            raise Problem(404, "folder_not_found")
        return folder

    @router.delete("/folders/{folder_id}", status_code=204)
    async def delete_folder(
        request: Request, grant: Annotated[Grant, Depends(granted)], folder_id: UUID
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            await store.delete_folder(account.id, folder_id)

    async def file(
        request: Request, grant: Grant, folder_id: UUID, paper_id: str, inside: bool
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            if not await store.file(account.id, folder_id, paper_id, inside):
                raise Problem(404, "not_found")

    @router.put("/folders/{folder_id}/papers/{paper_id}", status_code=204)
    async def put_in(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        folder_id: UUID,
        paper_id: CorpusId,
    ) -> None:
        await file(request, grant, folder_id, paper_id, True)

    @router.delete("/folders/{folder_id}/papers/{paper_id}", status_code=204)
    async def take_out(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        folder_id: UUID,
        paper_id: CorpusId,
    ) -> None:
        await file(request, grant, folder_id, paper_id, False)

    @router.get("/searches")
    async def searches(
        request: Request, grant: Annotated[Grant, Depends(granted)]
    ) -> SavedSearches:
        store = opened()
        async with sessions.account(request, grant) as account:
            return SavedSearches(data=await store.searches(account.id))

    @router.post("/searches", status_code=201)
    async def save_search(
        request: Request, grant: Annotated[Grant, Depends(granted)]
    ) -> SavedSearch:
        store = opened()
        search = await body(request, grant, NewSavedSearch)
        async with sessions.account(request, grant) as account:
            return await store.save_search(account.id, search)

    @router.delete("/searches/{search_id}", status_code=204)
    async def delete_search(
        request: Request, grant: Annotated[Grant, Depends(granted)], search_id: UUID
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            await store.delete_search(account.id, search_id)

    @router.get("/export")
    async def export(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        query: Annotated[ExportQuery, Query()],
    ) -> Response:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            references = await store.references(account.id, query.folder)
        if references is None:
            raise Problem(404, "folder_not_found")
        write, media_type, extension = WRITERS[query.format]
        disposition = f'attachment; filename="openknowledge-library.{extension}"'
        return Response(
            write(references), media_type=media_type, headers={"Content-Disposition": disposition}
        )

    return router
