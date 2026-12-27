"""The library of the signed-in account, at /api/v1/library."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import Annotated
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from openknowledge_contracts.api import CorpusId, PaperBatch, PaperBatchRequest
from openknowledge_contracts.library import (
    MAX_LIBRARY_BODY,
    ExportQuery,
    Folder,
    FolderChange,
    Folders,
    LibraryFilter,
    LibraryQuery,
    NewFolder,
    NewSavedSearch,
    NoteChange,
    Reference,
    SavedIds,
    SavedLookup,
    SavedPaper,
    SavedPapers,
    SavedSearch,
    SavedSearches,
)
from services.app.export import FORMATS, Entry, Writing
from services.app.limits import DETAIL, DOWNLOADS, EXPORTS, LIBRARY, LIBRARY_READS, Limiter, Work
from services.app.papers import hide_author_ids, search
from services.app.settings import Settings
from services.app.user.identity import Account, Grant
from services.app.user.library import Library, LibraryFull, Mark, Maxima, unmigrated
from services.app.user.sessions import Sessions
from services.http import Problem, connected, read_json
from services.observability import failure, record_error
from services.problem import RateLimited

# Saved papers read at once, and the bytes of an export. Cloud Run sends at most 32 MiB in an answer
# of known length, and the largest page of notes adds a few MiB to the limit while it is written.
EXPORT_PAGE = 20
MAX_EXPORT_BYTES = 24 * 2**20
# Cloud Run ends a request of the app after 60 seconds: 20 to build a file and 40 to send it, in
# pieces small enough that a client that stops reading holds little of it, also in the middleware
# that still sends one when the time is up.
EXPORT_SECONDS = 20
SEND_SECONDS = 40
SEND_PIECE = 2**16


def routes(config: Settings, sessions: Sessions, limiter: Limiter) -> APIRouter:
    maxima = Maxima(
        papers=config.ok_library_papers,
        folders=config.ok_library_folders,
        searches=config.ok_library_searches,
    )
    library = Library(sessions.engine, maxima) if sessions.engine else None

    # A dependency, so that it runs before the parameters are validated.
    async def granted(request: Request) -> Grant:
        return sessions.grant(request, change=request.method != "GET")

    def opened() -> Library:
        # Dev has an account but no database to keep its library in.
        if library is None:
            raise Problem(503, "library_unavailable")
        return library

    router = APIRouter(prefix="/library", dependencies=[Depends(granted)])

    async def body[T: BaseModel](
        request: Request,
        grant: Grant,
        model: type[T],
        pool: Work = LIBRARY,
        *,
        limit: int = MAX_LIBRARY_BODY,
    ) -> T:
        async with limiter.admit(grant.subject, pool):
            return await read_json(request, model, limit=limit)

    @asynccontextmanager
    async def checked(request: Request, grant: Grant) -> AsyncGenerator[Account]:
        """The account, with the library's own troubles named in the log.

        A full library is a warning, with its kind and account. Full places are a 429, so that
        the client comes back later, where the account routes answer 503.
        """
        try:
            async with sessions.account(request, grant) as account:
                try:
                    yield account
                except LibraryFull as full:
                    request.state.outcome = f"{full.kind}_full"
                    request.state.account = account.id
                    request.state.warning = True
                    raise
                except Exception as error:
                    # An app that runs before migration 00004. The check names it in the log.
                    if unmigrated(error):
                        record_error(request, error)
                        raise Problem(503, "library_not_migrated") from None
                    raise
        except Problem as problem:
            busy = getattr(request.state, "trouble", None) == RateLimited().code
            if problem.code == "accounts_unavailable" and busy:
                raise RateLimited() from None
            raise

    # Accounts that are saving a paper now. One save at a time each, so that nobody fills the
    # place of paper pages that everybody shares.
    saving: set[str] = set()

    @router.get("/papers")
    async def papers(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        query: Annotated[LibraryQuery, Query()],
    ) -> SavedPapers:
        return await listed(request, grant, LibraryFilter.model_validate(query.model_dump()))

    @router.post("/papers/query")
    async def filtered(request: Request, grant: Annotated[Grant, Depends(granted)]) -> SavedPapers:
        """A filter can hold words of a note, so it comes in the body, which no log keeps."""
        opened()
        query = await body(request, grant, LibraryFilter, LIBRARY_READS)
        return await listed(request, grant, query)

    async def listed(request: Request, grant: Grant, query: LibraryFilter) -> SavedPapers:
        store = opened()
        async with checked(request, grant) as account:
            page = await store.papers(account.id, query)
        if page is None:
            raise Problem(404, "folder_not_found")
        for item in page.data:
            hide_author_ids(item.paper, config)
        return page

    @router.post("/saved")
    async def saved(request: Request, grant: Annotated[Grant, Depends(granted)]) -> SavedIds:
        """Which of these papers are saved, as for a page of search results."""
        store = opened()
        lookup = await body(request, grant, SavedLookup, LIBRARY_READS)
        async with checked(request, grant) as account:
            return SavedIds(ids=await store.saved(account.id, lookup.ids))

    @router.put("/papers/{paper_id}")
    async def save(
        request: Request, grant: Annotated[Grant, Depends(granted)], paper_id: CorpusId
    ) -> SavedPaper:
        """Save a paper with what search knows about it now. Saving it again changes nothing."""
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with checked(request, grant) as account:
            saved = await store.find(account.id, paper_id)
        if saved:
            hide_author_ids(saved.paper, config)
            return saved
        if grant.subject in saving:
            raise RateLimited()
        saving.add(grant.subject)
        try:
            lookup = PaperBatchRequest(ids=[paper_id])
            # Counted per person, so that saves never use up the paper pages of an address.
            async with connected(request), limiter.admit(grant.subject, DETAIL):
                found = await search(config, request, "papers/batch", PaperBatch, lookup)
            if [paper.id for paper in found.data] != [paper_id]:
                raise Problem(404, "paper_not_found")
            # The first check may have renewed the session.
            async with checked(request, sessions.latest(request, grant)) as account:
                reference = Reference.of(found.data[0])
                hide_author_ids(reference, config)
                saved = await store.save(account.id, reference)
                # A concurrent save may have won with an older reference.
                hide_author_ids(saved.paper, config)
                return saved
        finally:
            saving.discard(grant.subject)

    @router.delete("/papers/{paper_id}", status_code=204)
    async def remove(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        paper_id: CorpusId,
        discard_note: bool = False,
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with checked(request, grant) as account:
            await store.remove(account.id, paper_id, discard_note=discard_note)

    @router.put("/papers/{paper_id}/note", response_model=SavedPaper)
    async def note(
        request: Request, grant: Annotated[Grant, Depends(granted)], paper_id: CorpusId
    ) -> SavedPaper | Response:
        store = opened()
        change = await body(request, grant, NoteChange, limit=2 * MAX_LIBRARY_BODY)
        async with checked(request, grant) as account:
            saved = await store.note(account.id, paper_id, change)
        if saved is None:
            raise Problem(404, "paper_not_saved")
        if saved.note != change.note:
            return failure(request, 409, "note_changed", note=saved.note)
        hide_author_ids(saved.paper, config)
        return saved

    @router.get("/folders")
    async def folders(request: Request, grant: Annotated[Grant, Depends(granted)]) -> Folders:
        store = opened()
        async with checked(request, grant) as account:
            return Folders(data=await store.folders(account.id))

    @router.post("/folders", status_code=201)
    async def create_folder(request: Request, grant: Annotated[Grant, Depends(granted)]) -> Folder:
        store = opened()
        folder = await body(request, grant, NewFolder)
        async with checked(request, grant) as account:
            return await store.create_folder(account.id, folder)

    @router.patch("/folders/{folder_id}")
    async def change_folder(
        request: Request, grant: Annotated[Grant, Depends(granted)], folder_id: UUID
    ) -> Folder:
        store = opened()
        change = await body(request, grant, FolderChange)
        async with checked(request, grant) as account:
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
        async with checked(request, grant) as account:
            await store.delete_folder(account.id, folder_id)

    async def file(
        request: Request, grant: Grant, folder_id: UUID, paper_id: str, inside: bool
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with checked(request, grant) as account:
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
        async with checked(request, grant) as account:
            return SavedSearches(data=await store.searches(account.id))

    @router.post("/searches", status_code=201)
    async def save_search(
        request: Request, grant: Annotated[Grant, Depends(granted)]
    ) -> SavedSearch:
        store = opened()
        search = await body(request, grant, NewSavedSearch)
        async with checked(request, grant) as account:
            return await store.save_search(account.id, search)

    @router.delete("/searches/{search_id}", status_code=204)
    async def delete_search(
        request: Request, grant: Annotated[Grant, Depends(granted)], search_id: UUID
    ) -> None:
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        async with checked(request, grant) as account:
            await store.delete_search(account.id, search_id)

    @router.get("/export")
    async def export(
        request: Request,
        grant: Annotated[Grant, Depends(granted)],
        query: Annotated[ExportQuery, Query()],
    ) -> Response:
        """The whole file, with its length, so that a download cut off shows in the browser.

        Built off the event loop, a page at a time, and refused once it outgrows the limit.
        """
        store = opened()
        limiter.spend(grant.subject, LIBRARY)
        format = FORMATS[query.format]
        writing = Writing(format)
        chunks: list[bytes] = []
        size = 0
        # A paper deleted and saved again while the file is built comes back on a later page.
        written: set[str] = set()

        async def page(account: UUID, after: Mark | None) -> Mark | None:
            """Read and write one page. Return where the next begins, if there is one."""
            nonlocal size
            read = await store.references(
                account, query.folder, notes=query.notes, after=after, limit=EXPORT_PAGE
            )
            if read is None:
                raise Problem(404, "folder_not_found")
            references, mark = read
            entries: list[Entry] = []
            for reference, note in references:
                if reference.id not in written:
                    written.add(reference.id)
                    entries.append(Entry(reference, note))
            chunk = await _finished(_encoded, writing, entries, done=mark is None)
            size += len(chunk)
            if size > MAX_EXPORT_BYTES:
                request.state.outcome = "export_too_large"
                request.state.account = account
                request.state.warning = True
                raise Problem(422, "export_too_large")
            chunks.append(chunk)
            return mark

        # Held until the file is sent, the client has left or time is up: the file is in memory.
        sending = AsyncExitStack()
        await sending.enter_async_context(limiter.hold(grant.subject, DOWNLOADS))
        try:
            async with (
                asyncio.timeout(EXPORT_SECONDS),
                connected(request),
                limiter.hold(grant.subject, EXPORTS),
            ):
                # The first page in the place of the check. The others only need the account.
                async with checked(request, grant) as account:
                    mark = await page(account.id, None)
                while mark:
                    mark = await page(account.id, mark)
        except BaseException as error:
            await sending.aclose()
            if isinstance(error, TimeoutError):
                raise Problem(503, "export_timeout") from None
            raise
        name = f"openknowledge-library.{format.extension}"
        headers = {
            "Content-Disposition": f'attachment; filename="{name}"',
            "Content-Length": str(size),
        }
        return _Download(chunks, format.media_type, headers, sending.aclose)

    return router


class _Download(StreamingResponse):
    """A finished file, sent in small pieces. Then, or when sending fails, it calls done."""

    def __init__(
        self,
        chunks: list[bytes],
        media_type: str,
        headers: dict[str, str],
        done: Callable[[], Awaitable[object]],
    ) -> None:
        super().__init__(iter(()), media_type=media_type, headers=headers)
        self._chunks = chunks
        self._done = done

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # A client that stops reading stops it here. Cut off, the file is shorter than its
            # length, which the browser and Python's clients take as a failed download.
            async with asyncio.timeout(SEND_SECONDS):
                start = {"type": "http.response.start", "status": 200, "headers": self.raw_headers}
                await send(start)
                for i, chunk in enumerate(self._chunks):
                    # Freed as it goes.
                    self._chunks[i] = b""
                    for at in range(0, len(chunk), SEND_PIECE):
                        piece = chunk[at : at + SEND_PIECE]
                        await send({"type": "http.response.body", "body": piece, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        except TimeoutError:
            # Logged by the server as a response that ended early. Its place is free again.
            return
        finally:
            self._chunks.clear()
            await self._done()


async def _finished[**P, T](work: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run in a worker thread, and wait for it also when cancelled.

    The thread cannot be stopped, so the places of the caller stay taken while it works.
    """
    running = asyncio.ensure_future(run_in_threadpool(work, *args, **kwargs))
    try:
        return await asyncio.shield(running)
    except asyncio.CancelledError:
        # Shielded, or an anyio scope would cancel the wait again on each turn of the loop.
        with anyio.CancelScope(shield=True):
            while not running.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait([running])
        if not running.cancelled():
            running.exception()
        raise


def _encoded(writing: Writing, entries: list[Entry], *, done: bool) -> bytes:
    return (writing.write(entries) + (writing.end() if done else "")).encode()
