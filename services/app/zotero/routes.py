"""Connect a personal library and send one page per explicit request."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from time import time
from typing import Annotated
from urllib.parse import urlencode
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, SecretStr, StrictBool, TypeAdapter, ValidationError

from openknowledge_contracts.library import MAX_LIBRARY_BODY
from services.app import export
from services.app.limits import LIBRARY, ZOTERO, Limiter
from services.app.settings import Settings
from services.app.user.identity import Grant
from services.app.user.library import Library, Mark, Maxima
from services.app.user.sessions import Sessions
from services.app.user.zotero import Store, database_errors
from services.app.zotero.batch import Batch, Result, child, send
from services.app.zotero.client import (
    OAUTH,
    TEMP,
    Credentials,
    Key,
    Temporary,
    Zotero,
    revoke,
    temporary,
)
from services.http import Problem, read_body, read_json

REQUEST_SECONDS = 40
_COOKIE = "__Host-ok_zotero"


class Start(BaseModel, extra="forbid"):
    notes: StrictBool = False
    stay_connected: StrictBool = False


class Attempt(BaseModel):
    notes: bool = False
    stay_connected: bool
    id: UUID
    sid: str
    expires: int
    token: str
    secret: str
    verifier: str = ""


class Collection(BaseModel):
    key: Key
    name: str
    deleted: bool = False


class Entry(BaseModel):
    data: Collection


class Authorization(BaseModel):
    url: str


class Connection(BaseModel):
    connection: UUID
    user: int
    username: str
    stay_connected: bool
    notes: bool
    retry_after: int


class Collections(Connection):
    data: list[Collection]
    next_start: int | None


class Ending(BaseModel, extra="forbid"):
    connection: UUID | None


class Disconnected(BaseModel):
    revoked: bool
    remaining: bool


class Page(BaseModel):
    data: list[Result]
    after: Mark | None
    retry_after: int


@asynccontextmanager
async def remote() -> AsyncGenerator[Zotero]:
    try:
        async with (
            asyncio.timeout(REQUEST_SECONDS) as deadline,
            httpx.AsyncClient(
                timeout=10,
                trust_env=False,
                follow_redirects=False,
                headers={"Accept-Encoding": "identity"},
            ) as http,
        ):
            with database_errors():
                yield Zotero(http, deadline)
    except (TimeoutError, httpx.TimeoutException):
        raise Problem(504, "zotero_timeout") from None
    except (httpx.HTTPError, ValueError, RecursionError):
        raise Problem(502, "zotero_bad_response") from None


def routes(config: Settings, sessions: Sessions, limiter: Limiter) -> APIRouter:
    router = APIRouter(prefix="/zotero")
    engine = sessions.engine
    assert engine
    cipher = config.zotero_cipher
    library = Library(
        engine,
        Maxima(config.ok_library_papers, config.ok_library_folders, config.ok_library_searches),
    )

    async def checked(request: Request) -> tuple[Store, Grant]:
        grant = sessions.grant(request, change=request.method != "GET")
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            store = Store(engine, account.id, cipher)
            store.temp = temporary(request, grant.sid, cipher)
            return store, grant

    @router.post("/start")
    async def start(request: Request, response: Response) -> Authorization:
        async with remote() as client:
            grant = sessions.grant(request, change=True)
            async with limiter.admit(grant.subject, LIBRARY):
                choice = await read_json(request, Start, limit=1024)
            async with sessions.account(request, grant) as account:
                store = Store(engine, account.id, cipher)
            sid = grant.sid
            if temporary(request, sid, cipher):
                raise Problem(409, "zotero_connected")
            attempt = uuid4()
            async with limiter.hold(grant.subject, ZOTERO):
                await store.start(attempt)
                tokens = await client.exchange(config)
            if tokens.get("oauth_callback_confirmed", "true") != "true":
                raise Problem(502, "zotero_bad_response")
            data = Attempt(
                notes=choice.notes,
                stay_connected=choice.stay_connected,
                id=attempt,
                sid=sid,
                expires=int(time()) + 600,
                token=tokens["oauth_token"],
                secret=tokens["oauth_token_secret"],
            )
            sessions.cookies.seal(response, _COOKIE, data, 600)
            query = urlencode(
                dict(
                    oauth_token=data.token,
                    name="OpenKnowledge",
                    library_access=1,
                    write_access=1,
                    notes_access=int(data.notes),
                    all_groups="none",
                )
            )
            return Authorization(url=OAUTH + "authorize?" + query)

    def accept_verifier(request: Request, attempt: Attempt) -> RedirectResponse | None:
        grant = sessions.grant(request, change=False)
        limiter.spend(grant.subject, LIBRARY)
        query = request.query_params
        verifier = query.get("oauth_verifier", "")
        if (
            attempt.sid != grant.sid
            or attempt.expires <= time()
            or not 0 < len(verifier) <= 512
            or "denied" in query
            or "error" in query
        ):
            return None
        response = RedirectResponse("/library/?zotero=finish", 303)
        attempt.verifier = verifier
        sessions.cookies.seal(response, _COOKIE, attempt, attempt.expires - int(time()))
        return response

    @router.get("/callback")
    async def callback(request: Request) -> RedirectResponse:
        cancelled = RedirectResponse("/library/?zotero=cancelled", 303)
        try:
            attempt = sessions.cookies.opened(request, _COOKIE, Attempt)
            if not attempt or request.query_params.get("oauth_token") != attempt.token:
                return cancelled
            response = accept_verifier(request, attempt)
            if response is not None:
                return response
        except Exception as error:
            if not isinstance(error, Problem) or error.status >= 500:
                request.state.trouble = type(error).__name__

        sessions.cookies.clear(cancelled, _COOKIE)
        return cancelled

    @router.post("/finish")
    async def finish(request: Request, response: Response) -> Connection:
        async with remote() as client:
            store, grant = await checked(request)
            sid = grant.sid
            attempt = sessions.cookies.opened(request, _COOKIE, Attempt)
            if (
                not attempt
                or attempt.sid != sid
                or attempt.expires <= time()
                or not attempt.verifier
            ):
                raise Problem(409, "zotero_expired")
            async with limiter.hold(grant.subject, ZOTERO):
                await store.consume(attempt.id)
                try:
                    tokens = await client.exchange(
                        config, attempt.token, attempt.secret, attempt.verifier
                    )
                except (
                    TimeoutError,
                    httpx.HTTPError,
                    ValueError,
                    Problem,
                    asyncio.CancelledError,
                ) as error:
                    if isinstance(error, Problem) and error.status < 500:
                        raise
                    raise Problem(502, "zotero_key_may_remain") from None
                key = tokens["oauth_token_secret"]
                try:
                    credentials = Credentials(
                        user=int(tokens.get("userID", "")), key=SecretStr(key)
                    )
                    client.credentials = credentials
                    username = await client.check()
                    await store.finish(credentials if attempt.stay_connected else None, client.wait)
                    if not attempt.stay_connected:
                        Temporary(
                            sid=sid,
                            generation=store.lease,
                            user=credentials.user,
                            key=credentials.key.get_secret_value(),
                        ).keep(response, cipher)
                except (Exception, asyncio.CancelledError) as error:
                    if not await revoke(client, key):
                        wait = error.retry_after if isinstance(error, Problem) else None
                        raise Problem(502, "zotero_key_may_remain", retry_after=wait) from None
                    raise
            sessions.cookies.clear(response, _COOKIE)
            return Connection(
                connection=store.lease,
                notes=client.notes,
                user=credentials.user,
                username=username,
                stay_connected=attempt.stay_connected,
                retry_after=client.wait,
            )

    @router.post("/disconnect")
    async def disconnect(request: Request, response: Response) -> Disconnected:
        async with remote() as client:
            store, grant = await checked(request)
            async with limiter.hold(grant.subject, LIBRARY):
                body = await read_body(request, limit=1024)
            try:
                connection = Ending.model_validate_json(body).connection if body else None
            except ValidationError:
                raise Problem(422, "invalid_parameter") from None
            # First, because a refusal must leave the connection as it is, to be ended later.
            async with limiter.hold(grant.subject, ZOTERO):
                client.credentials = await store.disconnect(connection)
                if connection is None or (store.temp and store.temp.generation == connection):
                    sessions.cookies.clear(response, TEMP)
                    sessions.cookies.clear(response, _COOKIE)
                revoked = client.credentials is not None and await revoke(
                    client, client.credentials.key.get_secret_value()
                )
            return Disconnected(revoked=revoked, remaining=store.remaining)

    @router.get("/collections")
    async def collections(
        request: Request, start: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0
    ) -> Collections:
        async with remote() as client:
            store, grant = await checked(request)
            async with (
                limiter.hold(grant.subject, ZOTERO),
                store.connected(client) as (user, connection),
            ):
                page = await client.api(f"/collections?limit=100&start={start}")
                data = [c.data for c in TypeAdapter(list[Entry]).validate_python(page)]
                return Collections(
                    connection=connection,
                    notes=client.notes,
                    user=user,
                    username=client.username,
                    stay_connected=store.persistent,
                    data=[c for c in data if not c.deleted],
                    next_start=start + 100 if len(data) == 100 else None,
                    retry_after=client.wait,
                )

    @router.post("/batch")
    async def batch(request: Request) -> Page:
        async with remote() as client:
            grant = sessions.grant(request, change=True)
            async with limiter.admit(grant.subject, LIBRARY):
                query = await read_json(request, Batch, limit=MAX_LIBRARY_BODY)
            async with sessions.account(request, grant) as account:
                store = Store(engine, account.id, cipher)
                store.temp = temporary(request, grant.sid, cipher)
            async with limiter.hold(grant.subject, ZOTERO), store.connected(client) as (user, _):
                if user != query.user:
                    raise Problem(409, "zotero_account_changed")
                if query.notes and not client.notes:
                    raise Problem(403, "zotero_permissions")
                if query.collection:
                    data = await client.api("/collections/" + query.collection)
                    target = Entry.model_validate(data).data
                    if target.deleted or target.key != query.collection:
                        raise Problem(404, "zotero_missing")
                page = await library.references(
                    account.id,
                    query.folder,
                    notes=query.notes,
                    after=query.after,
                    limit=25 if query.notes else 50,
                )
                if page is None:
                    raise Problem(404, "folder_not_found")
                entries, after = page
                papers = {p.id: export.zotero(p) for p, _ in entries if p.title and p.title.strip()}
                results = [
                    Result(paper=p.id, note=False, state="invalid")
                    for p, _ in entries
                    if p.id not in papers
                ]
                results += await send(store, client, query, papers, note=False)
                parents = {
                    r.paper: r.key for r in results if r.state in ("present", "confirmed") and r.key
                }
                notes = {p.id: child(parents[p.id], n) for p, n in entries if n and p.id in parents}
                results += [
                    Result(paper=p.id, note=True, state="skipped")
                    for p, n in entries
                    if n and p.id not in parents
                ]
                results += await send(store, client, query, notes, note=True)
                return Page(data=results, after=after, retry_after=client.wait)

    return router
