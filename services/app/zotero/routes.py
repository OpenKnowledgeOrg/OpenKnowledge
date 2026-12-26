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
from pydantic import BaseModel, SecretStr, StrictBool, TypeAdapter

from openknowledge_contracts.library import MAX_LIBRARY_BODY
from services.app import export
from services.app.limits import DOWNLOADS, LIBRARY, Limiter
from services.app.settings import Settings
from services.app.user.library import Library, Maxima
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
from services.http import Problem, read_json

_COOKIE = "__Host-ok_zotero"


class Start(BaseModel, extra="forbid"):
    stay_connected: StrictBool = False


class Attempt(BaseModel):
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


@asynccontextmanager
async def remote() -> AsyncGenerator[Zotero]:
    try:
        async with (
            asyncio.timeout(40),
            httpx.AsyncClient(
                timeout=10,
                trust_env=False,
                follow_redirects=False,
                headers={"Accept-Encoding": "identity"},
            ) as http,
        ):
            with database_errors():
                yield Zotero(http)
    except (TimeoutError, httpx.TimeoutException):
        raise Problem(504, "zotero_timeout") from None
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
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

    async def checked(request: Request) -> tuple[Store, str]:
        grant = sessions.grant(request, change=request.method != "GET")
        limiter.spend(grant.subject, LIBRARY)
        async with sessions.account(request, grant) as account:
            store = Store(engine, account.id, cipher)
            store.temp = temporary(request, grant.sid, cipher)
            return store, grant.sid

    @router.post("/start")
    async def start(request: Request, response: Response) -> dict[str, str]:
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
            await store.start(attempt)
            tokens = await client.exchange(config)
            if tokens.get("oauth_callback_confirmed", "true") != "true":
                raise Problem(502, "zotero_bad_response")
            data = Attempt(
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
                    notes_access=1,
                    all_groups="none",
                )
            )
            return {"url": OAUTH + "authorize?" + query}

    @router.get("/callback")
    async def callback(request: Request) -> RedirectResponse:
        grant = sessions.grant(request, change=False)
        limiter.spend(grant.subject, LIBRARY)
        attempt = sessions.cookies.opened(request, _COOKIE, Attempt)
        query = request.query_params
        verifier = query.get("oauth_verifier", "")
        if (
            not attempt
            or attempt.sid != grant.sid
            or attempt.expires <= time()
            or query.get("oauth_token") != attempt.token
            or not 0 < len(verifier) <= 512
            or "denied" in query
            or "error" in query
        ):
            return RedirectResponse("/library/?zotero=cancelled", 303)
        response = RedirectResponse("/library/?zotero=finish", 303)
        attempt.verifier = verifier
        sessions.cookies.seal(response, _COOKIE, attempt, attempt.expires - int(time()))
        return response

    @router.post("/finish")
    async def finish(request: Request, response: Response) -> dict[str, object]:
        async with remote() as client:
            store, sid = await checked(request)
            attempt = sessions.cookies.opened(request, _COOKIE, Attempt)
            if (
                not attempt
                or attempt.sid != sid
                or attempt.expires <= time()
                or not attempt.verifier
            ):
                raise Problem(409, "zotero_expired")
            await store.consume(attempt.id)
            tokens = await client.exchange(config, attempt.token, attempt.secret, attempt.verifier)
            credentials = Credentials(
                user=int(tokens["userID"]), key=SecretStr(tokens["oauth_token_secret"])
            )
            client.credentials = credentials
            try:
                username = await client.check()
                await store.finish(credentials if attempt.stay_connected else None, client.wait)
                if not attempt.stay_connected:
                    Temporary(
                        account=store.account,
                        sid=sid,
                        generation=store.lease,
                        user=credentials.user,
                        key=credentials.key.get_secret_value(),
                    ).keep(response, cipher)
            except Exception:
                await revoke(client)
                raise
            sessions.cookies.clear(response, _COOKIE)
            return dict(
                user=credentials.user,
                username=username,
                stay_connected=attempt.stay_connected,
                retry_after=client.wait,
            )

    @router.post("/disconnect")
    async def disconnect(request: Request, response: Response) -> dict[str, bool]:
        async with remote() as client:
            store, _ = await checked(request)
            sessions.cookies.clear(response, TEMP)
            sessions.cookies.clear(response, _COOKIE)
            client.credentials = await store.disconnect()
            return {"revoked": client.credentials is not None and await revoke(client)}

    @router.get("/collections")
    async def collections(
        request: Request, start: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0
    ) -> dict[str, object]:
        async with remote() as client:
            store, _ = await checked(request)
            async with limiter.hold(store.account, DOWNLOADS), store.connected(client) as user:
                page = await client.api(f"/collections?limit=100&start={start}")
                data = [c.data for c in TypeAdapter(list[Entry]).validate_python(page)]
                return dict(
                    user=user,
                    username=client.username,
                    stay_connected=store.persistent,
                    data=[c for c in data if not c.deleted],
                    next_start=start + 100 if len(data) == 100 else None,
                    retry_after=client.wait,
                )

    @router.post("/batch")
    async def batch(request: Request) -> dict[str, object]:
        async with remote() as client:
            grant = sessions.grant(request, change=True)
            async with limiter.admit(grant.subject, LIBRARY):
                query = await read_json(request, Batch, limit=MAX_LIBRARY_BODY)
            async with sessions.account(request, grant) as account:
                store = Store(engine, account.id, cipher)
                store.temp = temporary(request, grant.sid, cipher)
            async with limiter.hold(account.id, DOWNLOADS), store.connected(client) as user:
                if user != query.user:
                    raise Problem(409, "zotero_account_changed")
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
                return dict(data=results, after=after, retry_after=client.wait)

    return router
