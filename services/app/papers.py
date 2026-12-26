"""Same-origin search. Forward only validated parameters and service credentials."""

from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ValidationError

from openknowledge_contracts.api import (
    MAX_SEARCH_BODY,
    AuthorId,
    AuthorLookup,
    AuthorPage,
    AuthorRequest,
    Citation,
    CorpusId,
    Paper,
    PaperDetail,
    PaperLookup,
    SearchRequest,
    SearchResponse,
)
from openknowledge_contracts.resolve import MAX_RESOLVE_BODY, ResolveRequest, ResolveResponse
from services.app.ingress import Client, identify, require_origin
from services.app.limits import (
    DETAIL,
    RESOLVE,
    RESOLVING,
    SEARCH,
    SEARCH_BODY,
    UPSTREAM_SECONDS,
    Limiter,
)
from services.app.settings import Settings
from services.app.user.sessions import Sessions
from services.http import Problem, connected, fetch, read_json
from services.service_auth import authorization

# How far anonymous visitors can page. The contract's window stays for signed-in use.
PUBLIC_WINDOW = 200

# Named one by one, so a field added to the contract stays hidden until it is listed here.
_METADATA = {
    "id",
    "ids",
    "title",
    "reference_count",
    "authors",
    "author_ids",
    "matched_author_name",
    "author_count",
    "venue",
    "year",
    "citation_count",
    "open_access",
    "retracted",
    "source",
    "release",
    "licence",
    "citation",
    "snapshot",
}
_NO_TEXT = {
    "abstract": None,
    "abstract_source": None,
    "abstract_truncated": False,
    "tldr": None,
    "tldr_truncated": False,
    "text_hidden": True,
}


def hide_author_ids(paper: Paper | Citation, config: Settings) -> None:
    hidden = config.ok_hidden_author_ids
    if hidden and paper.author_ids:
        paper.author_ids = [None if value in hidden else value for value in paper.author_ids]


def _without_text[T: Paper](paper: T) -> T:
    return type(paper).model_validate({**paper.model_dump(include=_METADATA), **_NO_TEXT})


async def search[T: BaseModel](
    config: Settings, request: Request, path: str, model: type[T], body: BaseModel | None = None
) -> T:
    """Ask the private search service. The caller holds a place for it."""
    if not config.ok_search_url:
        raise Problem(503, "upstream_unavailable")
    auth = await authorization(config, config.ok_search_url)
    headers = {"Authorization": auth, "X-Request-ID": request.state.request_id}
    if config.ok_search_auth == "cloud_run":
        headers["X-Serverless-Authorization"] = auth
    upstream = httpx.Request(
        "POST" if body else "GET",
        f"{config.ok_search_url}v1/{path}",
        json=body.model_dump(mode="json", exclude_none=True) if body else None,
        headers=headers,
    )
    payload = await fetch(upstream, seconds=UPSTREAM_SECONDS, internal=True)
    try:
        return model.model_validate_json(payload, strict=True)
    except ValidationError:
        raise Problem(503, "upstream_unavailable") from None


def routes(config: Settings, sessions: Sessions, limiter: Limiter) -> APIRouter:
    # A dependency, so that it runs before the parameters are validated.
    async def admitted(request: Request) -> Client:
        require_origin(request, config)
        client = identify(request, config)
        if not config.ok_public_search:
            await sessions.require_account(request)
        return client

    router = APIRouter(dependencies=[Depends(admitted)])

    def visible[T: Paper](paper: T) -> T:
        hide_author_ids(paper, config)
        if isinstance(paper, PaperDetail) and paper.citation:
            hide_author_ids(paper.citation, config)
        hidden = config.ok_public_search and not config.ok_public_abstracts
        return _without_text(paper) if hidden else paper

    @router.get("/authors/{author_id}")
    async def author(
        request: Request,
        client: Annotated[Client, Depends(admitted)],
        author_id: AuthorId,
        query: Annotated[AuthorRequest, Query()],
    ) -> AuthorPage:
        if author_id in config.ok_hidden_author_ids:
            raise Problem(404, "author_not_found")
        if config.ok_public_search and query.offset + query.limit > PUBLIC_WINDOW:
            raise Problem(400, "invalid_parameter")
        path = f"authors/{author_id}?{httpx.QueryParams(query.model_dump())}"
        async with connected(request), limiter.admit(client, SEARCH):
            result = await search(config, request, path, AuthorLookup)
        page = result.data
        if page is None:
            raise Problem(404, "author_not_found")
        if page.id != author_id:
            raise Problem(503, "upstream_unavailable")
        page.papers = [visible(paper) for paper in page.papers]
        following = page.meta.next_offset
        if config.ok_public_search and following and following + query.limit > PUBLIC_WINDOW:
            page.meta.next_offset = None
        return page

    @router.post("/papers")
    async def papers(
        request: Request, client: Annotated[Client, Depends(admitted)]
    ) -> SearchResponse:
        # Search text never belongs in a URL, where proxies and browsers keep it.
        if request.url.query:
            raise Problem(400, "invalid_parameter")
        async with limiter.admit(client, SEARCH_BODY):
            query = await read_json(request, SearchRequest, limit=MAX_SEARCH_BODY)
        if config.ok_public_search and query.offset + query.limit > PUBLIC_WINDOW:
            raise Problem(400, "invalid_parameter")
        async with connected(request), limiter.admit(client, SEARCH):
            page = await search(config, request, "papers", SearchResponse, query)
        page.data = [visible(paper) for paper in page.data]
        following = page.meta.next_offset
        if config.ok_public_search and following and following + query.limit > PUBLIC_WINDOW:
            page.meta.next_offset = None
        return page

    @router.get("/papers/{paper_id}")
    async def detail(
        request: Request, client: Annotated[Client, Depends(admitted)], paper_id: CorpusId
    ) -> PaperDetail:
        async with connected(request), limiter.admit(client, DETAIL):
            result = await search(config, request, f"papers/{paper_id}", PaperLookup)
        if result.data is None:
            raise Problem(404, "paper_not_found")
        if result.data.id != paper_id:
            raise Problem(503, "upstream_unavailable")
        return visible(result.data)

    @router.post("/papers/resolve")
    async def resolve(
        request: Request, client: Annotated[Client, Depends(admitted)]
    ) -> ResolveResponse:
        if request.url.query:
            raise Problem(400, "invalid_parameter")
        limiter.spend(client, RESOLVE)
        async with limiter.admit(client, SEARCH_BODY):
            found = await read_json(request, ResolveRequest, limit=MAX_RESOLVE_BODY)
        # Takes the place of a search, which shares the slots of the search service.
        async with (
            connected(request),
            limiter.hold(client, RESOLVING),
            limiter.hold(client, SEARCH),
        ):
            result = await search(config, request, "papers/resolve", ResolveResponse, found)
        if len(result.data) != len(found.references):
            raise Problem(503, "upstream_unavailable")
        for resolution in result.data:
            resolution.papers = [visible(paper) for paper in resolution.papers]
        return result

    return router
