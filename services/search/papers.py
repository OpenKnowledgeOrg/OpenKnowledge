"""Private, authenticated search over the papers alias."""

import asyncio
import json
import re
import ssl
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager
from hashlib import sha256
from typing import Annotated, Any, Self

import httpx
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.routing import APIRoute
from pydantic import Field, JsonValue, SecretStr, ValidationError, model_validator

from openknowledge_contracts.api import (
    CONCURRENT_READS,
    MAX_ABSTRACT,
    MAX_CITED_AUTHORS,
    MAX_PAGE,
    MAX_SEARCH_BODY,
    MAX_TLDR,
    READ_SECONDS,
    AuthorId,
    AuthorLookup,
    AuthorRequest,
    CorpusId,
    PaperBatch,
    PaperBatchRequest,
    PaperDetail,
    PaperLookup,
    RankedSearchResponse,
    SearchRequest,
)
from openknowledge_contracts.resolve import (
    MAX_RESOLVE_BODY,
    Reference,
    ResolveRequest,
    ResolveResponse,
)
from openknowledge_contracts.search.papers import PAPERS
from services.http import (
    DEFAULT_MAX_BYTES,
    Origin,
    Problem,
    RateLimited,
    connected,
    fetch,
    read_json,
)
from services.search import rerank, resolve
from services.search.query import (
    author_query,
    author_summary,
    build_lookup,
    build_query,
    is_title,
    is_topic,
)
from services.search.result import Reply, excerpt
from services.service_auth import CallerSettings, require_caller

# Of the time left, the store may use this share, so that it gives up first and says so.
_STORE_SHARE = 0.8
# With less time left, another search has no real chance.
_SHORTEST_SECONDS = 2
# Kept back from a second search, to still answer with what the first one found.
_FALLBACK_SECONDS = 0.5
# Separate budgets for the required papers and optional first-page statistics.
_AUTHOR_SECONDS = 6
_SUMMARY_SECONDS = 2.5
# One search of a reference list, so that a slow one leaves time for the others.
_RESOLVE_SECONDS = 3
# If a browser leaves, the app gives its slot to the next search at once, but the one here is free
# only when the disconnect arrives.
_HANDOVER_SECONDS = 1


class Settings(CallerSettings):
    opensearch_url: Origin | None = None
    opensearch_username: str | None = None
    opensearch_password: SecretStr | None = None
    opensearch_ca_pem: SecretStr | None = None
    ok_topic_rerank: bool = False
    ok_encoder_url: Origin | None = None
    ok_encoder_token: SecretStr | None = None
    ok_vectors_url: Origin | None = None
    ok_vectors_user: str | None = None
    ok_vectors_password: SecretStr | None = None
    ok_vectors_ca_pem: SecretStr | None = None
    # Authors of a reference in a detail or batch lookup.
    ok_cited_authors: int = Field(default=50, ge=1, le=MAX_CITED_AUTHORS)

    def reranker(self) -> rerank.Reranker | None:
        if not self.ok_topic_rerank:
            return None
        if not (
            self.ok_encoder_url
            and self.ok_vectors_url
            and self.ok_vectors_user
            and self.ok_vectors_password
        ):
            raise ValueError(
                "OK_TOPIC_RERANK needs OK_ENCODER_URL and OK_VECTORS_URL, "
                "OK_VECTORS_USER, OK_VECTORS_PASSWORD"
            )
        cloud = self.ok_search_auth == "cloud_run"
        if cloud and self.ok_vectors_url.scheme != "https":
            raise ValueError("Cloud Run search requires HTTPS for OK_VECTORS_URL")
        if not cloud and not self.ok_encoder_token:
            raise ValueError("OK_TOPIC_RERANK needs OK_ENCODER_TOKEN in bearer mode")
        outbound = CallerSettings(
            ok_search_auth=self.ok_search_auth,
            ok_search_token=self.ok_encoder_token,
            ok_search_audience=self.ok_encoder_url if cloud else None,
        )
        tls = None
        if self.ok_vectors_ca_pem:
            pem = self.ok_vectors_ca_pem.get_secret_value()
            if self.ok_vectors_url.scheme != "https" or "PRIVATE KEY" in pem:
                raise ValueError("OK_VECTORS_CA_PEM requires HTTPS and a CA certificate")
            tls = ssl.create_default_context(cadata=pem)
        return rerank.Reranker(
            self.ok_encoder_url,
            outbound,
            self.ok_vectors_url,
            self.ok_vectors_user,
            self.ok_vectors_password,
            tls,
        )

    def store_tls(self) -> ssl.SSLContext | None:
        if self.opensearch_ca_pem is None:
            return None
        if not self.opensearch_url or self.opensearch_url.scheme != "https":
            raise ValueError("A store CA requires an HTTPS OpenSearch URL")
        pem = self.opensearch_ca_pem.get_secret_value()
        if "PRIVATE KEY" in pem:
            raise ValueError("Only CA certificates belong in OPENSEARCH_CA_PEM")
        try:
            return ssl.create_default_context(cadata=pem)
        except (ssl.SSLError, ValueError):
            raise ValueError("Invalid OPENSEARCH_CA_PEM") from None

    @model_validator(mode="after")
    def private_search(self) -> Self:
        if self.ok_search_auth == "cloud_run":
            if not self.ok_search_caller_ids:
                raise ValueError("Cloud Run search requires OK_SEARCH_CALLER_IDS")
            if self.opensearch_url and self.opensearch_url.scheme != "https":
                raise ValueError("Cloud Run search requires HTTPS for OpenSearch")
        return self


class _Bounded(APIRoute):
    """One deadline for authentication, body and store. The store stops when its caller leaves."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def bounded(request: Request) -> Response:
            try:
                async with asyncio.timeout(READ_SECONDS) as limit:
                    request.state.deadline = limit.when()
                    return await handle(request)
            except TimeoutError:
                raise Problem(504, "upstream_timeout") from None

        return bounded


def routes(config: Settings, ranker: rerank.Reranker | None = None) -> APIRouter:
    tls = config.store_tls()
    slots = asyncio.Semaphore(CONCURRENT_READS)

    async def authenticate(request: Request) -> None:
        await require_caller(config, request)
        incoming = request.headers.get("x-request-id", "")
        if re.fullmatch(r"[a-f0-9]{32}", incoming):
            request.state.request_id = incoming

    router = APIRouter(route_class=_Bounded, dependencies=[Depends(authenticate)])

    @asynccontextmanager
    async def slot() -> AsyncGenerator[None]:
        try:
            await asyncio.wait_for(slots.acquire(), _HANDOVER_SECONDS)
        except TimeoutError:
            raise RateLimited() from None
        try:
            yield
        finally:
            slots.release()

    async def send(
        body: dict[str, JsonValue],
        auth: httpx.BasicAuth,
        deadline: float,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> Reply:
        """Search the store once. Any failure is a Problem."""
        left = deadline - asyncio.get_running_loop().time()
        if left < _SHORTEST_SECONDS:
            raise Problem(504, "upstream_timeout")
        request = httpx.Request(
            "POST",
            f"{config.opensearch_url}{PAPERS.name}/_search",
            # With "false" the store reports its own timeout as a plain 500. With "true" it marks
            # the reply, except for a rare 500 time_exceeded_exception, which ends as 503.
            # Reply.page refuses every partial result.
            params={"allow_partial_search_results": "true"},
            json=body | {"timeout": f"{left * _STORE_SHARE * 1000:.0f}ms"},
        )
        payload = await fetch(request, seconds=left, auth=auth, tls=tls, max_bytes=max_bytes)
        try:
            return Reply.model_validate_json(payload, strict=True)
        except ValidationError:
            raise Problem(503, "upstream_unavailable") from None

    async def ask(
        caller: Request,
        query: SearchRequest,
        auth: httpx.BasicAuth,
        deadline: float,
        *,
        detail: bool = False,
        fixes: dict[str, str] | None = None,
        empty_retry: bool = False,
    ) -> tuple[Reply, RankedSearchResponse]:
        interpretation, body = build_query(
            query,
            detail=detail,
            fixes=fixes,
            empty_retry=empty_retry,
            authors=config.ok_cited_authors,
        )
        fused = False
        if ranker and is_topic(query):
            if query.offset >= rerank.WINDOW:
                reply = await send(body, auth, deadline)
                caller.state.outcome = "keyword_tail"
                # A cursor past the fused window still belongs to the same search.
                fused = True
            elif not ranker.ready():
                reply = await send(body, auth, deadline)
                caller.state.outcome = "keyword_warming"
            else:

                async def prefix(size: int) -> Reply:
                    return await send(
                        body | {"from": 0, "size": size},
                        auth,
                        deadline,
                        max_bytes=DEFAULT_MAX_BYTES * ((size + MAX_PAGE - 1) // MAX_PAGE),
                    )

                reply, outcome = await ranker.search(query, deadline, prefix)
                caller.state.outcome = outcome
                fused = outcome == "granite_rrf"
        else:
            reply = await send(body, auth, deadline)
        try:
            page = reply.page(query, interpretation)
            # Bind to the successful attempt, including spelling fixes, independent of paging.
            order = [body.get(key) for key in ("query", "sort", "rescore")]
            if fused:
                order.append(f"granite-r2-v1-raw-rrf60-{rerank.WINDOW}")
            ranking = sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()
            return reply, RankedSearchResponse(
                data=page.data, meta=page.meta, links=page.links, ranking=ranking
            )
        except ValidationError:
            raise Problem(503, "upstream_unavailable") from None

    def store_auth() -> httpx.BasicAuth:
        if (
            not config.opensearch_url
            or not config.opensearch_username
            or not config.opensearch_password
        ):
            raise Problem(503, "upstream_unavailable")
        return httpx.BasicAuth(
            config.opensearch_username, config.opensearch_password.get_secret_value()
        )

    async def read(
        caller: Request, query: SearchRequest, *, detail: bool = False
    ) -> tuple[Reply, RankedSearchResponse]:
        auth = store_auth()
        deadline: float = caller.state.deadline
        async with connected(caller), slot():
            first = reply, page = await ask(caller, query, auth, deadline, detail=detail)
            # A likely misspelling, or no match for a few words, is worth one more search.
            fixes = reply.fixes()
            nothing = (
                page.meta.interpretation == "paper"
                and not page.meta.total
                and not is_title(query.q)
            )
            sorted_empty = (
                query.sort != "relevance"
                and not page.meta.total
                and (nothing or page.meta.interpretation == "topic")
            )
            if not fixes and not nothing and not sorted_empty:
                return first
            if not page.data:
                return await ask(
                    caller, query, auth, deadline, fixes=fixes, empty_retry=sorted_empty
                )
            try:
                return await ask(caller, query, auth, deadline - _FALLBACK_SECONDS, fixes=fixes)
            except Problem:
                return first

    @router.get("/authors/{author_id}")
    async def author(
        request: Request, author_id: AuthorId, query: Annotated[AuthorRequest, Query()]
    ) -> AuthorLookup:
        auth = store_auth()
        loop = asyncio.get_running_loop()
        async with connected(request), slot():
            # Leave room to return papers even if the optional aggregation times out.
            deadline = min(
                request.state.deadline - _FALLBACK_SECONDS, loop.time() + _AUTHOR_SECONDS
            )
            reply = await send(author_query(author_id, query), auth, deadline)
            try:
                result = reply.author(author_id, query)
            except ValidationError:
                raise Problem(503, "upstream_unavailable") from None
            page = result.data
            if page and not query.offset and page.meta.snapshot:
                deadline = min(
                    request.state.deadline - _FALLBACK_SECONDS, loop.time() + _SUMMARY_SECONDS
                )
                try:
                    body = author_summary(author_id)
                    summary = await send(body, auth, deadline)
                    summary.add_summary(page)
                except Problem as error:
                    request.state.outcome = f"author_summary_{error.code}"
                    request.state.warning = True
            return result

    @router.post("/papers")
    async def papers(request: Request, response: Response) -> RankedSearchResponse:
        query = await read_json(request, SearchRequest, limit=MAX_SEARCH_BODY)
        if ranker:
            request.state.outcome = "keyword"
        _, page = await read(request, query)
        if ranker:
            response.headers["X-OK-Search-Order"] = request.state.outcome
        return page

    @router.get("/papers/{paper_id}")
    async def detail(request: Request, paper_id: CorpusId) -> PaperLookup:
        query = SearchRequest(q=f"corpusid:{paper_id}", limit=1)
        reply, page = await read(request, query, detail=True)
        if page.meta.total_relation != "eq" or page.meta.total != len(page.data):
            raise Problem(503, "upstream_unavailable")
        if not page.data:
            return PaperLookup(data=None)
        paper = page.data[0]
        if paper.id != paper_id:
            raise Problem(503, "upstream_unavailable")
        hit = reply.hits.hits[0]
        source = hit.source
        abstract = source.abstract if paper.abstract_source else None
        try:
            citation = hit.citation()
        except ValidationError:
            raise Problem(503, "upstream_unavailable") from None
        return PaperLookup(
            data=PaperDetail(
                **paper.model_dump(exclude={"abstract", "tldr"}),
                citation=citation,
                snapshot=hit.index,
                abstract=excerpt(abstract, MAX_ABSTRACT),
                abstract_truncated=len(abstract or "") > MAX_ABSTRACT,
                tldr=excerpt(source.tldr, MAX_TLDR),
                tldr_truncated=len(source.tldr or "") > MAX_TLDR,
            )
        )

    @router.post("/papers/batch")
    async def batch(request: Request) -> PaperBatch:
        lookup = await read_json(request, PaperBatchRequest, limit=MAX_SEARCH_BODY)
        auth = store_auth()
        async with connected(request), slot():
            body = build_lookup(lookup.ids, config.ok_cited_authors)
            reply = await send(body, auth, request.state.deadline)
        try:
            return PaperBatch(data=reply.found(lookup.ids))
        except ValidationError:
            raise Problem(503, "upstream_unavailable") from None

    @router.post("/papers/resolve")
    async def resolve_papers(request: Request) -> ResolveResponse:
        found = await read_json(request, ResolveRequest, limit=MAX_RESOLVE_BODY)
        auth = store_auth()
        loop = asyncio.get_running_loop()
        # Leaves time to answer with what was checked, and the rest as not checked.
        end = request.state.deadline - _FALLBACK_SECONDS
        searching = asyncio.Semaphore(resolve.CONCURRENT_SEARCHES)

        async def one(reference: Reference) -> bytes | None:
            async with searching:
                left = end - loop.time()
                # Too little time for a search that is worth it.
                if left < _SHORTEST_SECONDS / 2:
                    return None
                upstream = httpx.Request(
                    "POST",
                    f"{config.opensearch_url}{PAPERS.name}/_search",
                    params={"allow_partial_search_results": "true"},
                    json=resolve.search(reference, min(left, _RESOLVE_SECONDS) * _STORE_SHARE),
                )
                try:
                    return await fetch(
                        upstream, seconds=min(left, _RESOLVE_SECONDS), auth=auth, tls=tls
                    )
                except Problem:
                    return None

        async with connected(request), slot():
            payloads = await asyncio.gather(*(one(r) for r in found.references))
        return resolve.resolutions(found.references, payloads)

    return router
