"""Private, authenticated search over the papers alias."""

import asyncio
import re
import ssl
from typing import Self

import httpx
from fastapi import APIRouter, Depends, Request
from pydantic import SecretStr, ValidationError, model_validator

from openknowledge_contracts.api import (
    MAX_ABSTRACT,
    MAX_TLDR,
    CorpusId,
    PaperDetail,
    PaperLookup,
    SearchRequest,
    SearchResponse,
)
from openknowledge_contracts.search.papers import PAPERS
from services.http import Origin, Problem, fetch
from services.search.query import build_query
from services.search.result import Reply, excerpt
from services.service_auth import CallerSettings, require_caller


class Settings(CallerSettings):
    opensearch_url: Origin | None = None
    opensearch_username: str | None = None
    opensearch_password: SecretStr | None = None
    opensearch_ca_pem: SecretStr | None = None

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


def routes(config: Settings) -> APIRouter:
    tls = config.store_tls()
    slots = asyncio.Semaphore(4)

    async def authenticate(request: Request) -> None:
        await require_caller(config, request)
        incoming = request.headers.get("x-request-id", "")
        if re.fullmatch(r"[a-f0-9]{32}", incoming):
            request.state.request_id = incoming

    router = APIRouter(dependencies=[Depends(authenticate)])

    async def read(query: SearchRequest) -> tuple[Reply, SearchResponse]:
        if (
            not config.opensearch_url
            or not config.opensearch_username
            or not config.opensearch_password
        ):
            raise Problem(503, "upstream_unavailable")
        if slots.locked():
            raise Problem(429, "rate_limited")
        async with slots:
            interpretation, body = build_query(query)
            request = httpx.Request(
                "POST",
                f"{config.opensearch_url}{PAPERS.name}/_search",
                params={"allow_partial_search_results": "false"},
                json=body,
            )
            auth = httpx.BasicAuth(
                config.opensearch_username, config.opensearch_password.get_secret_value()
            )
            payload = await fetch(request, seconds=6, auth=auth, tls=tls)
            try:
                reply = Reply.model_validate_json(payload, strict=True)
                return reply, reply.page(query, interpretation)
            except ValidationError:
                raise Problem(503, "upstream_unavailable") from None

    @router.post("/papers")
    async def papers(query: SearchRequest) -> SearchResponse:
        _, page = await read(query)
        return page

    @router.get("/papers/{paper_id}")
    async def detail(paper_id: CorpusId) -> PaperLookup:
        reply, page = await read(SearchRequest(q=f"corpusid:{paper_id}", limit=1))
        if page.meta.total_relation != "eq" or page.meta.total != len(page.data):
            raise Problem(503, "upstream_unavailable")
        if not page.data:
            return PaperLookup(data=None)
        paper = page.data[0]
        if paper.id != paper_id:
            raise Problem(503, "upstream_unavailable")
        hit = reply.hits.hits[0]
        source = hit.source
        # Only known v2 records predate the need for an explicit abstract origin.
        origin = (
            paper.abstract_source
            if source.abstract_source or source.contract_version == 2
            else None
        )
        abstract = source.abstract if origin else None
        return PaperLookup(
            data=PaperDetail(
                **paper.model_dump(exclude={"abstract", "abstract_source", "tldr"}),
                snapshot=hit.index,
                abstract_source=origin,
                abstract=excerpt(abstract, MAX_ABSTRACT),
                abstract_truncated=len(abstract or "") > MAX_ABSTRACT,
                tldr=excerpt(source.tldr, MAX_TLDR),
                tldr_truncated=len(source.tldr or "") > MAX_TLDR,
            )
        )

    return router
