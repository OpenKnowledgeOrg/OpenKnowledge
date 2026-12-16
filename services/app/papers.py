"""Same-origin search. Forward only validated parameters and service credentials."""

from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ValidationError

from openknowledge_contracts.api import (
    CorpusId,
    PaperDetail,
    PaperLookup,
    SearchRequest,
    SearchResponse,
)
from services.app.settings import Settings
from services.app.user.sessions import Sessions
from services.http import Problem, fetch
from services.service_auth import authorization


def routes(config: Settings, sessions: Sessions) -> APIRouter:
    router = APIRouter(dependencies=[Depends(sessions.require_access)])

    async def read[T: BaseModel](
        request: Request, path: str, model: type[T], query: SearchRequest | None = None
    ) -> T:
        if not config.ok_search_url:
            raise Problem(503, "upstream_unavailable")
        auth = await authorization(config, config.ok_search_url)
        headers = {"Authorization": auth, "X-Request-ID": request.state.request_id}
        if config.ok_search_auth == "cloud_run":
            headers["X-Serverless-Authorization"] = auth
        upstream = httpx.Request(
            "POST" if query else "GET",
            f"{config.ok_search_url}v1/{path}",
            json=query.model_dump(exclude_none=True) if query else None,
            headers=headers,
        )
        payload = await fetch(upstream, seconds=8, internal=True)
        try:
            return model.model_validate_json(payload, strict=True)
        except ValidationError:
            raise Problem(503, "upstream_unavailable") from None

    @router.get("/papers")
    async def papers(request: Request, query: Annotated[SearchRequest, Query()]) -> SearchResponse:
        return await read(request, "papers", SearchResponse, query)

    @router.get("/papers/{paper_id}")
    async def detail(request: Request, paper_id: CorpusId) -> PaperDetail:
        result = await read(request, f"papers/{paper_id}", PaperLookup)
        if result.data is None:
            raise Problem(404, "paper_not_found")
        if result.data.id != paper_id:
            raise Problem(503, "upstream_unavailable")
        return result.data

    return router
