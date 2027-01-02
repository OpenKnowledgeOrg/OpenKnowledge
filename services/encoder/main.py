"""Private, offline Granite query encoder."""

import asyncio
import math
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from openknowledge_adapters.encoders import EncoderConfig, TransformerEncoder, connect
from openknowledge_contracts.api import MAX_SEARCH_BODY
from openknowledge_core.embedding_runs.models import GRANITE_R2_V1 as RUN
from openknowledge_core.embedding_runs.shards import clean_text, render
from services.http import Problem, RateLimited, api, read_json
from services.service_auth import CallerSettings, require_caller


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str = Field(min_length=1, max_length=500)


class Encoding(BaseModel):
    run: str = RUN.run
    config_sha256: str = RUN.sha256
    transform: Literal["raw"] = "raw"
    vector: list[float]


async def encode_query(encoder: TransformerEncoder, query: str) -> Encoding:
    text = render(RUN, clean_text(query), "")
    if not text:
        raise Problem(400, "invalid_parameter")
    vector = (await encoder.encode([text]))[0]
    norm = math.hypot(*vector.tolist())
    if vector.shape != (RUN.dim,) or not math.isfinite(norm) or norm == 0:
        raise Problem(503, "encoder_unavailable")
    return Encoding(vector=(vector / norm).tolist())


def create_app() -> FastAPI:
    auth = CallerSettings()
    if auth.ok_search_auth == "cloud_run" and not auth.ok_search_caller_ids:
        raise ValueError("Cloud Run encoder requires OK_SEARCH_CALLER_IDS")
    config = EncoderConfig(
        model_id=RUN.model_id,
        revision=RUN.model_revision,
        weights_file=RUN.weights_file,
        weights_sha256=RUN.weights_sha256,
        max_tokens=RUN.max_tokens,
        require_gpu=False,
    )
    model: TransformerEncoder
    busy = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        nonlocal model
        async with connect(config) as model:
            yield

    app = api("ok-encoder", lifespan=lifespan)

    @app.post("/v1/encode")
    async def encode(request: Request) -> Encoding:
        await require_caller(auth, request)
        query = await read_json(request, Query, limit=MAX_SEARCH_BODY)
        if busy.locked():
            raise RateLimited()
        async with busy:
            return await encode_query(model, query.q)

    return app
