"""Optional rank fusion within a fixed prefix of the filtered keyword results."""

import asyncio
import logging
import math
import ssl
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat, SecretStr

from openknowledge_contracts.api import SearchRequest
from services.http import Origin, Problem, fetch
from services.search.result import Hit, Reply
from services.service_auth import CallerSettings, authorization

WINDOW = 200
SECONDS = 0.5
_RUN = "granite-r2-v1"
_ROW = struct.Struct("<Qf768s")
_SQL = (
    "SELECT corpusid, scale, vector_int8 FROM openknowledge.paper_vectors "
    "WHERE run = {run:String} AND corpusid IN {ids:Array(UInt64)} "
    "ORDER BY corpusid, loaded_at DESC, source_generation DESC LIMIT 1 BY corpusid "
    "FORMAT RowBinary"
)


class Encoding(BaseModel):
    # GRANITE_R2_V1.sha256 covers weights, tokenizer revision, rendering and pooling.
    config_sha256: Literal["b0c6893ef2ad18f5ba107b576ebd7172dab6814d2531a42aebcc6facbc9f2540"]
    run: Literal["granite-r2-v1"]
    transform: Literal["raw"]
    vector: Annotated[list[FiniteFloat], Field(min_length=768, max_length=768)]


def fuse(ids: list[int], rows: bytes, query: list[float]) -> list[int]:
    """Return original positions in reciprocal rank order, resolving ties by keyword rank."""
    if len(rows) != len(ids) * _ROW.size or len(set(ids)) != len(ids):
        raise ValueError("incomplete vector window")
    cosine: dict[int, float] = {}
    for paper, scale, data in _ROW.iter_unpack(rows):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("invalid vector scale")
        # A positive per-row scale cancels in cosine. The query is already a unit vector.
        vector = memoryview(data).cast("b")
        cosine[paper] = math.sumprod(query, vector) / math.sqrt(math.sumprod(vector, vector))
    semantic = sorted(range(len(ids)), key=lambda i: -cosine[ids[i]])
    scores = [0.0] * len(ids)
    for rank, i in enumerate(semantic, 1):
        scores[i] = 1 / (60 + rank) + 1 / (60 + i + 1)
    return sorted(range(len(ids)), key=scores.__getitem__, reverse=True)


class Reranker:
    def __init__(
        self,
        encoder: Origin,
        auth: CallerSettings,
        store: Origin,
        user: str,
        password: SecretStr,
        tls: ssl.SSLContext | None,
    ) -> None:
        self.encoder = encoder
        self.auth = auth
        self.store = store
        self.credentials = httpx.BasicAuth(user, password.get_secret_value())
        self.tls = tls
        self._warmup: asyncio.Task[None] | None = None

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None]:
        self.ready()
        try:
            yield
        finally:
            if task := self._warmup:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def ready(self) -> bool:
        # Start once per process. After a failure the next topic can try again.
        if self._warmup is None:
            self._warmup = asyncio.create_task(self._warm())
        return self._warmup.done()

    async def _warm(self) -> None:
        try:
            await self.encode("warmup")
        except Exception:
            self._warmup = None
            logging.getLogger("openknowledge.http").warning("Encoder warmup failed")

    async def encode(self, text: str) -> list[float]:
        token = await authorization(self.auth, self.encoder)
        headers = {"Authorization": token}
        if self.auth.ok_search_auth == "cloud_run":
            headers["X-Serverless-Authorization"] = token
        request = httpx.Request(
            "POST", f"{self.encoder}v1/encode", headers=headers, json={"q": text}
        )
        payload = await fetch(request, seconds=60, max_bytes=32768)
        encoding = Encoding.model_validate_json(payload, strict=True)
        if not math.isclose(math.hypot(*encoding.vector), 1, abs_tol=1e-5):
            raise ValueError("expected unit query vector")
        return encoding.vector

    async def vectors(self, ids: list[int]) -> bytes:
        request = httpx.Request(
            "POST",
            str(self.store),
            params={"readonly": "1", "param_run": _RUN, "param_ids": str(ids)},
            content=_SQL,
        )
        return await fetch(
            request,
            auth=self.credentials,
            tls=self.tls,
            seconds=SECONDS,
            max_bytes=len(ids) * _ROW.size,
        )

    async def search(
        self,
        query: SearchRequest,
        deadline: float,
        keywords: Callable[[int], Awaitable[Reply]],
    ) -> tuple[Reply, str]:
        end = query.offset + query.limit
        size = max(WINDOW, end)
        encoding = asyncio.create_task(self.encode(query.q))
        try:
            reply = await keywords(size)
            hits = reply.hits.hits
            reply.check_window(size)
            first = hits[:WINDOW]
            if len(first) < 2:
                outcome = "keyword_small"
            else:
                first, outcome = await self.order(first, encoding, deadline)
            reply.hits.hits = (first + hits[WINDOW:])[query.offset : end]
            return reply, outcome
        finally:
            encoding.cancel()
            await asyncio.gather(encoding, return_exceptions=True)

    async def order(
        self, hits: list[Hit], encoding: asyncio.Task[list[float]], deadline: float
    ) -> tuple[list[Hit], str]:
        loop = asyncio.get_running_loop()
        stop = min(loop.time() + SECONDS, deadline - 0.5)
        if stop <= loop.time():
            return hits, "keyword_deadline"
        stage = "encoder"
        try:
            async with asyncio.timeout_at(stop):
                vector = await encoding
                stage = "vectors"
                ids = [int(hit.source.corpusid) for hit in hits]
                rows = await self.vectors(ids)
                order = fuse(ids, rows, vector)
                if loop.time() < stop:
                    return [hits[i] for i in order], "granite_rrf"
        except TimeoutError:
            pass
        except Problem as exc:
            if exc.status != 504:
                return hits, f"keyword_{stage}"
        except Exception:
            # Optional upstream data must never turn a valid keyword page into an error.
            return hits, f"keyword_{stage}"
        return hits, f"keyword_{stage}_timeout"
