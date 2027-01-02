"""Optional rank fusion within a fixed prefix of the filtered keyword results."""

import asyncio
import logging
import math
import ssl
import struct
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from time import monotonic
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat, JsonValue, SecretStr

from openknowledge_contracts.api import SearchRequest
from services.http import Origin, Problem, fetch
from services.search.result import Reply, Total
from services.service_auth import CallerSettings, authorization

WINDOW = 100
SECONDS = 0.5
_ORDER_SECONDS = 15 * 60
_FALLBACK_ORDER_SECONDS = 60
_RUN = "granite-r2-v1"
_ROW = struct.Struct("<Qf768s")
_SQL = (
    "SELECT corpusid, scale, vector_int8 FROM openknowledge.paper_vectors "
    "WHERE run = {run:String} AND corpusid IN {ids:Array(UInt64)} "
    "ORDER BY corpusid, loaded_at DESC, source_generation DESC LIMIT 1 BY corpusid "
    "FORMAT RowBinary"
)


class _OrderMismatch(Exception):
    """The selected IDs and their projection no longer describe the same results."""


class Order(BaseModel):
    snapshot: str | None
    total: Total
    ids: list[str] | None = None
    fallback: bool = False
    expires: float = Field(default_factory=lambda: monotonic() + _ORDER_SECONDS)


type Search = Callable[[dict[str, JsonValue]], Awaitable[Reply]]


class Encoding(BaseModel):
    # GRANITE_R2_V1.sha256 covers weights, tokenizer revision, rendering and pooling.
    config_sha256: Literal["b0c6893ef2ad18f5ba107b576ebd7172dab6814d2531a42aebcc6facbc9f2540"]
    run: Literal["granite-r2-v1"]
    transform: Literal["raw"]
    vector: Annotated[list[FiniteFloat], Field(min_length=768, max_length=768)]


def fuse(ids: list[int], rows: bytes, query: list[float]) -> list[int]:
    """Return original positions in reciprocal rank order, resolving ties by keyword rank."""
    expected = set(ids)
    if len(rows) % _ROW.size or len(expected) != len(ids):
        raise ValueError("invalid vector window")
    cosine: dict[int, float] = {}
    for paper, scale, data in _ROW.iter_unpack(rows):
        if paper not in expected or not math.isfinite(scale) or scale <= 0:
            raise ValueError("unexpected paper or invalid scale")
        expected.remove(paper)
        # A positive per-row scale cancels in cosine. The query is already a unit vector.
        vector = memoryview(data).cast("b")
        norm = math.sqrt(math.sumprod(vector, vector))
        if norm:
            cosine[paper] = math.sumprod(query, vector) / norm
    # Reserve the original rank of every missing or zero vector in both lists.
    present = [i for i, paper in enumerate(ids) if paper in cosine]
    semantic = sorted(present, key=lambda i: -cosine[ids[i]])
    scores = [2 / (61 + i) for i in range(len(ids))]
    for rank, i in zip(present, semantic, strict=True):
        scores[i] = 1 / (61 + rank) + 1 / (61 + i)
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
        self._warmup: asyncio.Task[bool] | None = None
        self._warm_until = 0.0
        self._orders: dict[str, Order] = {}

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None]:
        self.ready()
        try:
            yield
        finally:
            if task := self._warmup:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def ready(self, *, restart: bool = False) -> bool:
        # CPU may have been suspended between requests, including during a warm-up.
        task = self._warmup
        if task and not task.done():
            if monotonic() < self._warm_until:
                return False
            task.cancel()
        elif task and not restart and not task.cancelled() and task.result():
            return True
        self._warm_until = monotonic() + 60
        self._warmup = asyncio.create_task(self._warm())
        return False

    async def _warm(self) -> bool:
        try:
            await self.encode("warmup")
            return True
        except Exception:
            logging.getLogger("openknowledge.http").warning("Encoder warmup failed")
            return False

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
            params={
                "readonly": "1",
                "cancel_http_readonly_queries_on_client_close": "1",
                "param_run": _RUN,
                "param_ids": str(ids),
            },
            content=_SQL,
        )
        return await fetch(
            request,
            auth=self.credentials,
            tls=self.tls,
            seconds=SECONDS,
            max_bytes=len(ids) * _ROW.size,
        )

    def cached(self, key: str) -> Order | None:
        entry = self._orders.pop(key, None)
        now = monotonic()
        if entry is None or entry.expires <= now:
            return None
        if not entry.fallback:
            entry.expires = now + _ORDER_SECONDS
        self._orders[key] = entry
        return entry

    def remember(self, key: str, order: Order) -> Order:
        # Concurrent first pages must agree even when only one encoder call succeeds.
        current = self.cached(key)
        if current and current.snapshot == order.snapshot:
            return current
        if len(self._orders) >= 256:
            del self._orders[next(iter(self._orders))]
        if order.fallback:
            order.expires = monotonic() + _FALLBACK_ORDER_SECONDS
        self._orders[key] = order
        return order

    async def search(
        self,
        query: SearchRequest,
        key: str,
        body: dict[str, JsonValue],
        deadline: float,
        send: Search,
    ) -> tuple[Reply, str, bool]:
        cached = self.cached(key)
        if query.offset >= WINDOW:
            reply = await send(body)
            snapshot = reply.check_window(query.limit, query.offset)
            fused = cached is not None and cached.snapshot == snapshot and cached.ids is not None
            return reply, "keyword_tail", fused

        ready = self.ready()
        if (cached and cached.ids is None) or (not cached and not ready):
            reply = await send(body)
            snapshot = reply.check_window(query.limit, query.offset)
            if cached and cached.snapshot == snapshot:
                return reply, "keyword_cached", False
            saved = self.remember(
                key, Order(snapshot=snapshot, total=reply.hits.total, fallback=True)
            )
            if saved.ids is None:
                return reply, "keyword_cached" if cached else "keyword_warming", False
            cached = saved

        end = query.offset + query.limit
        outcome = "granite_rrf"
        try:
            if cached and cached.ids and end <= WINDOW:
                order, ids = cached, cached.ids
            else:
                order, ids, outcome = await self.prefix(query, key, body, deadline, send, cached)
            selected = ids[query.offset : end]
            if not selected:
                return await send(body), outcome, order.ids is not None
            page: dict[str, JsonValue] = {
                "query": {"bool": {"filter": [{"terms": {"corpusid": list[JsonValue](selected)}}]}},
                "size": len(selected),
                "track_total_hits": True,
                "_source": False,
                "script_fields": body["script_fields"],
            }
            reply = await send(page)
            snapshot = reply.check_window(len(selected))
            found = {str(hit.source.corpusid): hit for hit in reply.hits.hits}
            if (
                snapshot != order.snapshot
                or found.keys() != set(selected)
                or reply.hits.total != Total(value=len(selected), relation="eq")
            ):
                raise _OrderMismatch
            reply.hits.hits = [found[i] for i in selected]
            reply.hits.total = order.total
            return reply, outcome, order.ids is not None
        except _OrderMismatch:
            # Alias rollover or a missing projected paper: restart with one normal search.
            self._orders.pop(key, None)
            reply = await send(body)
            snapshot = reply.check_window(query.limit, query.offset)
            self.remember(key, Order(snapshot=snapshot, total=reply.hits.total, fallback=True))
            return reply, "keyword_snapshot", False

    async def prefix(
        self,
        query: SearchRequest,
        key: str,
        body: dict[str, JsonValue],
        deadline: float,
        send: Search,
        cached: Order | None,
    ) -> tuple[Order, list[str], str]:
        size = max(WINDOW, query.offset + query.limit)
        encoding = None if cached else asyncio.create_task(self.encode(query.q))
        try:
            prefix: dict[str, JsonValue] = {
                **body,
                "from": 0,
                "size": size,
                "_source": False,
                "script_fields": {
                    "paper": {"script": {"source": "return ['corpusid': doc['corpusid'].value];"}}
                },
            }
            # Tag titles containing every query word without scoring them or fetching _source.
            title: JsonValue = {"query": query.q, "operator": "and", "_name": "title"}
            prefix["post_filter"] = {
                "bool": {"must": {"match_all": {}}, "should": {"match": {"title.exact": title}}}
            }
            reply = await send(prefix)
            snapshot = reply.check_window(size)
            ids = [str(hit.source.corpusid) for hit in reply.hits.hits]
            first = ids[:WINDOW]
            if cached is not None:
                if (
                    snapshot != cached.snapshot
                    or reply.hits.total != cached.total
                    or cached.ids is None
                    or set(first) != set(cached.ids)
                ):
                    raise _OrderMismatch
                return cached, cached.ids + ids[WINDOW:], "granite_rrf"
            outcome = "keyword_small"
            proposed = Order(snapshot=snapshot, total=reply.hits.total)
            if first and "title" in reply.hits.hits[0].matched_queries:
                outcome = "keyword_title"
            elif encoding and len(first) >= 2:
                proposed.ids, outcome = await self.order(first, encoding, deadline)
                proposed.fallback = proposed.ids is None
            order = self.remember(key, proposed)
            if order is not proposed:
                outcome = "granite_rrf" if order.ids else "keyword_cached"
            return order, (order.ids or first) + ids[WINDOW:], outcome
        finally:
            if encoding:
                encoding.cancel()
                await asyncio.gather(encoding, return_exceptions=True)

    async def order(
        self, papers: list[str], encoding: asyncio.Task[list[float]], deadline: float
    ) -> tuple[list[str] | None, str]:
        loop = asyncio.get_running_loop()
        stop = min(loop.time() + SECONDS, deadline)
        if stop <= loop.time():
            return None, "keyword_deadline"
        stage = "encoder"
        reason = "timeout"
        vectors_task = None
        try:
            async with asyncio.timeout_at(stop):
                try:
                    ids = [int(paper) for paper in papers]
                except ValueError:
                    await encoding  # Encoder errors still take precedence.
                    return None, "keyword_vectors_invalid"
                vectors_task = asyncio.create_task(self.vectors(ids))
                vector = await encoding
                stage = "vectors"
                rows = await vectors_task
                if not rows:
                    return None, "keyword_vectors_empty"
                order = fuse(ids, rows, vector)
                if loop.time() < stop:
                    return [papers[i] for i in order], "granite_rrf"
        except TimeoutError:
            pass
        except Problem as exc:
            if exc.status != 504:
                reason = "unavailable"
        except Exception:
            reason = "invalid"
        finally:
            if vectors_task:
                vectors_task.cancel()
                await asyncio.gather(vectors_task, return_exceptions=True)
        if stage == "encoder":
            self.ready(restart=True)
        return None, f"keyword_{stage}_{reason}"
