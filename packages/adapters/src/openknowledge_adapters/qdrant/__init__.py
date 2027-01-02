"""Qdrant over async HTTP: narrow collection sink, snapshot store, and VectorSearch retriever."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import NamedTuple

import httpx

from openknowledge_adapters.qdrant.config import QdrantConfig
from openknowledge_adapters.qdrant.retriever import QdrantRetriever, translate_filter
from openknowledge_adapters.qdrant.sink import (
    MAX_SERIALIZED_BATCH_BYTES,
    QdrantSink,
    collection_create_body,
    payload_index_schema,
)
from openknowledge_adapters.qdrant.transport import HttpxQdrantTransport, QdrantHttpError
from openknowledge_contracts.vectors import PAPERS_VECTORS, VectorContract
from openknowledge_core.vectors.models import CollectionName, VectorArray


class Qdrant(NamedTuple):
    sink: QdrantSink
    retriever: QdrantRetriever


@asynccontextmanager
async def connect(
    config: QdrantConfig,
    *,
    contract: VectorContract = PAPERS_VECTORS,
    target: CollectionName | None = None,
    corpus_mean: VectorArray | None = None,
    verify_retriever: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncGenerator[Qdrant, None]:
    async with HttpxQdrantTransport(config, transport=transport) as http:
        if config.url.scheme == "https" and not verify_retriever:
            # Verify the private trust chain before exporting or reading any shard.
            await http.get_json("/aliases")
        sink = QdrantSink(http, config)
        retriever = QdrantRetriever(
            http,
            config,
            target=target or contract.alias,
            contract=contract,
            corpus_mean=corpus_mean,
        )
        if verify_retriever:
            await retriever.verify_contract()
        yield Qdrant(sink=sink, retriever=retriever)


__all__ = [
    "MAX_SERIALIZED_BATCH_BYTES",
    "HttpxQdrantTransport",
    "Qdrant",
    "QdrantConfig",
    "QdrantHttpError",
    "QdrantRetriever",
    "QdrantSink",
    "collection_create_body",
    "connect",
    "payload_index_schema",
    "translate_filter",
]
