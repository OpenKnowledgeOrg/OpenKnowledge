"""An embedding run's plan, receipts and shards of generated vectors, for loads that read them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import numpy.typing as npt

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs import GRANITE_R2_V1, RunPaths, RunStore
from openknowledge_core.embedding_runs.models import (
    TEXT_SOURCES,
    InputReceipt,
    ObjectBinding,
    ShardMetrics,
    ShardPlan,
    TextSource,
    VectorCheck,
    VectorReceipt,
)
from openknowledge_core.embedding_runs.shards import (
    ShardText,
    l2_normalize,
    vector_table,
    write_vectors,
)
from openknowledge_core.ingestion.models import StoredObject
from tests.fakes.ports import PRODUCER, FakeStore, clock

CONFIG = GRANITE_R2_V1
WIDTH = CONFIG.shard_width
SHA = "0" * 64
IMAGE = "sha256:" + "a" * 64

type Vectors = npt.NDArray[np.float32]


class FakeRunStore(FakeStore):
    async def replace(self, path: ObjectPath, data: bytes, *, content_type: str) -> None:
        self.put(path, data)

    async def delete(self, path: ObjectPath, generation: int) -> bool:
        self.remove(path)
        return True


def raw_vectors(rows: int, seed: int = 0) -> Vectors:
    """As granite-r2-v1 stored them: the model's output, about 30 long."""
    drawn = np.random.default_rng(seed).standard_normal((rows, CONFIG.dim)).astype(np.float32)
    return l2_normalize(drawn) * np.float32(30.3)


def write_shard(file: Path, corpusids: Sequence[int], vectors: Vectors) -> None:
    rows = len(corpusids)
    text = ShardText(tuple(corpusids), ("s2_abstract",) * rows, ("text",) * rows, 0)
    write_vectors(vector_table(CONFIG, text, [2] * rows, vectors, input_sha="AAAAAA=="), file)


def binding(stored: StoredObject | None) -> ObjectBinding:
    assert stored is not None
    return ObjectBinding(generation=stored.ref.generation, size=stored.size, crc32c=stored.crc32c)


async def put_plan(store: RunStore, paths: RunPaths, shards: int) -> None:
    plan = ShardPlan(
        run=CONFIG.run,
        config_sha256=CONFIG.sha256,
        config=CONFIG,
        max_corpusid=shards * WIDTH - 1,
        shards=shards,
        papers=dict.fromkeys(range(shards), 1),
        pilot=(0,),
        planned_at=clock(),
        producer=PRODUCER,
    )
    await _write(store, paths.plan, plan.model_dump_json())


async def put_shard(
    store: RunStore, paths: RunPaths, shard: int, papers: Mapping[int, npt.NDArray[np.float32]]
) -> None:
    """A finished shard, or without ``papers`` one whose input has no text to embed."""
    counts: dict[TextSource, int] = dict.fromkeys(TEXT_SOURCES, 0)
    counts["s2_abstract"] = len(papers)
    await store.replace(paths.input(shard), b"text", content_type="text/plain")
    source = InputReceipt(
        run=CONFIG.run,
        config_sha256=CONFIG.sha256,
        shard=shard,
        id_start=shard * WIDTH,
        id_stop=(shard + 1) * WIDTH,
        input=binding(await store.stat(paths.input(shard))),
        rows=len(papers),
        rows_by_text_source=counts,
        empty_titles=0,
        releases={},
        query_sha256=SHA,
        producer=PRODUCER,
        completed_at=clock(),
    )
    await _write(store, paths.input_receipt(shard), source.model_dump_json())
    if papers:
        await put_vectors(store, paths, source, papers)


async def put_vectors(
    store: RunStore,
    paths: RunPaths,
    source: InputReceipt,
    papers: Mapping[int, npt.NDArray[np.float32]],
) -> None:
    """The vectors of ``source``'s shard and their receipt."""
    shard = source.shard
    with TemporaryDirectory() as scratch:
        file = Path(scratch) / "shard.parquet"
        write_shard(file, list(papers), np.stack(list(papers.values())))
        await store.replace_file(paths.vectors(shard), file, content_type="application/parquet")
    metrics = ShardMetrics(
        attempt=0,
        device="cpu",
        versions={},
        read_seconds=0,
        load_seconds=0,
        encode_seconds=0,
        write_seconds=0,
        wall_seconds=0,
        batches=1,
        by_text_source={},
        gpu=None,
    )
    receipt = VectorReceipt(
        run=CONFIG.run,
        config_sha256=CONFIG.sha256,
        shard=shard,
        input=source.input,
        vectors=binding(await store.stat(paths.vectors(shard))),
        image_digest=IMAGE,
        rows=len(papers),
        rows_by_text_source=source.rows_by_text_source,
        check=VectorCheck(int8_cosine_min=1.0, norms={}),
        metrics=metrics,
        producer=PRODUCER,
        completed_at=clock(),
    )
    await _write(store, paths.vector_receipt(shard), receipt.model_dump_json())


async def _write(store: RunStore, path: ObjectPath, document: str) -> None:
    await store.replace(path, document.encode(), content_type="application/json")
