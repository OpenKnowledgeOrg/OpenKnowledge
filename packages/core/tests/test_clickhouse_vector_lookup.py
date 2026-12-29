from collections.abc import Sequence

import numpy as np
import pytest

from openknowledge_core.embedding_runs import (
    ClickHouseVectorLookup,
    CompositeVectorStore,
    InMemoryVectorStore,
    VectorLookup,
    VectorStore,
    VectorStoreInvalid,
)
from openknowledge_core.embedding_runs.shards import l2_normalize, quantize_int8
from tests.fakes.embedding_run import CONFIG, Vectors, raw_vectors


class Rows:
    def __init__(self, rows: Sequence[tuple[int, bytes, float]]) -> None:
        self.rows = rows
        self.asked: list[list[int]] = []

    async def fetch_int8_rows(self, corpusids: Sequence[int]) -> Sequence[tuple[int, bytes, float]]:
        self.asked.append(list(corpusids))
        return self.rows


def stored_rows(corpusids: Sequence[int], vectors: Vectors) -> list[tuple[int, bytes, float]]:
    quantized, scale = quantize_int8(vectors)
    return [
        (corpusid, row.tobytes(), float(step))
        for corpusid, row, step in zip(corpusids, quantized, scale, strict=True)
    ]


async def test_raw_int8_rows_become_unit_vectors() -> None:
    raw = raw_vectors(3)
    raw[2] = 0
    rows = Rows(stored_rows([30, 10, 20], raw))
    lookup: VectorLookup = ClickHouseVectorLookup(rows, CONFIG.dim, "granite", run=CONFIG.run)
    batch = await lookup.get_vectors([10, 40, 30, 20, 10, -1])
    assert rows.asked == [[10, 40, 30, 20]]
    assert (list(batch.vectors), batch.missing, batch.run) == ([10, 30, 20], (40, -1), CONFIG.run)
    for corpusid, wanted in ((30, raw[0]), (10, raw[1])):
        vector = batch.vectors[corpusid]
        assert vector.dtype == np.float32
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(vector, l2_normalize(wanted[None])[0], atol=2e-3)
    assert not batch.vectors[20].any()


async def test_unusable_rows_are_an_error() -> None:
    with pytest.raises(VectorStoreInvalid, match="3 bytes for corpus ID 1, not 2"):
        await ClickHouseVectorLookup(Rows([(1, b"abc", 1.0)]), 2, "m").get_vectors([1])
    with pytest.raises(VectorStoreInvalid, match="NaN or infinite"):
        await ClickHouseVectorLookup(Rows([(1, b"ab", np.inf)]), 2, "m").get_vectors([1])


@pytest.mark.parametrize("scale", [0.0, -0.5])
async def test_a_scale_that_would_erase_or_flip_a_vector_is_an_error(scale: float) -> None:
    with pytest.raises(VectorStoreInvalid, match=f"the scale {scale} for corpus ID 1"):
        await ClickHouseVectorLookup(Rows([(1, b"ab", scale)]), 2, "m").get_vectors([1])


async def test_no_ids_ask_no_backend() -> None:
    rows = Rows([])
    batch = await ClickHouseVectorLookup(rows, 2, "m").get_vectors([])
    assert (batch.vectors, batch.missing, rows.asked) == ({}, (), [])


async def test_it_joins_a_search_backend_as_one_store() -> None:
    raw = raw_vectors(2)
    store: VectorStore = CompositeVectorStore(
        ClickHouseVectorLookup(Rows(stored_rows([1, 2], raw)), CONFIG.dim, "granite"),
        InMemoryVectorStore({8: raw[0], 9: raw[1]}, model_id="granite", dim=CONFIG.dim),
    )
    batch = await store.get_vectors([1, 2])
    (hit,) = await store.search_similar(batch.vectors[2], limit=1)
    assert hit.corpusid == 9
