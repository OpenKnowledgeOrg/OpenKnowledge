import asyncio
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.embedding_runs import (
    GRANITE_R2_V1,
    EmbeddingBatch,
    GraniteParquetProvider,
    InMemoryEmbeddingProvider,
    LocalDirShardCache,
    LocalFileShardByteSource,
    NullEmbeddingProvider,
    RunConfig,
    RunPaths,
    ShardInvalid,
)
from openknowledge_core.embedding_runs.models import TEXT_SOURCES
from openknowledge_core.embedding_runs.shards import (
    ShardText,
    dequantize_int8,
    l2_normalize,
    quantize_int8,
    read_shard_vectors,
    vector_table,
    write_vectors,
)
from openknowledge_core.ingestion.errors import StoreUnavailable

WIDTH = GRANITE_R2_V1.shard_width
DIM = GRANITE_R2_V1.dim
RAW_NORM = 30.3  # what granite-r2-v1 stored, as its config does not normalize
PATHS = RunPaths(bucket="curated", run=GRANITE_R2_V1.run)

type Vectors = npt.NDArray[np.float32]


def raw_vectors(rows: int, seed: int) -> Vectors:
    drawn = np.random.default_rng(seed).standard_normal((rows, DIM)).astype(np.float32)
    return l2_normalize(drawn) * np.float32(RAW_NORM)


def shard_table(
    corpusids: Sequence[int], vectors: Vectors, config: RunConfig = GRANITE_R2_V1
) -> pa.Table:
    text = ShardText(
        corpusids=tuple(corpusids),
        sources=tuple(TEXT_SOURCES[row % 3] for row in range(len(corpusids))),
        texts=("text",) * len(corpusids),
        empty_titles=0,
    )
    return vector_table(config, text, [2] * len(corpusids), vectors, input_sha="AAAAAA==")


def write_shard(root: Path, shard: int, rows: int = 50) -> tuple[list[int], Vectors]:
    """A shard of every third ID at its place under ``root``, as a run writes it."""
    corpusids = [shard * WIDTH + 3 * row for row in range(rows)]
    vectors = raw_vectors(rows, seed=shard)
    file = root / PATHS.vectors(shard).name
    file.parent.mkdir(parents=True, exist_ok=True)
    write_vectors(shard_table(corpusids, vectors), file)
    return corpusids, vectors


class Source(LocalFileShardByteSource):
    """Records the shards read, and how many at once."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.reads: list[ObjectPath] = []
        self.active = self.peak = 0

    async def read_shard(self, path: ObjectPath, generation: int) -> bytes:
        self.reads.append(path)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.001)
            return await super().read_shard(path, generation)
        finally:
            self.active -= 1


def assert_unit(vector: Vectors) -> None:
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_int8_dequantizes_within_half_a_step() -> None:
    vectors = raw_vectors(4, seed=1)
    vectors[3] = 0
    quantized, scale = quantize_int8(vectors)
    restored = dequantize_int8(quantized, scale)
    assert restored.dtype == np.float32
    assert (np.abs(restored - vectors) <= scale[:, None] / 2 + 1e-6).all()


def test_normalizing_is_safe_for_zero_tiny_and_huge_rows() -> None:
    rows = raw_vectors(4, seed=1)
    rows[1] = 0
    rows[2] *= 1e-30  # their squares underflow and overflow float32
    rows[3] *= 1e30
    unit = l2_normalize(rows)
    assert not unit[1].any()
    for row in (0, 2, 3):
        assert_unit(unit[row])
    assert l2_normalize(np.zeros((0, DIM), dtype=np.float32)).shape == (0, DIM)


def test_a_shard_stores_raw_vectors_which_are_normalized_on_read(tmp_path: Path) -> None:
    corpusids, vectors = write_shard(tmp_path, 7)
    file = tmp_path / PATHS.vectors(7).name
    raw, _ = read_shard_vectors(file, corpusids, GRANITE_R2_V1, normalize=False)
    unit, sources = read_shard_vectors(file.read_bytes(), corpusids, GRANITE_R2_V1)
    assert list(unit) == list(raw) == corpusids
    for row, corpusid in enumerate(corpusids):
        assert np.linalg.norm(raw[corpusid]) == pytest.approx(RAW_NORM, abs=0.1)
        assert_unit(unit[corpusid])
        assert unit[corpusid] @ vectors[row] / RAW_NORM > 0.999
        assert sources[corpusid] == TEXT_SOURCES[row % 3]


def test_int8_and_fp16_agree(tmp_path: Path) -> None:
    corpusids, _ = write_shard(tmp_path, 7)
    file = tmp_path / PATHS.vectors(7).name
    coarse, _ = read_shard_vectors(file, corpusids, GRANITE_R2_V1, precision="int8")
    fine, _ = read_shard_vectors(file, corpusids, GRANITE_R2_V1, precision="fp16")
    assert all(coarse[corpusid] @ fine[corpusid] > 0.999 for corpusid in corpusids)
    assert any((coarse[corpusid] != fine[corpusid]).any() for corpusid in corpusids)


def test_papers_are_found_across_row_groups_and_decoded_pieces(tmp_path: Path) -> None:
    vectors = raw_vectors(2_500, seed=1)
    file = tmp_path / "shard.parquet"
    pq.write_table(shard_table(range(2_500), vectors), file, row_group_size=1_200)  # pyright: ignore[reportUnknownMemberType]
    asked = [0, 999, 1_000, 1_199, 1_200, 2_200, 2_399, 2_400, 2_499]
    found, sources = read_shard_vectors(file, [*reversed(asked), 5_000, -1, 2**64], GRANITE_R2_V1)
    assert list(found) == asked
    for corpusid, vector in found.items():
        assert vector @ vectors[corpusid] / RAW_NORM > 0.999
        assert sources[corpusid] == TEXT_SOURCES[corpusid % 3]


def test_each_precision_needs_only_its_own_columns(tmp_path: Path) -> None:
    table = shard_table([1, 2], raw_vectors(2, seed=1))
    file = tmp_path / "shard.parquet"
    write_vectors(table.drop_columns(["vector_fp16", "n_tokens"]), file)
    assert len(read_shard_vectors(file, [1, 2], GRANITE_R2_V1, precision="int8")[0]) == 2
    with pytest.raises(ShardInvalid, match="not a readable"):
        read_shard_vectors(file, [1, 2], GRANITE_R2_V1, precision="fp16")


def test_a_shard_of_another_run_or_of_garbage_is_refused(tmp_path: Path) -> None:
    write_shard(tmp_path, 7)
    file = tmp_path / PATHS.vectors(7).name
    asked = [7 * WIDTH]
    assert list(read_shard_vectors(file, asked, GRANITE_R2_V1)[0]) == asked
    other_run = GRANITE_R2_V1.model_copy(update={"run": "other"})
    with pytest.raises(ShardInvalid, match="run tag is granite-r2-v1, not other"):
        read_shard_vectors(file, asked, other_run)
    other_model = GRANITE_R2_V1.model_copy(update={"model_revision": "0" * 40})
    with pytest.raises(ShardInvalid, match="config_sha256 tag is"):
        read_shard_vectors(file, asked, other_model)
    with pytest.raises(ShardInvalid, match="not a readable"):
        read_shard_vectors(file.read_bytes()[:-100], asked, GRANITE_R2_V1)
    bare = tmp_path / "bare.parquet"
    write_vectors(shard_table([1], raw_vectors(1, 1)).replace_schema_metadata(None), bare)  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(ShardInvalid, match="run tag is missing"):
        read_shard_vectors(bare, [1], GRANITE_R2_V1)


def test_a_shard_that_would_shift_or_flip_vectors_is_refused(tmp_path: Path) -> None:
    table = shard_table([1, 2], raw_vectors(2, seed=1))
    row = [1] * DIM
    vectors = pa.list_(pa.int8(), DIM)
    columns: list[tuple[str, pa.Array[Any], str]] = [
        ("vector_int8", pa.array([None, row], vectors), "vector_int8 holds null"),
        ("vector_int8", pa.array([[None, *row[1:]], row], vectors), "vector_int8 holds null"),
        ("vector_int8", pa.array([1, 2], pa.int64()), "vector_int8 is int64"),
        ("vector_int8", pa.array([row, row], pa.list_(pa.int8())), "vector_int8 is list"),
        ("corpusid", pa.array([None, 2], pa.uint64()), "corpusid holds null"),
        ("scale", pa.array([None, 1.0], pa.float32()), "scale holds null"),
        ("scale", pa.array([0.0, 1.0], pa.float32()), "not a positive number"),
        ("scale", pa.array([1.0, -1.0], pa.float32()), "not a positive number"),
        ("text_source", pa.array([None, "title_only"]), "unknown text source None"),
    ]
    for name, column, message in columns:
        file = tmp_path / "shard.parquet"
        changed = table.set_column(table.schema.get_field_index(name), name, column)
        pq.write_table(changed, file)  # pyright: ignore[reportUnknownMemberType]
        with pytest.raises(ShardInvalid, match=message):
            read_shard_vectors(file, [1, 2], GRANITE_R2_V1)


@pytest.mark.parametrize("precision", ["int8", "fp16"])
async def test_only_touched_shards_are_read_and_the_rest_is_missing(
    tmp_path: Path, precision: str
) -> None:
    for shard in (0, 1, 2, 5):
        write_shard(tmp_path, shard)
    source = Source(tmp_path)
    provider = GraniteParquetProvider(
        PATHS, source, precision="fp16" if precision == "fp16" else "int8"
    )
    absent_shard, absent_paper = 2771 * WIDTH + 5, 2 * WIDTH + 1
    asked = [5 * WIDTH, absent_shard, 3, 2 * WIDTH + 3, absent_paper, 3, 0, -4, absent_shard]
    batch = await provider.fetch(asked)

    assert sorted(source.reads, key=str) == [PATHS.vectors(shard) for shard in (0, 2, 5)]
    assert list(batch.vectors) == [5 * WIDTH, 3, 2 * WIDTH + 3, 0]
    assert list(batch.text_sources) == list(batch.vectors)
    assert batch.missing == (absent_shard, absent_paper, -4)
    for vector in batch.vectors.values():
        assert_unit(vector)
    assert (batch.model_id, batch.run) == (GRANITE_R2_V1.model_id, "granite-r2-v1")
    assert (batch.dim, batch.normalized) == (DIM, True)
    assert (batch.shards_touched, batch.cache_hits) == (4, 0)


async def test_the_last_id_of_a_shard_and_the_first_of_the_next_are_apart(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    write_shard(tmp_path, 1)
    source = Source(tmp_path)
    await GraniteParquetProvider(PATHS, source).fetch([WIDTH - 1, WIDTH])
    assert sorted(source.reads, key=str) == [PATHS.vectors(0), PATHS.vectors(1)]


async def test_ids_that_no_shard_can_hold_read_nothing(tmp_path: Path) -> None:
    source = Source(tmp_path)
    for asked in ((), (-1, 2**64, 10**500)):
        batch = await GraniteParquetProvider(PATHS, source).fetch(asked)
        assert (batch.vectors, batch.missing, source.reads) == ({}, asked, [])


async def test_an_all_zero_vector_stays_zero(tmp_path: Path) -> None:
    vectors = raw_vectors(2, seed=1)
    vectors[1] = 0
    write_vectors(shard_table([1, 2], vectors), tmp_path / "shard-000000.parquet")  # a flat copy
    batch = await GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path)).fetch([1, 2])
    assert_unit(batch.vectors[1])
    assert not batch.vectors[2].any()
    assert batch.missing == ()


async def test_a_wrong_local_directory_is_an_error_not_a_run_without_vectors(
    tmp_path: Path,
) -> None:
    source = LocalFileShardByteSource(tmp_path / "typo")
    with pytest.raises(NotADirectoryError, match="typo"):
        await GraniteParquetProvider(PATHS, source).fetch([1])


async def test_shard_reads_are_bounded(tmp_path: Path) -> None:
    for shard in range(12):
        write_shard(tmp_path, shard, rows=1)
    default, lower = Source(tmp_path), Source(tmp_path)
    for provider in (
        GraniteParquetProvider(PATHS, default),
        GraniteParquetProvider(PATHS, lower, max_concurrency=3),
    ):
        await provider.fetch([shard * WIDTH for shard in range(12)])
    assert (len(default.reads), default.peak) == (12, 4)
    assert (len(lower.reads), lower.peak) == (12, 3)


async def test_fetches_at_the_same_time_share_the_bound(tmp_path: Path) -> None:
    for shard in range(12):
        write_shard(tmp_path, shard, rows=1)
    source = Source(tmp_path)
    provider = GraniteParquetProvider(PATHS, source)
    fetches = (provider.fetch([shard * WIDTH for shard in range(12)]) for _ in range(4))
    await asyncio.gather(*fetches)
    assert (len(source.reads), source.peak) == (48, 4)


async def test_a_cancelled_fetch_keeps_its_slot_until_its_shard_is_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_shard(tmp_path, 0)
    decoding, release = threading.Event(), threading.Event()
    active = peak = 0

    def decode(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        decoding.set()
        assert release.wait(5)
        try:
            return read_shard_vectors(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr("openknowledge_core.embedding_runs.provider.read_shard_vectors", decode)
    provider = GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path), max_concurrency=1)
    first = asyncio.create_task(provider.fetch([0]))
    assert await asyncio.to_thread(decoding.wait, 5)
    first.cancel()
    await asyncio.sleep(0)
    first.cancel()
    second = asyncio.create_task(provider.fetch([0]))
    await asyncio.sleep(0.05)  # long enough for the second to start decoding if it could
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert list((await second).vectors) == [0]
    assert peak == 1


async def test_a_store_failure_is_raised_as_itself() -> None:
    class Down:
        async def generation(self, path: ObjectPath) -> int | None:
            return 1

        async def read_shard(self, path: ObjectPath, generation: int) -> bytes:
            raise StoreUnavailable("GCS answered HTTP 503")

    with pytest.raises(StoreUnavailable, match="503"):
        await GraniteParquetProvider(PATHS, Down()).fetch([1, WIDTH, 2 * WIDTH])


async def test_vectors_of_another_dimension_are_refused(tmp_path: Path) -> None:
    config = GRANITE_R2_V1.model_copy(update={"dim": 384})
    tags = {"run": config.run, "config_sha256": config.sha256}
    table = shard_table([0], raw_vectors(1, seed=0)).replace_schema_metadata(tags)  # pyright: ignore[reportUnknownMemberType]
    write_vectors(table, tmp_path / "shard-000000.parquet")
    provider = GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path), config)
    with pytest.raises(ShardInvalid, match="vectors of 768, not 384"):
        await provider.fetch([0])


def test_a_provider_refuses_settings_its_run_does_not_have(tmp_path: Path) -> None:
    source = LocalFileShardByteSource(tmp_path)
    with pytest.raises(ValueError, match="paths are of run 'other'"):
        GraniteParquetProvider(RunPaths(bucket="curated", run="other"), source)
    only_int8 = GRANITE_R2_V1.model_copy(update={"precisions": ("int8",)})
    with pytest.raises(ValueError, match="no fp16"):
        GraniteParquetProvider(PATHS, source, only_int8, precision="fp16")
    with pytest.raises(ValueError, match="at least 1"):
        GraniteParquetProvider(PATHS, source, max_concurrency=0)


async def test_a_cached_shard_is_not_read_again(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    write_shard(tmp_path, 1)
    source = Source(tmp_path)
    cache = LocalDirShardCache(tmp_path / "cache")
    provider = GraniteParquetProvider(PATHS, source, cache=cache)
    first = await provider.fetch([0])
    second = await provider.fetch([0, 3, WIDTH])
    assert (first.cache_hits, second.cache_hits, second.shards_touched) == (0, 1, 2)
    assert source.reads == [PATHS.vectors(0), PATHS.vectors(1)]
    np.testing.assert_array_equal(first.vectors[0], second.vectors[0])


async def test_a_damaged_cached_shard_is_read_again_and_replaced(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    source = Source(tmp_path)
    cache = LocalDirShardCache(tmp_path / "cache")
    provider = GraniteParquetProvider(PATHS, source, cache=cache)
    await provider.fetch([0])
    (cached,) = (tmp_path / "cache").iterdir()
    cached.write_bytes(b"PAR1 cut short")
    counts = [(await provider.fetch([0])).cache_hits for _ in range(2)]
    assert (counts, len(source.reads)) == ([0, 1], 2)


async def test_a_shard_embedded_again_is_not_served_from_the_cache(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    cache = LocalDirShardCache(tmp_path / "cache")
    provider = GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path), cache=cache)
    await provider.fetch([0])
    again = raw_vectors(1, seed=99)
    file = tmp_path / PATHS.vectors(0).name
    written = file.stat().st_mtime_ns
    write_vectors(shard_table([0], again), file)
    os.utime(file, ns=(written, written))  # as a copy that keeps the original's times
    batch = await provider.fetch([0])
    assert batch.cache_hits == 0
    assert batch.vectors[0] @ again[0] / RAW_NORM > 0.999


async def test_a_batch_is_a_frozen_model_of_the_arrays_it_was_given(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    batch = await GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path)).fetch([0, 3])
    copy = EmbeddingBatch.model_validate(dict(batch))
    assert copy.vectors[0] is batch.vectors[0]
    assert copy != batch  # and no error from comparing arrays
    with pytest.raises(ValidationError, match="instance of ndarray"):
        EmbeddingBatch.model_validate({**dict(batch), "vectors": {0: [1.0]}})


async def test_an_unwritable_cache_does_not_fail_the_fetch(tmp_path: Path) -> None:
    write_shard(tmp_path, 0)
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    provider = GraniteParquetProvider(
        PATHS, LocalFileShardByteSource(tmp_path), cache=LocalDirShardCache(blocked)
    )
    assert list((await provider.fetch([0])).vectors) == [0]


async def test_the_cache_evicts_the_least_recently_used(tmp_path: Path) -> None:
    cache = LocalDirShardCache(tmp_path, max_bytes=250)
    for age, key in ((300, "a"), (200, "b")):
        before = set(os.listdir(tmp_path))
        await cache.put(key, key.encode() * 100)
        (name,) = set(os.listdir(tmp_path)) - before
        used = time.time() - age
        os.utime(tmp_path / name, (used, used))
    assert await cache.get("a") == b"a" * 100  # now newer than b
    await cache.put("c", b"c" * 100)
    assert [await cache.get(key) for key in "abc"] == [b"a" * 100, None, b"c" * 100]
    await cache.put("huge", b"h" * 251)
    assert await cache.get("huge") is None
    assert await cache.get("a") == b"a" * 100


async def test_cache_keys_stay_apart_and_inside_the_directory(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    cache = LocalDirShardCache(root)
    keys = ["../../up", "..-..-up", "gs://b/x/y", "gs://b/x-y", "k" * 1_000]
    for key in keys:
        await cache.put(key, key.encode())
    assert [await cache.get(key) for key in keys] == [key.encode() for key in keys]
    assert len(os.listdir(root)) == len(keys)
    assert os.listdir(tmp_path) == ["cache"]


async def test_the_null_provider_has_no_vectors() -> None:
    provider = NullEmbeddingProvider()
    batch = await provider.fetch([3, 1, 3])
    assert (provider.model_id, provider.dim) == (batch.model_id, batch.dim) == ("none", 0)
    assert (batch.vectors, batch.missing, batch.normalized) == ({}, (3, 1), True)


async def test_the_in_memory_provider_normalizes_what_it_is_given() -> None:
    provider = InMemoryEmbeddingProvider(
        {1: np.array([3.0, 4.0]), 2: np.zeros(2)},
        model_id="qwen3",
        dim=2,
        text_sources={1: "s2_abstract"},
    )
    batch = await provider.fetch([2, 9, 1, 2])
    assert (batch.model_id, batch.dim, batch.missing) == ("qwen3", 2, (9,))
    assert list(batch.vectors) == [2, 1]
    np.testing.assert_allclose(batch.vectors[1], [0.6, 0.8], rtol=1e-6)
    assert not batch.vectors[2].any()
    assert batch.text_sources == {1: "s2_abstract"}


def test_the_in_memory_provider_refuses_unusable_vectors() -> None:
    with pytest.raises(ValueError, match="corpus ID 1 has shape"):
        InMemoryEmbeddingProvider({1: np.ones(3)}, model_id="m", dim=2)
    with pytest.raises(ValueError, match="NaN or infinite"):
        InMemoryEmbeddingProvider({1: np.array([1.0, np.nan])}, model_id="m", dim=2)


async def test_2000_papers_of_20_shards_take_under_a_second(tmp_path: Path) -> None:
    asked: list[int] = []
    for shard in range(20):
        corpusids, _ = write_shard(tmp_path, shard, rows=1_000)
        asked += corpusids[::10]
    provider = GraniteParquetProvider(PATHS, LocalFileShardByteSource(tmp_path))
    started = time.perf_counter()
    batch = await provider.fetch(asked)
    elapsed = time.perf_counter() - started
    assert (len(batch.vectors), batch.shards_touched, batch.missing) == (2_000, 20, ())
    norms = np.linalg.norm(np.stack(list(batch.vectors.values())), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert elapsed < 1.0
