import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from openknowledge_core.embedding_runs import (
    GRANITE_R2_V1,
    CompositeVectorStore,
    GraniteParquetProvider,
    InMemoryEmbeddingProvider,
    InMemoryVectorStore,
    LocalFileShardByteSource,
    NullEmbeddingProvider,
    PaperMetadataPayload,
    RunPaths,
    ScoredHit,
    VectorFilter,
    VectorLookup,
    VectorStore,
    mmr_select,
    pairwise_cosine_matrix,
)
from openknowledge_core.embedding_runs.shards import (
    ShardText,
    l2_normalize,
    vector_table,
    write_vectors,
)

DIM = 768
RAW_NORM = 30.3  # what granite-r2-v1 stored, as its config does not normalize

type Vectors = npt.NDArray[np.float32]


def raw_vectors(rows: int, seed: int = 0) -> Vectors:
    drawn = np.random.default_rng(seed).standard_normal((rows, DIM)).astype(np.float32)
    return l2_normalize(drawn) * np.float32(RAW_NORM)


def flat(*values: float) -> Vectors:
    return np.array(values, dtype=np.float32)


def ids_of(hits: Sequence[ScoredHit]) -> list[int]:
    return [hit.corpusid for hit in hits]


def assert_unit(vector: Vectors) -> None:
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def plane(**options: Any) -> InMemoryVectorStore:  # noqa: ANN401
    """Papers around a circle, at raw length: 1 at 0 degrees, 2 at 45, 3 at 90, 4 at 180."""
    vectors = {1: flat(30, 0), 2: flat(20, 20), 3: flat(0, 30), 4: flat(-30, 0)}
    return InMemoryVectorStore(vectors, model_id="m", dim=2, **options)


async def test_the_memory_store_normalizes_what_it_is_given() -> None:
    raw = raw_vectors(3)
    raw[2] = 0
    store: VectorStore = InMemoryVectorStore(
        dict(zip((5, 6, 7), raw, strict=True)), model_id="granite", dim=DIM
    )
    batch = await store.get_vectors([7, 9, 5, 7])
    assert (list(batch.vectors), batch.missing, batch.normalized) == ([7, 5], (9,), True)
    assert_unit(batch.vectors[5])
    assert not batch.vectors[7].any()
    hits = await store.search_similar(raw[0], limit=3)
    assert hits[0].corpusid == 5
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert all(np.isfinite(hit.score) for hit in hits)


async def test_search_ranks_by_cosine_whatever_the_query_length() -> None:
    for length in (0.01, 1, 1_000):
        hits = await plane().search_similar(flat(length, 0), limit=3)
        assert ids_of(hits) == [1, 2, 3]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 2**-0.5, 0.0], abs=1e-6)


async def test_equal_scores_are_ordered_by_id() -> None:
    store = InMemoryVectorStore({key: flat(1, 0) for key in (9, 2, 5)}, model_id="m", dim=2)
    assert ids_of(await store.search_similar(flat(1, 0), limit=2)) == [2, 5]


async def test_the_memory_store_takes_every_uint64_id() -> None:
    top = 2**64 - 1
    store = InMemoryVectorStore({top: flat(1, 0), 2**63: flat(1, 0)}, model_id="m", dim=2)
    assert ids_of(await store.search_similar(flat(1, 0), limit=2)) == [2**63, top]
    assert ids_of(await store.recommend([2**63], [2**64], limit=2)) == [top]


async def test_an_all_zero_query_is_similar_to_nothing() -> None:
    assert await plane().search_similar(flat(0, 0), limit=3) == ()
    # Papers 1 and 4 are opposite, so their mean is no direction to search in.
    assert await plane().recommend([1, 4], limit=3) == ()


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (VectorFilter(), [1, 2, 3, 4]),
        (VectorFilter(year_min=2020), [2, 3]),
        (VectorFilter(year_max=2020), [1, 2]),
        (VectorFilter(year_min=2020, year_max=2020), [2]),
        (VectorFilter(fields=("Biology", "Physics")), [1, 3]),
        (VectorFilter(archetypes=("survey",)), [2]),
        (VectorFilter(is_open_access=False), [2]),
        (VectorFilter(has_abstract=True), [3]),
        (VectorFilter(year_min=2000, fields=("Physics",)), [3]),
    ],
)
async def test_filters_need_every_condition_and_a_known_value(
    filters: VectorFilter, expected: list[int]
) -> None:
    store = plane(
        metadata={
            1: PaperMetadataPayload(year=1999, fields=("Biology", "Medicine"), is_open_access=True),
            2: PaperMetadataPayload(year=2020, archetypes=("survey",), is_open_access=False),
            3: PaperMetadataPayload(year=2024, fields=("Physics",), has_abstract=True),
        }
    )
    assert ids_of(await store.search_similar(flat(1, 0), limit=9, filters=filters)) == expected


def test_filters_that_cannot_match_are_refused() -> None:
    with pytest.raises(ValidationError, match="year_min 2021 is after year_max 2020"):
        VectorFilter(year_min=2021, year_max=2020)
    with pytest.raises(ValidationError):
        VectorFilter(fields=())


async def test_recommend_leaves_out_the_examples_and_moves_away_from_negatives() -> None:
    store = plane()
    assert ids_of(await store.recommend([2], limit=9)) == [1, 3, 4]  # 1 and 3 are equally near
    assert ids_of(await store.recommend([2], [1], limit=9)) == [3, 4]
    assert ids_of(await store.recommend([2], [3], limit=1)) == [1]
    recent = VectorFilter(year_min=2020)
    dated = plane(metadata={4: PaperMetadataPayload(year=2024)})
    assert ids_of(await dated.recommend([2], limit=9, filters=recent)) == [4]


async def test_recommend_counts_a_positive_twice_as_much_as_a_negative() -> None:
    raw = raw_vectors(40)
    store = InMemoryVectorStore(dict(enumerate(raw)), model_id="m", dim=DIM)
    unit = l2_normalize(raw)
    query = 2 * unit[[0, 1]].mean(axis=0) - unit[[2, 3]].mean(axis=0)
    expected = [hit for hit in await store.search_similar(query, limit=40) if hit.corpusid > 3]
    hits = await store.recommend([0, 1], [2, 3], limit=40)
    assert ids_of(hits) == ids_of(expected)
    assert [hit.score for hit in hits] == pytest.approx([hit.score for hit in expected], abs=1e-5)


async def test_recommend_ignores_examples_without_a_vector() -> None:
    assert ids_of(await plane().recommend([99, 1], [98], limit=1)) == [2]
    assert await plane().recommend([99], [1], limit=1) == ()


async def test_unusable_requests_are_refused() -> None:
    store = plane()
    with pytest.raises(ValueError, match="limit"):
        await store.search_similar(flat(1, 0), limit=0)
    with pytest.raises(ValueError, match="limit"):
        await store.recommend([1], limit=0)
    with pytest.raises(ValueError, match="positive ID"):
        await store.recommend([], [1], limit=1)
    with pytest.raises(ValueError, match=r"shape \(3,\), not \(2,\)"):
        await store.search_similar(flat(1, 0, 0), limit=1)
    with pytest.raises(ValueError, match="NaN"):
        await store.search_similar(flat(np.nan, 0), limit=1)


async def test_every_provider_is_a_vector_lookup(tmp_path: Path) -> None:
    paths = RunPaths(bucket="curated", run=GRANITE_R2_V1.run)
    lookups: list[VectorLookup] = [
        GraniteParquetProvider(paths, LocalFileShardByteSource(tmp_path)),
        InMemoryEmbeddingProvider({}, model_id="m", dim=2),
        NullEmbeddingProvider(),
    ]
    for lookup in lookups:
        assert (await lookup.get_vectors([3, 1, 3])).missing == (3, 1)


async def test_lookup_and_search_can_come_from_two_backends(tmp_path: Path) -> None:
    raw = raw_vectors(2)
    text = ShardText((1, 2), ("title_only",) * 2, ("t",) * 2, 0)
    table = vector_table(GRANITE_R2_V1, text, [1, 1], raw, input_sha="AAAAAA==")
    write_vectors(table, tmp_path / "shard-000000.parquet")
    paths = RunPaths(bucket="curated", run=GRANITE_R2_V1.run)
    searched = InMemoryVectorStore(
        {8: raw[0], 9: raw[1]},
        model_id="granite",
        dim=DIM,
        metadata={8: PaperMetadataPayload(has_abstract=True)},
    )
    store: VectorStore = CompositeVectorStore(
        GraniteParquetProvider(paths, LocalFileShardByteSource(tmp_path)), searched
    )
    batch = await store.get_vectors([1, 8, 2])
    assert (list(batch.vectors), batch.missing) == ([1, 2], (8,))
    filters = VectorFilter(has_abstract=True)
    assert ids_of(await store.search_similar(batch.vectors[2], limit=4, filters=filters)) == [8]
    assert ids_of(await store.recommend([9], [], limit=1)) == [8]


def test_pairwise_cosines_of_raw_vectors() -> None:
    raw = raw_vectors(1_000)
    raw[5] = 0
    pairwise_cosine_matrix(raw)  # the first call starts the BLAS threads
    timings: list[float] = []
    similar = np.zeros(0, dtype=np.float32)
    for _ in range(3):
        started = time.perf_counter()
        similar = pairwise_cosine_matrix(raw)
        timings.append(time.perf_counter() - started)
    assert (similar.shape, similar.dtype) == ((1_000, 1_000), np.float32)
    assert np.abs(similar).max() <= 1.0
    np.testing.assert_allclose(np.delete(np.diag(similar), 5), 1.0, atol=1e-5)
    assert not similar[5].any()
    np.testing.assert_array_equal(similar, similar.T)
    assert similar[0, 1] == pytest.approx(raw[0] @ raw[1] / RAW_NORM**2, abs=1e-5)
    assert min(timings) < 0.05


def test_mmr_prefers_a_different_paper_to_a_near_copy() -> None:
    query = flat(1, 0)
    ids = [10, 11, 12]
    vectors = np.stack([flat(30, 3), flat(30, 3.1), flat(20, -20)])
    assert mmr_select(query, ids, vectors, limit=2, lambda_mult=1.0) == (10, 11)
    assert mmr_select(query, ids, vectors, limit=2) == (10, 12)
    assert mmr_select(query, ids, vectors, limit=9) == (10, 12, 11)
    assert mmr_select(query, [], np.zeros((0, 2), dtype=np.float32), limit=2) == ()


def test_mmr_weighs_the_same_when_every_vector_shares_a_direction() -> None:
    raw = raw_vectors(60)
    query, papers = l2_normalize(raw[:1])[0], l2_normalize(raw[1:])

    def shared(vectors: Vectors, cosine: float) -> Vectors:
        # Adds one axis that all vectors point along, so every cosine c becomes
        # cosine + (1 - cosine) * c, like Granite's, whose unrelated papers are at 0.69.
        axis = np.full((*vectors.shape[:-1], 1), cosine**0.5, dtype=np.float32)
        return np.concatenate([axis, vectors * np.float32((1 - cosine) ** 0.5)], axis=-1)

    assert pairwise_cosine_matrix(shared(papers, 0.69)).min() > 0.6
    ids = range(59)
    for lambda_mult in (0.0, 0.3, 0.5, 0.7, 1.0):
        plain = mmr_select(query, ids, papers, limit=20, lambda_mult=lambda_mult)
        like_granite = mmr_select(
            shared(query, 0.69), ids, shared(papers, 0.69), limit=20, lambda_mult=lambda_mult
        )
        assert like_granite == plain


def test_mmr_refuses_unusable_input() -> None:
    vectors = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="1 IDs for 2 vectors"):
        mmr_select(flat(1, 0), [1], vectors, limit=1)
    vectors[1, 0] = np.nan  # argmax would pick it first
    with pytest.raises(ValueError, match="candidate vector has NaN"):
        mmr_select(flat(1, 0), [1, 2], vectors, limit=1)
    with pytest.raises(ValueError, match="NaN or infinite"):
        pairwise_cosine_matrix(vectors)
    with pytest.raises(ValueError, match="lambda_mult"):
        mmr_select(flat(1, 0), [1, 2], vectors, limit=1, lambda_mult=1.5)
