"""Stage-2 semantic rescoring evaluation over BM25 top-K and citation neighbours.

Offline evaluation takes captured candidate pools (JSONL) or a synthetic corpus with Granite R2's
measured anisotropy (~0.69 median random cosine) and compares lexical BM25 against raw and
corpus-centered Granite R2 cosine and RRF variants. Live capture against OpenSearch and ClickHouse
is strictly read-only and never runs during tests or CI.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt

from openknowledge_core.embedding_runs.models import GRANITE_R2_V1
from openknowledge_core.embedding_runs.shards import (
    clean_text,
    dequantize_int8,
    l2_normalize,
    quantize_int8,
    render,
)
from openknowledge_core.vectors.models import (
    corpus_mean_digest,
    load_corpus_mean,
    transform_vector,
)
from services.graph.scoring.models import CosineReference

# Read-only ClickHouse SQL templates used only during explicit operator capture.
CITATION_NEIGHBORS_SQL = (
    "SELECT corpusid, title, year, citationcount FROM papers_slim "
    "WHERE corpusid IN ("
    "SELECT DISTINCT neighbor FROM ("
    "SELECT cited AS neighbor FROM citation_edges_out WHERE citing IN {seeds:Array(UInt64)} "
    "UNION ALL "
    "SELECT citing AS neighbor FROM citation_edges_in WHERE cited IN {seeds:Array(UInt64)}"
    ") WHERE neighbor NOT IN {excluded:Array(UInt64)}"
    ") ORDER BY citationcount DESC, corpusid ASC LIMIT {limit:UInt32}"
)
CORPUS_MEAN_SAMPLE_SQL = (
    "SELECT base64Encode(vector_int8) AS vector, scale FROM paper_vectors "
    "WHERE run = {run:String} "
    "ORDER BY cityHash64(corpusid) LIMIT {limit:UInt32}"
)

DEFAULT_BM25_K = 500
DEFAULT_SEED_K = 20
DEFAULT_MAX_CITATIONS = 200
DEFAULT_RRF_K = 60
DEFAULT_CIT_WEIGHT = 0.5
DIM = GRANITE_R2_V1.dim

type RescoreVariant = Literal[
    "bm25",
    "cosine_raw",
    "cosine_centered",
    "rrf_raw",
    "rrf_centered",
    "rrf_raw_cit",
    "rrf_centered_cit",
]

RESCORE_VARIANTS: tuple[RescoreVariant, ...] = (
    "bm25",
    "cosine_raw",
    "cosine_centered",
    "rrf_raw",
    "rrf_centered",
    "rrf_raw_cit",
    "rrf_centered_cit",
)


class QueryEncoder(Protocol):
    async def encode_query(self, text: str) -> tuple[npt.NDArray[np.float32], float]:
        """Return a unit-length float32 query vector and wall-clock encode time in ms."""
        ...


class Candidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    corpusid: int
    source: Literal["bm25", "citation"] = "bm25"
    bm25_rank: int | None = None
    bm25_score: float | None = None
    citation_rank: int | None = None
    title: str | None = None
    has_abstract: bool = True
    year: int | None = None
    citations: int | None = None
    # Optional quantized vector stored inline for reproducible offline replay.
    vector_int8_b64: str | None = None
    scale: float | None = None


class StageTimings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    encode_ms: NonNegativeFloat = 0.0
    bm25_ms: NonNegativeFloat = 0.0
    citation_ms: NonNegativeFloat = 0.0
    vector_fetch_ms: NonNegativeFloat = 0.0
    rescore_ms: NonNegativeFloat = 0.0

    @property
    def stage2_overhead_ms(self) -> float:
        return self.encode_ms + self.citation_ms + self.vector_fetch_ms + self.rescore_ms

    @property
    def total_ms(self) -> float:
        return self.bm25_ms + self.stage2_overhead_ms


class QueryPool(BaseModel):
    """One query with its captured lexical + citation candidates and encoded query vector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    q: str
    kind: str
    group: Literal["famous", "ordinary", "topic"] = "topic"
    language: Literal["en", "de", "other"] = "en"
    expect: list[int] = []
    query_vector: list[float]
    candidates: list[Candidate]
    timings: StageTimings = StageTimings()


class StopGateThresholds(BaseModel):
    """Shipping bar before any Stage-2 rescoring change is proposed for ok-search."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_topic_ndcg_gain: float = 0.03
    max_known_hit1_drop: float = 0.02
    max_non_english_ndcg_drop: float = 0.05
    max_stage2_p95_ms: float = 300.0
    max_total_p95_ms: float = 1200.0


DEFAULT_STOP_GATE = StopGateThresholds()


class StopGateDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: RescoreVariant
    passed: bool
    reasons: list[str]
    topic_ndcg_delta: float | None = None
    known_hit1_delta: float | None = None
    non_english_ndcg_delta: float | None = None
    stage2_p95_ms: float = 0.0
    total_p95_ms: float = 0.0


class RankedQueryResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    q: str
    kind: str
    group: Literal["famous", "ordinary", "topic"]
    language: Literal["en", "de", "other"]
    variant: RescoreVariant
    ranked_ids: tuple[int, ...]
    has_abstract_top10: tuple[bool, ...]
    candidate_ids: frozenset[int]
    expect: tuple[int, ...]
    timings: StageTimings


def prepare_query_text(query: str) -> str:
    """Clean and render a query identically to GRANITE_R2_V1 title-only indexing."""
    return render(GRANITE_R2_V1, clean_text(query), "")


def encode_int8_b64(vector: npt.NDArray[np.float32]) -> tuple[str, float]:
    """Quantize a single float32 vector to int8 + scale using the run's exact scheme."""
    quantized, scales = quantize_int8(vector.reshape(1, -1).astype(np.float32))
    return base64.b64encode(quantized[0].tobytes()).decode("ascii"), float(scales[0])


def decode_int8_b64(encoded: str, scale: float, dim: int = DIM) -> npt.NDArray[np.float32]:
    """Decode one base64 int8 vector and scale into a unit-length float32 row."""
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != dim:
        raise ValueError(f"expected {dim} int8 bytes, got {len(raw)}")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be positive and finite, got {scale}")
    values = np.frombuffer(raw, dtype=np.int8).reshape(1, dim)
    dequantized = dequantize_int8(values, np.array([scale], dtype=np.float32))
    return l2_normalize(dequantized)[0]


def estimate_corpus_mean(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Mean of unit-length non-zero corpus vectors, so zero rows never dilute the mean."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("corpus mean requires a non-empty 2D vector matrix")
    unit = l2_normalize(vectors.astype(np.float32))
    norms = np.linalg.norm(unit, axis=1)
    valid = norms > 0
    if not np.any(valid):
        raise ValueError("all vectors are zero; cannot estimate corpus mean")
    return np.mean(unit[valid], axis=0, dtype=np.float64).astype(np.float32)


def center_vectors(
    vectors: npt.NDArray[np.float32], corpus_mean: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Subtract the corpus mean from unit vectors and re-normalize via the shared core transform."""
    rows = np.asarray(vectors, dtype=np.float32)
    single = rows.ndim == 1
    matrix = rows.reshape(1, -1) if single else rows
    dim = int(corpus_mean.shape[0])
    if matrix.shape[1] != dim:
        raise ValueError(f"vector dim {matrix.shape[1]} does not match corpus mean dim {dim}")
    centered = np.zeros_like(matrix, dtype=np.float32)
    for idx in range(matrix.shape[0]):
        out = transform_vector(
            matrix[idx], dim=dim, transform_mode="corpus_centered", corpus_mean=corpus_mean
        )
        if out is not None:
            centered[idx] = out
    return centered[0] if single else centered


def ndcg_at_k(
    ranked_ids: Sequence[int], grades: Mapping[str, int] | Mapping[int, int], k: int = 10
) -> float:
    """Standard nDCG@k with exponential gain (2^g - 1) / log2(rank + 1)."""
    if k <= 0:
        raise ValueError("k must be positive")
    normalized = {int(key): int(val) for key, val in grades.items()}
    ideal_grades = sorted((g for g in normalized.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0
    idcg = sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal_grades, start=1))
    dcg = 0.0
    for rank, corpusid in enumerate(ranked_ids[:k], start=1):
        gain = normalized.get(corpusid, 0)
        if gain > 0:
            dcg += (2**gain - 1) / math.log2(rank + 1)
    return dcg / idcg


def mrr_at_k(ranked_ids: Sequence[int], expected: set[int], k: int = 10) -> float:
    for rank, corpusid in enumerate(ranked_ids[:k], start=1):
        if corpusid in expected:
            return 1.0 / rank
    return 0.0


def first_rank(ranked_ids: Sequence[int], expected: set[int], k: int = 10) -> int | None:
    for rank, corpusid in enumerate(ranked_ids[:k], start=1):
        if corpusid in expected:
            return rank
    return None


def _percentile(values: Sequence[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(share * (len(ordered) - 1)))
    return float(ordered[index])


def _extract_candidate_vectors(
    candidates: Sequence[Candidate], dim: int = DIM
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    matrix = np.zeros((len(candidates), dim), dtype=np.float32)
    present = np.zeros(len(candidates), dtype=bool)
    for idx, cand in enumerate(candidates):
        if cand.vector_int8_b64 is not None and cand.scale is not None:
            matrix[idx] = decode_int8_b64(cand.vector_int8_b64, cand.scale, dim=dim)
            present[idx] = True
    return matrix, present


def rescore_pool(
    pool: QueryPool,
    variant: RescoreVariant,
    *,
    corpus_mean: npt.NDArray[np.float32] | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    citation_weight: float = DEFAULT_CIT_WEIGHT,
    top_k: int = 10,
) -> RankedQueryResult:
    """Rank one query's candidate pool under a Stage-2 variant deterministically."""
    use_citations = variant in ("rrf_raw_cit", "rrf_centered_cit")
    use_centered = variant in ("cosine_centered", "rrf_centered", "rrf_centered_cit")
    candidates = [c for c in pool.candidates if use_citations or c.source == "bm25"]
    cand_ids = frozenset(c.corpusid for c in candidates)
    t0 = time.perf_counter()

    if not candidates:
        timings = pool.timings.model_copy(
            update={
                "rescore_ms": 0.0,
                "citation_ms": pool.timings.citation_ms if use_citations else 0.0,
            }
        )
        return RankedQueryResult(
            q=pool.q,
            kind=pool.kind,
            group=pool.group,
            language=pool.language,
            variant=variant,
            ranked_ids=(),
            has_abstract_top10=(),
            candidate_ids=cand_ids,
            expect=tuple(pool.expect),
            timings=timings,
        )

    if variant == "bm25":
        ordered = sorted(
            candidates,
            key=lambda c: (c.bm25_rank if c.bm25_rank is not None else 10**9, c.corpusid),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings = StageTimings(
            encode_ms=0.0,
            bm25_ms=pool.timings.bm25_ms,
            citation_ms=0.0,
            vector_fetch_ms=0.0,
            rescore_ms=elapsed_ms,
        )
    else:
        q_vec = l2_normalize(np.asarray(pool.query_vector, dtype=np.float32).reshape(1, -1))[0]
        dim = int(q_vec.shape[0])
        mat, present = _extract_candidate_vectors(candidates, dim=dim)
        if use_centered:
            if corpus_mean is None:
                raise ValueError(f"variant {variant!r} requires corpus_mean")
            q_vec = center_vectors(q_vec, corpus_mean)
            if np.any(present):
                mat[present] = center_vectors(mat[present], corpus_mean)
        cosines = np.full(len(candidates), -2.0, dtype=np.float32)
        if np.any(present):
            cosines[present] = mat[present] @ q_vec

        # Deterministic cosine ranking (tie-break by BM25 rank then corpusid).
        cos_order = sorted(
            range(len(candidates)),
            key=lambda i: (
                -float(cosines[i]),
                candidates[i].bm25_rank if candidates[i].bm25_rank is not None else 10**9,
                candidates[i].corpusid,
            ),
        )
        cos_rank = {idx: rank for rank, idx in enumerate(cos_order, start=1)}

        if variant in ("cosine_raw", "cosine_centered"):
            ordered = [candidates[i] for i in cos_order]
        else:
            scores: list[tuple[float, int, int]] = []
            for idx, cand in enumerate(candidates):
                score = 0.0
                if present[idx]:
                    score += 1.0 / (rrf_k + cos_rank[idx])
                if cand.bm25_rank is not None:
                    score += 1.0 / (rrf_k + cand.bm25_rank)
                elif use_citations and cand.citation_rank is not None:
                    score += citation_weight / (rrf_k + cand.citation_rank)
                bm25_tie = cand.bm25_rank if cand.bm25_rank is not None else 10**9
                scores.append((-score, bm25_tie, cand.corpusid))
            order = sorted(range(len(candidates)), key=lambda i: scores[i])
            ordered = [candidates[i] for i in order]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings = StageTimings(
            encode_ms=pool.timings.encode_ms,
            bm25_ms=pool.timings.bm25_ms,
            citation_ms=pool.timings.citation_ms if use_citations else 0.0,
            vector_fetch_ms=pool.timings.vector_fetch_ms,
            rescore_ms=elapsed_ms,
        )

    top = ordered[:top_k]
    return RankedQueryResult(
        q=pool.q,
        kind=pool.kind,
        group=pool.group,
        language=pool.language,
        variant=variant,
        ranked_ids=tuple(c.corpusid for c in top),
        has_abstract_top10=tuple(c.has_abstract for c in top),
        candidate_ids=cand_ids,
        expect=tuple(pool.expect),
        timings=timings,
    )


class SliceMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n: NonNegativeInt
    cand_recall: float | None = None
    hit1: float | None = None
    hit10: float | None = None
    mrr10: float | None = None
    ndcg10: float | None = None
    p10: float | None = None
    grade10: float | None = None
    unjudged: NonNegativeInt = 0
    title_only_share: float = 0.0
    up: NonNegativeInt = 0
    down: NonNegativeInt = 0
    out: NonNegativeInt = 0


class LatencyMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    encode_p50_ms: float
    encode_p95_ms: float
    bm25_p50_ms: float
    bm25_p95_ms: float
    citation_p50_ms: float
    citation_p95_ms: float
    vector_fetch_p50_ms: float
    vector_fetch_p95_ms: float
    rescore_p50_ms: float
    rescore_p95_ms: float
    stage2_overhead_p50_ms: float
    stage2_overhead_p95_ms: float
    total_p50_ms: float
    total_p95_ms: float


class VariantReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: RescoreVariant
    slices: dict[str, SliceMetrics]
    latency: LatencyMetrics
    stop_gate: StopGateDecision


class CosineDistribution(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_pairs: NonNegativeInt
    p10: float
    p50: float
    p90: float
    p95: float
    p99: float


class CosineCalibration(BaseModel):
    """Empirical Granite R2 CosineReference calibration for OK-Score RelevanceSignalProvider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pair_kind: Literal["query_paper", "paper_paper"]
    mode: Literal["raw", "corpus_centered"]
    unrelated: CosineDistribution
    related: CosineDistribution
    reference: CosineReference


def _cosine_distribution(values: Sequence[float]) -> CosineDistribution:
    if not values:
        raise ValueError("cosine distribution requires at least one pair")
    arr = np.asarray(values, dtype=np.float64)
    return CosineDistribution(
        n_pairs=len(values),
        p10=round(float(np.percentile(arr, 10)), 4),
        p50=round(float(np.percentile(arr, 50)), 4),
        p90=round(float(np.percentile(arr, 90)), 4),
        p95=round(float(np.percentile(arr, 95)), 4),
        p99=round(float(np.percentile(arr, 99)), 4),
    )


def estimate_cosine_reference(
    unrelated_cosines: Sequence[float],
    related_cosines: Sequence[float],
    *,
    pair_kind: Literal["query_paper", "paper_paper"],
    mode: Literal["raw", "corpus_centered"],
    floor_percentile: float = 90.0,
    ceiling_percentile: float = 95.0,
) -> CosineCalibration:
    """Estimate a validated ``CosineReference(floor, ceiling)`` from unrelated and related pairs.

    Defaults map ~90% of unrelated pairs to 0.0 and top-related pairs (p95) to 1.0.
    """
    unrel_dist = _cosine_distribution(unrelated_cosines)
    rel_dist = _cosine_distribution(related_cosines)
    floor = float(np.percentile(np.asarray(unrelated_cosines, dtype=np.float64), floor_percentile))
    ceiling = float(
        np.percentile(np.asarray(related_cosines, dtype=np.float64), ceiling_percentile)
    )
    floor = min(1.0, max(-1.0, round(floor, 4)))
    ceiling = min(1.0, max(-1.0, round(ceiling, 4)))
    if floor >= ceiling:
        raise ValueError(
            f"{pair_kind}/{mode} unrelated p{floor_percentile:.0f} ({floor:.4f}) >= "
            f"related p{ceiling_percentile:.0f} ({ceiling:.4f}); embeddings do not separate pairs"
        )
    return CosineCalibration(
        pair_kind=pair_kind,
        mode=mode,
        unrelated=unrel_dist,
        related=rel_dist,
        reference=CosineReference(floor=floor, ceiling=ceiling),
    )


def calibrate_cosine_references(
    pools: Sequence[QueryPool],
    judgments: Mapping[str, Mapping[str, int]],
    *,
    corpus_mean: npt.NDArray[np.float32] | None = None,
    corpus_mean_sha256: str | None = None,
    max_pairs_per_query: int = 200,
) -> list[CosineCalibration]:
    """Measure Granite R2 query-paper and paper-paper CosineReferences for raw and centered modes.

    Requires an explicit immutable ``corpus_mean`` (optionally SHA-256 verified) whenever
    evaluating ``corpus_centered`` mode — never silently re-estimated from the calibration subset.
    """
    if corpus_mean is not None and corpus_mean_sha256 is not None:
        actual = corpus_mean_digest(corpus_mean)
        if actual != corpus_mean_sha256:
            raise ValueError(
                f"corpus_mean digest {actual} does not match expected {corpus_mean_sha256}"
            )
    query_records: list[
        tuple[npt.NDArray[np.float32], list[npt.NDArray[np.float32]], list[npt.NDArray[np.float32]]]
    ] = []
    for pool in pools:
        if pool.expect or pool.q not in judgments or pool.language != "en":
            continue
        q_grades = {int(k): int(v) for k, v in judgments[pool.q].items()}
        q_vec = l2_normalize(np.asarray(pool.query_vector, dtype=np.float32).reshape(1, -1))[0]
        mat, present = _extract_candidate_vectors(pool.candidates, dim=int(q_vec.shape[0]))
        rel_vecs: list[npt.NDArray[np.float32]] = []
        unrel_vecs: list[npt.NDArray[np.float32]] = []
        for idx, cand in enumerate(pool.candidates):
            if not present[idx]:
                continue
            vec = mat[idx]
            grade = q_grades.get(cand.corpusid)
            if grade == 2:
                rel_vecs.append(vec)
            elif grade == 0:
                unrel_vecs.append(vec)
        if rel_vecs and unrel_vecs:
            query_records.append((q_vec, rel_vecs, unrel_vecs))

    if len(query_records) < 2:
        raise ValueError(
            "need at least 2 judged English topic queries with grade-2 and grade-0 hits"
        )

    calibrations: list[CosineCalibration] = []
    modes: tuple[Literal["raw", "corpus_centered"], ...] = (
        ("raw", "corpus_centered") if corpus_mean is not None else ("raw",)
    )
    for mode in modes:
        qp_rel: list[float] = []
        qp_unrel: list[float] = []
        pp_rel: list[float] = []
        pp_unrel: list[float] = []

        transformed: list[
            tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]]
        ] = []
        for q_vec, rel_list, unrel_list in query_records:
            rel_m = np.vstack(rel_list)
            unrel_m = np.vstack(unrel_list)
            if mode == "corpus_centered":
                assert corpus_mean is not None
                q_t = center_vectors(q_vec, corpus_mean)
                rel_t = center_vectors(rel_m, corpus_mean)
                unrel_t = center_vectors(unrel_m, corpus_mean)
            else:
                q_t, rel_t, unrel_t = q_vec, rel_m, unrel_m
            transformed.append((q_t, rel_t, unrel_t))
            qp_rel.extend((rel_t @ q_t).tolist()[:max_pairs_per_query])
            qp_unrel.extend((unrel_t @ q_t).tolist()[:max_pairs_per_query])
            if len(rel_t) >= 2:
                sim = rel_t @ rel_t.T
                tri = sim[np.triu_indices(len(rel_t), k=1)]
                pp_rel.extend(tri.tolist()[:max_pairs_per_query])

        # Cross-topic paper-paper pairs estimate unrelated paper similarity without self-pairs.
        for i in range(len(transformed)):
            other = (i + 1) % len(transformed)
            left = transformed[i][1][:15]
            right = transformed[other][1][:15]
            pp_unrel.extend((left @ right.T).reshape(-1).tolist()[:max_pairs_per_query])

        calibrations.append(
            estimate_cosine_reference(qp_unrel, qp_rel, pair_kind="query_paper", mode=mode)
        )
        calibrations.append(
            estimate_cosine_reference(pp_unrel, pp_rel, pair_kind="paper_paper", mode=mode)
        )
    return calibrations


def format_calibrations(calibrations: Sequence[CosineCalibration]) -> str:
    lines = [
        f"{'pair_kind':12} {'mode':16} {'unrel_p50':>9} {'unrel_p90':>9} "
        f"{'rel_p50':>8} {'rel_p95':>8} {'floor':>7} {'ceiling':>7}"
    ]
    for cal in calibrations:
        lines.append(
            f"{cal.pair_kind:12} {cal.mode:16} "
            f"{cal.unrelated.p50:9.4f} {cal.unrelated.p90:9.4f} "
            f"{cal.related.p50:8.4f} {cal.related.p95:8.4f} "
            f"{cal.reference.floor:7.4f} {cal.reference.ceiling:7.4f}"
        )
    return "\n".join(lines)


def _summarize_slice(
    items: Sequence[RankedQueryResult],
    judgments: Mapping[str, Mapping[str, int]],
    baseline_by_key: Mapping[tuple[str, str], RankedQueryResult],
) -> SliceMetrics:
    known = [item for item in items if item.expect]
    topics = [item for item in items if not item.expect and item.q in judgments]

    cand_recalls: list[float] = []
    hit1 = hit10 = mrr10 = None
    up = down = out = 0
    if known:
        hit1 = sum(first_rank(item.ranked_ids, set(item.expect)) == 1 for item in known) / len(
            known
        )
        hit10 = sum(
            first_rank(item.ranked_ids, set(item.expect)) is not None for item in known
        ) / len(known)
        mrr10 = sum(mrr_at_k(item.ranked_ids, set(item.expect)) for item in known) / len(known)
        for item in known:
            exp = set(item.expect)
            cand_recalls.append(1.0 if (exp & item.candidate_ids) else 0.0)
            base = baseline_by_key.get((item.q, item.kind))
            if base is not None:
                b_rank = first_rank(base.ranked_ids, exp) or 11
                n_rank = first_rank(item.ranked_ids, exp) or 11
                if n_rank < b_rank:
                    up += 1
                elif n_rank > b_rank:
                    down += 1
                    if n_rank == 11:
                        out += 1

    ndcg10 = p10 = grade10 = None
    unjudged = 0
    if topics:
        ndcgs: list[float] = []
        p10s: list[float] = []
        grade10s: list[float] = []
        for item in topics:
            q_grades = judgments[item.q]
            int_grades = {int(cid): int(g) for cid, g in q_grades.items()}
            ndcgs.append(ndcg_at_k(item.ranked_ids, int_grades, k=10))
            top10 = item.ranked_ids[:10]
            gs = [int_grades.get(cid, 0) for cid in top10]
            p10s.append(sum(g > 0 for g in gs) / 10)
            grade10s.append(sum(gs) / 10)
            unjudged += sum(cid not in int_grades for cid in top10)
            relevant = {cid for cid, g in int_grades.items() if g > 0}
            if relevant:
                cand_recalls.append(len(relevant & item.candidate_ids) / len(relevant))
        ndcg10 = statistics.mean(ndcgs)
        p10 = statistics.mean(p10s)
        grade10 = statistics.mean(grade10s)

    total_shown = sum(len(item.has_abstract_top10) for item in items)
    title_only_count = sum(
        sum(not has_abs for has_abs in item.has_abstract_top10) for item in items
    )
    title_only_share = title_only_count / total_shown if total_shown else 0.0

    return SliceMetrics(
        n=len(items),
        cand_recall=statistics.mean(cand_recalls) if cand_recalls else None,
        hit1=hit1,
        hit10=hit10,
        mrr10=mrr10,
        ndcg10=ndcg10,
        p10=p10,
        grade10=grade10,
        unjudged=unjudged,
        title_only_share=title_only_share,
        up=up,
        down=down,
        out=out,
    )


def _summarize_latency(items: Sequence[RankedQueryResult]) -> LatencyMetrics:
    enc = [item.timings.encode_ms for item in items]
    bm25 = [item.timings.bm25_ms for item in items]
    cit = [item.timings.citation_ms for item in items]
    fetch = [item.timings.vector_fetch_ms for item in items]
    res = [item.timings.rescore_ms for item in items]
    over = [item.timings.stage2_overhead_ms for item in items]
    tot = [item.timings.total_ms for item in items]
    return LatencyMetrics(
        encode_p50_ms=_percentile(enc, 0.50),
        encode_p95_ms=_percentile(enc, 0.95),
        bm25_p50_ms=_percentile(bm25, 0.50),
        bm25_p95_ms=_percentile(bm25, 0.95),
        citation_p50_ms=_percentile(cit, 0.50),
        citation_p95_ms=_percentile(cit, 0.95),
        vector_fetch_p50_ms=_percentile(fetch, 0.50),
        vector_fetch_p95_ms=_percentile(fetch, 0.95),
        rescore_p50_ms=_percentile(res, 0.50),
        rescore_p95_ms=_percentile(res, 0.95),
        stage2_overhead_p50_ms=_percentile(over, 0.50),
        stage2_overhead_p95_ms=_percentile(over, 0.95),
        total_p50_ms=_percentile(tot, 0.50),
        total_p95_ms=_percentile(tot, 0.95),
    )


def evaluate_stop_gate(
    variant: RescoreVariant,
    slices: Mapping[str, SliceMetrics],
    baseline_slices: Mapping[str, SliceMetrics],
    latency: LatencyMetrics,
    thresholds: StopGateThresholds = DEFAULT_STOP_GATE,
) -> StopGateDecision:
    """Decide whether a Stage-2 variant earns a shipping proposal for ok-search."""
    if variant == "bm25":
        return StopGateDecision(
            variant=variant,
            passed=True,
            reasons=["lexical baseline"],
            stage2_p95_ms=latency.stage2_overhead_p95_ms,
            total_p95_ms=latency.total_p95_ms,
        )

    reasons: list[str] = []
    topic_delta: float | None = None
    known_delta: float | None = None
    non_en_delta: float | None = None

    topic_now = slices.get("topic_english")
    topic_base = baseline_slices.get("topic_english")
    if topic_now and topic_base and topic_now.ndcg10 is not None and topic_base.ndcg10 is not None:
        topic_delta = topic_now.ndcg10 - topic_base.ndcg10
        if topic_delta < thresholds.min_topic_ndcg_gain:
            reasons.append(
                f"topic_english nDCG@10 delta {topic_delta:+.3f} < "
                f"{thresholds.min_topic_ndcg_gain:+.3f}"
            )
    else:
        reasons.append("missing judged English topic slice")

    known_now = slices.get("known_all")
    known_base = baseline_slices.get("known_all")
    if known_now and known_base and known_now.hit1 is not None and known_base.hit1 is not None:
        known_delta = known_now.hit1 - known_base.hit1
        if known_delta < -thresholds.max_known_hit1_drop:
            reasons.append(
                f"known_all hit@1 delta {known_delta:+.3f} < -{thresholds.max_known_hit1_drop:.3f}"
            )
    else:
        reasons.append("missing known-item hit@1")

    de_now = slices.get("topic_non_english")
    de_base = baseline_slices.get("topic_non_english")
    if de_now and de_base and de_now.ndcg10 is not None and de_base.ndcg10 is not None:
        non_en_delta = de_now.ndcg10 - de_base.ndcg10
        if non_en_delta < -thresholds.max_non_english_ndcg_drop:
            reasons.append(
                f"topic_non_english nDCG@10 delta {non_en_delta:+.3f} < "
                f"-{thresholds.max_non_english_ndcg_drop:.3f}"
            )
    else:
        reasons.append("missing judged non-English topic slice")

    if latency.stage2_overhead_p95_ms > thresholds.max_stage2_p95_ms:
        reasons.append(
            f"stage2 p95 overhead {latency.stage2_overhead_p95_ms:.1f} ms > "
            f"{thresholds.max_stage2_p95_ms:.1f} ms"
        )
    if latency.total_p95_ms > thresholds.max_total_p95_ms:
        reasons.append(
            f"total p95 {latency.total_p95_ms:.1f} ms > {thresholds.max_total_p95_ms:.1f} ms"
        )

    return StopGateDecision(
        variant=variant,
        passed=not reasons,
        reasons=reasons or ["meets quality and latency stop-gate"],
        topic_ndcg_delta=topic_delta,
        known_hit1_delta=known_delta,
        non_english_ndcg_delta=non_en_delta,
        stage2_p95_ms=latency.stage2_overhead_p95_ms,
        total_p95_ms=latency.total_p95_ms,
    )


def evaluate_pools(
    pools: Sequence[QueryPool],
    judgments: Mapping[str, Mapping[str, int]],
    *,
    corpus_mean: npt.NDArray[np.float32] | None = None,
    corpus_mean_sha256: str | None = None,
    variants: Sequence[RescoreVariant] = RESCORE_VARIANTS,
    rrf_k: int = DEFAULT_RRF_K,
    citation_weight: float = DEFAULT_CIT_WEIGHT,
    thresholds: StopGateThresholds = DEFAULT_STOP_GATE,
) -> list[VariantReport]:
    """Evaluate all requested variants over a sequence of captured QueryPools.

    Centered variants require an explicit immutable ``corpus_mean`` (optionally SHA-256 verified)
    so ranking and calibration never silently compute different means from candidate pools.
    """
    if not pools:
        raise ValueError("evaluate_pools requires at least one QueryPool")
    needs_centered = any(
        v in ("cosine_centered", "rrf_centered", "rrf_centered_cit") for v in variants
    )
    if needs_centered and corpus_mean is None:
        raise ValueError(
            "centered variants require an explicit immutable corpus_mean artifact "
            "(do not estimate corpus_mean from biased candidate pools)"
        )
    if corpus_mean is not None and corpus_mean_sha256 is not None:
        actual = corpus_mean_digest(corpus_mean)
        if actual != corpus_mean_sha256:
            raise ValueError(
                f"corpus_mean digest {actual} does not match expected {corpus_mean_sha256}"
            )

    ordered_variants: list[RescoreVariant] = ["bm25", *(v for v in variants if v != "bm25")]
    ranked_by_variant: dict[RescoreVariant, list[RankedQueryResult]] = {}
    for variant in ordered_variants:
        ranked_by_variant[variant] = [
            rescore_pool(
                pool,
                variant,
                corpus_mean=corpus_mean,
                rrf_k=rrf_k,
                citation_weight=citation_weight,
            )
            for pool in pools
        ]

    baseline_items = ranked_by_variant["bm25"]
    baseline_by_key = {(item.q, item.kind): item for item in baseline_items}

    def slice_map(
        items: Sequence[RankedQueryResult],
        compare_against: Mapping[tuple[str, str], RankedQueryResult],
    ) -> dict[str, SliceMetrics]:
        buckets: dict[str, list[RankedQueryResult]] = {
            "all": list(items),
            "known_all": [i for i in items if i.expect],
            "known_famous": [i for i in items if i.expect and i.group == "famous"],
            "known_ordinary": [i for i in items if i.expect and i.group == "ordinary"],
            "topic_english": [i for i in items if not i.expect and i.language == "en"],
            "topic_non_english": [i for i in items if not i.expect and i.language != "en"],
        }
        return {
            name: _summarize_slice(group, judgments, compare_against)
            for name, group in buckets.items()
            if group
        }

    baseline_slices = slice_map(baseline_items, {})
    reports: list[VariantReport] = []
    for variant in variants:
        items = ranked_by_variant[variant]
        slices = baseline_slices if variant == "bm25" else slice_map(items, baseline_by_key)
        latency = _summarize_latency(items)
        decision = evaluate_stop_gate(variant, slices, baseline_slices, latency, thresholds)
        reports.append(
            VariantReport(
                variant=variant,
                slices=slices,
                latency=latency,
                stop_gate=decision,
            )
        )
    return reports


def load_pools(path: Path) -> list[QueryPool]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [QueryPool.model_validate_json(line) for line in lines]


def save_pools(pools: Sequence[QueryPool], path: Path) -> None:
    path.write_text("\n".join(pool.model_dump_json() for pool in pools) + "\n")


class GraniteQueryEncoder:
    """CPU Granite R2 query encoder pinned to GRANITE_R2_V1 (revision 47ea694b, CLS pooling)."""

    def __init__(self) -> None:
        from openknowledge_adapters.encoders import EncoderConfig, TransformerEncoder

        self._encoder = TransformerEncoder(
            EncoderConfig(
                model_id=GRANITE_R2_V1.model_id,
                revision=GRANITE_R2_V1.model_revision,
                weights_file=GRANITE_R2_V1.weights_file,
                weights_sha256=GRANITE_R2_V1.weights_sha256,
                max_tokens=GRANITE_R2_V1.max_tokens,
                require_gpu=False,
            )
        )

    async def encode_query(self, text: str) -> tuple[npt.NDArray[np.float32], float]:
        device, _ = await self._encoder.device()
        if device != "cpu":
            raise RuntimeError("CPU benchmark requires a CPU encoder. Hide CUDA devices first.")
        cleaned = prepare_query_text(text)
        t0 = time.perf_counter()
        raw = await self._encoder.encode([cleaned])
        unit = l2_normalize(raw)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return unit, elapsed_ms

    def close(self) -> None:
        self._encoder.close()


def build_synthetic_benchmark(
    *,
    seed: int = 20270101,
    dim: int = DIM,
    bm25_k: int = DEFAULT_BM25_K,
    citation_k: int = 100,
) -> tuple[list[QueryPool], dict[str, dict[str, int]], npt.NDArray[np.float32], float]:
    """Build a deterministic offline benchmark mimicking Granite R2's ~0.69 anisotropic cone.

    Returns ``(pools, judgments, corpus_mean, measured_random_median_cosine)``.
    """
    rng = np.random.default_rng(seed)
    # Dominant shared direction producing ~0.69 median cosine between unrelated unit vectors.
    cone = rng.standard_normal(dim).astype(np.float32)
    cone /= np.linalg.norm(cone)

    def make_anisotropic(
        signal: npt.NDArray[np.float32], signal_scale: float
    ) -> npt.NDArray[np.float32]:
        noise = rng.standard_normal(dim).astype(np.float32)
        noise -= float(np.dot(noise, cone)) * cone
        noise /= np.linalg.norm(noise) + 1e-12
        # cos^2(theta) ~= 0.69 => alpha ~= sqrt(0.69) ~= 0.831 on shared cone.
        raw = 0.831 * cone + 0.556 * (
            signal_scale * signal + math.sqrt(max(0.0, 1.0 - signal_scale**2)) * noise
        )
        # Scale up to ~30 norm like GRANITE_R2_V1 (normalise=False) before int8 quantization.
        return (raw / (np.linalg.norm(raw) + 1e-12) * 30.3).astype(np.float32)

    # Measure empirical median random cosine on 500 synthetic corpus vectors.
    sample_raw = np.vstack(
        [make_anisotropic(np.zeros(dim, dtype=np.float32), 0.0) for _ in range(500)]
    )
    sample_unit = l2_normalize(sample_raw)
    sim = sample_unit @ sample_unit.T
    tri = sim[np.triu_indices(len(sample_unit), k=1)]
    random_median_cosine = float(np.median(tri))
    corpus_mean = estimate_corpus_mean(sample_unit)

    pools: list[QueryPool] = []
    judgments: dict[str, dict[str, int]] = {}
    next_id = 10_000_000

    # 1) 12 English topic queries: BM25 misses synonym/abstract matches ranked at 40..250,
    #    plus 3 highly relevant papers only reachable via 1-hop citation neighbours.
    for t_idx in range(12):
        topic_dir = rng.standard_normal(dim).astype(np.float32)
        topic_dir -= float(np.dot(topic_dir, cone)) * cone
        topic_dir /= np.linalg.norm(topic_dir)
        q_text = f"english topic query {t_idx}"
        q_vec = l2_normalize(make_anisotropic(topic_dir, 0.92).reshape(1, -1))[0]
        q_grades: dict[str, int] = {}
        cands: list[Candidate] = []
        for rank in range(1, bm25_k + 1):
            cid = next_id
            next_id += 1
            if rank <= 3:
                grade = 2
                vec = make_anisotropic(topic_dir, 0.80)
            elif rank <= 15:
                # Lexical keyword traps (title-only stubs or off-topic overlap).
                grade = 0 if rank % 2 == 0 else 1
                vec = make_anisotropic(topic_dir, 0.10 if grade == 0 else 0.40)
            elif 40 <= rank < 52:
                # Deep BM25 hits with strong semantic match (synonym/method phrasing).
                grade = 2
                vec = make_anisotropic(topic_dir, 0.88)
            else:
                grade = 0
                vec = make_anisotropic(topic_dir, 0.05)
            q_grades[str(cid)] = grade
            b64, scale = encode_int8_b64(vec)
            cands.append(
                Candidate(
                    corpusid=cid,
                    source="bm25",
                    bm25_rank=rank,
                    bm25_score=100.0 / (1.0 + 0.1 * rank),
                    title=f"Paper {cid}",
                    has_abstract=not (grade == 0 and rank <= 15),
                    year=2022,
                    citations=100,
                    vector_int8_b64=b64,
                    scale=scale,
                )
            )
        for c_rank in range(1, citation_k + 1):
            cid = next_id
            next_id += 1
            grade = 2 if c_rank <= 3 else 0
            vec = make_anisotropic(topic_dir, 0.91 if grade == 2 else 0.05)
            q_grades[str(cid)] = grade
            b64, scale = encode_int8_b64(vec)
            cands.append(
                Candidate(
                    corpusid=cid,
                    source="citation",
                    citation_rank=c_rank,
                    title=f"Cited paper {cid}",
                    has_abstract=True,
                    year=2024,
                    citations=45,
                    vector_int8_b64=b64,
                    scale=scale,
                )
            )
        judgments[q_text] = q_grades
        pools.append(
            QueryPool(
                q=q_text,
                kind="topic_question" if t_idx >= 6 else "topic_short",
                group="topic",
                language="en",
                query_vector=q_vec.tolist(),
                candidates=cands,
                timings=StageTimings(
                    encode_ms=42.0, bm25_ms=280.0, citation_ms=45.0, vector_fetch_ms=95.0
                ),
            )
        )

    # 2) 4 German topic queries: English-only Granite R2 produces weaker signal on German queries.
    for g_idx in range(4):
        topic_dir = rng.standard_normal(dim).astype(np.float32)
        topic_dir -= float(np.dot(topic_dir, cone)) * cone
        topic_dir /= np.linalg.norm(topic_dir)
        q_text = f"deutsches Thema {g_idx}"
        q_vec = l2_normalize(make_anisotropic(topic_dir, 0.45).reshape(1, -1))[0]
        q_grades = {}
        cands = []
        for rank in range(1, 101):
            cid = next_id
            next_id += 1
            grade = 2 if rank in (1, 2, 18, 22) else (1 if rank <= 6 else 0)
            vec = make_anisotropic(topic_dir, 0.50 if grade == 2 else 0.15)
            q_grades[str(cid)] = grade
            b64, scale = encode_int8_b64(vec)
            cands.append(
                Candidate(
                    corpusid=cid,
                    source="bm25",
                    bm25_rank=rank,
                    bm25_score=80.0 / (1.0 + 0.1 * rank),
                    title=f"German paper {cid}",
                    has_abstract=True,
                    year=2023,
                    citations=20,
                    vector_int8_b64=b64,
                    scale=scale,
                )
            )
        judgments[q_text] = q_grades
        pools.append(
            QueryPool(
                q=q_text,
                kind="topic_german",
                group="topic",
                language="de",
                query_vector=q_vec.tolist(),
                candidates=cands,
                timings=StageTimings(
                    encode_ms=44.0, bm25_ms=190.0, citation_ms=40.0, vector_fetch_ms=60.0
                ),
            )
        )

    # 3) 10 known-item queries (5 famous, 5 ordinary) where lexical BM25 already ranks target #1-3.
    for k_idx in range(10):
        group: Literal["famous", "ordinary"] = "famous" if k_idx < 5 else "ordinary"
        topic_dir = rng.standard_normal(dim).astype(np.float32)
        topic_dir -= float(np.dot(topic_dir, cone)) * cone
        topic_dir /= np.linalg.norm(topic_dir)
        q_text = f"known item {group} {k_idx}"
        q_vec = l2_normalize(make_anisotropic(topic_dir, 0.90).reshape(1, -1))[0]
        target_rank = 1 if k_idx % 3 != 2 else 3
        target_id = next_id + target_rank - 1
        cands = []
        for rank in range(1, 101):
            cid = next_id
            next_id += 1
            is_target = cid == target_id
            vec = make_anisotropic(topic_dir, 0.92 if is_target else 0.25)
            b64, scale = encode_int8_b64(vec)
            cands.append(
                Candidate(
                    corpusid=cid,
                    source="bm25",
                    bm25_rank=rank,
                    bm25_score=120.0 / (1.0 + 0.2 * rank),
                    title=f"Known paper {cid}",
                    has_abstract=k_idx % 2 == 0,
                    year=2020,
                    citations=5000 if group == "famous" else 12,
                    vector_int8_b64=b64,
                    scale=scale,
                )
            )
        pools.append(
            QueryPool(
                q=q_text,
                kind="title" if k_idx % 2 == 0 else "partial",
                group=group,
                language="en",
                expect=[target_id],
                query_vector=q_vec.tolist(),
                candidates=cands,
                timings=StageTimings(
                    encode_ms=39.0, bm25_ms=310.0, citation_ms=42.0, vector_fetch_ms=65.0
                ),
            )
        )

    return pools, judgments, corpus_mean, random_median_cosine


def format_report(reports: Sequence[VariantReport], *, header: str | None = None) -> str:
    """Format a compact plain-text comparison table across all evaluated Stage-2 variants."""
    lines: list[str] = []
    if header:
        lines.append(header)
    lines.append(
        f"{'variant':17} {'en_ndcg10':>9} {'en_rec':>7} {'de_ndcg10':>9} "
        f"{'kn_hit1':>7} {'kn_mrr':>7} {'tit_sh':>6} {'s2_p95':>8} {'tot_p95':>8}  gate"
    )
    for rep in reports:
        en = rep.slices.get("topic_english")
        de = rep.slices.get("topic_non_english")
        kn = rep.slices.get("known_all")
        all_slice = rep.slices.get("all")

        def fmt(val: float | None) -> str:
            return "-" if val is None else f"{val:.3f}"

        gate = "PASS" if rep.stop_gate.passed else "FAIL"
        lines.append(
            f"{rep.variant:17} "
            f"{fmt(en.ndcg10 if en else None):>9} "
            f"{fmt(en.cand_recall if en else None):>7} "
            f"{fmt(de.ndcg10 if de else None):>9} "
            f"{fmt(kn.hit1 if kn else None):>7} "
            f"{fmt(kn.mrr10 if kn else None):>7} "
            f"{fmt(all_slice.title_only_share if all_slice else None):>6} "
            f"{rep.latency.stage2_overhead_p95_ms:7.1f}m "
            f"{rep.latency.total_p95_ms:7.1f}m  "
            f"{gate} ({'; '.join(rep.stop_gate.reasons)})"
        )
    return "\n".join(lines)


def run_synthetic_cli() -> str:
    pools, judgments, corpus_mean, med_cos = build_synthetic_benchmark()
    reports = evaluate_pools(pools, judgments, corpus_mean=corpus_mean)
    calibrations = calibrate_cosine_references(pools, judgments, corpus_mean=corpus_mean)
    # Repeatability check on identical inputs.
    repeat = evaluate_pools(pools, judgments, corpus_mean=corpus_mean)
    assert [r.slices for r in reports] == [r.slices for r in repeat], "non-deterministic rescoring"
    header = (
        f"Synthetic Granite-R2 anisotropy check: n_queries={len(pools)}, "
        f"random_median_cosine={med_cos:.3f}, dim={DIM}"
    )
    return (
        format_report(reports, header=header)
        + "\n\nOK-Score CosineReference calibration (synthetic Granite-R2 geometry):\n"
        + format_calibrations(calibrations)
    )


def run_eval_cli(
    pools_path: Path,
    judgments_path: Path,
    mean_path: Path | None = None,
    mean_sha256: str | None = None,
) -> str:
    if (mean_path is None) != (mean_sha256 is None):
        raise ValueError("supply the corpus mean artifact and its expected SHA-256 together")
    pools = load_pools(pools_path)
    judgments = cast(dict[str, dict[str, int]], json.loads(judgments_path.read_text()))
    corpus_mean: npt.NDArray[np.float32] | None = None
    if mean_path is not None:
        corpus_mean = load_corpus_mean(mean_path, dim=DIM, expected_sha256=mean_sha256)
    variants: tuple[RescoreVariant, ...] = (
        RESCORE_VARIANTS
        if corpus_mean is not None
        else ("bm25", "cosine_raw", "rrf_raw", "rrf_raw_cit")
    )
    reports = evaluate_pools(
        pools,
        judgments,
        corpus_mean=corpus_mean,
        corpus_mean_sha256=mean_sha256,
        variants=variants,
    )
    out = format_report(reports, header=f"Offline Stage-2 evaluation: {pools_path.name}")
    try:
        calibrations = calibrate_cosine_references(
            pools, judgments, corpus_mean=corpus_mean, corpus_mean_sha256=mean_sha256
        )
        out += "\n\nOK-Score CosineReference calibration:\n" + format_calibrations(calibrations)
    except ValueError as exc:
        out += f"\n\nCosineReference calibration skipped: {exc}"
    return out


async def _encode_queries_with_cpu_granite(
    queries: Sequence[str],
) -> list[tuple[list[float], float]]:
    encoder = GraniteQueryEncoder()
    try:
        out: list[tuple[list[float], float]] = []
        for q in queries:
            vec, ms = await encoder.encode_query(q)
            out.append((vec.tolist(), ms))
        return out
    finally:
        encoder.close()


def benchmark_cpu_query_encoding(queries: Sequence[str]) -> dict[str, float]:
    """Measure CPU Granite R2 query encoding latency (requires cached weights at 47ea694b)."""
    encoded = asyncio.run(_encode_queries_with_cpu_granite(queries))
    times = [ms for _, ms in encoded]
    return {
        "n": float(len(times)),
        "p50_ms": _percentile(times, 0.50),
        "p95_ms": _percentile(times, 0.95),
        "max_ms": max(times) if times else 0.0,
    }


def main(argv: Sequence[str]) -> None:
    match list(argv):
        case ["synthetic"]:
            print(run_synthetic_cli())
        case ["eval", pools_file]:
            judgments_file = Path(__file__).parent / "judgments.json"
            print(run_eval_cli(Path(pools_file), judgments_file))
        case ["eval", pools_file, mean_file, mean_sha256]:
            judgments_file = Path(__file__).parent / "judgments.json"
            print(run_eval_cli(Path(pools_file), judgments_file, Path(mean_file), mean_sha256))
        case _:
            raise SystemExit(
                "usage: python -m tests.search_quality.semantic "
                "[synthetic | eval <pools.jsonl> [corpus_mean.npy mean_sha256]]"
            )


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
