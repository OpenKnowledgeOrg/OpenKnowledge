"""Reproducible 5-10M vector pilot harness: Qdrant (32G / 64G equiv) vs LanceDB IVF_RQ.

Defines exact collection/index configurations, standardized unfiltered + metadata-filtered query
workloads, exact brute-force ground-truth Recall@10 evaluation, cold/warm latency & resource
telemetry schemas, and the two hard pre-242M ingestion gates.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveInt, model_validator

from openknowledge_core.embedding_runs.models import GRANITE_R2_V1
from openknowledge_core.embedding_runs.shards import l2_normalize
from tests.vector_pilot.sizing import (
    all_architecture_sizings,
    compute_pilot_plan,
    format_sizing_table,
)

DIM = GRANITE_R2_V1.dim

# Phase 1 payload indexes exist in the corpus today and are ready for the initial pilot and build.
# Phase 2 adds fields (OK-29) and archetypes (Hub #198/#199) via a planned one-shot ~$15-$50
# rebuild/snapshot once those labels are finalized; they do NOT block the first Qdrant build.
PHASE1_PAYLOAD_INDEXES: dict[str, Literal["integer", "keyword", "bool"]] = {
    "year": "integer",
    "has_abstract": "bool",
    "citation_count": "integer",
    "is_open_access": "bool",
}
PHASE2_PAYLOAD_INDEXES: dict[str, Literal["integer", "keyword", "bool"]] = {
    **PHASE1_PAYLOAD_INDEXES,
    "fields": "keyword",
    "archetypes": "keyword",
}
PILOT_PAYLOAD_INDEXES = PHASE2_PAYLOAD_INDEXES


class Pre242MGates(BaseModel):
    """Pre-242M ingestion gates.

    Only Gate A (raw vs corpus-centered Granite R2 ranking) is a hard blocker before the first
    242M build. Late ``fields`` and ``archetypes`` payload indexes are a planned ~$15-$50 one-shot
    rebuild/snapshot once finalized, not a blocker for launching Phase 1 global ANN.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    ranking_mode_settled: bool = False
    ranking_mode: Literal["unsettled", "raw", "corpus_centered"] = "unsettled"
    payload_phase: Literal["phase1_available", "phase2_with_fields_archetypes"] = "phase1_available"
    fields_ready: bool = False
    archetypes_ready: bool = False

    def ready_for_phase1_242m_build(self) -> tuple[bool, list[str]]:
        """Phase 1 build uses available payload fields (year, has_abstract, citation_count, OA)."""
        blockers: list[str] = []
        if not self.ranking_mode_settled or self.ranking_mode == "unsettled":
            blockers.append(
                "Gate A open: raw vs corpus-centered Granite R2 ranking not yet settled by "
                "Workstream A."
            )
        return (not blockers), blockers

    def ready_for_phase2_rebuild(self) -> tuple[bool, list[str]]:
        """Phase 2 one-shot rebuild (~$15-$50) adds fields and archetypes payload indexes."""
        ready_p1, blockers = self.ready_for_phase1_242m_build()
        if not (self.fields_ready and self.archetypes_ready):
            blockers.append(
                "Phase 2 rebuild pending: fields (OK-29) and archetypes (Hub #198/#199) "
                "not yet finalized (non-blocking for Phase 1)."
            )
        return (ready_p1 and self.fields_ready and self.archetypes_ready), blockers


type QdrantProfileName = Literal[
    "qdrant_32g_1bit_pinned",
    "qdrant_32g_1_5bit_evictable",
    "qdrant_32g_1_5bit_evictable_turbo4",
    "qdrant_64g_1_5bit_pinned",
]


class QdrantPilotProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: QdrantProfileName
    target_ram_gib: float
    shard_number: PositiveInt = 4
    vector_datatype: Literal["turbo8", "turbo4", "float16"] = "turbo8"
    code_bits: Literal["bits1", "bits1_5", "bits2"] = "bits1_5"
    codes_memory: Literal["pinned", "cached"] = "pinned"
    id_tracker_memory: Literal["cached", "cold"] = "cached"
    hnsw_memory: Literal["cold", "cached"] = "cold"
    payload_index_memory: Literal["cold", "cached"] = "cold"
    vectors_memory: Literal["cold", "cached"] = "cold"
    hnsw_m: PositiveInt = 16
    rescore_oversampling: float = 4.0

    def collection_spec(self, dim: int = DIM) -> dict[str, Any]:
        return {
            "vectors": {
                "size": dim,
                "distance": "Dot",
                "datatype": self.vector_datatype,
                "memory": self.vectors_memory,
            },
            "shard_number": self.shard_number,
            "id_tracker": {"memory": self.id_tracker_memory},
            "hnsw_config": {"m": self.hnsw_m, "memory": self.hnsw_memory},
            "quantization_config": {"turbo": {"bits": self.code_bits, "memory": self.codes_memory}},
        }

    def payload_index_specs(self, *, include_phase2: bool = False) -> dict[str, dict[str, str]]:
        schema = PHASE2_PAYLOAD_INDEXES if include_phase2 else PHASE1_PAYLOAD_INDEXES
        return {
            field: {"type": kind, "memory": self.payload_index_memory}
            for field, kind in schema.items()
        }


class LanceDBPilotProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Literal["lancedb_ivf_rq_2bit", "lancedb_ivf_rq_4bit"]
    index_type: Literal["IVF_RQ"] = "IVF_RQ"
    num_bits: Literal[2, 4]
    num_partitions: PositiveInt = 4096
    nprobes: PositiveInt = 32
    refine_factor: PositiveInt = 4
    scalar_indexes: dict[str, Literal["BTREE", "BITMAP", "LABEL_LIST"]] = Field(
        default_factory=lambda: {
            "year": "BTREE",
            "citation_count": "BTREE",
            "has_abstract": "BITMAP",
            "is_open_access": "BITMAP",
            "fields": "LABEL_LIST",
            "archetypes": "LABEL_LIST",
        }
    )


QDRANT_PILOT_PROFILES: dict[QdrantProfileName, QdrantPilotProfile] = {
    "qdrant_32g_1bit_pinned": QdrantPilotProfile(
        name="qdrant_32g_1bit_pinned",
        target_ram_gib=32.0,
        vector_datatype="turbo8",
        code_bits="bits1",
        codes_memory="pinned",
        id_tracker_memory="cached",
        hnsw_memory="cold",
        payload_index_memory="cold",
        rescore_oversampling=8.0,
    ),
    "qdrant_32g_1_5bit_evictable": QdrantPilotProfile(
        name="qdrant_32g_1_5bit_evictable",
        target_ram_gib=32.0,
        vector_datatype="turbo8",
        code_bits="bits1_5",
        codes_memory="cached",
        id_tracker_memory="cached",
        hnsw_memory="cold",
        payload_index_memory="cold",
        rescore_oversampling=4.0,
    ),
    "qdrant_32g_1_5bit_evictable_turbo4": QdrantPilotProfile(
        name="qdrant_32g_1_5bit_evictable_turbo4",
        target_ram_gib=32.0,
        vector_datatype="turbo4",
        code_bits="bits1_5",
        codes_memory="cached",
        id_tracker_memory="cached",
        hnsw_memory="cold",
        payload_index_memory="cold",
        rescore_oversampling=4.0,
    ),
    "qdrant_64g_1_5bit_pinned": QdrantPilotProfile(
        name="qdrant_64g_1_5bit_pinned",
        target_ram_gib=64.0,
        vector_datatype="turbo8",
        code_bits="bits1_5",
        codes_memory="pinned",
        id_tracker_memory="cached",
        hnsw_memory="cold",
        payload_index_memory="cold",
        rescore_oversampling=4.0,
    ),
}

LANCEDB_PILOT_PROFILES: dict[str, LanceDBPilotProfile] = {
    "lancedb_ivf_rq_2bit": LanceDBPilotProfile(
        name="lancedb_ivf_rq_2bit", num_bits=2, num_partitions=4096, nprobes=32, refine_factor=4
    ),
    "lancedb_ivf_rq_4bit": LanceDBPilotProfile(
        name="lancedb_ivf_rq_4bit", num_bits=4, num_partitions=4096, nprobes=32, refine_factor=2
    ),
}


class FilterScenario(BaseModel):
    """One metadata filter scenario evaluated in the pilot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    year_min: int | None = None
    has_abstract: bool | None = None
    field: str | None = None
    archetype: str | None = None
    expected_selectivity: str

    def qdrant_filter(self) -> dict[str, Any] | None:
        must: list[dict[str, Any]] = []
        if self.year_min is not None:
            must.append({"key": "year", "range": {"gte": self.year_min}})
        if self.has_abstract is not None:
            must.append({"key": "has_abstract", "match": {"value": self.has_abstract}})
        if self.field is not None:
            must.append({"key": "fields", "match": {"any": [self.field]}})
        if self.archetype is not None:
            must.append({"key": "archetypes", "match": {"any": [self.archetype]}})
        return {"must": must} if must else None

    def lancedb_where(self) -> str | None:
        clauses: list[str] = []
        if self.year_min is not None:
            clauses.append(f"year >= {self.year_min}")
        if self.has_abstract is not None:
            clauses.append(f"has_abstract = {'true' if self.has_abstract else 'false'}")
        if self.field is not None:
            clauses.append(f"array_has(fields, '{self.field}')")
        if self.archetype is not None:
            clauses.append(f"array_has(archetypes, '{self.archetype}')")
        return " AND ".join(clauses) if clauses else None


STANDARD_FILTER_SCENARIOS: tuple[FilterScenario, ...] = (
    FilterScenario(name="unfiltered", expected_selectivity="100%"),
    FilterScenario(name="has_abstract", has_abstract=True, expected_selectivity="~65-80%"),
    FilterScenario(name="recent_2021_plus", year_min=2021, expected_selectivity="~25-35%"),
    FilterScenario(name="field_cs", field="Computer Science", expected_selectivity="~10-15%"),
    FilterScenario(name="archetype_survey", archetype="survey", expected_selectivity="~5-15%"),
    FilterScenario(
        name="combined_recent_cs_abstract",
        year_min=2021,
        has_abstract=True,
        field="Computer Science",
        expected_selectivity="~2-5%",
    ),
)


class ScenarioMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str
    supported: bool = True
    selectivity: float | None = Field(ge=0, le=1)
    recall_at_10: float | None = Field(default=None, ge=0, le=1)
    cold_p50_ms: NonNegativeFloat | None = None
    cold_p95_ms: NonNegativeFloat | None = None
    warm_p50_ms: NonNegativeFloat | None = None
    warm_p95_ms: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def _measured(self) -> ScenarioMetrics:
        if self.supported != (self.selectivity is not None):
            raise ValueError("supported filters require measured selectivity")
        if bool(self.selectivity) != (self.recall_at_10 is not None):
            raise ValueError("recall requires a nonempty ground truth")
        return self


class PilotRunResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    profile: str
    pilot_papers: PositiveInt
    container_ram_limit_gib: float
    peak_rss_gib: NonNegativeFloat
    disk_used_gb: NonNegativeFloat
    restart_ok: bool
    snapshot_restore_ok: bool
    scenarios: list[ScenarioMetrics]


def compute_recall_at_k(
    approx_ids: Sequence[int], exact_ids: Sequence[int], k: int = 10
) -> float | None:
    """Fraction of exact top-k neighbours recovered in the approximate top-k.

    Returns ``None`` when ``exact_ids`` is empty so unsupported or zero-selectivity filter
    scenarios (such as Phase 1 missing ``fields``/``archetypes``) are never masked as 1.0 recall.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    truth = set(exact_ids[:k])
    if not truth:
        return None
    return len(truth & set(approx_ids[:k])) / len(truth)


def exact_top_k(
    corpus_vectors: npt.NDArray[np.float32],
    corpus_ids: npt.NDArray[np.int64],
    query_vector: npt.NDArray[np.float32],
    *,
    mask: npt.NDArray[np.bool_] | None = None,
    k: int = 10,
) -> list[int]:
    """Brute-force exact cosine top-k ground truth with deterministic ID tie-breaking."""
    unit_corpus = l2_normalize(corpus_vectors.astype(np.float32))
    unit_q = l2_normalize(query_vector.astype(np.float32).reshape(1, -1))[0]
    if mask is not None:
        kept_idx = np.flatnonzero(mask)
        if kept_idx.size == 0:
            return []
        scores = unit_corpus[kept_idx] @ unit_q
        ids = corpus_ids[kept_idx]
    else:
        scores = unit_corpus @ unit_q
        ids = corpus_ids
    # Lexicographical sort: descending score, ascending corpus ID.
    order = np.lexsort((ids, -scores))[:k]
    return [int(ids[i]) for i in order]


def simulate_quantization_recall_offline(
    *, n_docs: int = 4_000, n_queries: int = 40, dim: int = DIM, seed: int = 20270101
) -> dict[str, float]:
    """Offline sanity check of 1-bit / 2-bit / 4-bit quantization recall on Granite-like vectors.

    Uses a random orthogonal rotation + uniform scalar levels (approximating rotated quantization)
    on anisotropic vectors (~0.69 median random cosine), comparing raw vs corpus-centered recall@10
    with 4x oversampled rescoring. Illustrates relative mechanics; real engine recall comes from
    the 5-10M Qdrant and LanceDB pilot.
    """
    rng = np.random.default_rng(seed)
    cone = rng.standard_normal(dim).astype(np.float32)
    cone /= np.linalg.norm(cone)
    noise = rng.standard_normal((n_docs + n_queries, dim)).astype(np.float32)
    noise -= (noise @ cone)[:, None] * cone[None, :]
    noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-12
    vecs = l2_normalize((0.831 * cone[None, :] + 0.556 * noise).astype(np.float32))
    docs, queries = vecs[:n_docs], vecs[n_docs:]
    doc_ids = np.arange(1, n_docs + 1, dtype=np.int64)

    # Random orthogonal rotation (QR of Gaussian matrix).
    rot, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
    rot = rot.astype(np.float32)

    def eval_bits(bits: int, centered: bool, oversample: int) -> float:
        if centered:
            mu = np.mean(docs, axis=0, dtype=np.float64).astype(np.float32)
            d_use = l2_normalize(docs - mu[None, :])
            q_use = l2_normalize(queries - mu[None, :])
        else:
            d_use, q_use = docs, queries
        d_rot = d_use @ rot
        q_rot = q_use @ rot
        if bits == 1:
            d_q = np.where(d_rot >= 0, 1.0, -1.0).astype(np.float32)
        else:
            levels = (1 << bits) - 1
            lo, hi = np.percentile(d_rot, 0.5), np.percentile(d_rot, 99.5)
            clipped = np.clip(d_rot, lo, hi)
            step = (hi - lo) / levels
            d_q = (np.rint((clipped - lo) / step) * step + lo).astype(np.float32)

        recalls: list[float] = []
        k = 10
        cand_k = min(n_docs, k * oversample)
        for q_idx in range(n_queries):
            truth = exact_top_k(d_use, doc_ids, q_use[q_idx], k=k)
            approx_scores = d_q @ q_rot[q_idx]
            cand = np.argpartition(-approx_scores, cand_k - 1)[:cand_k]
            rescore = d_use[cand] @ q_use[q_idx]
            top_local = cand[np.argsort(-rescore, kind="stable")[:k]]
            recall = compute_recall_at_k([int(doc_ids[i]) for i in top_local], truth, k=k)
            if recall is not None:
                recalls.append(recall)
        return round(statistics.mean(recalls), 4)

    return {
        "1bit_raw_os4": eval_bits(1, centered=False, oversample=4),
        "1bit_centered_os4": eval_bits(1, centered=True, oversample=4),
        "2bit_raw_os4": eval_bits(2, centered=False, oversample=4),
        "2bit_centered_os4": eval_bits(2, centered=True, oversample=4),
        "4bit_raw_os4": eval_bits(4, centered=False, oversample=4),
    }


def evaluate_pilot_summary(
    *, pilot_papers: int = 10_000_000, host_free_disk_gb: float = 20.0
) -> str:
    sizings = all_architecture_sizings()
    p32 = compute_pilot_plan(
        target_name="qdrant_32g_equiv",
        target_ram_gib=32.0,
        pilot_papers=pilot_papers,
        host_free_disk_gb=host_free_disk_gb,
    )
    p64 = compute_pilot_plan(
        target_name="qdrant_64g_equiv",
        target_ram_gib=64.0,
        pilot_papers=pilot_papers,
        host_free_disk_gb=host_free_disk_gb,
    )
    gates = Pre242MGates()
    ready_p1, blockers_p1 = gates.ready_for_phase1_242m_build()
    ready_p2, blockers_p2 = gates.ready_for_phase2_rebuild()
    sim = simulate_quantization_recall_offline()
    lines = [
        "=== 242.16M x 768d Sizing & Monthly europe-west4 Cost ===",
        format_sizing_table(sizings),
        "",
        (
            f"=== Pilot Container Caps ({pilot_papers:,} papers, "
            f"host free disk={host_free_disk_gb:.1f} GB) ==="
        ),
        (
            f"32 GiB equiv: proportional={p32.proportional_ram_gib:.2f} GiB, "
            f"recommended container cap={p32.recommended_container_ram_gib:.2f} GiB, "
            f"est peak disk={p32.estimated_peak_disk_with_merges_gb:.2f} GB, "
            f"fits host disk={p32.fits_host_free_disk}"
        ),
        (
            f"64 GiB equiv: proportional={p64.proportional_ram_gib:.2f} GiB, "
            f"recommended container cap={p64.recommended_container_ram_gib:.2f} GiB, "
            f"est peak disk={p64.estimated_peak_disk_with_merges_gb:.2f} GB, "
            f"fits host disk={p64.fits_host_free_disk}"
        ),
        "",
        "=== Offline Rotated-Quantization Recall@10 Sanity Check (4k anisotropic vectors) ===",
        ", ".join(f"{k}={v:.3f}" for k, v in sim.items()),
        "",
        f"=== Pre-242M Gates (phase1_ready={ready_p1}, phase2_rebuild_ready={ready_p2}) ===",
        *[f"- {b}" for b in blockers_p1],
        *[f"- {b}" for b in blockers_p2 if b not in blockers_p1],
    ]
    return "\n".join(lines)


def main() -> None:
    print(evaluate_pilot_summary())


if __name__ == "__main__":
    main()
