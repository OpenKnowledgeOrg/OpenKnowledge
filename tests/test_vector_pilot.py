"""Behavioral tests for Workstream B 32G/64G Qdrant vs LanceDB sizing and pilot harness."""

from __future__ import annotations

import numpy as np
import pytest

from tests.vector_pilot.runner import (
    LANCEDB_PILOT_PROFILES,
    PHASE1_PAYLOAD_INDEXES,
    PHASE2_PAYLOAD_INDEXES,
    QDRANT_PILOT_PROFILES,
    STANDARD_FILTER_SCENARIOS,
    Pre242MGates,
    ScenarioMetrics,
    compute_recall_at_k,
    exact_top_k,
    simulate_quantization_recall_offline,
)
from tests.vector_pilot.sizing import (
    all_architecture_sizings,
    compute_pilot_plan,
    format_sizing_table,
)


def test_architecture_sizings_and_hypothesis_labels() -> None:
    sizings = {s.name: s for s in all_architecture_sizings()}
    q32_1bit = sizings["qdrant_32g_c4a_lssd_1bit_turbo8"]
    q32_evict = sizings["qdrant_32g_c4a_lssd_1_5bit_evictable_turbo4"]
    q32_e2 = sizings["qdrant_32g_e2_pdssd_500g_1_5bit_evictable"]
    q64_e2 = sizings["qdrant_64g_e2_pdssd_500g_1_5bit_turbo8"]
    q64 = sizings["qdrant_64g_c4a_lssd_1_5bit_turbo8"]
    lance2 = sizings["lancedb_ivf_rq_2bit_gcs"]

    assert q32_1bit.monthly_total_usd < 240.0
    assert not q32_1bit.fits_full_local_snapshot
    assert q32_evict.index_disk_gb < q32_1bit.index_disk_gb
    assert q32_e2.monthly_total_usd < 260.0
    assert not q32_e2.fits_full_local_snapshot
    assert q64_e2.fits_ram_without_code_eviction
    assert 370.0 <= q64_e2.monthly_total_usd <= 410.0
    assert q64.fits_ram_without_code_eviction
    assert q64.fits_full_local_snapshot
    assert 420.0 <= q64.monthly_total_usd <= 460.0
    assert lance2.status == "unmeasured_hypothesis"
    assert (lance2.monthly_storage_usd, lance2.monthly_total_usd) == (5.0, 15.0)
    lance4 = sizings["lancedb_ivf_rq_4bit_gcs"]
    assert (lance4.monthly_storage_usd, lance4.monthly_total_usd) == (5.9, 20.9)

    table = format_sizing_table(list(sizings.values()))
    assert "qdrant_32g_c4a_lssd_1bit_turbo8" in table
    assert "unmeasured_hypothesis" in table


def test_pilot_container_caps_match_242m_ratios_and_flag_tight_disk() -> None:
    plan_32_10m = compute_pilot_plan(
        target_name="qdrant_32g_equiv",
        target_ram_gib=32.0,
        pilot_papers=10_000_000,
        host_free_disk_gb=20.0,
    )
    plan_64_10m = compute_pilot_plan(
        target_name="qdrant_64g_equiv",
        target_ram_gib=64.0,
        pilot_papers=10_000_000,
        host_free_disk_gb=20.0,
    )
    assert 1.25 <= plan_32_10m.proportional_ram_gib <= 1.40
    assert 2.55 <= plan_64_10m.proportional_ram_gib <= 2.75
    assert plan_32_10m.recommended_container_ram_gib > plan_32_10m.proportional_ram_gib
    # 10M turbo8 peak (~16.6 GB + shard) exceeds 85% of a 20 GB disk budget.
    assert not plan_32_10m.fits_host_free_disk

    plan_32_5m = compute_pilot_plan(
        target_name="qdrant_32g_equiv",
        target_ram_gib=32.0,
        pilot_papers=5_000_000,
        host_free_disk_gb=20.0,
        stream_shards=True,
    )
    assert plan_32_5m.fits_host_free_disk


def test_phase1_gates_do_not_block_on_fields_or_archetypes() -> None:
    # Unsettled ranking blocks Phase 1.
    unsettled = Pre242MGates()
    ready_p1, blockers = unsettled.ready_for_phase1_242m_build()
    assert not ready_p1
    assert len(blockers) == 1

    # Settled ranking unblocks Phase 1 immediately even while fields/archetypes wait for Phase 2.
    settled_p1 = Pre242MGates(ranking_mode_settled=True, ranking_mode="corpus_centered")
    ready_p1, blockers = settled_p1.ready_for_phase1_242m_build()
    assert ready_p1 and not blockers
    ready_p2, blockers_p2 = settled_p1.ready_for_phase2_rebuild()
    assert not ready_p2
    assert any("Phase 2 rebuild" in b for b in blockers_p2)


def test_pilot_profiles_filter_specs_and_exact_recall() -> None:
    p64 = QDRANT_PILOT_PROFILES["qdrant_64g_1_5bit_pinned"]
    spec = p64.collection_spec()
    assert spec["quantization_config"]["turbo"] == {"bits": "bits1_5", "memory": "pinned"}
    assert spec["hnsw_config"]["memory"] == "cold"
    assert set(p64.payload_index_specs(include_phase2=False)) == set(PHASE1_PAYLOAD_INDEXES)
    assert set(p64.payload_index_specs(include_phase2=True)) == set(PHASE2_PAYLOAD_INDEXES)

    p32_evict = QDRANT_PILOT_PROFILES["qdrant_32g_1_5bit_evictable"]
    assert p32_evict.collection_spec()["quantization_config"]["turbo"]["memory"] == "cached"

    assert set(LANCEDB_PILOT_PROFILES) == {"lancedb_ivf_rq_2bit", "lancedb_ivf_rq_4bit"}
    for scenario in STANDARD_FILTER_SCENARIOS:
        if scenario.name == "unfiltered":
            assert scenario.qdrant_filter() is None
            assert scenario.lancedb_where() is None
        else:
            assert scenario.qdrant_filter() is not None
            assert scenario.lancedb_where() is not None

    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    ids = np.array([10, 20, 30], dtype=np.int64)
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert exact_top_k(vecs, ids, q, k=2) == [10, 20]
    assert exact_top_k(vecs, ids, q, mask=np.array([False, True, True]), k=2) == [20, 30]
    assert compute_recall_at_k([10, 30], [10, 20], k=2) == pytest.approx(0.5)
    assert compute_recall_at_k([10, 30], [], k=2) is None
    assert ScenarioMetrics(scenario="field", supported=False, selectivity=None).recall_at_10 is None
    with pytest.raises(ValueError, match="nonempty"):
        ScenarioMetrics(scenario="empty", selectivity=0, recall_at_10=1)

    sim = simulate_quantization_recall_offline(n_docs=500, n_queries=10, dim=64, seed=42)
    assert sim["4bit_raw_os4"] >= sim["1bit_raw_os4"]
