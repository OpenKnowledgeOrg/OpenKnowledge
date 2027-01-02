"""Behavioral tests for Workstream A Stage-2 semantic rescoring and CosineReference calibration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from openknowledge_core.embedding_runs.models import GRANITE_R2_V1
from openknowledge_core.embedding_runs.shards import clean_text, render
from services.graph.scoring.models import PaperSignalInput
from services.graph.scoring.signals import RelevanceSignalProvider
from tests.search_quality.semantic import (
    RESCORE_VARIANTS,
    Candidate,
    QueryPool,
    StopGateThresholds,
    build_synthetic_benchmark,
    calibrate_cosine_references,
    center_vectors,
    decode_int8_b64,
    encode_int8_b64,
    estimate_corpus_mean,
    evaluate_pools,
    evaluate_stop_gate,
    load_pools,
    ndcg_at_k,
    prepare_query_text,
    save_pools,
)


def test_prepare_query_text_matches_granite_r2_v1_cleaning() -> None:
    raw = "  Graph   neural\tnetworks  .|\n"
    expected = render(GRANITE_R2_V1, clean_text(raw), "")
    assert prepare_query_text(raw) == expected == "Graph neural networks"


def test_ndcg_at_k_exact_and_edge_cases() -> None:
    grades = {"1": 2, "2": 1, "3": 0}
    assert ndcg_at_k([1, 2, 3], grades, k=10) == pytest.approx(1.0)
    # Reversed order lowers nDCG.
    reversed_score = ndcg_at_k([3, 2, 1], grades, k=10)
    expected_idcg = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_dcg = 1.0 / math.log2(3) + 3.0 / math.log2(4)
    assert reversed_score == pytest.approx(expected_dcg / expected_idcg)
    assert ndcg_at_k([3], {"3": 0}, k=10) == 0.0


def test_int8_roundtrip_and_corpus_centering_skip_zero_vectors() -> None:
    vec = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32) * 6.0
    b64, scale = encode_int8_b64(vec)
    restored = decode_int8_b64(b64, scale, dim=4)
    assert np.linalg.norm(restored) == pytest.approx(1.0, abs=1e-4)
    assert float(restored @ np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)) > 0.999

    rows = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],  # Zero vector must not dilute the mean.
        ],
        dtype=np.float32,
    )
    mean = estimate_corpus_mean(rows)
    assert mean.tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0])
    centered = center_vectors(rows, mean)
    assert np.linalg.norm(centered[0]) == pytest.approx(1.0, abs=1e-5)
    assert float(centered[0] @ centered[1]) == pytest.approx(-1.0, abs=1e-5)
    assert centered[2].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_synthetic_stage2_benchmark_improves_ndcg_and_calibrates_ok_score(tmp_path: Path) -> None:
    pools, judgments, corpus_mean, med_cos = build_synthetic_benchmark(
        seed=20270101, bm25_k=80, citation_k=20
    )
    # Synthetic fixture reproduces Granite R2's ~0.69 median random cosine.
    assert 0.65 <= med_cos <= 0.73

    # Round-trip JSONL persistence.
    pools_file = tmp_path / "pools.jsonl"
    save_pools(pools, pools_file)
    reloaded = load_pools(pools_file)
    assert len(reloaded) == len(pools)

    reports = evaluate_pools(reloaded, judgments, corpus_mean=corpus_mean)
    by_name = {r.variant: r for r in reports}
    assert set(by_name) == set(RESCORE_VARIANTS)

    bm25_en = by_name["bm25"].slices["topic_english"]
    rrf_cit_en = by_name["rrf_centered_cit"].slices["topic_english"]
    assert bm25_en.ndcg10 is not None and rrf_cit_en.ndcg10 is not None
    assert rrf_cit_en.ndcg10 > bm25_en.ndcg10 + 0.03
    assert rrf_cit_en.p10 is not None and bm25_en.p10 is not None
    assert rrf_cit_en.p10 > bm25_en.p10 + 0.10
    assert rrf_cit_en.cand_recall is not None and bm25_en.cand_recall is not None
    assert rrf_cit_en.cand_recall > bm25_en.cand_recall
    assert by_name["rrf_centered_cit"].stop_gate.passed

    # Calibrate OK-Score CosineReference for both pair kinds and modes.
    calibrations = calibrate_cosine_references(reloaded, judgments, corpus_mean=corpus_mean)
    assert {(c.pair_kind, c.mode) for c in calibrations} == {
        ("query_paper", "raw"),
        ("paper_paper", "raw"),
        ("query_paper", "corpus_centered"),
        ("paper_paper", "corpus_centered"),
    }
    qp_raw = next(c for c in calibrations if c.pair_kind == "query_paper" and c.mode == "raw")
    provider = RelevanceSignalProvider(
        bm25_weight=0.0, semantic_weight=1.0, cosine_reference=qp_raw.reference
    )
    readings = provider.compute(
        [
            PaperSignalInput(corpusid="1", semantic_cosine=qp_raw.reference.floor),
            PaperSignalInput(corpusid="2", semantic_cosine=qp_raw.reference.ceiling),
        ],
        [],
        reference_year=2027,
    )
    assert readings["1"].available and readings["1"].normalized == pytest.approx(0.0)
    assert readings["2"].available and readings["2"].normalized == pytest.approx(1.0)


def test_short_topic_results_and_missing_safety_slices() -> None:
    pool = QueryPool(
        q="topic", kind="topic", query_vector=[1.0], candidates=[Candidate(corpusid=1)]
    )
    baseline, variant = evaluate_pools(
        [pool],
        {"topic": {"1": 2}},
        variants=["bm25", "rrf_raw"],
        thresholds=StopGateThresholds(min_topic_ndcg_gain=0),
    )
    topic = baseline.slices["topic_english"]
    assert topic.p10 == 0.1 and topic.grade10 == 0.2
    assert not variant.stop_gate.passed
    assert "missing known-item hit@1" in variant.stop_gate.reasons
    assert "missing judged non-English topic slice" in variant.stop_gate.reasons


def test_stop_gate_rejects_slow_or_regressing_variant() -> None:
    pools, judgments, corpus_mean, _ = build_synthetic_benchmark(
        seed=20270101, bm25_k=60, citation_k=10
    )
    reports = evaluate_pools(pools, judgments, corpus_mean=corpus_mean)
    by_name = {r.variant: r for r in reports}
    strict_latency = StopGateThresholds(max_stage2_p95_ms=50.0)
    decision = evaluate_stop_gate(
        "rrf_centered_cit",
        by_name["rrf_centered_cit"].slices,
        by_name["bm25"].slices,
        by_name["rrf_centered_cit"].latency,
        thresholds=strict_latency,
    )
    assert not decision.passed
    assert any("stage2 p95 overhead" in reason for reason in decision.reasons)

    # Centered variants must refuse when no explicit immutable corpus_mean is supplied.
    with pytest.raises(ValueError, match="explicit immutable corpus_mean"):
        evaluate_pools(pools, judgments, corpus_mean=None)
