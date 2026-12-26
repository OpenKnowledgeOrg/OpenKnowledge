"""Tests for core duplicate quality gate, subset selection, and Batch GCS orchestration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing
import signal
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates import (
    DetectBatch,
    DetectCandidateCounts,
    DetectDuplicates,
    DetectionRefused,
    DetectJob,
    DetectOptions,
    DetectResult,
    DetectSubsetInfo,
    DetectTelemetry,
    DuplicateBatchDetection,
    ExportFile,
    ExportManifest,
    select_subset_parts,
)
from openknowledge_core.duplicates.progress import DetectionJournal
from openknowledge_core.duplicates.quality_gate import GateConfig, apply_gate, final_audit
from openknowledge_core.ingestion.errors import StoreUnavailable
from openknowledge_core.ingestion.models import StoredObject
from tests.fakes.ports import PRODUCER, FakeStore, crc32c_b64


def _base_paper(cid: int) -> dict[str, Any]:
    return {
        "corpusid": cid,
        "title": f"Paper {cid}",
        "tn": f"paper {cid}",
        "authors": ["John Smith"],
        "year": 2020,
        "venue": "Journal",
        "journal_name": "Journal",
        "journal_volume": "1",
        "journal_pages": "1-10",
        "doi": "",
        "arxiv": "",
        "pmid": "",
        "mag": "",
        "work_id": None,
        "id_types": [],
        "citationcount": 5,
        "pubtypes": ["JournalArticle"],
        "pubdate": "2020-01-01",
    }


def _judge_rec(rec: dict[str, Any]) -> dict[str, Any]:
    return {"title": rec["title"], "authors": rec["authors"]}


_P1_CASES: list[tuple[tuple[list[str], list[str]], list[str], str]] = [
    ((["different"], []), [], "likely"),
    (([], ["unsure"]), [], "likely"),
    ((["same_record"], []), [], "sure"),
    ((["same_record"], ["same_record"]), ["different", "same_record"], "sure"),
]


@pytest.mark.parametrize(("p1_judges", "p1_human", "tier"), _P1_CASES)
def test_negative_label_blocks_listing_in_other_passes(
    tmp_path: Path,
    p1_judges: tuple[list[str], list[str]],
    p1_human: list[str],
    tier: str,
) -> None:
    papers = {i: _base_paper(i) for i in range(1, 602)}
    pairs: list[dict[str, Any]] = [
        {"cid_a": 1, "cid_b": 2, "hide_candidate": True, "primary_pass": 1},
        *(
            {"cid_a": i, "cid_b": i + 1, "hide_candidate": True, "primary_pass": 2}
            for i in (2, *range(4, 602, 2))
        ),
    ]
    cfg = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
    )
    draw = apply_gate(papers, pairs, cfg, _judge_rec)
    assert not draw["strata"]["P1"]["sample_large_enough"]
    assert draw["strata"]["P2"]["sample_large_enough"]

    qids = {
        frozenset((it["paper_a"]["corpusid"], it["paper_b"]["corpusid"])): it["pid"]
        for it in json.loads((tmp_path / "human_items.json").read_text(encoding="utf-8"))
    }
    p1 = qids.pop(frozenset((1, 2)))
    files = [tmp_path / name for name in ("first.jsonl", "second.jsonl", "human.jsonl")]
    for path, key, labels in zip(files, ("qid", "qid", "pid"), (*p1_judges, p1_human), strict=True):
        rows = [{key: q, "label": "same_record"} for q in qids.values()] + [
            {key: p1, "label": x} for x in labels
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    reviewed_cfg = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
        judgments=(files[0], files[1]),
        human_answers=files[2],
    )
    report = apply_gate(papers, pairs, reviewed_cfg, _judge_rec)
    assert report["strata"]["P2"]["passed"] and not report["strata"]["P1"]["passed"]
    assert pairs[1]["tier"] == tier and pairs[2]["tier"] == "sure"


def test_release_cannot_borrow_precision_from_quarantined_family(tmp_path: Path) -> None:
    papers = {i: _base_paper(i) for i in range(1, 226)}
    for i in range(1, 26):
        papers[i].update(doi="10.1000/many", work_id=55)
    edges = [(i, j) for i in range(1, 26) for j in range(i + 1, 26)]
    edges += [(i, i + 1) for i in range(26, 226, 2)]
    pairs = [{"cid_a": i, "cid_b": j, "hide_candidate": True, "primary_pass": 1} for i, j in edges]
    history = tmp_path / "history"
    history.write_text("corpusid:9999\n", encoding="utf-8")
    cfg = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
        release_exclusions=history,
    )
    draw = apply_gate(papers, pairs, cfg, _judge_rec)["strata"]["P1"]
    ids = [
        it["pid"] for it in json.loads((tmp_path / "human_items.json").read_text(encoding="utf-8"))
    ]
    assert len(ids) == 300 and not draw["sample_large_enough"]
    files = [tmp_path / name for name in ("a", "b", "human")]
    for path, key in zip(files, ("qid", "qid", "pid"), strict=True):
        path.write_text(
            "".join(json.dumps({key: q, "label": "same_record"}) + "\n" for q in ids),
            encoding="utf-8",
        )
    reviewed = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
        release_exclusions=history,
        judgments=(files[0], files[1]),
        human_answers=files[2],
    )
    result = apply_gate(papers, pairs, reviewed, _judge_rec)["strata"]["P1"]
    assert result["lower95"] > 0.98 and not result["passed"]
    assert result["eligible_components"] == draw["eligible_components"] <= 100
    assert all(pair["tier"] == "likely" for pair in pairs)


def test_final_audit_samples_actual_hides_and_binds_decisions(tmp_path: Path) -> None:
    papers = {i: _base_paper(i) for i in range(1, 604)}
    cfg = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
    )
    rows = [
        {"corpusid": i, "record_keep": i + i % 2, "is_hidden": bool(i % 2)} for i in range(1, 603)
    ]

    def draw() -> dict[tuple[int, int], str]:
        report = final_audit(papers, rows, cfg)
        items = json.loads((tmp_path / "final_items.json").read_text(encoding="utf-8"))
        assert report["independent_review_required"] and len(items) == 300
        assert all(it["reveal"] is None for it in items)
        return {
            (
                min(it["paper_a"]["corpusid"], it["paper_b"]["corpusid"]),
                max(it["paper_a"]["corpusid"], it["paper_b"]["corpusid"]),
            ): it["pid"]
            for it in items
        }

    first = draw()
    assert first == draw()
    rows[0]["record_keep"] = 4
    assert set(first.values()).isdisjoint(draw().values())


def test_command_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        DetectDuplicates(input_dir=tmp_path)
    with pytest.raises(ValidationError, match="exactly one"):
        DetectDuplicates(input_dir=tmp_path, output_dir=tmp_path, check_sample=True)
    with pytest.raises(ValidationError, match="manifest-sha256"):
        DetectDuplicates(input_dir=tmp_path, output_dir=tmp_path, human_answers=tmp_path / "a")
    with pytest.raises(ValidationError, match="check-sample"):
        DetectDuplicates(
            input_dir=tmp_path, check_sample=True, prev_groups=tmp_path / "prev.parquet"
        )
    with pytest.raises(ValidationError, match="max-papers-parts"):
        DetectDuplicates(
            input_dir=tmp_path,
            output_dir=tmp_path,
            max_papers_parts=2,
            release_exclusions=tmp_path / "ex.txt",
        )


def _seed_store_export(store: FakeStore, export_id: str = "20261207") -> tuple[str, ExportManifest]:
    bucket = "curated"

    def put_part(name: str, payload: bytes, rows: int, start: int, stop: int) -> ExportFile:
        path = ObjectPath.under(bucket, "duplicates/input", export_id, name)
        generation = store.put(path, payload)
        return ExportFile(
            name=name,
            rows=rows,
            size=len(payload),
            crc32c=crc32c_b64(payload),
            generation=generation,
            key_start=start,
            key_stop=stop,
        )

    files = {
        "papers": (
            put_part("papers/part-00000.parquet", b"P0", 10, 0, 100),
            put_part("papers/part-00001.parquet", b"P1", 10, 100, 200),
        ),
        "xwalk": (
            put_part("xwalk/part-00000.parquet", b"X0", 5, 0, 100),
            put_part("xwalk/part-00001.parquet", b"X1", 5, 100, 200),
        ),
        "abstracts": (
            put_part("abstracts/part-00000.parquet", b"A0", 5, 0, 100),
            put_part("abstracts/part-00001.parquet", b"A1", 5, 100, 200),
        ),
        "openalex_works": (put_part("openalex_works/part-00000.parquet", b"O0", 8, 0, 500),),
    }
    now = datetime(2026, 12, 7, tzinfo=UTC)
    manifest = ExportManifest(
        export_id=export_id,
        started_at=now,
        finished_at=now,
        producer=PRODUCER,
        releases={
            "papers": "2026-12-01",
            "paper_xwalk": "2026-12-01",
            "paper_xwalk@openalex_works": "2026-11-01",
            "paper_abstract_best": "2026-12-01",
            "paper_abstract_best@openalex_works": "2026-11-01",
            "openalex_works": "2026-11-01",
        },
        behind_papers=(),
        rows={"papers": 20, "xwalk": 10, "abstracts": 10, "openalex_works": 8},
        files=files,
    )
    raw = manifest.model_dump_json(indent=2).encode()
    store.put(ObjectPath.under(bucket, "duplicates/input", export_id, "manifest.json"), raw)
    return hashlib.sha256(raw).hexdigest(), manifest


class _FakeDetector:
    def __init__(self) -> None:
        self.calls: list[DetectOptions] = []
        self.staged_files: list[str] = []

    async def detect(self, options: DetectOptions) -> DetectResult:
        self.calls.append(options)
        self.staged_files = sorted(
            str(p.relative_to(options.input_dir)) for p in options.input_dir.rglob("*.parquet")
        )
        subset = options.max_papers_parts is not None
        telemetry = DetectTelemetry(
            phases_seconds={"verify_export": 0.01, "stage_papers": 0.02, "total": 0.03},
            peak_rss_bytes=1_000_000,
            duckdb_spill_peak_bytes=0,
            duckdb_spill_end_bytes=0,
            candidate_counts=DetectCandidateCounts(
                papers_loaded=10 if subset else 20,
                candidate_papers=2,
                candidate_pairs_bound=1,
                candidate_pairs=1,
                scored_pairs=1,
                p5_lsh_filtered=0,
            ),
            subset=DetectSubsetInfo(
                enabled=subset,
                max_papers_parts=options.max_papers_parts,
                papers_parts_used=1 if subset else 2,
                papers_parts_total=2,
                manifest_papers_total=20,
                subset_papers=10 if subset else 20,
                corpus_scale_factor=2.0 if subset else None,
            ),
        )
        if not options.check_sample and options.output_dir is not None:
            (options.output_dir / "pairs_all.parquet").write_bytes(b"PAR1")
            (options.output_dir / "counts.json").write_text(
                json.dumps({"build_id": 20261207, "telemetry": telemetry.model_dump(mode="json")}),
                encoding="utf-8",
            )
        return DetectResult(
            export_id="20261207",
            rule_version=options.rule_version,
            check_sample=options.check_sample,
            subset_mode=subset,
            papers_parts_used=1 if subset else 2,
            papers_parts_total=2,
            papers=10 if subset else 20,
            scored_pairs=1,
            filtered_lsh_non_matches=0,
            wall_seconds=0.03,
            peak_rss_bytes=1_000_000,
            duckdb_spill_peak_bytes=0,
            output_dir=str(options.output_dir) if options.output_dir else None,
            telemetry=telemetry,
        )


def test_select_subset_parts_filters_overlapping_corpusid_ranges() -> None:
    store = FakeStore()
    _, manifest = _seed_store_export(store)
    selected = select_subset_parts(manifest, 1)
    assert [p.name for p in selected["papers"]] == ["papers/part-00000.parquet"]
    assert [p.name for p in selected["xwalk"]] == ["xwalk/part-00000.parquet"]
    assert [p.name for p in selected["abstracts"]] == ["abstracts/part-00000.parquet"]
    assert [p.name for p in selected["openalex_works"]] == ["openalex_works/part-00000.parquet"]


async def test_batch_detection_subset_reads_input_only_and_writes_output() -> None:
    store = FakeStore()
    pin, _ = _seed_store_export(store)
    before_inputs = {
        k: v for k, v in store.objects.items() if k.startswith("gs://curated/duplicates/input/")
    }
    detector = _FakeDetector()
    service = DuplicateBatchDetection(store=store, detector=detector, retry_delays=(0.0,))
    result = await service.run(
        DetectBatch(
            bucket="curated",
            export_id="20261207",
            manifest_sha256=pin,
            max_papers_parts=1,
            output_tag="subset-1p",
        )
    )
    # Only subset parts were downloaded!
    assert detector.staged_files == [
        "abstracts/part-00000.parquet",
        "openalex_works/part-00000.parquet",
        "papers/part-00000.parquet",
        "xwalk/part-00000.parquet",
    ]
    assert detector.calls[0].manifest_sha256 == pin
    # duplicates/input/ is completely untouched.
    after_inputs = {
        k: v for k, v in store.objects.items() if k.startswith("gs://curated/duplicates/input/")
    }
    assert after_inputs == before_inputs
    # Outputs live strictly under duplicates/output/20261207/subset-1p/, counts.json last.
    assert result.uploaded == (
        "duplicates/output/20261207/subset-1p/pairs_all.parquet",
        "duplicates/output/20261207/subset-1p/counts.json",
    )
    assert result.counts_object == ObjectPath(
        bucket="curated", name="duplicates/output/20261207/subset-1p/counts.json"
    )
    assert result.counts_object is not None
    uploaded_counts = json.loads(store.data(result.counts_object))
    assert uploaded_counts["telemetry"]["downloaded_parts"] == 4
    assert "download" in uploaded_counts["telemetry"]["phases_seconds"]
    assert "upload" in uploaded_counts["telemetry"]["phases_seconds"]


async def test_batch_detection_refuses_bad_manifest_pin_and_missing_manifest() -> None:
    store = FakeStore()
    detector = _FakeDetector()
    service = DuplicateBatchDetection(store=store, detector=detector, retry_delays=(0.0,))
    with pytest.raises(DetectionRefused, match="does not exist"):
        await service.run(DetectBatch(bucket="curated", export_id="20261207"))
    _seed_store_export(store)
    with pytest.raises(DetectionRefused, match="does not match pin"):
        await service.run(
            DetectBatch(bucket="curated", export_id="20261207", manifest_sha256="0" * 64)
        )
    assert not detector.calls


def test_apply_gate_negative_paths_disagreement_human_different_and_missing(
    tmp_path: Path,
) -> None:
    """Verify apply_gate (wrapping apply_gate_streaming) enforces judge disagreement & missing."""
    papers = {i: _base_paper(i) for i in range(1, 603)}
    pairs: list[dict[str, Any]] = [
        {"cid_a": i, "cid_b": i + 1, "hide_candidate": True, "primary_pass": 1}
        for i in range(1, 601, 2)
    ]
    cfg = GateConfig(
        output_dir=tmp_path,
        build_id=20261207,
        rule_version="v2.2",
        sample_seed=20261207,
        manifest_sha256="a" * 64,
    )
    apply_gate(papers, pairs, cfg, _judge_rec)
    ids = [
        it["pid"] for it in json.loads((tmp_path / "human_items.json").read_text(encoding="utf-8"))
    ]
    assert len(ids) == 300

    j1, j2, hum = tmp_path / "j1.jsonl", tmp_path / "j2.jsonl", tmp_path / "h.jsonl"
    # Case 1: Judge disagreement on one pair -> recorded as disagreement and lowers Wilson bound
    j1.write_text(
        "".join(json.dumps({"qid": q, "label": "same_record"}) + "\n" for q in ids),
        encoding="utf-8",
    )
    j2.write_text(
        "".join(
            json.dumps({"qid": q, "label": "different" if idx == 0 else "same_record"}) + "\n"
            for idx, q in enumerate(ids)
        ),
        encoding="utf-8",
    )
    hum.write_text(
        "".join(json.dumps({"pid": q, "label": "same_record"}) + "\n" for q in ids),
        encoding="utf-8",
    )
    rep_disagree = apply_gate(
        papers,
        pairs,
        GateConfig(
            output_dir=tmp_path,
            build_id=20261207,
            rule_version="v2.2",
            sample_seed=20261207,
            manifest_sha256="a" * 64,
            judgments=(j1, j2),
            human_answers=hum,
        ),
        _judge_rec,
    )
    assert rep_disagree["strata"]["P1"]["disagreements"] == 1
    assert rep_disagree["strata"]["P1"]["same_record"] == 299

    # Case 2: Missing one human answer -> stratum cannot pass even when judges agree 100%
    j2.write_text(
        "".join(json.dumps({"qid": q, "label": "same_record"}) + "\n" for q in ids),
        encoding="utf-8",
    )
    hum.write_text(
        "".join(json.dumps({"pid": q, "label": "same_record"}) + "\n" for q in ids[:-1]),
        encoding="utf-8",
    )
    rep_missing = apply_gate(
        papers,
        pairs,
        GateConfig(
            output_dir=tmp_path,
            build_id=20261207,
            rule_version="v2.2",
            sample_seed=20261207,
            manifest_sha256="a" * 64,
            judgments=(j1, j2),
            human_answers=hum,
        ),
        _judge_rec,
    )
    assert rep_missing["strata"]["P1"]["passed"] is False
    assert all(p["tier"] == "likely" for p in pairs)

    # Case 3: Human marks one pair 'different' -> human_non_matches == 1 & pair stays likely
    hum.write_text(
        "".join(
            json.dumps({"pid": q, "label": "different" if idx == 0 else "same_record"}) + "\n"
            for idx, q in enumerate(ids)
        ),
        encoding="utf-8",
    )
    rep_human_diff = apply_gate(
        papers,
        pairs,
        GateConfig(
            output_dir=tmp_path,
            build_id=20261207,
            rule_version="v2.2",
            sample_seed=20261207,
            manifest_sha256="a" * 64,
            judgments=(j1, j2),
            human_answers=hum,
        ),
        _judge_rec,
    )
    assert rep_human_diff["strata"]["P1"]["human_non_matches"] == 1
    assert rep_human_diff["strata"]["P1"]["passed"] is True
    assert sum(1 for p in pairs if p["tier"] == "likely") == 1
    assert sum(1 for p in pairs if p["tier"] == "sure") == 299


def test_non_full_modes_isolate_default_output_paths() -> None:
    digest = "sha256:" + "a" * 64
    full_cmd = DetectBatch(bucket="curated", export_id="20261207")
    sub_cmd = DetectBatch(bucket="curated", export_id="20261207", max_papers_parts=2)
    sample_cmd = DetectBatch(bucket="curated", export_id="20261207", sample_only=True)
    both_cmd = DetectBatch(
        bucket="curated", export_id="20261207", max_papers_parts=2, sample_only=True
    )
    explicit_cmd = DetectBatch(
        bucket="curated", export_id="20261207", max_papers_parts=2, output_tag="custom-tag"
    )

    assert full_cmd.paths.output("counts.json").name == "duplicates/output/20261207/counts.json"
    assert (
        sub_cmd.paths.output("counts.json").name
        == "duplicates/output/20261207/subset-2/counts.json"
    )
    assert (
        sample_cmd.paths.output("counts.json").name
        == "duplicates/output/20261207/sample-only/counts.json"
    )
    assert (
        both_cmd.paths.output("counts.json").name
        == "duplicates/output/20261207/subset-2-sample-only/counts.json"
    )
    assert (
        explicit_cmd.paths.output("counts.json").name
        == "duplicates/output/20261207/custom-tag/counts.json"
    )

    full_job = DetectJob(bucket="curated", export_id="20261207", image_digest=digest)
    sub_job = DetectJob(
        bucket="curated", export_id="20261207", image_digest=digest, max_papers_parts=4
    )
    sample_job = DetectJob(
        bucket="curated", export_id="20261207", image_digest=digest, sample_only=True
    )
    assert full_job.effective_output_tag is None
    assert sub_job.effective_output_tag == "subset-4"
    assert sample_job.effective_output_tag == "sample-only"
    assert (
        sub_job.paths.output("counts.json").name
        == "duplicates/output/20261207/subset-4/counts.json"
    )


async def test_partial_results_and_reruns_do_not_clobber_completed_outputs() -> None:
    store = FakeStore()
    pin, _ = _seed_store_export(store)
    full_counts = ObjectPath.under("curated", "duplicates/output", "20261207", "counts.json")
    full_groups = ObjectPath.under(
        "curated", "duplicates/output", "20261207", "paper_groups.parquet"
    )
    store.put(full_counts, b'{"full": true}')
    store.put(full_groups, b"FULL_PARQUET")

    detector = _FakeDetector()
    service = DuplicateBatchDetection(store=store, detector=detector, retry_delays=(0.0,))

    # Subset and sample-only runs without --output-tag isolate themselves away from full output
    sub_res = await service.run(
        DetectBatch(bucket="curated", export_id="20261207", manifest_sha256=pin, max_papers_parts=1)
    )
    assert sub_res.counts_object == ObjectPath(
        bucket="curated", name="duplicates/output/20261207/subset-1/counts.json"
    )
    sample_res = await service.run(
        DetectBatch(bucket="curated", export_id="20261207", manifest_sha256=pin, sample_only=True)
    )
    assert sample_res.counts_object == ObjectPath(
        bucket="curated", name="duplicates/output/20261207/sample-only/counts.json"
    )
    assert sample_res.counts_object is not None
    sample_counts_body = json.loads(store.data(sample_res.counts_object))
    assert sample_counts_body["release_ready"] is False

    # Full run artifacts remain completely untouched!
    assert store.data(full_counts) == b'{"full": true}'
    assert store.data(full_groups) == b"FULL_PARQUET"

    with pytest.raises(DetectionRefused, match="fresh --output-tag"):
        await service.run(DetectBatch(bucket="curated", export_id="20261207", manifest_sha256=pin))
    assert store.data(full_counts) == b'{"full": true}'
    assert store.data(full_groups) == b"FULL_PARQUET"

    race = DetectBatch(bucket="curated", export_id="20261207", output_tag="race")
    store.appears_before_create[str(race.paths.output("attempt.json"))] = b"other"
    with pytest.raises(DetectionRefused, match="already claimed"):
        await service.run(race)
    assert await store.stat(race.paths.output("counts.json")) is None
    assert await store.stat(race.paths.output("pairs_all.parquet")) is None


async def test_final_claim_survives_lost_create_response() -> None:
    class LostResponse(FakeStore):
        async def create(
            self, path: ObjectPath, data: bytes, *, content_type: str
        ) -> StoredObject | None:
            result = await super().create(path, data, content_type=content_type)
            if result and path.name.endswith("/attempt.json"):
                raise StoreUnavailable("response lost")
            return result

    store = LostResponse()
    _seed_store_export(store)
    command = DetectBatch(bucket="curated", export_id="20261207", max_papers_parts=1)
    service = DuplicateBatchDetection(store=store, detector=_FakeDetector(), retry_delays=(0,))
    await service.run(command)
    assert (
        json.loads(store.data(command.paths.output("counts.json")))["attempt"]
        == json.loads(store.data(command.paths.output("attempt.json")))["attempt"]
    )


async def test_failed_detector_keeps_only_partial_results() -> None:
    store = FakeStore()
    pin, _ = _seed_store_export(store)

    class Interrupted(_FakeDetector):
        async def detect(self, options: DetectOptions) -> DetectResult:
            assert options.progress and options.temp_dir
            path = options.temp_dir / "p1.parquet"
            path.write_bytes(b"partial pairs")
            await asyncio.to_thread(options.progress, "p1", 3, path)
            raise RuntimeError("interrupted")

    command = DetectBatch(bucket="curated", export_id="20261207", max_papers_parts=1)
    service = DuplicateBatchDetection(store=store, detector=Interrupted(), retry_delays=())
    with pytest.raises(RuntimeError, match="interrupted"):
        await service.run(command)
    objects = await store.list_objects(command.paths.output("partial"))
    assert len(objects) == 2
    progress = json.loads(
        store.data(next(o.ref.path for o in objects if o.ref.path.name.endswith(".json")))
    )
    assert progress["manifest_sha256"] == pin and progress["release_ready"] is False
    saved, ended = progress["events"][-2:]
    assert saved["rows"] == 3 and saved["sha256"] == hashlib.sha256(b"partial pairs").hexdigest()
    assert ended["phase"] == progress["status"] == "failed"
    assert progress["error"]["message"] == "interrupted"
    assert "in detect" in progress["error"]["traceback"]
    assert await store.stat(command.paths.output("counts.json")) is None
    assert await store.stat(command.paths.output("attempt.json")) is None


async def test_failed_diagnostics_do_not_block_final_outputs() -> None:
    class UnavailableDiagnostics(FakeStore):
        async def replace_file(
            self, path: ObjectPath, file: Path, *, content_type: str
        ) -> StoredObject:
            if file.name == "p1.parquet" or (
                file.name == "progress.json"
                and json.loads(await asyncio.to_thread(file.read_text))["status"] == "running"
            ):
                raise StoreUnavailable("diagnostics offline")
            return await super().replace_file(path, file, content_type=content_type)

    class Detector(_FakeDetector):
        async def detect(self, options: DetectOptions) -> DetectResult:
            assert options.progress and options.temp_dir
            path = options.temp_dir / "p1.parquet"
            path.write_bytes(b"partial pairs")
            await asyncio.to_thread(options.progress, "p1", 3, path)
            return await super().detect(options)

    store = UnavailableDiagnostics()
    _seed_store_export(store)
    command = DetectBatch(bucket="curated", export_id="20261207")
    await DuplicateBatchDetection(store=store, detector=Detector(), retry_delays=()).run(command)
    attempt = json.loads(store.data(command.paths.output("counts.json")))["attempt"]
    journal = json.loads(store.data(command.paths.output("partial", attempt, "progress.json")))
    assert journal["status"] == "completed"
    assert any(e.get("missing_file") == "p1.parquet" for e in journal["events"])


def _stop_during_detection(root: Path) -> None:
    async def run() -> None:
        command = DetectBatch(bucket="curated", export_id="20261207")
        async with DetectionJournal(FakeStore(), command, "a" * 64, root, ()) as journal:
            await journal.save("download")
            signal.raise_signal(signal.SIGTERM)
            await asyncio.sleep(10)

    asyncio.run(run())


def test_sigterm_saves_progress_and_exits(tmp_path: Path) -> None:
    worker = multiprocessing.get_context("spawn").Process(
        target=_stop_during_detection, args=(tmp_path,)
    )
    worker.start()
    worker.join(timeout=15)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 143
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "terminated"
