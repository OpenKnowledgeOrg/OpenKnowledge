"""Tests for the strictly audit-gated DuplicatePublishService."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_core.duplicates import (
    DuplicatePublishService,
    PublishDuplicates,
    PublishedTable,
    PublishPlan,
    PublishRefused,
)
from openknowledge_core.duplicates.quality_gate import final_sample, read_labels_from_text


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_fixture(
    root: Path,
    *,
    export_id: str = "20261207",
    rule_version: str = "v2.2",
    manifest_sha256: str = "a" * 64,
    decision_sha256: str | None = None,
    exclusions_sha256: str | None = "c" * 64,
    gate_exclusions_sha256: str | None = "c" * 64,
    groups_rows: int = 400,
    links_rows: int = 4,
    flags_rows: int = 2,
    hidden_records: int = 200,
    approved_hide_passes: list[str] | None = None,
    counts_passed_passes: dict[str, bool] | None = None,
    stage1_passed: bool = True,
    stage2_passed: bool = True,
    subset_mode: bool = False,
    release_ready: bool | None = True,
    final_sampled: int | None = None,
    final_non_matches: int = 0,
    final_answered: int | None = None,
    include_final_items_sha: bool = True,
    sample_seed: int = 20261207,
    answers_filename: str = "final_answers.jsonl",
    repeat_first_pair: bool = False,
    forge_first_item: bool = False,
    cid_offset: int = 0,
    reverse_rows: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    approved = ["P1"] if approved_hide_passes is None else approved_hide_passes
    strata_map = {"P1": True, "P2": False} if counts_passed_passes is None else counts_passed_passes

    # Record 1 stands alone; each hidden record 2i is kept as 2i + 1.
    hidden = [(2 * i + cid_offset, 2 * i + 1 + cid_offset) for i in range(1, hidden_records + 1)]
    rows = [(1, 1)] + [row for cid, keep in hidden for row in ((cid, keep), (keep, keep))]
    if reverse_rows:
        rows.reverse()
    groups = pa.table(  # pyright: ignore[reportUnknownMemberType]
        {
            "corpusid": [cid for cid, _ in rows],
            "record_keep": [keep for _, keep in rows],
            "is_hidden": [cid != keep for cid, keep in rows],
        }
    )
    pq.write_table(groups, root / "paper_groups.parquet")  # pyright: ignore[reportUnknownMemberType]
    output_sha256 = {"paper_groups.parquet": _sha256(root / "paper_groups.parquet")}
    for name in ("paper_links.parquet", "paper_flags.parquet"):
        path = root / name
        path.write_bytes(b"PAR1xxxx" + name.encode() + b"PAR1")
        output_sha256[name] = _sha256(path)

    drawn_sha256, drawn = final_sample(
        hidden, manifest_sha256=manifest_sha256, rule_version=rule_version, sample_seed=sample_seed
    )
    decision_sha256 = decision_sha256 or drawn_sha256
    effective_sampled = min(300, hidden_records) if final_sampled is None else final_sampled
    answers_sha: str | None = None
    if hidden_records > 0:
        items: list[dict[str, Any]] = [
            {
                "idx": idx,
                "pid": pid,
                "bucket": "final",
                "reveal": None,
                "paper_a": {"corpusid": a},
                "paper_b": {"corpusid": b},
            }
            for idx, (pid, a, b) in enumerate(drawn[:effective_sampled], 1)
        ]
        if repeat_first_pair:
            first = items[0]
            items[-1] = {**first, "paper_a": first["paper_b"], "paper_b": first["paper_a"]}
        if forge_first_item:
            # Bound to the decision digest like a real pid, but 1000 is no hidden record.
            seed = f"final-v1/{manifest_sha256}/{rule_version}/{sample_seed}"
            rank = hashlib.sha256(f"{seed}/1000/1001".encode()).digest()
            pid = hashlib.sha256(bytes.fromhex(decision_sha256) + rank).hexdigest()[:24]
            items[0] |= {"pid": pid, "paper_a": {"corpusid": 1000}, "paper_b": {"corpusid": 1001}}
        pids = [item["pid"] for item in items]
        final_items_path = root / "final_items.json"
        final_items_path.write_text(json.dumps(items), encoding="utf-8")
        if include_final_items_sha:
            output_sha256["final_items.json"] = _sha256(final_items_path)

        total_answered = len(items) if final_answered is None else final_answered
        answer_lines: list[str] = []
        for idx in range(total_answered):
            label = "different" if idx < final_non_matches else "same_record"
            answer_lines.append(json.dumps({"pid": pids[idx], "label": label}))
        answers_path = root / answers_filename
        answers_path.write_text("\n".join(answer_lines) + "\n", encoding="utf-8")
        answers_sha = _sha256(answers_path)

    counts: dict[str, Any] = {
        "build_id": int(export_id),
        "rule_version": rule_version,
        "output_sha256": output_sha256,
        "export": {
            "export_id": export_id,
            "manifest_sha256": manifest_sha256,
            "subset_mode": subset_mode,
        },
        "groups": {
            "paper_groups_rows": groups_rows,
            "hidden_records": hidden_records,
        },
        "links": {
            "bidirectional_rows": links_rows,
        },
        "flags": {
            "total_rows": flags_rows,
        },
        "quality_gate": {
            "release_exclusions_sha256": exclusions_sha256,
            "sample_seed": sample_seed,
            "strata": {k: {"passed": v} for k, v in strata_map.items()},
            "final_audit": {
                "decision_sha256": decision_sha256,
                "sampled": effective_sampled if hidden_records > 0 else 0,
                "independent_review_required": hidden_records > 0,
            },
        },
    }
    if release_ready is not None:
        counts["release_ready"] = release_ready
    (root / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

    gate_report: dict[str, Any] = {
        "export_id": export_id,
        "build_id": int(export_id),
        "rule_version": rule_version,
        "manifest_sha256": manifest_sha256,
        "stage1_passed": stage1_passed,
        "stage2_passed": stage2_passed,
        "approved_hide_passes": approved,
        "decision_sha256": decision_sha256 if hidden_records > 0 else None,
        "final_audit_answers_sha256": answers_sha,
        "paper_groups_rows": groups_rows,
        "paper_links_rows": links_rows,
        "paper_flags_rows": flags_rows,
        "hidden_records": hidden_records,
        "release_exclusions_sha256": gate_exclusions_sha256,
    }
    (root / "gate_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    return root


class _FakePublisher:
    def __init__(self) -> None:
        self.plans: list[PublishPlan] = []

    async def publish(self, plan: PublishPlan) -> tuple[PublishedTable, ...]:
        self.plans.append(plan)
        return tuple(
            PublishedTable(
                table=spec.table,
                staging_table=f"{spec.staging_prefix}_attempt",
                loaded_rows=spec.expected_rows,
                live_rows=spec.expected_rows,
                table_uuid=UUID(int=idx),
                projections_materialized=spec.materialize_projections,
            )
            for idx, spec in enumerate(plan.tables, 1)
        )


async def test_publish_defaults_to_dry_run_and_never_touches_clickhouse(tmp_path: Path) -> None:
    source = _valid_fixture(tmp_path / "release")
    port = _FakePublisher()
    service = DuplicatePublishService(port)

    cmd = PublishDuplicates(source_dir=source)
    assert cmd.dry_run is True
    result = await service.publish(cmd)

    assert result.dry_run is True
    assert result.applied is False
    assert result.published == ()
    assert port.plans == []
    assert [t.table for t in result.plan.tables] == ["paper_groups", "paper_links", "paper_flags"]
    assert [t.staging_prefix for t in result.plan.tables] == [
        "paper_groups__stage_20261207",
        "paper_links__stage_20261207",
        "paper_flags__stage_20261207",
    ]
    assert result.plan.tables[0].materialize_projections == ("by_work",)


async def test_publish_apply_invokes_port_after_passing_all_gates(tmp_path: Path) -> None:
    source = _valid_fixture(tmp_path / "release")
    port = _FakePublisher()
    service = DuplicatePublishService(port)

    result = await service.publish(
        PublishDuplicates(source_dir=source, export_id="20261207", dry_run=False)
    )
    assert result.dry_run is False
    assert result.applied is True
    assert len(port.plans) == 1
    assert [p.live_rows for p in result.published] == [400, 4, 2]
    assert result.published[0].projections_materialized == ("by_work",)


async def test_publish_supports_custom_final_audit_answers_path_and_zero_hidden(
    tmp_path: Path,
) -> None:
    custom = _valid_fixture(tmp_path / "custom", answers_filename="reviewer_b.jsonl")
    service = DuplicatePublishService(_FakePublisher())
    plan = service.plan(
        PublishDuplicates(
            source_dir=custom,
            final_audit_answers=custom / "reviewer_b.jsonl",
        )
    )
    assert plan.hidden_records == 200

    # Zero hidden records needs no exclusions hash or Stage 2 final answers
    zero_hidden = _valid_fixture(
        tmp_path / "zero_hidden",
        hidden_records=0,
        approved_hide_passes=[],
        counts_passed_passes={"P1": False},
        exclusions_sha256=None,
        gate_exclusions_sha256=None,
    )
    plan_zero = service.plan(PublishDuplicates(source_dir=zero_hidden))
    assert plan_zero.hidden_records == 0

    # 188/188 cannot reach the Wilson bound, but a clean full census of the hidden records passes
    census = _valid_fixture(tmp_path / "census", hidden_records=188)
    assert service.plan(PublishDuplicates(source_dir=census)).hidden_records == 188
    assert plan.tables[0].sha256 == _sha256(custom / "paper_groups.parquet")


def test_review_lines_split_only_at_newlines() -> None:
    text = '{"pid": "p1", "label": "same_record", "note": "a\u2028b\u2029c\u0085d"}\r\n'
    text += json.dumps({"pid": "p2", "label": "different"}) + "\n"
    assert read_labels_from_text(text, {"p1", "p2"}, human=True) == {
        "p1": "same_record",
        "p2": "different",
    }


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"stage1_passed": False}, "stage1_passed is False"),
        ({"stage2_passed": False}, "stage2_passed is False"),
        ({"release_ready": False}, "release_ready must be true"),
        ({"release_ready": None}, "release_ready must be true"),
        ({"groups_rows": 0}, "paper_groups_rows must be greater than 0"),
        ({"subset_mode": True}, "subset/smoke-test"),
        (
            {"approved_hide_passes": ["P1"], "counts_passed_passes": {"P1": True, "P2": True}},
            "unapproved hiding rule",
        ),
        (
            {"approved_hide_passes": ["P1", "P2"], "counts_passed_passes": {"P1": True}},
            "approved_hide_passes did not pass",
        ),
        (
            {
                "approved_hide_passes": [],
                "counts_passed_passes": {"P1": False},
                "hidden_records": 3,
            },
            "hidden_records > 0",
        ),
        (
            {"gate_exclusions_sha256": None},
            "release_exclusions_sha256 is required",
        ),
        (
            {"gate_exclusions_sha256": "e" * 64},
            "release_exclusions_sha256 is required and must match",
        ),
        (
            {"final_answered": 199},
            "incomplete Stage 2 final audit answers",
        ),
        (
            # 199/200 -> Wilson 95% lower bound = 0.9722 < 0.98
            {"final_sampled": 200, "final_non_matches": 1},
            "Wilson 95% lower bound",
        ),
        (
            # A census with one miss falls back to Wilson: 99/100 -> 0.9455 < 0.98
            {"hidden_records": 100, "final_non_matches": 1},
            "Wilson 95% lower bound",
        ),
        ({"hidden_records": 100, "repeat_first_pair": True}, "not a distinct pair"),
        ({"forge_first_item": True}, "not a distinct pair of this build"),
        ({"hidden_records": 1, "forge_first_item": True}, "not a distinct pair of this build"),
        ({"decision_sha256": "b" * 64}, "does not match the hidden rows"),
        ({"reverse_rows": True}, "row order changed"),
    ],
)
async def test_publish_refuses_failed_gates_and_integrity_violations(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    source = _valid_fixture(tmp_path / "bad", **overrides)
    port = _FakePublisher()
    service = DuplicatePublishService(port)
    with pytest.raises(PublishRefused, match=match):
        await service.publish(PublishDuplicates(source_dir=source, dry_run=False))
    assert port.plans == []


@pytest.mark.parametrize("in_place", [False, True])
async def test_publish_redraws_the_audit_from_the_hashed_paper_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_place: bool
) -> None:
    """A swap of paper_groups.parquet after hashing cannot pass its own audit off as A's."""
    source = _valid_fixture(tmp_path / "a")
    other = _valid_fixture(tmp_path / "b", cid_offset=1000)
    counts = json.loads((source / "counts.json").read_text(encoding="utf-8"))
    other_counts = json.loads((other / "counts.json").read_text(encoding="utf-8"))
    counts["quality_gate"]["final_audit"] = other_counts["quality_gate"]["final_audit"]
    counts["output_sha256"]["final_items.json"] = other_counts["output_sha256"]["final_items.json"]
    (source / "counts.json").write_text(json.dumps(counts), encoding="utf-8")
    for name in ("final_items.json", "final_answers.jsonl", "gate_report.json"):
        (source / name).write_bytes((other / name).read_bytes())

    parquet_file = pq.ParquetFile
    groups = source / "paper_groups.parquet"

    def swapped(file: Any) -> Any:  # noqa: ANN401
        if in_place:
            with groups.open("r+b") as fh:
                fh.write((other / "paper_groups.parquet").read_bytes())
                fh.truncate()
        else:
            (other / "paper_groups.parquet").replace(groups)
        return parquet_file(file)

    monkeypatch.setattr(pq, "ParquetFile", swapped)
    match = "changed while the gate read it" if in_place else "does not match the hidden rows"
    with pytest.raises(PublishRefused, match=match):
        DuplicatePublishService().plan(PublishDuplicates(source_dir=source))


async def test_publish_refuses_tampered_hashes_counts_and_stage2_files(
    tmp_path: Path,
) -> None:
    port = _FakePublisher()
    service = DuplicatePublishService(port)

    # Mismatched export_id requested
    src1 = _valid_fixture(tmp_path / "r1")
    with pytest.raises(PublishRefused, match="requested export_id"):
        await service.publish(PublishDuplicates(source_dir=src1, export_id="20261208"))

    # Tampered counts.json row count
    src2 = _valid_fixture(tmp_path / "r2")
    counts = json.loads((src2 / "counts.json").read_text(encoding="utf-8"))
    counts["groups"]["paper_groups_rows"] = 999
    (src2 / "counts.json").write_text(json.dumps(counts), encoding="utf-8")
    with pytest.raises(PublishRefused, match="paper_groups_rows mismatch"):
        await service.publish(PublishDuplicates(source_dir=src2))

    # Tampered decision_sha256
    src3 = _valid_fixture(tmp_path / "r3")
    gate = json.loads((src3 / "gate_report.json").read_text(encoding="utf-8"))
    gate["decision_sha256"] = "f" * 64
    (src3 / "gate_report.json").write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(PublishRefused, match="decision_sha256"):
        await service.publish(PublishDuplicates(source_dir=src3))

    # Corrupt Parquet file
    src4 = _valid_fixture(tmp_path / "r4")
    (src4 / "paper_links.parquet").write_bytes(b"NOT_A_PARQUET")
    with pytest.raises(PublishRefused, match="not a valid Parquet"):
        await service.publish(PublishDuplicates(source_dir=src4))
    (src4 / "paper_links.parquet").write_bytes(b"PAR1")
    with pytest.raises(PublishRefused, match="truncated Parquet"):
        await service.publish(PublishDuplicates(source_dir=src4))

    # Valid Parquet magic bytes, but contents tampered after counts.json output_sha256
    src5 = _valid_fixture(tmp_path / "r5")
    (src5 / "paper_groups.parquet").write_bytes(b"PAR1TAMPEREDPAR1")
    with pytest.raises(PublishRefused, match="paper_groups.parquet sha256 mismatch"):
        await service.publish(PublishDuplicates(source_dir=src5))

    # Missing output_sha256 entry
    src6 = _valid_fixture(tmp_path / "r6")
    c6 = json.loads((src6 / "counts.json").read_text(encoding="utf-8"))
    del c6["output_sha256"]["paper_flags.parquet"]
    (src6 / "counts.json").write_text(json.dumps(c6), encoding="utf-8")
    with pytest.raises(PublishRefused, match="paper_flags.parquet"):
        await service.publish(PublishDuplicates(source_dir=src6))

    # Tampered final_items.json caught by output_sha256
    src7 = _valid_fixture(tmp_path / "r7")
    (src7 / "final_items.json").write_text("[]", encoding="utf-8")
    with pytest.raises(PublishRefused, match="final_items.json sha256 mismatch"):
        await service.publish(PublishDuplicates(source_dir=src7))

    # Missing final_answers.jsonl
    src8 = _valid_fixture(tmp_path / "r8")
    (src8 / "final_answers.jsonl").unlink()
    with pytest.raises(PublishRefused, match="missing Stage 2 final audit answers"):
        await service.publish(PublishDuplicates(source_dir=src8))

    # Tampered final_answers.jsonl caught by gate_report final_audit_answers_sha256
    src9 = _valid_fixture(tmp_path / "r9")
    (src9 / "final_answers.jsonl").write_text(
        (src9 / "final_answers.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(PublishRefused, match="final_audit_answers_sha256 mismatch"):
        await service.publish(PublishDuplicates(source_dir=src9))

    # Missing final_audit_answers_sha256 in gate_report.json
    src10 = _valid_fixture(tmp_path / "r10")
    g10 = json.loads((src10 / "gate_report.json").read_text(encoding="utf-8"))
    g10["final_audit_answers_sha256"] = None
    (src10 / "gate_report.json").write_text(json.dumps(g10), encoding="utf-8")
    with pytest.raises(PublishRefused, match="missing final_audit_answers_sha256"):
        await service.publish(PublishDuplicates(source_dir=src10))

    # Missing final_items.json entry in counts.output_sha256 must be refused
    src11 = _valid_fixture(tmp_path / "r11", include_final_items_sha=False)
    with pytest.raises(PublishRefused, match="final_items.json"):
        await service.publish(PublishDuplicates(source_dir=src11))

    # Sample count violating min(300, hidden_records) must be refused
    src12 = _valid_fixture(tmp_path / "r12", hidden_records=3, final_sampled=200)
    with pytest.raises(PublishRefused, match="must equal min\\(300, hidden_records\\)"):
        await service.publish(PublishDuplicates(source_dir=src12))

    # Fabricated pid not matching decision_sha256 cryptographic binding must be refused
    src13 = _valid_fixture(tmp_path / "r13")
    items13 = json.loads((src13 / "final_items.json").read_text(encoding="utf-8"))
    items13[0]["pid"] = "0" * 24
    (src13 / "final_items.json").write_text(json.dumps(items13), encoding="utf-8")
    c13 = json.loads((src13 / "counts.json").read_text(encoding="utf-8"))
    c13["output_sha256"]["final_items.json"] = _sha256(src13 / "final_items.json")
    (src13 / "counts.json").write_text(json.dumps(c13), encoding="utf-8")
    with pytest.raises(PublishRefused, match="not a distinct pair"):
        await service.publish(PublishDuplicates(source_dir=src13))

    assert port.plans == []
