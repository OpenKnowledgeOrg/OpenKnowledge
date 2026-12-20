"""Audit-gated publication service for ClickHouse duplicate-detection tables."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO, cast

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from openknowledge_core.duplicates.commands import PublishDuplicates, PublishResult
from openknowledge_core.duplicates.errors import PublishRefused
from openknowledge_core.duplicates.models import (
    DUPLICATE_TABLES,
    DuplicateTableName,
    PublishGateEvidence,
    PublishPlan,
    TablePublishSpec,
    safe_stage_suffix,
)
from openknowledge_core.duplicates.ports import DuplicatePublishPort
from openknowledge_core.duplicates.quality_gate import (
    MIN_LOWER95,
    final_sample,
    read_labels_from_text,
    wilson_low,
)

PARQUET_MAGIC = b"PAR1"
HASH_CHUNK_BYTES = 1024 * 1024
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PROJECTIONS_BY_TABLE: dict[DuplicateTableName, tuple[str, ...]] = {
    "paper_groups": ("by_work",),
    "paper_links": (),
    "paper_flags": (),
}


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise PublishRefused(f"Refusing to publish: missing {label} at {path}")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PublishRefused(f"Refusing to publish: unreadable {label} at {path}: {exc}") from None
    if not isinstance(parsed, dict):
        raise PublishRefused(f"Refusing to publish: {label} at {path} must be a JSON object")
    return cast(dict[str, Any], parsed)


def _require_mapping(parent: dict[str, Any], key: str, *, label: str) -> dict[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise PublishRefused(f"Refusing to publish: {label} lacks object field {key!r}")
    return cast(dict[str, Any], value)


def _require_int(parent: dict[str, Any], key: str, *, label: str) -> int:
    value = parent.get(key)
    if type(value) is not int:
        raise PublishRefused(f"Refusing to publish: {label}.{key} must be an integer")
    return value


def _require_non_empty_str(parent: dict[str, Any], key: str, *, label: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PublishRefused(f"Refusing to publish: {label}.{key} must be a non-empty string")
    return value


def _read_bytes_with_sha256(path: Path, *, label: str) -> tuple[bytes, str]:
    if not path.is_file():
        raise PublishRefused(f"Refusing to publish: missing {label} at {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise PublishRefused(f"Refusing to publish: unreadable {label} at {path}: {exc}") from None
    return raw, hashlib.sha256(raw).hexdigest()


def _hidden_decisions(groups: BinaryIO, path: Path) -> Iterator[tuple[int, int]]:
    """Yield ``(corpusid, record_keep)`` of every hidden ``paper_groups`` row in file order."""
    previous = -1
    try:
        reader = pq.ParquetFile(groups)
        for batch in reader.iter_batches(columns=["corpusid", "record_keep", "is_hidden"]):  # pyright: ignore[reportUnknownMemberType]
            hidden = batch.filter(batch.column("is_hidden"))  # pyright: ignore[reportUnknownArgumentType]
            cids = cast(list[int], hidden.column("corpusid").to_pylist())
            keeps = cast(list[int], hidden.column("record_keep").to_pylist())
            for cid, keep in zip(cids, keeps, strict=True):
                if cid <= previous:
                    raise PublishRefused(
                        f"Refusing to publish: row order changed in {path}; hidden corpusid "
                        f"{cid} follows {previous}, but the audit digests them in corpusid order"
                    )
                previous = cid
                yield cid, keep
    except (pa.ArrowException, OSError, KeyError) as exc:
        raise PublishRefused(f"Refusing to publish: unreadable hidden rows in {path}: {exc}") from (
            None
        )


def _require_lower_sha256(parent: dict[str, Any], key: str, *, label: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or _LOWER_SHA256_RE.fullmatch(value) is None:
        raise PublishRefused(
            f"Refusing to publish: {label}[{key!r}] must be a lowercase 64-hex SHA-256 digest"
        )
    return value


def _open_parquet(files: ExitStack, path: Path) -> tuple[BinaryIO, str, tuple[int, ...]]:
    """Open ``path`` once, check its Parquet magic and hash it from that open file.

    Returns the file, its SHA-256 and its size and times, to see later whether it was rewritten
    in place while the gate read it.
    """
    if not path.is_file():
        raise PublishRefused(f"Refusing to publish: missing Parquet output {path}")
    digest = hashlib.sha256()
    try:
        fh = files.enter_context(path.open("rb"))
        identity = _identity(fh)
        if identity[1] < len(PARQUET_MAGIC) * 2:
            raise PublishRefused(f"Refusing to publish: truncated Parquet output {path}")
        head = fh.read(len(PARQUET_MAGIC))
        fh.seek(-len(PARQUET_MAGIC), 2)
        if (head, fh.read(len(PARQUET_MAGIC))) != (PARQUET_MAGIC, PARQUET_MAGIC):
            raise PublishRefused(f"Refusing to publish: {path} is not a valid Parquet file")
        fh.seek(0)
        while chunk := fh.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    except OSError as exc:
        raise PublishRefused(f"Refusing to publish: unreadable Parquet output {path}: {exc}") from (
            None
        )
    return fh, digest.hexdigest(), identity


def _identity(fh: BinaryIO) -> tuple[int, ...]:
    stat = os.fstat(fh.fileno())
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class DuplicatePublishService:
    """Validate two-stage audit gate evidence and publish duplicate tables atomically.

    In ``dry_run=True`` mode (the default), every gate, manifest, counts, and Parquet check
    runs locally and returns the validated ``PublishPlan`` without touching ClickHouse.
    """

    def __init__(self, publisher: DuplicatePublishPort | None = None) -> None:
        self._publisher = publisher

    def plan(self, command: PublishDuplicates) -> PublishPlan:
        """Validate the audit gate, ``counts.json``, and Parquet files and build a publish plan.

        Each Parquet file is opened once: its digest, which the publisher checks the uploaded
        bytes against, and the final-audit redraw both come from that open file.
        """
        with ExitStack() as files:
            return self._plan(command, files)

    def _plan(self, command: PublishDuplicates, files: ExitStack) -> PublishPlan:
        source_dir = command.source_dir
        if not source_dir.is_dir():
            raise PublishRefused(f"Refusing to publish: source directory not found: {source_dir}")

        gate_path = command.gate_report or (source_dir / "gate_report.json")
        raw_gate = _read_json_object(gate_path, label="gate report")
        try:
            evidence = PublishGateEvidence.model_validate(raw_gate)
        except ValidationError as exc:
            raise PublishRefused(
                f"Refusing to publish: invalid gate report at {gate_path}: {exc}"
            ) from None

        # 1. Hard two-stage audit gate
        if not evidence.stage1_passed:
            raise PublishRefused("Refusing to publish: stage1_passed is False in gate report")
        if not evidence.stage2_passed:
            raise PublishRefused("Refusing to publish: stage2_passed is False in gate report")

        # 2. Build / export identity invariants
        if str(evidence.build_id) != evidence.export_id:
            raise PublishRefused(
                f"Refusing to publish: gate report build_id {evidence.build_id} "
                f"does not match export_id {evidence.export_id!r}"
            )
        if command.export_id is not None and command.export_id != evidence.export_id:
            raise PublishRefused(
                f"Refusing to publish: requested export_id {command.export_id!r} "
                f"does not match gate report export_id {evidence.export_id!r}"
            )

        counts = _read_json_object(source_dir / "counts.json", label="counts.json")
        if counts.get("release_ready") is not True:
            raise PublishRefused("Refusing to publish: counts.json release_ready must be true")
        output_sha256 = _require_mapping(counts, "output_sha256", label="counts.json")
        counts_build_id = _require_int(counts, "build_id", label="counts.json")
        if counts_build_id != evidence.build_id:
            raise PublishRefused(
                f"Refusing to publish: counts.json build_id {counts_build_id} "
                f"does not match gate report build_id {evidence.build_id}"
            )
        counts_rule = _require_non_empty_str(counts, "rule_version", label="counts.json")
        if counts_rule != evidence.rule_version:
            raise PublishRefused(
                f"Refusing to publish: counts.json rule_version {counts_rule!r} "
                f"does not match gate report rule_version {evidence.rule_version!r}"
            )

        export_meta = _require_mapping(counts, "export", label="counts.json")
        counts_export_id = str(export_meta.get("export_id", "")).strip()
        if not counts_export_id or counts_export_id != evidence.export_id:
            raise PublishRefused(
                f"Refusing to publish: counts.json export.export_id {counts_export_id!r} "
                f"does not match gate report export_id {evidence.export_id!r}"
            )
        if export_meta.get("subset_mode") is True:
            raise PublishRefused(
                "Refusing to publish: counts.json marks this build as a subset/smoke-test run"
            )
        counts_manifest_sha = _require_non_empty_str(
            export_meta, "manifest_sha256", label="counts.json.export"
        ).lower()
        if counts_manifest_sha != evidence.manifest_sha256.lower():
            raise PublishRefused(
                f"Refusing to publish: counts.json manifest_sha256 {counts_manifest_sha} "
                f"does not match gate report manifest_sha256 {evidence.manifest_sha256.lower()}"
            )

        # 3. Non-empty paper_groups and exact row count parity
        if evidence.paper_groups_rows <= 0:
            raise PublishRefused("Refusing to publish: paper_groups_rows must be greater than 0")

        groups_meta = _require_mapping(counts, "groups", label="counts.json")
        links_meta = _require_mapping(counts, "links", label="counts.json")
        flags_meta = _require_mapping(counts, "flags", label="counts.json")

        counts_groups_rows = _require_int(groups_meta, "paper_groups_rows", label="counts.groups")
        counts_hidden = _require_int(groups_meta, "hidden_records", label="counts.groups")
        counts_links_rows = _require_int(links_meta, "bidirectional_rows", label="counts.links")
        counts_flags_rows = _require_int(flags_meta, "total_rows", label="counts.flags")

        if counts_groups_rows != evidence.paper_groups_rows:
            raise PublishRefused(
                f"Refusing to publish: paper_groups_rows mismatch "
                f"(counts.json={counts_groups_rows}, gate_report={evidence.paper_groups_rows})"
            )
        if counts_links_rows != evidence.paper_links_rows:
            raise PublishRefused(
                f"Refusing to publish: paper_links_rows mismatch "
                f"(counts.json={counts_links_rows}, gate_report={evidence.paper_links_rows})"
            )
        if counts_flags_rows != evidence.paper_flags_rows:
            raise PublishRefused(
                f"Refusing to publish: paper_flags_rows mismatch "
                f"(counts.json={counts_flags_rows}, gate_report={evidence.paper_flags_rows})"
            )
        if counts_hidden != evidence.hidden_records:
            raise PublishRefused(
                f"Refusing to publish: hidden_records mismatch "
                f"(counts.json={counts_hidden}, gate_report={evidence.hidden_records})"
            )

        # 4. Integrity invariants: no unapproved hiding passes, final audit binds hidden decisions
        gate_meta = _require_mapping(counts, "quality_gate", label="counts.json")
        strata = _require_mapping(gate_meta, "strata", label="counts.quality_gate")
        passed_passes: set[str] = set()
        for pass_name, entry in strata.items():
            if not isinstance(entry, dict):
                raise PublishRefused(
                    f"Refusing to publish: counts.quality_gate.strata.{pass_name} must be an object"
                )
            entry_map = cast(dict[str, Any], entry)
            if entry_map.get("passed") is True:
                passed_passes.add(str(pass_name))

        approved_passes = set(evidence.approved_hide_passes)
        unapproved = sorted(passed_passes - approved_passes)
        if unapproved:
            raise PublishRefused(
                "Refusing to publish: unapproved hiding rule(s) enabled in counts.json: "
                f"{', '.join(unapproved)}"
            )
        unpassed = sorted(approved_passes - passed_passes)
        if unpassed:
            raise PublishRefused(
                "Refusing to publish: approved_hide_passes did not pass in counts.json: "
                f"{', '.join(unpassed)}"
            )

        parquet_sha: dict[DuplicateTableName, str] = {}
        opened: dict[DuplicateTableName, tuple[BinaryIO, tuple[int, ...]]] = {}
        for table in DUPLICATE_TABLES:
            filename = f"{table}.parquet"
            expected_sha = _require_lower_sha256(
                output_sha256, filename, label="counts.output_sha256"
            )
            fh, actual_sha, identity = _open_parquet(files, source_dir / filename)
            opened[table] = (fh, identity)
            if actual_sha != expected_sha:
                raise PublishRefused(
                    f"Refusing to publish: {filename} sha256 mismatch "
                    f"(expected {expected_sha}, got {actual_sha})"
                )
            parquet_sha[table] = expected_sha

        if evidence.hidden_records > 0:
            if not passed_passes:
                raise PublishRefused(
                    "Refusing to publish: hidden_records > 0 but no hiding pass passed Stage 1"
                )
            excl_sha = _require_non_empty_str(
                gate_meta, "release_exclusions_sha256", label="counts.quality_gate"
            ).lower()
            if (
                evidence.release_exclusions_sha256 is None
                or evidence.release_exclusions_sha256.lower() != excl_sha
            ):
                raise PublishRefused(
                    "Refusing to publish: gate report release_exclusions_sha256 is required "
                    "and must match counts.json when hidden_records > 0"
                )
            final_audit_meta = _require_mapping(
                gate_meta, "final_audit", label="counts.quality_gate"
            )
            counts_decision_sha = _require_non_empty_str(
                final_audit_meta, "decision_sha256", label="counts.quality_gate.final_audit"
            ).lower()
            if (
                evidence.decision_sha256 is None
                or evidence.decision_sha256.lower() != counts_decision_sha
            ):
                raise PublishRefused(
                    "Refusing to publish: gate report decision_sha256 does not match "
                    "counts.json quality_gate.final_audit.decision_sha256"
                )
            self._verify_stage2_final_audit(
                source_dir=source_dir,
                groups=opened["paper_groups"][0],
                command=command,
                evidence=evidence,
                gate_meta=gate_meta,
                final_audit_meta=final_audit_meta,
                output_sha256=output_sha256,
                manifest_sha256=counts_manifest_sha,
                decision_sha256=counts_decision_sha,
            )

        for table, (fh, identity) in opened.items():
            if _identity(fh) != identity:
                raise PublishRefused(
                    f"Refusing to publish: {table}.parquet changed while the gate read it"
                )

        # 5. Staging plan over the Parquet files whose digests were validated above
        suffix = safe_stage_suffix(evidence.export_id)
        expected_by_table: dict[DuplicateTableName, int] = {
            "paper_groups": evidence.paper_groups_rows,
            "paper_links": evidence.paper_links_rows,
            "paper_flags": evidence.paper_flags_rows,
        }
        specs = [
            TablePublishSpec(
                table=table,
                staging_prefix=f"{table}__stage_{suffix}",
                parquet_path=source_dir / f"{table}.parquet",
                sha256=parquet_sha[table],
                expected_rows=expected_by_table[table],
                materialize_projections=PROJECTIONS_BY_TABLE[table],
            )
            for table in DUPLICATE_TABLES
        ]

        return PublishPlan(
            export_id=evidence.export_id,
            build_id=evidence.build_id,
            rule_version=evidence.rule_version,
            manifest_sha256=counts_manifest_sha,
            approved_hide_passes=tuple(sorted(approved_passes)),
            hidden_records=evidence.hidden_records,
            tables=tuple(specs),
        )

    def _verify_stage2_final_audit(
        self,
        *,
        source_dir: Path,
        groups: BinaryIO,
        command: PublishDuplicates,
        evidence: PublishGateEvidence,
        gate_meta: dict[str, Any],
        final_audit_meta: dict[str, Any],
        output_sha256: dict[str, Any],
        manifest_sha256: str,
        decision_sha256: str,
    ) -> None:
        sampled = _require_int(final_audit_meta, "sampled", label="counts.quality_gate.final_audit")
        expected_sampled = min(300, evidence.hidden_records)
        if final_audit_meta.get("independent_review_required") is not True or sampled <= 0:
            raise PublishRefused(
                "Refusing to publish: hidden_records > 0 requires final_audit "
                "independent_review_required=true with sampled > 0"
            )
        if sampled != expected_sampled:
            raise PublishRefused(
                f"Refusing to publish: final_audit.sampled ({sampled}) must equal "
                f"min(300, hidden_records) ({expected_sampled})"
            )
        sample_seed = _require_int(gate_meta, "sample_seed", label="counts.quality_gate")

        # Require final_items.json digest unconditionally and parse the exact hashed bytes.
        expected_items_sha = _require_lower_sha256(
            output_sha256, "final_items.json", label="counts.output_sha256"
        )
        final_items_path = source_dir / "final_items.json"
        items_bytes, actual_items_sha = _read_bytes_with_sha256(
            final_items_path, label="final_items.json"
        )
        if actual_items_sha != expected_items_sha:
            raise PublishRefused(
                "Refusing to publish: final_items.json sha256 mismatch "
                f"(expected {expected_items_sha}, got {actual_items_sha})"
            )
        try:
            parsed_items = json.loads(items_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise PublishRefused(
                f"Refusing to publish: unreadable final_items.json at {final_items_path}: {exc}"
            ) from None
        if not isinstance(parsed_items, list):
            raise PublishRefused(
                f"Refusing to publish: final_items.json at {final_items_path} must be a JSON array"
            )
        items = cast(list[Any], parsed_items)
        if len(items) != sampled:
            raise PublishRefused(
                f"Refusing to publish: final_items.json item count mismatch "
                f"(expected {sampled}, got {len(items)})"
            )
        hidden_rows = 0

        def hidden() -> Iterator[tuple[int, int]]:
            nonlocal hidden_rows
            for decision in _hidden_decisions(groups, source_dir / "paper_groups.parquet"):
                hidden_rows += 1
                yield decision

        # Redraw the sample from the build's own hidden rows, so the audit covers this build.
        drawn_sha256, drawn = final_sample(
            hidden(),
            manifest_sha256=manifest_sha256,
            rule_version=evidence.rule_version,
            sample_seed=sample_seed,
        )
        if hidden_rows != evidence.hidden_records:
            raise PublishRefused(
                f"Refusing to publish: paper_groups.parquet hides {hidden_rows} records, "
                f"gate report says {evidence.hidden_records}"
            )
        if drawn_sha256 != decision_sha256:
            raise PublishRefused(
                "Refusing to publish: decision_sha256 does not match the hidden rows of "
                "paper_groups.parquet"
            )
        drawn_pairs = {pid: frozenset((a, b)) for pid, a, b in drawn}
        expected_pids: set[str] = set()
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] must be a JSON object"
                )
            item_map = cast(dict[str, Any], item)
            pid = item_map.get("pid")
            if not isinstance(pid, str) or not pid.strip():
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] lacks a non-empty string 'pid'"
                )
            if item_map.get("bucket") != "final":
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] must have bucket='final'"
                )
            paper_a = item_map.get("paper_a")
            paper_b = item_map.get("paper_b")
            if not isinstance(paper_a, dict) or not isinstance(paper_b, dict):
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] must contain paper_a and paper_b"
                )
            cid_a = cast(dict[str, Any], paper_a).get("corpusid")
            cid_b = cast(dict[str, Any], paper_b).get("corpusid")
            if type(cid_a) is not int or type(cid_b) is not int:
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] papers must carry int corpusid"
                )
            # len(items) == min(300, hidden records) == len(drawn), so distinct drawn pids are
            # exactly the sample; a census then covers every hidden record of the build.
            if pid in expected_pids or drawn_pairs.get(pid) != frozenset((cid_a, cid_b)):
                raise PublishRefused(
                    f"Refusing to publish: final_items.json[{idx}] (pid {pid!r}, corpusids "
                    f"{cid_a}/{cid_b}) is not a distinct pair of this build's final audit sample"
                )
            expected_pids.add(pid)

        if evidence.final_audit_answers_sha256 is None:
            raise PublishRefused(
                "Refusing to publish: gate report missing final_audit_answers_sha256"
            )
        answers_path = command.final_audit_answers or (source_dir / "final_answers.jsonl")
        # Read immutable bytes once so SHA-256 and Wilson calculation cover identical content.
        answers_bytes, actual_answers_sha = _read_bytes_with_sha256(
            answers_path, label="Stage 2 final audit answers"
        )
        expected_answers_sha = evidence.final_audit_answers_sha256.lower()
        if actual_answers_sha != expected_answers_sha:
            raise PublishRefused(
                "Refusing to publish: final_audit_answers_sha256 mismatch "
                f"(expected {expected_answers_sha}, got {actual_answers_sha})"
            )

        try:
            answers_text = answers_bytes.decode("utf-8")
            answers = read_labels_from_text(
                answers_text, expected_pids, human=True, source=str(answers_path)
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise PublishRefused(
                f"Refusing to publish: invalid Stage 2 final audit answers at {answers_path}: {exc}"
            ) from None

        if len(answers) != len(expected_pids):
            raise PublishRefused(
                f"Refusing to publish: incomplete Stage 2 final audit answers "
                f"({len(answers)}/{len(expected_pids)} answered)"
            )
        same_count = sum(label == "same_record" for label in answers.values())
        # Below 189 hidden records no sample reaches the bound, so a clean census passes.
        census = sampled == evidence.hidden_records and same_count == len(expected_pids)
        lower95 = wilson_low(same_count, len(expected_pids))
        if not census and lower95 < MIN_LOWER95:
            raise PublishRefused(
                f"Refusing to publish: Stage 2 final audit Wilson 95% lower bound "
                f"{lower95:.4f} < {MIN_LOWER95:.2f} "
                f"({same_count}/{len(expected_pids)} same_record)"
            )

    async def publish(self, command: PublishDuplicates) -> PublishResult:
        """Validate audit evidence and either return the dry-run plan or publish to ClickHouse."""
        plan = self.plan(command)
        if command.dry_run:
            return PublishResult(
                dry_run=True,
                applied=False,
                export_id=plan.export_id,
                build_id=plan.build_id,
                rule_version=plan.rule_version,
                manifest_sha256=plan.manifest_sha256,
                approved_hide_passes=plan.approved_hide_passes,
                hidden_records=plan.hidden_records,
                plan=plan,
                published=(),
            )
        if self._publisher is None:
            raise PublishRefused(
                "Refusing to publish: ClickHouse publisher adapter is required when dry_run=False"
            )
        published = await self._publisher.publish(plan)
        return PublishResult(
            dry_run=False,
            applied=True,
            export_id=plan.export_id,
            build_id=plan.build_id,
            rule_version=plan.rule_version,
            manifest_sha256=plan.manifest_sha256,
            approved_hide_passes=plan.approved_hide_passes,
            hidden_records=plan.hidden_records,
            plan=plan,
            published=published,
        )
