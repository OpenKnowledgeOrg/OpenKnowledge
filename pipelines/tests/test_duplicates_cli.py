"""CLI tests for okp duplicates detect, detect-batch, and detect-spec."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import duckdb
import google_crc32c
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates import (
    DuplicateBatchDetection,
    DuplicatePublishService,
    PublishedTable,
    PublishPlan,
)
from openknowledge_core.duplicates.quality_gate import final_sample
from openknowledge_pipelines import admission, bootstrap, cli, deployments
from openknowledge_pipelines.settings import CommonSettings, DuplicatesPublishSettings
from tests.fakes.ports import FakeStore, crc32c_b64

TITLE_A = "Adaptive finite element methods for nonlinear elliptic equations"
TITLE_B = "High-Resolution Climate Modeling of East Asian Monsoon Variability"

DETECT_BATCH_ENV = {
    "OKP_BATCH_PROJECT": "p",
    "OKP_BATCH_REGION": "europe-west4",
    "OKP_BATCH_NETWORK": "projects/p/global/networks/n",
    "OKP_DETECT_BATCH_SERVICE_ACCOUNT": "dup@p.iam.gserviceaccount.com",
    "OKP_DETECT_BATCH_SUBNETWORK": "projects/p/regions/europe-west4/subnetworks/s",
    "OKP_DETECT_BATCH_IMAGE_REPOSITORY": "europe-west4-docker.pkg.dev/p/r/pipelines",
}


def _make_export(root: Path, export_id: str = "20261207") -> tuple[dict[str, Any], str]:
    """Create a 2-part papers staged export with valid manifest and CRC32C checksums."""
    for sub in ("papers", "xwalk", "abstracts", "openalex_works"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    parts_meta: dict[str, list[tuple[str, int, int, int]]] = {}
    with duckdb.connect() as con:
        paper_groups = [
            [
                (
                    1,
                    TITLE_A,
                    [{"name": "John Smith"}],
                    False,
                    2020,
                    "2020-01-01",
                    "J",
                    "",
                    None,
                    True,
                    {"DOI": "10.1000/a"},
                    ["JournalArticle"],
                    False,
                    10,
                    0,
                    0,
                    "2026-12-01",
                ),
                (
                    2,
                    TITLE_A,
                    [{"name": "J. Smith"}],
                    False,
                    2020,
                    "2020-01-01",
                    "J",
                    "",
                    None,
                    True,
                    {"DOI": "10.1000/a"},
                    ["JournalArticle"],
                    False,
                    25,
                    0,
                    0,
                    "2026-12-01",
                ),
            ],
            [
                (
                    101,
                    TITLE_B,
                    [{"name": "Yuming Wang"}],
                    False,
                    2021,
                    "2021-01-01",
                    "J",
                    "",
                    None,
                    True,
                    {"DOI": "10.1000/b"},
                    ["JournalArticle"],
                    False,
                    5,
                    0,
                    0,
                    "2026-12-01",
                ),
                (
                    102,
                    TITLE_B,
                    [{"name": "Wang Ym"}],
                    False,
                    2021,
                    "2021-01-01",
                    "J",
                    "",
                    None,
                    True,
                    {"DOI": "10.1000/b"},
                    ["JournalArticle"],
                    False,
                    9,
                    0,
                    0,
                    "2026-12-01",
                ),
            ],
        ]
        parts_meta["papers"] = []
        bounds = [(0, 100), (100, 200)]
        for idx, (rows, (k0, k1)) in enumerate(zip(paper_groups, bounds, strict=True)):
            con.execute(
                """
                CREATE OR REPLACE TABLE t_p (
                    corpusid UBIGINT, title VARCHAR, authors STRUCT(name VARCHAR)[],
                    authors_is_null BOOLEAN, year INTEGER, publicationdate VARCHAR,
                    venue VARCHAR, publicationvenueid VARCHAR,
                    journal STRUCT(name VARCHAR, volume VARCHAR, pages VARCHAR),
                    journal_is_null BOOLEAN, externalids MAP(VARCHAR, VARCHAR),
                    publicationtypes VARCHAR[], publicationtypes_is_null BOOLEAN,
                    citationcount INTEGER, referencecount INTEGER,
                    influentialcitationcount INTEGER, source_release VARCHAR
                )
                """
            )
            for row in rows:
                con.execute(
                    "INSERT INTO t_p VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    list(row),
                )
            rel = f"papers/part-{idx:05d}.parquet"
            con.execute(f"COPY t_p TO '{root / rel}' (FORMAT PARQUET)")
            parts_meta["papers"].append((rel, len(rows), k0, k1))

        con.execute(
            "CREATE TABLE t_x (corpusid UBIGINT, work_id UBIGINT, match_key VARCHAR, "
            "rank INTEGER, shared_work BOOLEAN)"
        )
        con.execute("INSERT INTO t_x VALUES (1, 10, 'doi', 1, TRUE), (101, 20, 'doi', 1, TRUE)")
        con.execute(f"COPY t_x TO '{root / 'xwalk/part-00000.parquet'}' (FORMAT PARQUET)")
        parts_meta["xwalk"] = [("xwalk/part-00000.parquet", 2, 0, 200)]

        con.execute("CREATE TABLE t_a (corpusid UBIGINT, source VARCHAR)")
        con.execute("INSERT INTO t_a VALUES (1, 's2'), (101, 's2')")
        con.execute(f"COPY t_a TO '{root / 'abstracts/part-00000.parquet'}' (FORMAT PARQUET)")
        parts_meta["abstracts"] = [("abstracts/part-00000.parquet", 2, 0, 200)]

        con.execute(
            "CREATE TABLE t_o (work_id UBIGINT, type VARCHAR, language VARCHAR, "
            "is_retracted BOOLEAN, is_paratext BOOLEAN)"
        )
        con.execute(
            "INSERT INTO t_o VALUES (10, 'article', 'en', FALSE, FALSE), "
            "(20, 'article', 'en', FALSE, FALSE)"
        )
        con.execute(f"COPY t_o TO '{root / 'openalex_works/part-00000.parquet'}' (FORMAT PARQUET)")
        parts_meta["openalex_works"] = [("openalex_works/part-00000.parquet", 2, 0, 100)]

    releases = {
        "papers": "2026-12-01",
        "paper_xwalk": "2026-12-01",
        "paper_xwalk@openalex_works": "2026-11-01",
        "paper_abstract_best": "2026-12-01",
        "paper_abstract_best@openalex_works": "2026-11-01",
        "openalex_works": "2026-11-01",
    }
    files: dict[str, list[dict[str, Any]]] = {}
    rows_total: dict[str, int] = {}
    for ds, entries in parts_meta.items():
        files[ds] = []
        for idx, (rel, nrows, k0, k1) in enumerate(entries, 1):
            payload = (root / rel).read_bytes()
            crc_int = int(cast(Any, google_crc32c).value(payload))
            crc = base64.b64encode(crc_int.to_bytes(4, "big")).decode("ascii")
            files[ds].append(
                {
                    "name": rel,
                    "rows": nrows,
                    "size": len(payload),
                    "crc32c": crc,
                    "generation": idx,
                    "key_start": k0,
                    "key_stop": k1,
                }
            )
        rows_total[ds] = sum(e["rows"] for e in files[ds])

    manifest: dict[str, Any] = {
        "export_id": export_id,
        "started_at": "2026-12-07T00:00:00Z",
        "finished_at": "2026-12-07T01:00:00Z",
        "producer": {
            "transform": "verbatim",
            "transform_version": 1,
            "software_version": "test",
            "image_digest": None,
        },
        "releases": releases,
        "behind_papers": [],
        "rows": rows_total,
        "files": files,
    }
    raw = json.dumps(manifest, indent=2).encode()
    (root / "manifest.json").write_bytes(raw)
    return manifest, hashlib.sha256(raw).hexdigest()


def test_cli_detect_local_full_subset_and_check_sample(tmp_path: Path) -> None:
    root = tmp_path / "export"
    _, pin = _make_export(root)
    runner = CliRunner()

    # Subset mode (1 of 2 parts)
    out_sub = tmp_path / "out_sub"
    res_sub = runner.invoke(
        cli.main,
        [
            "duplicates",
            "detect",
            "--input-dir",
            str(root),
            "--output-dir",
            str(out_sub),
            "--manifest-sha256",
            pin,
            "--max-papers-parts",
            "1",
            "--threads",
            "1",
        ],
    )
    assert res_sub.exit_code == 0, res_sub.output
    body_sub = json.loads(res_sub.output)
    assert body_sub["subset_mode"] is True
    assert body_sub["papers"] == 2
    assert body_sub["scored_pairs"] == 1
    assert body_sub["telemetry"]["subset"]["corpus_scale_factor"] == 2.0
    assert (out_sub / "counts.json").is_file()

    # check-sample mode
    res_chk = runner.invoke(
        cli.main,
        ["duplicates", "detect", "--input-dir", str(root), "--check-sample", "--threads", "1"],
    )
    assert res_chk.exit_code == 0, res_chk.output
    body_chk = json.loads(res_chk.output)
    assert body_chk["check_sample"] is True
    assert body_chk["papers"] == 4
    assert body_chk["scored_pairs"] == 2

    # Invalid flag combinations
    bad = runner.invoke(cli.main, ["duplicates", "detect", "--input-dir", str(root)])
    assert bad.exit_code == 2
    assert "exactly one" in bad.output


def test_cli_detect_batch_downloads_detects_and_uploads_only_to_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "export"
    manifest, _ = _make_export(root)
    store = FakeStore()
    bucket = "curated"
    export_id = "20261207"

    # Seed FakeStore and align manifest generations with FakeStore generations
    for ds_files in manifest["files"].values():
        for part in ds_files:
            payload = (root / part["name"]).read_bytes()
            generation = store.put(
                ObjectPath.under(bucket, "duplicates/input", export_id, part["name"]),
                payload,
            )
            part["generation"] = generation
            part["crc32c"] = crc32c_b64(payload)
            part["size"] = len(payload)
    manifest_bytes = json.dumps(manifest, indent=2).encode()
    pin = hashlib.sha256(manifest_bytes).hexdigest()
    store.put(
        ObjectPath.under(bucket, "duplicates/input", export_id, "manifest.json"), manifest_bytes
    )
    before_inputs = {
        k: v for k, v in store.objects.items() if k.startswith("gs://curated/duplicates/input/")
    }

    @asynccontextmanager
    async def open_fake_batch(
        _settings: CommonSettings,
    ) -> AsyncGenerator[DuplicateBatchDetection, None]:
        yield DuplicateBatchDetection(
            store=store,
            detector=bootstrap.open_duplicate_detector(),
            retry_delays=(0.0,),
        )

    monkeypatch.setattr(bootstrap, "open_duplicate_batch_detection", open_fake_batch)
    op_id = UUID(int=7).hex
    env = {"OKP_BATCH_OPERATION_ID": op_id, "BATCH_TASK_INDEX": "0"}

    res = CliRunner().invoke(
        cli.main,
        [
            "duplicates",
            "detect-batch",
            "--export-id",
            export_id,
            "--bucket",
            bucket,
            "--manifest-sha256",
            pin,
            "--max-papers-parts",
            "1",
            "--output-tag",
            "subset-1p",
            "--threads",
            "1",
            "--work-dir",
            str(tmp_path),
        ],
        env=env,
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["subset_mode"] is True
    assert payload["papers"] == 2
    assert payload["scored_pairs"] == 1
    assert payload["counts_object"] == {
        "bucket": bucket,
        "name": f"duplicates/output/{export_id}/subset-1p/counts.json",
    }
    assert any(name.endswith("pairs_all.parquet") for name in payload["uploaded"])
    assert payload["uploaded"][-1] == f"duplicates/output/{export_id}/subset-1p/counts.json"
    prefix = f"duplicates/output/{export_id}/subset-1p"
    counts = json.loads(store.data(ObjectPath.under(bucket, prefix, "counts.json")))
    partial = f"{prefix}/partial/{counts['attempt']}"
    progress = json.loads(store.data(ObjectPath.under(bucket, partial, "progress.json")))
    completed = [e for e in progress["events"] if "file" in e]
    assert [e["phase"] for e in completed] == ["p1", "p2", "p3", "p4", "p5", "candidates", "scored"]
    for entry in completed:
        data = store.data(ObjectPath.under(bucket, partial, entry["file"]))
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
        assert pq.ParquetFile(pa.BufferReader(data)).metadata.num_rows == entry["rows"]
    assert completed[-1]["rows"] == payload["scored_pairs"]
    # Input prefix remained strictly read-only
    after_inputs = {
        k: v for k, v in store.objects.items() if k.startswith("gs://curated/duplicates/input/")
    }
    assert after_inputs == before_inputs


def test_cli_detect_spec_prints_spot_highmem_batch_job_without_submitting() -> None:
    digest = "sha256:" + "a" * 64
    res = CliRunner().invoke(
        cli.main,
        [
            "duplicates",
            "detect-spec",
            "--export-id",
            "20261207",
            "--bucket",
            "curated",
            "--image-digest",
            digest,
            "--max-papers-parts",
            "2",
            "--output-tag",
            "smoke-2p",
        ],
        env=DETECT_BATCH_ENV,
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["job_id"].startswith("dup-20261207-smoke-2p-")
    spec = data["spec"]
    policy = spec["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-16"
    assert policy["provisioningModel"] == "SPOT"
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["lifecyclePolicies"] == [
        {"action": "RETRY_TASK", "actionCondition": {"exitCodes": [50001]}}
    ]
    cmds = task["runnables"][0]["container"]["commands"]
    assert cmds[:3] == ["okp", "duplicates", "detect-batch"]
    assert "--max-papers-parts" in cmds and "2" in cmds


def _make_publish_dir(
    root: Path,
    *,
    stage1_passed: bool = True,
    stage2_passed: bool = True,
    answers_filename: str = "final_answers.jsonl",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hidden = [(2 * i, 2 * i + 1) for i in range(1, 201)]
    rows = [row for cid, keep in hidden for row in ((cid, keep), (keep, keep))]
    groups = pa.table(  # pyright: ignore[reportUnknownMemberType]
        {
            "corpusid": [cid for cid, _ in rows],
            "record_keep": [keep for _, keep in rows],
            "is_hidden": [cid != keep for cid, keep in rows],
        }
    )
    pq.write_table(groups, root / "paper_groups.parquet")  # pyright: ignore[reportUnknownMemberType]
    output_sha256 = {
        "paper_groups.parquet": hashlib.sha256(
            (root / "paper_groups.parquet").read_bytes()
        ).hexdigest()
    }
    for name in ("paper_links.parquet", "paper_flags.parquet"):
        path = root / name
        path.write_bytes(b"PAR1DATAxxxx" + name.encode() + b"PAR1")
        output_sha256[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    manifest_sha = "a" * 64
    excl_sha = "c" * 64
    sample_seed = 20261207
    decision_sha, drawn = final_sample(
        hidden, manifest_sha256=manifest_sha, rule_version="v2.2", sample_seed=sample_seed
    )
    sampled = len(drawn)
    pids = [pid for pid, _, _ in drawn]
    items = [
        {
            "idx": idx,
            "pid": pid,
            "bucket": "final",
            "reveal": None,
            "paper_a": {"corpusid": a},
            "paper_b": {"corpusid": b},
        }
        for idx, (pid, a, b) in enumerate(drawn, 1)
    ]
    final_items_path = root / "final_items.json"
    final_items_path.write_text(json.dumps(items), encoding="utf-8")
    output_sha256["final_items.json"] = hashlib.sha256(final_items_path.read_bytes()).hexdigest()

    answers_path = root / answers_filename
    answers_path.write_text(
        "".join(json.dumps({"pid": pid, "label": "same_record"}) + "\n" for pid in pids),
        encoding="utf-8",
    )
    answers_sha = hashlib.sha256(answers_path.read_bytes()).hexdigest()

    (root / "counts.json").write_text(
        json.dumps(
            {
                "build_id": 20261207,
                "rule_version": "v2.2",
                "release_ready": True,
                "output_sha256": output_sha256,
                "export": {
                    "export_id": "20261207",
                    "manifest_sha256": manifest_sha,
                    "subset_mode": False,
                },
                "groups": {"paper_groups_rows": 400, "hidden_records": 200},
                "links": {"bidirectional_rows": 6},
                "flags": {"total_rows": 2},
                "quality_gate": {
                    "release_exclusions_sha256": excl_sha,
                    "sample_seed": sample_seed,
                    "strata": {"P1": {"passed": True}, "P2": {"passed": False}},
                    "final_audit": {
                        "decision_sha256": decision_sha,
                        "sampled": sampled,
                        "independent_review_required": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "gate_report.json").write_text(
        json.dumps(
            {
                "export_id": "20261207",
                "build_id": 20261207,
                "rule_version": "v2.2",
                "manifest_sha256": manifest_sha,
                "stage1_passed": stage1_passed,
                "stage2_passed": stage2_passed,
                "approved_hide_passes": ["P1"],
                "decision_sha256": decision_sha,
                "final_audit_answers_sha256": answers_sha,
                "paper_groups_rows": 400,
                "paper_links_rows": 6,
                "paper_flags_rows": 2,
                "hidden_records": 200,
                "release_exclusions_sha256": excl_sha,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_cli_publish_defaults_to_dry_run_and_enforces_audit_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()

    # 1. Default --dry-run succeeds without ClickHouse credentials or Prefect load lock
    good = _make_publish_dir(tmp_path / "good")
    res_dry = runner.invoke(
        cli.main, ["duplicates", "publish", "--source-dir", str(good), "--export-id", "20261207"]
    )
    assert res_dry.exit_code == 0, res_dry.output
    body = json.loads(res_dry.output)
    assert body["dry_run"] is True
    assert body["applied"] is False
    assert [t["staging_prefix"] for t in body["plan"]["tables"]] == [
        "paper_groups__stage_20261207",
        "paper_links__stage_20261207",
        "paper_flags__stage_20261207",
    ]

    # 1b. --final-audit-answers allows pointing to an explicit Stage 2 answers path
    custom = _make_publish_dir(tmp_path / "custom", answers_filename="audit_b.jsonl")
    res_custom = runner.invoke(
        cli.main,
        [
            "duplicates",
            "publish",
            "--source-dir",
            str(custom),
            "--final-audit-answers",
            str(custom / "audit_b.jsonl"),
        ],
    )
    assert res_custom.exit_code == 0, res_custom.output

    # 2. Failed Stage 2 gate is refused with exit code 1
    bad = _make_publish_dir(tmp_path / "bad", stage2_passed=False)
    res_bad = runner.invoke(cli.main, ["duplicates", "publish", "--source-dir", str(bad)])
    assert res_bad.exit_code == 1
    assert "stage2_passed is False" in res_bad.output

    # 3. --apply executes ClickHouse publisher adapter through _run_load (holds LOAD_LIMIT)
    applied_plans: list[PublishPlan] = []
    events: list[str] = []

    class _FakePort:
        async def publish(self, plan: PublishPlan) -> tuple[PublishedTable, ...]:
            events.append("publish")
            applied_plans.append(plan)
            return tuple(
                PublishedTable(
                    table=spec.table,
                    staging_table=f"{spec.staging_prefix}_attempt",
                    loaded_rows=spec.expected_rows,
                    live_rows=spec.expected_rows,
                    table_uuid=UUID(int=i),
                    projections_materialized=spec.materialize_projections,
                )
                for i, spec in enumerate(plan.tables, 1)
            )

    def fake_require_managed(limits: tuple[str, ...]) -> None:
        assert limits == (deployments.LOAD_LIMIT,)
        events.append("require_managed")

    @asynccontextmanager
    async def fake_loader(*, wait: bool = True) -> AsyncGenerator[None, None]:
        assert wait is False
        events.append("load_limit_acquired")
        try:
            yield
        finally:
            events.append("load_limit_released")

    @asynccontextmanager
    async def fake_open(
        _settings: DuplicatesPublishSettings,
    ) -> AsyncGenerator[DuplicatePublishService, None]:
        yield DuplicatePublishService(_FakePort())

    @asynccontextmanager
    async def noop_admission(**_kwargs: object) -> AsyncGenerator[None, None]:
        events.append("admission_acquired")
        yield

    monkeypatch.setattr(cli, "_require_managed_server", fake_require_managed)
    monkeypatch.setattr(deployments, "one_clickhouse_loader", fake_loader)
    monkeypatch.setattr(bootstrap, "open_duplicate_publish", fake_open)
    monkeypatch.setattr(admission, "execution", noop_admission)

    res_apply = runner.invoke(
        cli.main,
        ["duplicates", "publish", "--source-dir", str(good), "--apply"],
        env={
            "OKP_CLICKHOUSE_URL": "http://127.0.0.1:8123",
            "CLICKHOUSE_PASSWORD": "test",
        },
    )
    assert res_apply.exit_code == 0, res_apply.output
    applied_body = json.loads(res_apply.output)
    assert applied_body["dry_run"] is False
    assert applied_body["applied"] is True
    assert len(applied_plans) == 1
    assert [t["live_rows"] for t in applied_body["published"]] == [400, 6, 2]
    assert events == [
        "require_managed",
        "load_limit_acquired",
        "admission_acquired",
        "publish",
        "load_limit_released",
    ]
