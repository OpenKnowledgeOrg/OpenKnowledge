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
import pytest
from click.testing import CliRunner

from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.duplicates import DuplicateBatchDetection
from openknowledge_pipelines import bootstrap, cli
from openknowledge_pipelines.settings import CommonSettings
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
