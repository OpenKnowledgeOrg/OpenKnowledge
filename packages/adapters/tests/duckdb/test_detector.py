"""Tests for the DuckDB duplicate detection adapter (guard, subset mode, telemetry, engine)."""

from __future__ import annotations

import base64
import hashlib
import json
import resource
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, cast

import duckdb
import google_crc32c
import pytest

from openknowledge_adapters.duckdb import (
    BIT_CONTAINER_DOI,
    BIT_GENERIC_TITLE,
    BIT_PMID_CONFLICT,
    PARTS,
    DuckDbDuplicateDetector,
    MemoryBudgetError,
    MemoryGuard,
    build_groups_and_links,
    build_tables,
    candidate_pair_bound,
    load_enriched_papers,
    parse_size,
    run_blocking_passes,
    run_detection,
    stable_u64,
    stage_papers,
    verify_export,
)
from openknowledge_adapters.duckdb import detector as duckdb_detector
from openknowledge_core.duplicates import publish_service, rules
from openknowledge_core.duplicates.errors import DetectionMemoryError, DetectionRefused
from openknowledge_core.duplicates.models import DetectOptions
from openknowledge_core.duplicates.quality_gate import final_sample


def _write_pr125_parquet(
    input_dir: Path,
    papers_rows: list[dict[str, Any]],
    xwalk_rows: list[dict[str, Any]] | None = None,
    abstracts_rows: list[dict[str, Any]] | None = None,
    oa_rows: list[dict[str, Any]] | None = None,
    *,
    paper_parts: int = 1,
) -> dict[str, list[tuple[str, int, int, int]]]:
    """Write PR #125 ClickHouse-schema Parquet fixtures using DuckDB.

    Returns ``{dataset: [(relative_name, rows, key_start, key_stop), ...]}``.
    """
    for sub in ("papers", "xwalk", "abstracts", "openalex_works"):
        (input_dir / sub).mkdir(parents=True, exist_ok=True)

    meta: dict[str, list[tuple[str, int, int, int]]] = {}
    con = duckdb.connect()
    try:
        sorted_papers = sorted(papers_rows, key=lambda r: int(r["corpusid"]))
        chunks: list[list[dict[str, Any]]] = []
        if paper_parts <= 1 or len(sorted_papers) <= 1:
            chunks = [sorted_papers]
        else:
            step = max(1, (len(sorted_papers) + paper_parts - 1) // paper_parts)
            for idx in range(0, len(sorted_papers), step):
                chunks.append(sorted_papers[idx : idx + step])

        meta["papers"] = []
        prev_stop = 0
        for part_idx, chunk in enumerate(chunks):
            con.execute(
                """
                CREATE OR REPLACE TABLE t_papers (
                    corpusid UBIGINT,
                    title VARCHAR,
                    authors STRUCT(name VARCHAR)[],
                    authors_is_null BOOLEAN,
                    year INTEGER,
                    publicationdate VARCHAR,
                    venue VARCHAR,
                    publicationvenueid VARCHAR,
                    journal STRUCT(name VARCHAR, volume VARCHAR, pages VARCHAR),
                    journal_is_null BOOLEAN,
                    externalids MAP(VARCHAR, VARCHAR),
                    publicationtypes VARCHAR[],
                    publicationtypes_is_null BOOLEAN,
                    citationcount INTEGER,
                    referencecount INTEGER,
                    influentialcitationcount INTEGER,
                    source_release VARCHAR
                )
                """
            )
            for p in chunk:
                auths = [{"name": a} for a in p.get("authors", [])]
                j = p.get("journal")
                j_struct: dict[str, Any] | None
                if isinstance(j, dict):
                    jm = cast(dict[str, Any], j)
                    j_struct = {
                        "name": jm.get("name", ""),
                        "volume": jm.get("volume", ""),
                        "pages": jm.get("pages", ""),
                    }
                elif j:
                    j_struct = {"name": str(j), "volume": "", "pages": ""}
                else:
                    j_struct = None
                ext: dict[str, str] = dict(p.get("externalids") or {})
                row_params: list[Any] = [
                    p["corpusid"],
                    p.get("title", ""),
                    auths,
                    not auths,
                    p.get("year"),
                    p.get(
                        "publicationdate",
                        f"{p.get('year', 2020)}-01-01" if p.get("year") else None,
                    ),
                    p.get("venue", ""),
                    p.get("publicationvenueid", ""),
                    j_struct,
                    j_struct is None,
                    ext,
                    p.get("publicationtypes", []),
                    not p.get("publicationtypes"),
                    p.get("citationcount", 0),
                    p.get("referencecount", 0),
                    p.get("influentialcitationcount", 0),
                    p.get("source_release", "2026-12-01"),
                ]
                con.execute(
                    "INSERT INTO t_papers VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    row_params,
                )
            rel = f"papers/part-{part_idx:05d}.parquet"
            con.execute(f"COPY t_papers TO '{input_dir / rel}' (FORMAT PARQUET)")
            k_start = prev_stop if part_idx else 0
            k_stop = max(int(chunk[-1]["corpusid"]) + 1, k_start + 1) if chunk else k_start + 1
            prev_stop = k_stop
            meta["papers"].append((rel, len(chunk), k_start, k_stop))

        # xwalk
        con.execute(
            "CREATE TABLE t_xwalk ("
            "corpusid UBIGINT, work_id UBIGINT, match_key VARCHAR, "
            "rank INTEGER, shared_work BOOLEAN)"
        )
        for r in xwalk_rows or []:
            con.execute(
                "INSERT INTO t_xwalk VALUES (?, ?, ?, ?, ?)",
                [
                    r["corpusid"],
                    r["work_id"],
                    r.get("match_key", "doi"),
                    r.get("rank", 1),
                    r.get("shared_work", True),
                ],
            )
        xrel = "xwalk/part-00000.parquet"
        con.execute(f"COPY t_xwalk TO '{input_dir / xrel}' (FORMAT PARQUET)")
        meta["xwalk"] = [(xrel, len(xwalk_rows or []), 0, max(prev_stop, 10000))]

        # abstracts
        con.execute("CREATE TABLE t_abs (corpusid UBIGINT, source VARCHAR)")
        for r in abstracts_rows or []:
            con.execute("INSERT INTO t_abs VALUES (?, ?)", [r["corpusid"], r.get("source", "s2")])
        arel = "abstracts/part-00000.parquet"
        con.execute(f"COPY t_abs TO '{input_dir / arel}' (FORMAT PARQUET)")
        meta["abstracts"] = [(arel, len(abstracts_rows or []), 0, max(prev_stop, 10000))]

        # openalex_works
        con.execute(
            "CREATE TABLE t_oa ("
            "work_id UBIGINT, type VARCHAR, language VARCHAR, "
            "is_retracted BOOLEAN, is_paratext BOOLEAN)"
        )
        for r in oa_rows or []:
            con.execute(
                "INSERT INTO t_oa VALUES (?, ?, ?, ?, ?)",
                [
                    r["work_id"],
                    r.get("type", "article"),
                    r.get("language", "en"),
                    r.get("is_retracted", False),
                    r.get("is_paratext", False),
                ],
            )
        orel = "openalex_works/part-00000.parquet"
        con.execute(f"COPY t_oa TO '{input_dir / orel}' (FORMAT PARQUET)")
        meta["openalex_works"] = [(orel, len(oa_rows or []), 0, 100000)]
    finally:
        con.close()
    return meta


def _write_manifest(
    root: Path,
    meta: dict[str, list[tuple[str, int, int, int]]],
    export_id: str = "20261207",
) -> tuple[dict[str, Any], str]:
    releases = {"papers": "2026-12-01", "openalex_works": "2026-11-01"}
    for table in ("paper_xwalk", "paper_abstract_best"):
        releases[table] = releases["papers"]
        releases[f"{table}@openalex_works"] = releases["openalex_works"]
    files: dict[str, list[dict[str, Any]]] = {}
    rows: dict[str, int] = {}
    for dataset, parts in meta.items():
        ds_files: list[dict[str, Any]] = []
        for idx, (rel, count, k_start, k_stop) in enumerate(parts, 1):
            payload = (root / rel).read_bytes()
            crc_int = int(cast(Any, google_crc32c).value(payload))
            crc = base64.b64encode(crc_int.to_bytes(4, "big")).decode("ascii")
            ds_files.append(
                {
                    "name": rel,
                    "rows": count,
                    "size": len(payload),
                    "key_start": k_start,
                    "key_stop": k_stop,
                    "generation": 100 + idx,
                    "crc32c": crc,
                }
            )
        files[dataset] = ds_files
        rows[dataset] = sum(p["rows"] for p in ds_files)
    data: dict[str, Any] = {
        "export_id": export_id,
        "rows": rows,
        "files": files,
        "releases": releases,
        "behind_papers": [],
        "started_at": "2026-12-07T00:00:00Z",
        "finished_at": "2026-12-07T01:00:00Z",
        "producer": {
            "transform": "verbatim",
            "transform_version": 1,
            "software_version": "test",
            "image_digest": None,
        },
    }
    raw = json.dumps(data, indent=2).encode()
    (root / "manifest.json").write_bytes(raw)
    return data, hashlib.sha256(raw).hexdigest()


TITLE = "Adaptive finite element methods for nonlinear elliptic equations"


def test_export_guard_full_and_subset_verification(tmp_path: Path) -> None:
    root = tmp_path / "export"
    papers = [
        {"corpusid": 1, "title": TITLE, "authors": ["John Smith"], "year": 2020},
        {"corpusid": 2, "title": TITLE, "authors": ["J. Smith"], "year": 2020},
        {"corpusid": 101, "title": "Soil moisture sensing in arid regions", "authors": ["Ann Lee"]},
        {"corpusid": 102, "title": "Soil moisture sensing in arid regions", "authors": ["A. Lee"]},
    ]
    meta = _write_pr125_parquet(
        root,
        papers,
        [{"corpusid": 1, "work_id": 9}],
        [{"corpusid": 1}],
        [{"work_id": 9}],
        paper_parts=2,
    )
    data, pin = _write_manifest(root, meta)

    with duckdb.connect() as con:
        full = verify_export(con, root, 20261207, pinned_sha256=pin)
        assert full["manifest_sha256"] == pin
        assert full["subset_mode"] is False
        assert full["papers_parts_used"] == 2
        assert full["papers_parts_total"] == 2
        assert full["crc32c_verified_parts"] == 5

        subset = verify_export(con, root, 20261207, pinned_sha256=pin, max_papers_parts=1)
        assert subset["subset_mode"] is True
        assert subset["papers_parts_used"] == 1
        assert subset["papers_parts_total"] == 2
        assert subset["selected_rows"]["papers"] == 2
        assert subset["crc32c_verified_parts"] == 4

        # Stray parquet file is still rejected in subset mode!
        stray = root / "papers" / "stray.parquet"
        stray.touch()
        with pytest.raises(ValueError, match="Unexpected Parquet"):
            verify_export(con, root, 20261207, max_papers_parts=1)
        stray.unlink()

        # Deleting unchosen part-00001 still works in subset mode (partial Batch download)
        part1 = root / "papers" / "part-00001.parquet"
        part1_bytes = part1.read_bytes()
        part1.unlink()
        subset_partial = verify_export(con, root, 20261207, pinned_sha256=pin, max_papers_parts=1)
        assert subset_partial["papers_parts_used"] == 1
        with pytest.raises(ValueError, match="Expected export part"):
            verify_export(con, root, 20261207)
        part1.write_bytes(part1_bytes)

        # Corrupting CRC32C is caught when pinned
        data["files"]["papers"][0]["crc32c"] = "AAAAAA=="
        raw_bad = json.dumps(data).encode()
        (root / "manifest.json").write_bytes(raw_bad)
        with pytest.raises(ValueError, match="CRC32C mismatch"):
            verify_export(con, root, pinned_sha256=hashlib.sha256(raw_bad).hexdigest())


async def test_subset_mode_and_telemetry_reporting(tmp_path: Path) -> None:
    root = tmp_path / "export"
    out_subset = tmp_path / "out_subset"
    out_full = tmp_path / "out_full"
    papers = [
        {
            "corpusid": 1,
            "title": TITLE,
            "authors": ["John Smith"],
            "year": 2020,
            "externalids": {"DOI": "10.1000/abc"},
        },
        {
            "corpusid": 2,
            "title": TITLE,
            "authors": ["J. Smith"],
            "year": 2020,
            "externalids": {"DOI": "10.1000/ABC"},
        },
        {
            "corpusid": 101,
            "title": "High-Resolution Climate Modeling of East Asian Monsoon Variability",
            "authors": ["Yuming Wang"],
            "year": 2021,
            "externalids": {"DOI": "10.1000/def"},
        },
        {
            "corpusid": 102,
            "title": "High-Resolution Climate Modeling of East Asian Monsoon Variability",
            "authors": ["Wang Ym"],
            "year": 2021,
            "externalids": {"DOI": "10.1000/def"},
        },
    ]
    meta = _write_pr125_parquet(
        root,
        papers,
        [{"corpusid": 1, "work_id": 9}, {"corpusid": 101, "work_id": 10}],
        [{"corpusid": 1}, {"corpusid": 101}],
        [{"work_id": 9}, {"work_id": 10}],
        paper_parts=2,
    )
    _, pin = _write_manifest(root, meta)

    detector = DuckDbDuplicateDetector()
    sub_res = await detector.detect(
        DetectOptions(
            input_dir=root,
            output_dir=out_subset,
            manifest_sha256=pin,
            max_papers_parts=1,
            threads=1,
            temp_dir=tmp_path / "scratch",
        )
    )
    assert sub_res.subset_mode is True
    assert sub_res.papers == 2
    assert sub_res.papers_parts_used == 1
    assert sub_res.papers_parts_total == 2
    assert sub_res.scored_pairs == 1
    assert sub_res.peak_rss_bytes > 0
    assert sub_res.telemetry.subset.corpus_scale_factor == 2.0
    assert set(sub_res.telemetry.phases_seconds) >= {
        "verify_export",
        "stage_papers",
        "blocking_passes",
        "candidate_records",
        "score_candidates",
        "quality_gate",
        "closure",
        "write_outputs",
        "total",
    }

    counts = json.loads((out_subset / "counts.json").read_text(encoding="utf-8"))
    assert "selected_files" not in counts["export"]
    assert counts["telemetry"]["subset"]["enabled"] is True
    assert counts["telemetry"]["subset"]["corpus_scale_factor"] == 2.0
    assert counts["telemetry"]["candidate_counts"]["papers_loaded"] == 2
    assert counts["telemetry"]["peak_rss_bytes"] > 0

    full_res = await detector.detect(
        DetectOptions(input_dir=root, output_dir=out_full, manifest_sha256=pin, threads=1)
    )
    assert full_res.subset_mode is False
    assert full_res.papers == 4
    assert full_res.scored_pairs == 2
    assert full_res.telemetry.subset.corpus_scale_factor is None


def test_end_to_end_closure_vetoes_keep_retraction_and_gate(tmp_path: Path) -> None:
    in_dir = tmp_path / "export"
    out_dir = tmp_path / "output"

    papers: list[dict[str, Any]] = [
        {
            "corpusid": 101,
            "title": "Graph Neural Networks for Molecular Property Prediction in Drug Discovery",
            "authors": ["Alice Chen", "Bob Mueller"],
            "year": 2022,
            "venue": "Nature Machine Intelligence",
            "journal": {"name": "Nature Machine Intelligence", "volume": "4", "pages": "100-112"},
            "externalids": {"DOI": "10.1038/s42256-022-00101-1"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 12,
        },
        {
            "corpusid": 102,
            "title": "Graph Neural Networks for Molecular Property Prediction in Drug Discovery",
            "authors": ["Chen A", "Mueller B"],
            "year": 2022,
            "venue": "Nature Machine Intelligence",
            "journal": {"name": "Nature Machine Intelligence", "volume": "4", "pages": "100-112"},
            "externalids": {"DOI": "10.1038/s42256-022-00101-1"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 145,
        },
        {
            "corpusid": 103,
            "title": "Graph Neural Networks for Molecular Property Prediction in Drug Discovery",
            "authors": ["Alice Chen", "Bob Mueller"],
            "year": 2021,
            "venue": "arXiv",
            "externalids": {"DOI": "10.48550/arXiv.2105.00101", "ArXiv": "2105.00101"},
            "publicationtypes": [],
            "citationcount": 300,
        },
        {
            "corpusid": 104,
            "title": (
                "Retraction Note: Graph Neural Networks for Molecular Property Prediction "
                "in Drug Discovery"
            ),
            "authors": ["Alice Chen", "Bob Mueller"],
            "year": 2023,
            "venue": "Nature Machine Intelligence",
            "externalids": {"DOI": "10.1038/s42256-023-00999-9"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 2,
        },
        {
            "corpusid": 201,
            "title": "Longitudinal Outcomes of Cardiac Rehabilitation in Older Adults",
            "authors": ["David Kim", "Sarah Patel"],
            "year": 2020,
            "venue": "European Heart Journal",
            "externalids": {"DOI": "10.1093/eurheartj/ehaa111"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 40,
        },
        {
            "corpusid": 202,
            "title": "Longitudinal Outcomes of Cardiac Rehabilitation in Older Adults",
            "authors": ["David Kim", "Sarah Patel"],
            "year": 2020,
            "venue": "European Heart Journal",
            "externalids": {"DOI": "10.1093/eurheartj/ehaa222"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 15,
        },
        {
            "corpusid": 401,
            "title": (
                "Thermal Conductivity of Nanocrystalline Silicon Thin Films "
                "at Cryogenic Temperatures"
            ),
            "authors": ["Lukas Weber", "Elena Fischer"],
            "year": 2019,
            "venue": "Annalen der Physik",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 18,
        },
        {
            "corpusid": 402,
            "title": (
                "Warmeleitfahigkeit von nanokristallinen Siliziumdunnschichten "
                "bei kryogenen Temperaturen"
            ),
            "authors": ["L. Weber", "E. Fischer"],
            "year": 2019,
            "venue": "Annalen der Physik",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 4,
        },
        {
            "corpusid": 601,
            "title": "Flora of the Eastern Alpine Grasslands Part I",
            "authors": ["Martin Hofer"],
            "year": 2018,
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 9,
        },
        {
            "corpusid": 602,
            "title": "Flora of the Eastern Alpine Grasslands Part II",
            "authors": ["Martin Hofer"],
            "year": 2018,
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 7,
        },
    ]
    xwalk: list[dict[str, Any]] = [
        {"corpusid": 101, "work_id": 5001, "match_key": "title", "shared_work": True},
        {"corpusid": 102, "work_id": 5001, "match_key": "doi", "shared_work": True},
        {"corpusid": 401, "work_id": 5002, "match_key": "title", "shared_work": True},
        {"corpusid": 402, "work_id": 5002, "match_key": "title", "shared_work": True},
    ]
    abstracts = [{"corpusid": 102, "source": "s2"}]
    oa = [
        {
            "work_id": 5001,
            "type": "article",
            "language": "en",
            "is_retracted": True,
            "is_paratext": False,
        },
        {
            "work_id": 5002,
            "type": "article",
            "language": "de",
            "is_retracted": False,
            "is_paratext": False,
        },
    ]
    # Container DOI (>50 listings) + conflicting PMIDs + 300 independent P1 pairs for real gate
    for cid in range(700, 751):
        papers.append(
            {
                "corpusid": cid,
                "title": "Shared book entry" if cid < 702 else f"Item {cid}",
                "externalids": {"DOI": "10.1000/book"},
                "authors": ["Jane Doe"],
            }
        )
    xwalk.extend({"corpusid": cid, "work_id": 7000} for cid in (700, 701))
    for cid, pmid in enumerate(("", "123", "456"), 810):
        papers.append(
            {
                "corpusid": cid,
                "title": "Iron transport across membranes",
                "authors": ["A. Wu"],
                "externalids": {"DOI": "10.1000/iron", "PubMed": pmid},
            }
        )
        xwalk.append({"corpusid": cid, "work_id": 8100})
    for i in range(300):
        for cid in (1000 + 2 * i, 1001 + 2 * i):
            papers.append(
                {"corpusid": cid, "title": f"Study of flux {i}", "authors": ["Jane Smith"]}
            )
            xwalk.append({"corpusid": cid, "work_id": 6000 + i})

    meta = _write_pr125_parquet(in_dir, papers, xwalk, abstracts, oa)
    _, pin = _write_manifest(in_dir, meta)

    # First run without reviews: nothing hidden
    unreviewed = run_detection(
        DetectOptions(input_dir=in_dir, output_dir=out_dir, build_id=20261207, rule_version="v2.2")
    )
    assert unreviewed.hidden_records == 0
    sample = [
        json.loads(line)
        for line in (out_dir / "hide_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(sample) == 300

    # Approve all sampled P1 pairs with two judges + human review + manifest pin
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    answers = tmp_path / "answers.jsonl"
    labels_text = "".join(
        json.dumps({"qid": q["qid"], "label": "same_record"}) + "\n" for q in sample
    )
    first.write_text(labels_text, encoding="utf-8")
    second.write_text(labels_text, encoding="utf-8")
    items = json.loads((out_dir / "human_items.json").read_text(encoding="utf-8"))
    answers.write_text(
        "".join(json.dumps({"pid": it["pid"], "label": "same_record"}) + "\n" for it in items),
        encoding="utf-8",
    )

    reviewed = run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            build_id=20261207,
            rule_version="v2.2",
            manifest_sha256=pin,
            judgments=(first, second),
            human_answers=answers,
        )
    )
    assert reviewed.hidden_records >= 301
    counts = json.loads((out_dir / "counts.json").read_text(encoding="utf-8"))
    assert counts["quality_gate"]["strata"]["P1"]["passed"] is True
    assert counts["only_via_openalex"]["total_pairs"] >= 1

    with duckdb.connect() as con:
        groups = {
            int(r[0]): (int(r[2]), bool(r[4]), bool(r[11]))
            for r in con.execute(
                "SELECT * FROM read_parquet(?)", [str(out_dir / "paper_groups.parquet")]
            ).fetchall()
        }
        assert groups[101] == (102, True, True)
        assert groups[102] == (102, False, True)
        assert {103, 104, 201, 202, 601, 602, 700, 701, 810, 811, 812}.isdisjoint(groups)
        container = con.execute(
            "SELECT evidence, hide_candidate FROM read_parquet(?) WHERE cid_a=700 AND cid_b=701",
            [str(out_dir / "pairs_all.parquet")],
        ).fetchone()
        assert (
            container is not None and (int(container[0]) & BIT_CONTAINER_DOI) and not container[1]
        )
        conflict = con.execute(
            "SELECT evidence, hide_candidate FROM read_parquet(?) WHERE cid_a=811 AND cid_b=812",
            [str(out_dir / "pairs_all.parquet")],
        ).fetchone()
        assert conflict is not None and (int(conflict[0]) & BIT_PMID_CONFLICT) and not conflict[1]


def test_memory_guard_check_sample_and_non_candidate_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, out = tmp_path / "input", tmp_path / "output"
    papers = [
        {
            "corpusid": i,
            "title": TITLE,
            "venue": "Methods",
            "externalids": {"DOI": "10.1000/abc"} if i <= 2 else {},
        }
        for i in range(1, 22)
    ]
    papers.append({"corpusid": 22, "title": "Independent data"})
    meta = _write_pr125_parquet(
        root,
        papers,
        [{"corpusid": 22, "work_id": 9}],
        [{"corpusid": 22}],
        [{"work_id": 9, "type": "dataset"}],
    )
    _write_manifest(root, meta)
    monkeypatch.setattr(duckdb_detector, "LOAD_BATCH", 3)

    with pytest.raises(DetectionMemoryError):
        run_detection(
            DetectOptions(input_dir=root, output_dir=out, threads=1, python_memory_budget="1")
        )
    assert not list(out.iterdir())

    # check-sample mode writes no outputs and returns telemetry
    sample_res = run_detection(DetectOptions(input_dir=root, check_sample=True, threads=1))
    assert sample_res.check_sample is True
    assert sample_res.output_dir is None
    assert sample_res.papers == 22
    assert sample_res.scored_pairs == 1

    # Full run preserves recurring-item flags even for non-candidate papers
    full_res = run_detection(DetectOptions(input_dir=root, output_dir=out, threads=1))
    assert full_res.paper_flags_rows == 22
    with duckdb.connect() as db:
        flags = db.execute(
            "SELECT corpusid, series_id, series_size FROM read_parquet(?)",
            [str(out / "paper_flags.parquet")],
        ).fetchall()
        ev_row = db.execute(
            "SELECT evidence, hide_candidate FROM read_parquet(?)",
            [str(out / "pairs_all.parquet")],
        ).fetchone()
    sid = stable_u64(f"recurring_item|{TITLE.lower()}|methods")
    assert flags == [(i, sid, 21) for i in range(1, 22)] + [(22, None, None)]
    assert ev_row is not None and (int(ev_row[0]) & BIT_GENERIC_TITLE) and not ev_row[1]


def test_batched_load_and_memory_guard_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_size("16GB") == 16 * 10**9
    assert parse_size("14.9 GiB") == int(14.9 * 2**30)
    monkeypatch.setattr(duckdb_detector, "_memory_limit", lambda: 6 * 2**30)
    with duckdb.connect() as db:
        db.execute("SET memory_limit = '1GB'")
        available = MemoryGuard.beside_duckdb(db, None).budget
        assert 0 < available < 5 * 2**30
        assert MemoryGuard.beside_duckdb(db, "42GB").budget == available
        assert MemoryGuard.beside_duckdb(db, "2GB").budget == 2 * 10**9

    papers = [
        {"corpusid": 1, "title": TITLE, "authors": ["John Smith"], "year": 2020},
        {"corpusid": 2, "title": TITLE, "authors": ["J. Smith"], "year": 2020},
    ]
    _write_pr125_parquet(tmp_path, papers, [{"corpusid": 1, "work_id": 9}], [], [{"work_id": 9}])
    with duckdb.connect() as db:
        loaded, counts = load_enriched_papers(db, tmp_path)
        assert len(loaded) == counts["papers"] == 2
        bound = candidate_pair_bound(db)
        pairs, _, _, _ = run_blocking_passes(db)
        assert bound >= len(pairs) == 1
        with pytest.raises(MemoryBudgetError):
            stage_papers(db, tmp_path, MemoryGuard(10))


def test_p5_title_gate_matches_multiset_distance() -> None:
    for left, right in [
        ("", ""),
        ("字", "字a"),
        ("a" * 21, "a" * 25),  # length gap exactly 10%
        ("a" * 22, "a" * 26),
        ("a" * 42 + "b", "a" * 38 + "b" * 5),  # equal lengths, exactly 10%
        ("文" * 43 + "本", "文" * 39 + "本" * 5),
        ("abab" * 10, "baba" * 10),
        ("a" * 36 + "b" * 3, "a" * 41),  # length gap and unmatched grams only fail together
    ]:
        expected = rules.ngram_distance(left, right) < 0.10
        for a, b in [(left, right), (right, left)]:
            assert duckdb_detector.p5_title_match(a, b, a, b, False, False) == expected


def test_p5_arrow_filter_preserves_notices_and_other_passes() -> None:
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE papers_norm AS SELECT * FROM (VALUES
                (1, 'erratum to a sufficiently long article', 'a sufficiently long article', true),
                (2, 'a sufficiently long article', 'a sufficiently long article', false),
                (3, 'a completely unrelated title', 'a completely unrelated title', false)
            ) p(corpusid, tn, tn_base, is_notice);
            CREATE TEMP TABLE candidates AS SELECT * FROM (VALUES
                (1, 2, 16), (1, 3, 16), (2, 3, 17)
            ) c(cid_a, cid_b, mask)
        """)
        assert duckdb_detector._drop_p5_title_misses(con) == 1  # pyright: ignore[reportPrivateUsage]
        assert con.execute("FROM candidates ORDER BY cid_a").fetchall() == [(1, 2, 16), (2, 3, 17)]


def test_shared_work_metadata_uses_hashable_owner_lookup(tmp_path: Path) -> None:
    papers = [{"corpusid": cid, "title": TITLE} for cid in range(1, 5)]
    _write_pr125_parquet(
        tmp_path,
        papers,
        [
            {"corpusid": 1, "work_id": 9},
            {"corpusid": 2, "work_id": 9, "match_key": "pmid"},
            {"corpusid": 3, "work_id": 10, "shared_work": False},
        ],
        [],
        [{"work_id": 9, "type": "patent"}, {"work_id": 10, "type": "dataset"}, {"work_id": 11}],
    )
    with duckdb.connect() as db:
        records, counts = load_enriched_papers(db, tmp_path)
        assert [records[i]["oa_type"] for i in range(1, 5)] == ["patent", "", "dataset", ""]
        assert counts["openalex_works"] == 2
        plan = db.execute("EXPLAIN SELECT corpusid, oa_type FROM enriched").fetchone()
        assert plan and "BLOCKWISE_NL_JOIN" not in plan[1]


def test_letters_under_one_doi_and_closure_without_chaining(tmp_path: Path) -> None:
    nejm = {"name": "The New England journal of medicine", "volume": "371", "pages": ""}
    landray, hu = ["M. Landray", "R. Haynes"], ["Miao Hu", "B. Tomlinson"]
    groups_in: list[list[tuple[list[str], str, str]]] = [
        [(landray, "25390748", "1943-4"), (hu, "25390751", "1941-2")],
        [(landray, "25390748", "1943-4"), (hu, "25390751", "1941-2"), ([], "", "")],
    ]
    papers: list[dict[str, Any]] = []
    for i, listings in enumerate(groups_in):
        for side, (authors, pmid, pages) in enumerate(listings):
            ids = {"DOI": f"10.1056/nejmc14{i:05d}"} | ({"PubMed": pmid} if pmid else {})
            papers.append(
                {
                    "corpusid": 10 * i + side + 1,
                    "title": f"Niacin for reduction of cardiovascular risk {i}",
                    "authors": authors,
                    "year": 2014,
                    "externalids": ids,
                    "journal": nejm | {"pages": pages},
                }
            )
    _write_pr125_parquet(tmp_path, papers, [], [], [])
    with duckdb.connect() as con:
        guard = MemoryGuard.beside_duckdb(con, "256MB")
        stage_papers(con, tmp_path, guard)
        duckdb_detector._stage_passes(con, guard, title_gate=True)  # pyright: ignore[reportPrivateUsage]
        records = duckdb_detector._candidate_records(con, guard)  # pyright: ignore[reportPrivateUsage]
        scored, _ = duckdb_detector._score_candidates(con, records)  # pyright: ignore[reportPrivateUsage]
    for p in scored:
        if p["hide_candidate"]:
            p["tier"] = "sure"
    rows, links, stats = build_groups_and_links(records, scored, set(), "test", 1)
    assert not any(r["is_hidden"] for r in rows)
    assert stats["quarantined_record_papers"] == 3
    linked = {
        (int(r["corpusid"]), int(r["other_corpusid"]))
        for r in links
        if r["relation"] == "also_listed_as" and r["corpusid"] < r["other_corpusid"]
    }
    assert (1, 2) not in linked
    assert linked == {(11, 13), (12, 13)}


def test_release_atomic_staging_refuses_non_empty_output(tmp_path: Path) -> None:
    root = tmp_path / "export"
    out = tmp_path / "release_out"
    history = tmp_path / "exclusions.txt"
    history.write_text("corpusid:999\n", encoding="utf-8")
    papers = [
        {"corpusid": 1, "title": TITLE, "authors": ["John Smith"], "year": 2020},
        {"corpusid": 2, "title": TITLE, "authors": ["J. Smith"], "year": 2020},
    ]
    meta = _write_pr125_parquet(
        root, papers, [{"corpusid": 1, "work_id": 9}], [{"corpusid": 1}], [{"work_id": 9}]
    )
    _write_manifest(root, meta)
    res = run_detection(
        DetectOptions(input_dir=root, output_dir=out, release_exclusions=history, threads=1)
    )
    assert res.output_dir == str(out.resolve())
    assert (out / "counts.json").is_file()
    with pytest.raises(DetectionRefused, match="new or empty"):
        run_detection(
            DetectOptions(input_dir=root, output_dir=out, release_exclusions=history, threads=1)
        )


def test_build_tables_exposes_groups_links_and_flags(tmp_path: Path) -> None:
    _write_pr125_parquet(
        tmp_path,
        [
            {
                "corpusid": cid,
                "title": "Compatible listings",
                "citationcount": 10 if cid == 2 else 0,
            }
            for cid in (1, 2, 3)
        ],
    )
    with duckdb.connect() as db:
        papers, _ = load_enriched_papers(db, tmp_path)

    def edge(a: int, b: int) -> dict[str, Any]:
        return {
            "cid_a": a,
            "cid_b": b,
            "cls": "dup_high",
            "tier": "sure",
            "primary_pass": 1,
            "evidence": 1,
            "subtype": "id_double",
        }

    groups, _, _, stats = build_tables(papers, [edge(1, 2), edge(2, 3)], set(), set(), "test", 1)
    assert not groups and stats["quarantined_record_papers"] == 3
    groups, _, _, _ = build_tables(
        papers, [edge(1, 2), edge(2, 3), edge(1, 3)], set(), set(), "test", 1
    )
    assert {g["corpusid"] for g in groups if g["is_hidden"]} == {1, 3}
    assert set(PARTS) == {"papers", "xwalk", "abstracts", "openalex_works"}


def test_parallel_staging_and_streaming_closure_parity(tmp_path: Path) -> None:
    """Verify exact logical parity across single-part, multi-part, and parallel staging.

    Covers both unreviewed and mock-approved quality-gate runs (populating ``paper_groups``),
    plus ``telemetry.stage_workers`` and ``telemetry.phase_peak_rss_mb``.
    """
    papers: list[dict[str, Any]] = [
        # P1 + P2 + P4 duplicate pair + preprint version + retraction notice
        {
            "corpusid": 101,
            "title": "Stochastic Optimal Transport for Large Scale Population Genomics",
            "authors": ["Elena Rossi", "Lukas Weber"],
            "year": 2023,
            "venue": "Nature Genetics",
            "journal": {"name": "Nature Genetics", "volume": "55", "pages": "10-22"},
            "externalids": {"DOI": "10.1038/ng-2023-001"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 15,
        },
        {
            "corpusid": 102,
            "title": "Stochastic Optimal Transport for Large Scale Population Genomics",
            "authors": ["Rossi E", "Weber L"],
            "year": 2023,
            "venue": "Nature Genetics",
            "journal": {"name": "Nature Genetics", "volume": "55", "pages": "10-22"},
            "externalids": {"DOI": "10.1038/ng-2023-001"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 90,
        },
        {
            "corpusid": 103,
            "title": "Stochastic Optimal Transport for Large Scale Population Genomics",
            "authors": ["Elena Rossi", "Lukas Weber"],
            "year": 2022,
            "venue": "bioRxiv",
            "externalids": {"DOI": "10.1101/2022.09.0001"},
            "publicationtypes": [],
            "citationcount": 5,
        },
        {
            "corpusid": 104,
            "title": (
                "Retraction Note: Stochastic Optimal Transport for Large Scale Population Genomics"
            ),
            "authors": ["Elena Rossi", "Lukas Weber"],
            "year": 2024,
            "venue": "Nature Genetics",
            "externalids": {"DOI": "10.1038/ng-2024-999"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 1,
        },
        # Series part conflict -> multipart series flag
        {
            "corpusid": 201,
            "title": "Atlas of Alpine Bryophyte Communities in Central Europe Part I",
            "authors": ["Hannah Keller"],
            "year": 2021,
            "venue": "Botanical Review",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 8,
        },
        {
            "corpusid": 202,
            "title": "Atlas of Alpine Bryophyte Communities in Central Europe Part II",
            "authors": ["Hannah Keller"],
            "year": 2021,
            "venue": "Botanical Review",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 6,
        },
        # P5 near-title pair (MinHash LSH)
        {
            "corpusid": 301,
            "title": "Distributed Spectral Clustering over Dynamic Hypergraph Streams",
            "authors": ["Wei Wang", "Min Zhao"],
            "year": 2020,
            "venue": "ICML",
            "externalids": {},
            "publicationtypes": ["Conference"],
            "citationcount": 20,
        },
        {
            "corpusid": 302,
            "title": "Distributed Spectral Clustering over Dynamic Hypergraph Stream",
            "authors": ["W. Wang", "M. Zhao"],
            "year": 2021,
            "venue": "ICML",
            "externalids": {},
            "publicationtypes": ["Conference"],
            "citationcount": 12,
        },
        # Front-matter recurring items
        {
            "corpusid": 401,
            "title": "Editorial Board",
            "authors": [],
            "year": 2020,
            "venue": "Nature Genetics",
            "externalids": {},
        },
        {
            "corpusid": 402,
            "title": "Editorial Board",
            "authors": [],
            "year": 2021,
            "venue": "Nature Genetics",
            "externalids": {},
        },
    ]
    xwalk: list[dict[str, Any]] = [
        {"corpusid": 101, "work_id": 9001, "match_key": "title", "shared_work": True},
        {"corpusid": 102, "work_id": 9001, "match_key": "doi", "shared_work": True},
    ]
    abstracts = [{"corpusid": 102, "source": "s2"}]
    oa = [
        {
            "work_id": 9001,
            "type": "article",
            "language": "en",
            "is_retracted": True,
            "is_paratext": False,
        }
    ]
    # Add 300 independent P1 pairs so mock approvals satisfy Wilson lower95 >= 0.98.
    for i in range(300):
        for cid in (1000 + 2 * i, 1001 + 2 * i):
            papers.append(
                {
                    "corpusid": cid,
                    "title": f"High Precision Calorimetry Benchmark Experiment Number {i:04d}",
                    "authors": ["Jane Smith"],
                    "year": 2022,
                    "externalids": {"DOI": f"10.1000/cal.{i:04d}"},
                }
            )
            xwalk.append(
                {
                    "corpusid": cid,
                    "work_id": 20_000 + i,
                    "match_key": "doi",
                    "shared_work": True,
                }
            )

    in_multi = tmp_path / "export_multi"
    meta_multi = _write_pr125_parquet(in_multi, papers, xwalk, abstracts, oa, paper_parts=4)
    _, pin_multi = _write_manifest(in_multi, meta_multi)

    in_single = tmp_path / "export_single"
    meta_single = _write_pr125_parquet(in_single, papers, xwalk, abstracts, oa, paper_parts=1)
    _, pin_single = _write_manifest(in_single, meta_single)

    def _read_sorted(path: Path, order_cols: str) -> list[tuple[Any, ...]]:
        with duckdb.connect() as db:
            return db.execute(
                f"SELECT * FROM read_parquet(?) ORDER BY {order_cols}", [str(path)]
            ).fetchall()

    def _logical_counts(path: Path) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return {
            k: data[k]
            for k in (
                "build_id",
                "rule_version",
                "input_counts",
                "pass_stats",
                "dedup_pairs",
                "only_via_openalex",
                "groups",
                "links",
                "flags",
                "judge_sample",
                "quality_gate",
            )
        }

    # 1. Unreviewed run: single-worker vs 3-worker multi-part vs 3-worker sliced single-part
    out_w1 = tmp_path / "out_w1"
    out_w3_multi = tmp_path / "out_w3_multi"
    out_w3_single = tmp_path / "out_w3_single"

    res_w1 = run_detection(
        DetectOptions(
            input_dir=in_multi,
            output_dir=out_w1,
            checkpoint_dir=tmp_path / "review",
            manifest_sha256=pin_multi,
            threads=2,
            stage_workers=1,
        )
    )
    res_w3_multi = run_detection(
        DetectOptions(
            input_dir=in_multi,
            output_dir=out_w3_multi,
            manifest_sha256=pin_multi,
            threads=2,
            stage_workers=3,
        )
    )
    res_w3_single = run_detection(
        DetectOptions(
            input_dir=in_single,
            output_dir=out_w3_single,
            manifest_sha256=pin_single,
            threads=2,
            stage_workers=3,
        )
    )

    assert res_w1.telemetry.stage_workers == 1
    assert res_w3_multi.telemetry.stage_workers == 3
    assert res_w3_single.telemetry.stage_workers == 3
    assert res_w3_multi.telemetry.phase_peak_rss_mb is not None
    assert "stage_papers" in res_w3_multi.telemetry.phase_peak_rss_mb

    for other in (out_w3_multi, out_w3_single):
        assert _read_sorted(out_w1 / "pairs_all.parquet", "cid_a, cid_b") == _read_sorted(
            other / "pairs_all.parquet", "cid_a, cid_b"
        )
        assert _read_sorted(
            out_w1 / "paper_links.parquet", "corpusid, relation, other_corpusid"
        ) == _read_sorted(other / "paper_links.parquet", "corpusid, relation, other_corpusid")
        assert _read_sorted(out_w1 / "paper_groups.parquet", "corpusid") == _read_sorted(
            other / "paper_groups.parquet", "corpusid"
        )
        assert _read_sorted(out_w1 / "paper_flags.parquet", "corpusid") == _read_sorted(
            other / "paper_flags.parquet", "corpusid"
        )
        assert (out_w1 / "judge_sample.jsonl").read_text(encoding="utf-8") == (
            other / "judge_sample.jsonl"
        ).read_text(encoding="utf-8")

    assert _logical_counts(out_w1 / "counts.json") == _logical_counts(out_w3_multi / "counts.json")

    # 2. Approved run with mock Stage-1 + Stage-2 labels -> populates paper_groups (>0 rows)
    sample = [
        json.loads(line)
        for line in (out_w1 / "hide_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items = json.loads((out_w1 / "human_items.json").read_text(encoding="utf-8"))
    j1 = tmp_path / "judge1.jsonl"
    j2 = tmp_path / "judge2.jsonl"
    hum = tmp_path / "human.jsonl"
    j_txt = "".join(
        json.dumps({"qid": row["qid"], "label": "same_record"}) + "\n" for row in sample
    )
    j1.write_text(j_txt, encoding="utf-8")
    j2.write_text(j_txt, encoding="utf-8")
    hum.write_text(
        "".join(json.dumps({"pid": it["pid"], "label": "same_record"}) + "\n" for it in items),
        encoding="utf-8",
    )

    out_app_w1 = tmp_path / "out_app_w1"
    out_app_w3 = tmp_path / "out_app_w3"
    app_w1 = run_detection(
        DetectOptions(
            input_dir=in_multi,
            output_dir=out_app_w1,
            checkpoint_dir=tmp_path / "review",
            checkpoint_sha256=res_w1.checkpoint_sha256,
            manifest_sha256=pin_multi,
            judgments=(j1, j2),
            human_answers=hum,
            threads=2,
            stage_workers=1,
        )
    )
    app_w3 = run_detection(
        DetectOptions(
            input_dir=in_multi,
            output_dir=out_app_w3,
            manifest_sha256=pin_multi,
            judgments=(j1, j2),
            human_answers=hum,
            threads=2,
            stage_workers=3,
        )
    )
    assert res_w1.checkpoint_sha256 and "restore_checkpoint" in app_w1.telemetry.phases_seconds
    assert "score_candidates" not in app_w1.telemetry.phases_seconds
    assert app_w1.paper_groups_rows >= 602
    assert app_w1.hidden_records >= 301
    assert app_w3.paper_groups_rows == app_w1.paper_groups_rows
    assert app_w3.hidden_records == app_w1.hidden_records
    assert _read_sorted(out_app_w1 / "paper_groups.parquet", "corpusid") == _read_sorted(
        out_app_w3 / "paper_groups.parquet", "corpusid"
    )
    assert _read_sorted(
        out_app_w1 / "paper_links.parquet", "corpusid, relation, other_corpusid"
    ) == _read_sorted(out_app_w3 / "paper_links.parquet", "corpusid, relation, other_corpusid")
    assert _read_sorted(out_app_w1 / "paper_flags.parquet", "corpusid") == _read_sorted(
        out_app_w3 / "paper_flags.parquet", "corpusid"
    )
    assert _logical_counts(out_app_w1 / "counts.json") == _logical_counts(
        out_app_w3 / "counts.json"
    )

    (tmp_path / "review" / "scored_pairs.parquet").write_bytes(b"corrupt")
    with pytest.raises(DetectionRefused, match="SHA-256 mismatch for scored_pairs"):
        run_detection(
            DetectOptions(
                input_dir=in_multi,
                output_dir=tmp_path / "out_corrupt",
                manifest_sha256=pin_multi,
                checkpoint_dir=tmp_path / "review",
                checkpoint_sha256=res_w1.checkpoint_sha256,
            )
        )


def test_worker_duckdb_memory_limit_temp_directory_and_rusage_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workers get capped memory_limit + per-worker temp_directory; RSS includes RUSAGE_CHILDREN."""
    # 1. Worker memory plan guarantees parent + effective_workers * cap <= duckdb_limit_bytes
    for total_bytes, workers in (
        (96 * 10**9, 16),
        (2 * 10**9, 4),
        (512 * 10**6, 16),
        (100 * 10**6, 4),
    ):
        eff_w, cap, parent_cap = duckdb_detector._plan_parallel_worker_memory(  # pyright: ignore[reportPrivateUsage]
            total_bytes, workers
        )
        assert 1 <= eff_w <= workers
        assert parent_cap + cap * eff_w <= total_bytes
        assert cap * eff_w <= total_bytes // 2

    # Tight budget (512MB, 16 requested workers) clamps concurrency down instead of overcommitting
    eff_small, cap_small, parent_small = duckdb_detector._plan_parallel_worker_memory(  # pyright: ignore[reportPrivateUsage]
        512 * 10**6, 16
    )
    assert eff_small < 16
    assert parent_small + eff_small * cap_small <= 512 * 10**6

    # Sample mode forces serial staging even if stage_workers is explicitly requested
    assert (
        duckdb_detector._resolve_stage_workers(  # pyright: ignore[reportPrivateUsage]
            4, total_papers=100, threads=4, check_sample=True, collect_enabled=False
        )
        == 1
    )

    # 2. _open_worker_connection applies threads=1, memory_limit, and temp_directory
    worker_tmp = tmp_path / "duck_scratch" / "worker-00000"
    wcon = duckdb_detector._open_worker_connection("128MiB", worker_tmp)  # pyright: ignore[reportPrivateUsage]
    try:
        settings = wcon.execute(
            "SELECT current_setting('threads'), "
            "current_setting('memory_limit'), "
            "current_setting('temp_directory')"
        ).fetchone()
        assert settings is not None
        assert int(settings[0]) == 1
        assert parse_size(str(settings[1])) == 128 * 2**20
        assert Path(str(settings[2])).resolve() == worker_tmp.resolve()
    finally:
        wcon.close()

    # 3. _stage_papers_parallel passes capped memory_limit + temp_directory under duck_temp_path
    in_dir = tmp_path / "export"
    duck_tmp = tmp_path / "duck_tmp"
    duck_tmp.mkdir()
    papers = [
        {"corpusid": i, "title": f"Bounded worker paper {i}", "authors": ["Jane Smith"]}
        for i in range(1, 13)
    ]
    meta = _write_pr125_parquet(
        in_dir,
        papers,
        [{"corpusid": 1, "work_id": 9}],
        [{"corpusid": 1}],
        [{"work_id": 9}],
        paper_parts=3,
    )
    _, pin = _write_manifest(in_dir, meta)

    submitted_tasks: list[tuple[Any, ...]] = []
    real_executor = ProcessPoolExecutor

    class _SpyExecutor:
        def __init__(self, *, max_workers: int, mp_context: object) -> None:
            self._inner = real_executor(max_workers=max_workers, mp_context=cast(Any, mp_context))

        def __enter__(self) -> _SpyExecutor:
            self._inner.__enter__()
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
        ) -> None:
            self._inner.__exit__(exc_type, exc_val, exc_tb)

        def submit(
            self,
            fn: Callable[[tuple[Any, ...]], tuple[int, int, int, int]],
            arg: tuple[Any, ...],
        ) -> Future[tuple[int, int, int, int]]:
            submitted_tasks.append(arg)
            return self._inner.submit(fn, arg)

    monkeypatch.setattr(duckdb_detector, "ProcessPoolExecutor", _SpyExecutor)
    out_dir = tmp_path / "out_parallel"
    res = run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            manifest_sha256=pin,
            memory_limit="768MB",
            threads=2,
            stage_workers=3,
            temp_dir=duck_tmp,
        )
    )
    assert len(submitted_tasks) == 3
    seen_worker_dirs: set[str] = set()
    for task in submitted_tasks:
        worker_mem_str = str(task[7])
        worker_dir_path = Path(str(task[8]))
        assert parse_size(worker_mem_str) * 3 <= parse_size("768MB")
        assert duck_tmp.resolve() in worker_dir_path.resolve().parents
        assert not worker_dir_path.exists()  # cleaned up in worker finally
        seen_worker_dirs.add(str(worker_dir_path))
    assert len(seen_worker_dirs) == 3

    counts = json.loads((out_dir / "counts.json").read_text(encoding="utf-8"))
    preflight = counts["memory_preflight"]
    assert preflight["worker_duckdb_memory_limit_bytes"] * 3 <= preflight["duckdb_limit_bytes"]
    assert res.telemetry.worker_peak_rss_bytes is not None
    assert res.telemetry.worker_peak_rss_bytes > 0

    # 4. _peak_rss_bytes includes both RUSAGE_SELF and RUSAGE_CHILDREN on macOS and Linux
    def _fake_rusage(who: int) -> SimpleNamespace:
        if who == resource.RUSAGE_SELF:
            return SimpleNamespace(ru_maxrss=1000)
        if who == resource.RUSAGE_CHILDREN:
            return SimpleNamespace(ru_maxrss=250)
        raise AssertionError(f"unexpected rusage target {who}")

    monkeypatch.setattr(resource, "getrusage", _fake_rusage)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert duckdb_detector._peak_rss_bytes() == 1250  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(sys, "platform", "linux")
    assert duckdb_detector._peak_rss_bytes() == 1250 * 1024  # pyright: ignore[reportPrivateUsage]


def test_streaming_tiny_closure_batch_and_rec_cache_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forcing tiny CLOSURE_BATCH_PAPERS, REC_CACHE_MAX, and LOAD_BATCH preserves exact parity."""
    in_dir = tmp_path / "export"
    papers: list[dict[str, Any]] = [
        # 3-paper duplicate cluster + preprint version + retraction notice
        {
            "corpusid": 10,
            "title": "Variational Inference for Hierarchical Bayesian Time Series Models",
            "authors": ["Clara Novak", "Tomasz Kowalski"],
            "year": 2023,
            "venue": "JMLR",
            "externalids": {"DOI": "10.5555/jmlr-2023-010"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 10,
        },
        {
            "corpusid": 11,
            "title": "Variational Inference for Hierarchical Bayesian Time Series Models",
            "authors": ["Novak C", "Kowalski T"],
            "year": 2023,
            "venue": "JMLR",
            "externalids": {"DOI": "10.5555/jmlr-2023-010"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 80,
        },
        {
            "corpusid": 12,
            "title": "Variational Inference for Hierarchical Bayesian Time Series Models",
            "authors": ["C. Novak", "T. Kowalski"],
            "year": 2023,
            "venue": "JMLR",
            "externalids": {"DOI": "10.5555/jmlr-2023-010"},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 25,
        },
        {
            "corpusid": 13,
            "title": "Variational Inference for Hierarchical Bayesian Time Series Models",
            "authors": ["Clara Novak", "Tomasz Kowalski"],
            "year": 2022,
            "venue": "arXiv",
            "externalids": {"DOI": "10.48550/arXiv.2201.00010", "ArXiv": "2201.00010"},
            "publicationtypes": [],
            "citationcount": 4,
        },
        {
            "corpusid": 20,
            "title": "Survey of Deep Sea Hydrothermal Vent Ecosystems Part 1",
            "authors": ["Mei Lin"],
            "year": 2020,
            "venue": "Marine Biology",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 5,
        },
        {
            "corpusid": 21,
            "title": "Survey of Deep Sea Hydrothermal Vent Ecosystems Part 2",
            "authors": ["Mei Lin"],
            "year": 2020,
            "venue": "Marine Biology",
            "externalids": {},
            "publicationtypes": ["JournalArticle"],
            "citationcount": 3,
        },
    ]
    xwalk: list[dict[str, Any]] = [
        {"corpusid": 10, "work_id": 700, "match_key": "doi", "shared_work": True},
        {"corpusid": 11, "work_id": 700, "match_key": "doi", "shared_work": True},
        {"corpusid": 12, "work_id": 700, "match_key": "doi", "shared_work": True},
    ]
    for i in range(300):
        for cid in (1000 + 2 * i, 1001 + 2 * i):
            papers.append(
                {
                    "corpusid": cid,
                    "title": f"Spectral Analysis of Nonlocal Diffusion Operators Case {i:04d}",
                    "authors": ["Elena Meyer"],
                    "year": 2021,
                    "externalids": {"DOI": f"10.1000/spec.{i:04d}"},
                }
            )
            xwalk.append(
                {"corpusid": cid, "work_id": 50_000 + i, "match_key": "doi", "shared_work": True}
            )

    meta = _write_pr125_parquet(
        in_dir,
        papers,
        xwalk,
        [{"corpusid": 11}],
        [{"work_id": 700}],
        paper_parts=2,
    )
    _, pin = _write_manifest(in_dir, meta)

    out_draw = tmp_path / "draw"
    run_detection(DetectOptions(input_dir=in_dir, output_dir=out_draw, manifest_sha256=pin))
    sample = [
        json.loads(line)
        for line in (out_draw / "hide_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items = json.loads((out_draw / "human_items.json").read_text(encoding="utf-8"))
    j1, j2, hum = tmp_path / "j1.jsonl", tmp_path / "j2.jsonl", tmp_path / "hum.jsonl"
    j_txt = "".join(json.dumps({"qid": r["qid"], "label": "same_record"}) + "\n" for r in sample)
    j1.write_text(j_txt, encoding="utf-8")
    j2.write_text(j_txt, encoding="utf-8")
    hum.write_text(
        "".join(json.dumps({"pid": it["pid"], "label": "same_record"}) + "\n" for it in items),
        encoding="utf-8",
    )

    out_default = tmp_path / "out_default"
    out_tiny = tmp_path / "out_tiny"

    def _opts(out_dir: Path) -> DetectOptions:
        return DetectOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            manifest_sha256=pin,
            judgments=(j1, j2),
            human_answers=hum,
            threads=1,
            stage_workers=1,
        )

    res_default = run_detection(_opts(out_default))

    monkeypatch.setattr(duckdb_detector, "CLOSURE_BATCH_PAPERS", 2)
    monkeypatch.setattr(duckdb_detector, "REC_CACHE_MAX", 2)
    monkeypatch.setattr(duckdb_detector, "LOAD_BATCH", 3)
    observed_batches = 0
    orig_chunk = duckdb_detector._chunk_components  # pyright: ignore[reportPrivateUsage]

    def _counting_chunk(
        components: Iterable[list[int]], max_papers: int | None = None
    ) -> Iterator[list[list[int]]]:
        nonlocal observed_batches
        for batch in orig_chunk(components, max_papers=max_papers):
            observed_batches += 1
            yield batch

    monkeypatch.setattr(duckdb_detector, "_chunk_components", _counting_chunk)
    res_tiny = run_detection(_opts(out_tiny))
    assert observed_batches >= 100

    assert res_default.hidden_records >= 302
    assert res_tiny.hidden_records == res_default.hidden_records
    assert res_tiny.paper_groups_rows == res_default.paper_groups_rows
    assert res_tiny.paper_links_rows == res_default.paper_links_rows
    assert res_tiny.paper_flags_rows == res_default.paper_flags_rows

    with duckdb.connect() as db:
        for fname, order_by in (
            ("pairs_all.parquet", "cid_a, cid_b"),
            ("paper_groups.parquet", "corpusid"),
            ("paper_links.parquet", "corpusid, relation, other_corpusid"),
            ("paper_flags.parquet", "corpusid"),
        ):
            left = db.execute(
                f"SELECT * FROM read_parquet(?) ORDER BY {order_by}",
                [str(out_default / fname)],
            ).fetchall()
            right = db.execute(
                f"SELECT * FROM read_parquet(?) ORDER BY {order_by}",
                [str(out_tiny / fname)],
            ).fetchall()
            assert left == right, f"Mismatch in {fname}"
    assert (out_default / "judge_sample.jsonl").read_text(encoding="utf-8") == (
        out_tiny / "judge_sample.jsonl"
    ).read_text(encoding="utf-8")


def test_csv_insert_batch_round_trip_edge_cases(tmp_path: Path) -> None:
    """Round-trip _insert_batch across CSV fast-path and NUL-byte fallback edge cases."""
    # Put CRLF in the very first row to prove DuckDB NEW_LINE '\n' never mis-sniffs line endings.
    csv_rows: list[tuple[Any, ...]] = [
        (0, "Annual\r\nMeeting", True, 0.0, 0),
        (1, "", True, 0.0, 0),
        (2, None, False, None, None),
        (3, "__OK_NULL__", None, 1.5, -7),
        (4, '"__OK_NULL__"', True, -2.5, 42),
        (5, 'a,b,"c""d"', False, 3.14, 100),
        (6, '"', True, 0.0, 1),
        (7, "line1\nline2", False, 0.0, 2),
        (8, "cr\ronly", True, 0.0, 3),
        (9, "crlf\r\nline", False, 0.0, 4),
        (10, "\r\n", True, 0.0, 5),
        (11, "  spaces  ", False, 0.0, 6),
        (12, "Análisis – Ⅳ \\path\\", True, 1.0, 2**30),
    ]
    assert duckdb_detector._csv_encode_rows(csv_rows) is not None  # pyright: ignore[reportPrivateUsage]

    nul_rows: list[tuple[Any, ...]] = [
        (100, "before\x00after", True, 1.25, 9),
        (101, None, None, None, None),
        (102, "__OK_NULL__", False, 0.0, 0),
        (103, "", True, -1.0, -1),
        (104, 'quote"\r\n\x00end', False, 2.5, 7),
    ]
    assert duckdb_detector._csv_encode_rows(nul_rows) is None  # pyright: ignore[reportPrivateUsage]

    with duckdb.connect() as con:
        con.execute("CREATE TABLE rt (id BIGINT, s VARCHAR, b BOOLEAN, x DOUBLE, n INTEGER)")
        duckdb_detector._insert_batch(con, "rt", csv_rows, temp_dir=tmp_path)  # pyright: ignore[reportPrivateUsage]
        assert con.execute("SELECT * FROM rt ORDER BY id").fetchall() == csv_rows

        con.execute("DELETE FROM rt")
        duckdb_detector._insert_batch(con, "rt", nul_rows, temp_dir=tmp_path)  # pyright: ignore[reportPrivateUsage]
        assert con.execute("SELECT * FROM rt ORDER BY id").fetchall() == nul_rows


def test_part_marker_large_number_does_not_overflow_int32(tmp_path: Path) -> None:
    """Oversized numbers like 'Report No 12345678901' never crash DuckDB INT32 ordinal casts."""
    in_dir = tmp_path / "export"
    out_dir = tmp_path / "output"
    papers: list[dict[str, Any]] = [
        {
            "corpusid": 1,
            "title": "Report No 12345678901",
            "authors": ["John Smith"],
            "year": 2020,
            "venue": "Technical Reports",
        },
        {
            "corpusid": 2,
            "title": "Report No 12345678901",
            "authors": ["John Smith"],
            "year": 2021,
            "venue": "Technical Reports",
        },
        {
            "corpusid": 3,
            "title": "Editorial Board Report No 12345678901",
            "authors": [],
            "year": 2020,
            "venue": "Technical Reports",
        },
    ]
    meta = _write_pr125_parquet(
        in_dir,
        papers,
        [{"corpusid": 1, "work_id": 9}],
        [{"corpusid": 1}],
        [{"work_id": 9}],
    )
    _write_manifest(in_dir, meta)

    res = run_detection(DetectOptions(input_dir=in_dir, output_dir=out_dir, threads=1))
    assert res.papers == 3

    # Also verify TRY_CAST guards directly even if an out-of-range ordinal_value reaches DuckDB
    with duckdb.connect() as con:
        duckdb_detector._create_norm(con)  # pyright: ignore[reportPrivateUsage]
        con.execute("CREATE TEMP TABLE generic_titles (tn VARCHAR)")
        con.execute(
            "CREATE TEMP TABLE pair_series (corpusid BIGINT, series_type VARCHAR, skey VARCHAR)"
        )
        con.execute(
            """
            INSERT INTO papers_norm VALUES
                (1, NULL, '', '', '', '', 'report no 12345678901', 'report no 12345678901',
                 FALSE, 'research', '12345678901', 'tech', FALSE, 64),
                (2, NULL, '', '', '', '', 'report no 12345678902', 'report no 12345678902',
                 FALSE, 'research', '42', 'tech', FALSE, 64)
            """
        )
        con.execute(
            "INSERT INTO pair_series VALUES "
            "(1, 'multipart', 'report|smith'), (2, 'multipart', 'report|smith')"
        )
        duckdb_detector._stage_flags_from_db(con, "v2.2", 20261207)  # pyright: ignore[reportPrivateUsage]
        rows = con.execute(
            "SELECT corpusid, series_ordinal FROM out_paper_flags ORDER BY corpusid"
        ).fetchall()
        assert rows == [(1, None), (2, 42)]


def test_counts_release_ready_and_output_sha256(tmp_path: Path) -> None:
    """counts.json sets release_ready strictly for full release runs and records output_sha256."""
    in_dir = tmp_path / "export"
    papers: list[dict[str, Any]] = []
    xwalk: list[dict[str, Any]] = []
    for i in range(300):
        for cid in (1000 + 2 * i, 1001 + 2 * i):
            papers.append(
                {
                    "corpusid": cid,
                    "title": f"Release Audit Verification Study Number {i:04d}",
                    "authors": ["Ada Lovelace"],
                    "year": 2023,
                    "externalids": {"DOI": f"10.1000/rel.{i:04d}"},
                }
            )
            xwalk.append(
                {"corpusid": cid, "work_id": 80_000 + i, "match_key": "doi", "shared_work": True}
            )
    meta = _write_pr125_parquet(
        in_dir,
        papers,
        xwalk,
        [{"corpusid": 1000}],
        [{"work_id": 80_000}],
        paper_parts=2,
    )
    _, pin = _write_manifest(in_dir, meta)

    def _sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # 1. Unreviewed full run -> release_ready=False, 4 Parquet digests (stale final_items ignored)
    out_unrev = tmp_path / "out_unrev"
    out_unrev.mkdir()
    (out_unrev / "final_items.json").write_text('[{"stale": true}]', encoding="utf-8")
    run_detection(
        DetectOptions(input_dir=in_dir, output_dir=out_unrev, manifest_sha256=pin, threads=1)
    )
    counts_unrev = json.loads((out_unrev / "counts.json").read_text(encoding="utf-8"))
    assert counts_unrev["release_ready"] is False
    assert set(counts_unrev["output_sha256"]) == {
        "pairs_all.parquet",
        "paper_groups.parquet",
        "paper_links.parquet",
        "paper_flags.parquet",
    }
    for fname, digest in counts_unrev["output_sha256"].items():
        assert digest == _sha256(out_unrev / fname)

    # 2. Subset run -> release_ready=False, 3 Parquet digests
    out_sub = tmp_path / "out_sub"
    run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_sub,
            manifest_sha256=pin,
            max_papers_parts=1,
            threads=1,
        )
    )
    counts_sub = json.loads((out_sub / "counts.json").read_text(encoding="utf-8"))
    assert counts_sub["release_ready"] is False
    for fname, digest in counts_sub["output_sha256"].items():
        assert digest == _sha256(out_sub / fname)

    # 3. Non-release reviewed run (no release_exclusions) -> hides rows, but release_ready=False
    sample_unrev = [
        json.loads(line)
        for line in (out_unrev / "hide_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items_unrev = json.loads((out_unrev / "human_items.json").read_text(encoding="utf-8"))
    j1_nr, j2_nr, hum_nr = (
        tmp_path / "j1_nr.jsonl",
        tmp_path / "j2_nr.jsonl",
        tmp_path / "hum_nr.jsonl",
    )
    j_txt_nr = "".join(
        json.dumps({"qid": r["qid"], "label": "same_record"}) + "\n" for r in sample_unrev
    )
    j1_nr.write_text(j_txt_nr, encoding="utf-8")
    j2_nr.write_text(j_txt_nr, encoding="utf-8")
    hum_nr.write_text(
        "".join(
            json.dumps({"pid": it["pid"], "label": "same_record"}) + "\n" for it in items_unrev
        ),
        encoding="utf-8",
    )
    out_non_rel = tmp_path / "out_non_rel"
    res_nr = run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_non_rel,
            manifest_sha256=pin,
            judgments=(j1_nr, j2_nr),
            human_answers=hum_nr,
            threads=1,
        )
    )
    assert res_nr.hidden_records == 300
    counts_nr = json.loads((out_non_rel / "counts.json").read_text(encoding="utf-8"))
    assert counts_nr["release_ready"] is False
    assert "final_items.json" not in counts_nr["output_sha256"]

    # 4. Full release mode (draw with release_exclusions, then reviewed release run)
    exclusions = tmp_path / "exclusions.txt"
    exclusions.write_text("corpusid:999999\n", encoding="utf-8")
    out_rel_draw = tmp_path / "out_rel_draw"
    run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_rel_draw,
            manifest_sha256=pin,
            release_exclusions=exclusions,
            threads=1,
        )
    )
    counts_rel_draw = json.loads((out_rel_draw / "counts.json").read_text(encoding="utf-8"))
    assert counts_rel_draw["release_ready"] is False

    sample_rel = [
        json.loads(line)
        for line in (out_rel_draw / "hide_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    items_rel = json.loads((out_rel_draw / "human_items.json").read_text(encoding="utf-8"))
    j1_r, j2_r, hum_r = tmp_path / "j1_r.jsonl", tmp_path / "j2_r.jsonl", tmp_path / "hum_r.jsonl"
    j_txt_r = "".join(
        json.dumps({"qid": r["qid"], "label": "same_record"}) + "\n" for r in sample_rel
    )
    j1_r.write_text(j_txt_r, encoding="utf-8")
    j2_r.write_text(j_txt_r, encoding="utf-8")
    hum_r.write_text(
        "".join(json.dumps({"pid": it["pid"], "label": "same_record"}) + "\n" for it in items_rel),
        encoding="utf-8",
    )
    out_rel = tmp_path / "out_rel"
    res_rel = run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_rel,
            manifest_sha256=pin,
            release_exclusions=exclusions,
            judgments=(j1_r, j2_r),
            human_answers=hum_r,
            threads=1,
        )
    )
    assert res_rel.hidden_records == 300
    counts_rel = json.loads((out_rel / "counts.json").read_text(encoding="utf-8"))
    assert counts_rel["release_ready"] is True
    assert "final_audit" in counts_rel["quality_gate"]
    assert set(counts_rel["output_sha256"]) == {
        "pairs_all.parquet",
        "paper_groups.parquet",
        "paper_links.parquet",
        "paper_flags.parquet",
        "final_items.json",
    }
    for fname, digest in counts_rel["output_sha256"].items():
        assert len(digest) == 64 and digest == digest.lower()
        assert digest == _sha256(out_rel / fname)
    # The publish gate redraws the same final audit from the written paper_groups.parquet.
    groups_path = out_rel / "paper_groups.parquet"
    with groups_path.open("rb") as groups:
        redrawn_sha, redrawn = final_sample(
            publish_service._hidden_decisions(groups, groups_path),  # pyright: ignore[reportPrivateUsage]
            manifest_sha256=pin,
            rule_version=counts_rel["rule_version"],
            sample_seed=counts_rel["quality_gate"]["sample_seed"],
        )
    assert redrawn_sha == counts_rel["quality_gate"]["final_audit"]["decision_sha256"]
    final_items = json.loads((out_rel / "final_items.json").read_text(encoding="utf-8"))
    assert [
        (it["pid"], it["paper_a"]["corpusid"], it["paper_b"]["corpusid"]) for it in final_items
    ] == redrawn

    # 5. Release mode with empty review files (0 answers, 0 passed strata) -> release_ready=False
    empty_j1, empty_j2, empty_hum = (
        tmp_path / "empty_j1.jsonl",
        tmp_path / "empty_j2.jsonl",
        tmp_path / "empty_hum.jsonl",
    )
    empty_j1.write_text("", encoding="utf-8")
    empty_j2.write_text("", encoding="utf-8")
    empty_hum.write_text("", encoding="utf-8")
    out_empty_rel = tmp_path / "out_empty_rel"
    run_detection(
        DetectOptions(
            input_dir=in_dir,
            output_dir=out_empty_rel,
            manifest_sha256=pin,
            release_exclusions=exclusions,
            judgments=(empty_j1, empty_j2),
            human_answers=empty_hum,
            threads=1,
        )
    )
    counts_empty = json.loads((out_empty_rel / "counts.json").read_text(encoding="utf-8"))
    assert counts_empty["release_ready"] is False
