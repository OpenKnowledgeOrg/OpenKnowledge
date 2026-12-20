"""Tests for the DuckDB duplicate detection adapter (guard, subset mode, telemetry, engine)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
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
from openknowledge_core.duplicates.errors import DetectionMemoryError, DetectionRefused
from openknowledge_core.duplicates.models import DetectOptions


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
