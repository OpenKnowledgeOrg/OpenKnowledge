"""Production DuckDB Spot-Batch duplicate detection engine (v2).

Reads a verified Hub export (``manifest.json`` + Parquet parts for ``papers``, ``xwalk``,
``abstracts``, ``openalex_works``), runs P1-P5 blocking in DuckDB (including 8-band x 4-hash
MinHash LSH for P5), applies closure without chaining, keep/representative rules, retraction
propagation, and writes Parquet outputs, ``counts.json`` (with telemetry), and blind review
samples.
"""

from __future__ import annotations

import asyncio
import collections
import datetime
import hashlib
import json
import logging
import os
import pathlib
import random
import re
import resource
import shutil
import struct
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from itertools import islice
from typing import Any, cast

import duckdb

from openknowledge_adapters.duckdb.export_guard import verify_export
from openknowledge_core.duplicates import rules
from openknowledge_core.duplicates.commands import DetectResult
from openknowledge_core.duplicates.errors import DetectionMemoryError, DetectionRefused
from openknowledge_core.duplicates.models import (
    DetectCandidateCounts,
    DetectOptions,
    DetectSubsetInfo,
    DetectTelemetry,
)
from openknowledge_core.duplicates.quality_gate import (
    GateConfig,
    apply_gate,
    final_audit,
    oversized_cluster,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Evidence bitmask constants (UInt32)
# ---------------------------------------------------------------------------
BIT_SAME_WORK = 1 << 0
BIT_SAME_DOI = 1 << 1
BIT_SAME_ARXIV = 1 << 2
BIT_SAME_PMID = 1 << 3
BIT_SAME_MAG = 1 << 4
BIT_EXACT_TITLE = 1 << 5
BIT_NEAR_TITLE = 1 << 6
BIT_AUTHOR_MATCH = 1 << 7
BIT_ORCID_MATCH = 1 << 8
BIT_YEAR_MATCH = 1 << 9
BIT_VENUE_MATCH = 1 << 10
BIT_PAGES_MATCH = 1 << 11
BIT_OA_LOCATION_LINK = 1 << 12
BIT_NOTICE_PREFIX = 1 << 13
BIT_OA_NOTICE_TYPE = 1 << 14
BIT_JUDGE_AGREE = 1 << 15
BIT_USER_REPORT = 1 << 16
# Conflict bits (recorded on links / audit)
BIT_DOI_CONFLICT = 1 << 17
BIT_NUMERAL_CONFLICT = 1 << 18
BIT_AUTHOR_CONFLICT = 1 << 19
BIT_CONTAINER_DOI = 1 << 20
BIT_GENERIC_TITLE = 1 << 21
BIT_PMID_CONFLICT = 1 << 22

MATCH_KEY_RANK: dict[str, int] = {
    "doi": 4,
    "pmid": 3,
    "mag": 2,
    "title": 1,
}

VERSION_KIND_TIER: dict[str, int] = {
    "published": 3,
    "conference": 3,
    "preprint": 2,
    "thesis": 1,
    "translation": 0,
    "reprint": 0,
    "edition": 3,
    "abstract": -1,
    "patent": -1,
    "unknown": -1,
}

TIER_RANK: dict[str, int] = {"sure": 3, "high": 2, "likely": 1, "vetoed": 0, "below": 0}

RETRACTION_RE = re.compile(
    r"^(retraction|retracted|retraction note|withdrawn|withdrawal|notice of retraction)( |$)"
)
EOC_RE = re.compile(r"^expression of concern( |$)")
ERRATUM_RE = re.compile(
    r"^(erratum|errata|corrigendum|corrigenda|correction|corrections|addendum)( |$)"
)
REPLY_RE = re.compile(r"^(reply to|response to|reply|in reply|authors reply|author s reply)( |$)")
COMMENT_RE = re.compile(
    r"^(comment on|comments on|commentary on|letter to the editor|editorial comment)( |$)"
)
NOTICE_CONNECTOR_RE = re.compile(r"^(to|on|of|for)\s+")
OA_NOTICE_TYPES = frozenset({"erratum", "retraction", "corrigendum"})


def _build_notice_strip_re() -> re.Pattern[str]:
    pat = rules.NOTICE_PREFIX_RE.pattern
    inner = pat.removeprefix("^(").removesuffix(")( |$)")
    alts = sorted(inner.split("|"), key=len, reverse=True)
    return re.compile(f"^({'|'.join(alts)})( |$)")


NOTICE_STRIP_RE = _build_notice_strip_re()


# ---------------------------------------------------------------------------
# DuckDB query helpers & telemetry utilities
# ---------------------------------------------------------------------------


def _fetch_one(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Sequence[Any] | None = None,
) -> tuple[Any, ...]:
    row = (con.execute(sql, list(params)) if params is not None else con.execute(sql)).fetchone()
    if row is None:
        raise RuntimeError(f"Expected a single row from DuckDB query: {sql[:120]}")
    return row


def _fetch_int(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Sequence[Any] | None = None,
) -> int:
    return int(_fetch_one(con, sql, params)[0])


def _peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _dir_bytes(directory: pathlib.Path | None) -> int:
    if directory is None or not directory.exists():
        return 0
    total = 0
    for entry in directory.rglob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


# ---------------------------------------------------------------------------
# Normalization & Parquet value parsers (ClickHouse types + fixtures)
# ---------------------------------------------------------------------------


def strip_notice_prefix(tn: str) -> str:
    """Strip leading notice prefix + optional connector ('to', 'on', 'of', 'for')."""
    if not tn or not rules.NOTICE_PREFIX_RE.match(tn):
        return tn
    rest = NOTICE_STRIP_RE.sub("", tn, count=1).strip()
    rest = NOTICE_CONNECTOR_RE.sub("", rest, count=1).strip()
    return rest


def parse_authors(val: Any, is_null: bool = False) -> list[str]:  # noqa: ANN401
    """Parse ClickHouse Parquet authors: list of {name: ...} structs or list of strings."""
    if is_null or not val:
        return []
    out: list[str] = []
    for item in val:
        if item is None:
            continue
        if isinstance(item, dict):
            mapping = cast(dict[str, Any], item)
            name = mapping.get("name")
            if name:
                out.append(str(name))
        elif isinstance(item, str):
            if item:
                out.append(item)
        elif isinstance(item, (tuple, list)):
            seq = cast(Sequence[Any], item)
            if seq and seq[0]:
                out.append(str(seq[0]))
    return out


def parse_journal(val: Any, is_null: bool = False) -> tuple[str, str, str]:  # noqa: ANN401
    """Parse ClickHouse Parquet journal struct {name, volume, pages} or string."""
    if is_null or val is None:
        return "", "", ""
    if isinstance(val, dict):
        mapping = cast(dict[str, Any], val)
        return (
            str(mapping.get("name") or "").strip(),
            str(mapping.get("volume") or "").strip(),
            str(mapping.get("pages") or "").strip(),
        )
    if isinstance(val, str):
        return val.strip(), "", ""
    if isinstance(val, (tuple, list)):
        seq = cast(Sequence[Any], val)
        name = str(seq[0] or "").strip() if len(seq) > 0 else ""
        vol = str(seq[1] or "").strip() if len(seq) > 1 else ""
        pages = str(seq[2] or "").strip() if len(seq) > 2 else ""
        return name, vol, pages
    return "", "", ""


def parse_externalids(val: Any) -> dict[str, str]:  # noqa: ANN401
    """Parse ClickHouse MAP(String, String) or dict or list of (k, v) pairs."""
    if not val:
        return {}
    if isinstance(val, dict):
        mapping = cast(dict[Any, Any], val)
        if (
            set(mapping.keys()) == {"key", "value"}
            and isinstance(mapping["key"], list)
            and isinstance(mapping["value"], list)
        ):
            keys = cast(list[Any], mapping["key"])
            values = cast(list[Any], mapping["value"])
            return {
                str(k): str(v)
                for k, v in zip(keys, values, strict=False)
                if k is not None and v is not None and str(v).strip() != ""
            }
        return {
            str(k): str(v)
            for k, v in mapping.items()
            if k is not None and v is not None and str(v).strip() != ""
        }
    if isinstance(val, (list, tuple)):
        out: dict[str, str] = {}
        for item in cast(Sequence[Any], val):
            if isinstance(item, (list, tuple)):
                pair = cast(Sequence[Any], item)
                if len(pair) == 2:
                    k, v = pair[0], pair[1]
                    if k is not None and v is not None and str(v).strip() != "":
                        out[str(k)] = str(v)
            elif isinstance(item, dict):
                entry = cast(dict[Any, Any], item)
                if "key" in entry and "value" in entry:
                    k, v = entry["key"], entry["value"]
                    if k is not None and v is not None and str(v).strip() != "":
                        out[str(k)] = str(v)
        return out
    return {}


def parse_str_list(val: Any, is_null: bool = False) -> list[str]:  # noqa: ANN401
    if is_null or not val:
        return []
    return [str(x).strip() for x in val if x is not None and str(x).strip()]


def parse_pubdate(val: Any) -> str:  # noqa: ANN401
    if val is None:
        return ""
    if isinstance(val, (datetime.datetime, datetime.date)):
        return val.strftime("%Y-%m-%d")
    s = str(val).strip()
    return s[:10] if len(s) >= 10 else s


def norm_arxiv(raw_arxiv: str | None, norm_doi_val: str) -> str:
    a = (raw_arxiv or "").strip().lower()
    if not a and norm_doi_val.startswith("10.48550/arxiv."):
        a = norm_doi_val[len("10.48550/arxiv.") :]
    if not a:
        return ""
    return re.sub(r"v[0-9]+$", "", a)


def stable_u64(text: str) -> int:
    """Deterministic unsigned 64-bit hash for series_id."""
    return int(
        struct.unpack("<Q", hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest())[0]
    )


def has_parquet_files(directory: pathlib.Path) -> bool:
    return directory.is_dir() and any(directory.glob("*.parquet"))


def sql_quote_path(path: pathlib.Path | str) -> str:
    return str(path).replace("'", "''")


def _parquet_source_sql(paths: Sequence[str]) -> str:
    quoted = ", ".join(f"'{sql_quote_path(p)}'" for p in paths)
    return f"read_parquet([{quoted}])"


# ---------------------------------------------------------------------------
# Python memory guard
# ---------------------------------------------------------------------------

PAIR_BYTES = 2_500
LOAD_BATCH = 8_192
SAMPLE_ROWS = 512
CHECK_MAX_ROWS = 100_000  # per dataset, checked on verified Parquet footers
_SIZE_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}


class MemoryBudgetError(DetectionMemoryError):
    """Raised when the Python working set exceeds the configured memory budget."""


def parse_size(text: str) -> int:
    """Parse '16GB', '14.9 GiB' or '1000' into bytes (GB as in DuckDB: 10**9)."""
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*", text)
    if not m or m.group(2).lower() not in _SIZE_UNITS:
        raise ValueError(f"Invalid size {text!r}")
    return int(float(m.group(1)) * _SIZE_UNITS[m.group(2).lower()])


def _size(n: int) -> str:
    if n < 2**20:
        return f"{n:,} bytes"
    return f"{n / 2**20:.1f} MiB" if n < 2**30 else f"{n / 2**30:.1f} GiB"


def _memory_limit() -> int:
    """A Linux job can inherit a tighter cgroup v2 limit than host RAM."""
    limit = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    root = pathlib.Path("/sys/fs/cgroup")
    if not (root / "cgroup.controllers").exists():
        return limit
    membership = pathlib.Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    group = next((line[4:] for line in membership if line.startswith("0::/")), "")
    for part in ("", *pathlib.PurePosixPath(group).parts):
        if part == "..":
            break
        root /= part
        cap = root / "memory.max"
        if cap.exists():
            value = cap.read_text(encoding="utf-8").strip()
            if value.isdecimal():
                limit = min(limit, int(value))
    return limit


class MemoryGuard:
    """Estimate one normalization batch, then candidate metadata and graph state."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget = budget_bytes
        self.report: dict[str, Any] = {"python_budget_bytes": budget_bytes}

    @classmethod
    def beside_duckdb(cls, con: duckdb.DuckDBPyConnection, budget: str | None) -> MemoryGuard:
        """Leave 10% for native allocations and rounding of DuckDB's reported limit."""
        ram = _memory_limit()
        duck = parse_size(str(_fetch_one(con, "SELECT current_setting('memory_limit')")[0]))
        available = ram * 9 // 10 - duck
        if available <= 0:
            raise MemoryBudgetError(
                f"Lower --memory-limit to leave Python room within {_size(ram)}."
            )
        guard = cls(min(parse_size(budget), available) if budget is not None else available)
        guard.report.update(memory_limit_bytes=ram, duckdb_limit_bytes=duck)
        return guard

    @staticmethod
    @contextmanager
    def measure() -> Generator[Callable[[], int], None, None]:
        started = not tracemalloc.is_tracing()
        if started:
            tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        try:
            yield lambda: max(tracemalloc.get_traced_memory()[0] - baseline, 0)
        finally:
            if started:
                tracemalloc.stop()

    def check_batch(self, sampled: int, sample_bytes: int, rows: int) -> None:
        need = sample_bytes * rows // sampled
        if need <= int(self.report.get("normalization_batch_bytes", 0)):
            return
        self.report.update(normalization_batch_rows=rows, normalization_batch_bytes=need)
        if need > self.budget:
            raise MemoryBudgetError(
                f"Normalization batch of {rows} papers needs about {_size(need)} in Python. "
                f"Budget {_size(self.budget)}. Reduce the sample or adjust --python-memory-budget."
            )

    def check_papers(
        self, sampled: int, sample_bytes: int, total: int, extra_bytes: int = 0
    ) -> None:
        need = sample_bytes * total // max(sampled, 1) + extra_bytes
        per_record = need / max(total, 1)
        self.report.update(
            paper_sample=sampled,
            paper_bytes_per_record=round(per_record),
            paper_bytes_projected=need,
        )
        if need > self.budget:
            raise MemoryBudgetError(
                f"{total} paper records need about {_size(need)} in Python "
                f"({per_record:.0f} bytes each, measured on {sampled}). "
                f"Budget {_size(self.budget)}. "
                "Reduce the sample or adjust --python-memory-budget."
            )
        if "candidate_pairs" in self.report:
            self.check_pairs(int(self.report["candidate_pairs"]))

    def check_pairs(self, count: int) -> None:
        need = int(self.report.get("paper_bytes_projected", 0)) + count * PAIR_BYTES
        need = max(need, int(self.report.get("normalization_batch_bytes", 0)))
        self.report.update(candidate_pairs=count, total_bytes_projected=need)
        if need > self.budget:
            raise MemoryBudgetError(
                f"{count} distinct candidate pairs plus paper records need about {_size(need)} "
                f"in Python ({PAIR_BYTES} bytes per pair). Budget {_size(self.budget)}. "
                "Reduce the sample or adjust --python-memory-budget."
            )


# ---------------------------------------------------------------------------
# Union-Find helper
# ---------------------------------------------------------------------------


class DSU:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        p = self.parent.get(x, x)
        if p != x:
            p = self.find(p)
            self.parent[x] = p
        else:
            self.parent.setdefault(x, x)
        return p

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb

    def components(self, nodes: Iterable[int]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = collections.defaultdict(list)
        for n in nodes:
            groups[self.find(n)].append(n)
        return groups


# ---------------------------------------------------------------------------
# Paper record loading via DuckDB
# ---------------------------------------------------------------------------


def _describe_columns(con: duckdb.DuckDBPyConnection, source_sql: str) -> set[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {source_sql}").fetchall()
    return {str(r[0]).lower() for r in rows}


def _dataset_files(
    input_dir: pathlib.Path,
    dataset: str,
    selected_files: Mapping[str, Sequence[str]] | None,
) -> list[str]:
    if selected_files is not None:
        return list(selected_files.get(dataset, ()))
    ds_dir = input_dir / dataset
    if not ds_dir.is_dir():
        return []
    return [str(p) for p in sorted(ds_dir.glob("*.parquet"))]


def _prepare_export(
    con: duckdb.DuckDBPyConnection,
    input_dir: pathlib.Path,
    *,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    subset_mode: bool = False,
) -> dict[str, int]:
    """Bind the immutable input views once for blocking and candidate lookup."""
    papers_files = _dataset_files(input_dir, "papers", selected_files)
    if not papers_files:
        raise FileNotFoundError(f"No Parquet files found in {input_dir / 'papers'}")

    papers_source = _parquet_source_sql(papers_files)
    pcols = _describe_columns(con, papers_source)

    def opt_col(name: str, default_sql: str = "NULL") -> str:
        return name if name in pcols else f"{default_sql} AS {name}"

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_papers AS
        SELECT
            CAST(corpusid AS BIGINT) AS corpusid,
            {opt_col("title")},
            {opt_col("authors")},
            {opt_col("authors_is_null", "FALSE")},
            {opt_col("year")},
            {opt_col("publicationdate")},
            {opt_col("venue")},
            {opt_col("publicationvenueid")},
            {opt_col("journal")},
            {opt_col("journal_is_null", "FALSE")},
            {opt_col("externalids")},
            {opt_col("publicationtypes")},
            {opt_col("publicationtypes_is_null", "FALSE")},
            {opt_col("citationcount", "0")}
        FROM {papers_source}
        """
    )

    # Records are keyed by corpusid, so a repeated or missing id would let one row
    # silently replace another. Hub parts read disjoint ranges of a FINAL table.
    bad = con.execute("""
        SELECT corpusid FROM raw_papers GROUP BY corpusid
        HAVING count(*) > 1 OR corpusid IS NULL ORDER BY corpusid NULLS FIRST LIMIT 5
    """).fetchall()
    if bad:
        raise ValueError(f"papers repeat or miss corpusid: {', '.join(str(r[0]) for r in bad)}")
    input_counts: dict[str, int] = {
        "papers": _fetch_int(con, "SELECT COUNT(*) FROM raw_papers"),
        "xwalk": 0,
        "abstracts": 0,
        "openalex_works": 0,
    }

    # xwalk
    xwalk_files = _dataset_files(input_dir, "xwalk", selected_files)
    if xwalk_files:
        xs = _parquet_source_sql(xwalk_files)
        xcols = _describe_columns(con, xs)
        rank_expr = "rank" if "rank" in xcols else "1"
        shared_expr = "shared_work" if "shared_work" in xcols else "TRUE"
        semi = "SEMI JOIN raw_papers USING (corpusid)" if subset_mode else ""
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE raw_xwalk AS
            SELECT
                CAST(corpusid AS BIGINT) AS corpusid,
                CAST(work_id AS BIGINT) AS work_id,
                LOWER(TRIM(CAST(match_key AS VARCHAR))) AS match_key,
                CAST({shared_expr} AS BOOLEAN) AS shared_work
            FROM {xs}
            {semi}
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY corpusid
                ORDER BY {rank_expr} ASC NULLS LAST, work_id ASC
            ) = 1
            """
        )
        input_counts["xwalk"] = _fetch_int(con, "SELECT COUNT(*) FROM raw_xwalk")
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE raw_xwalk AS
            SELECT CAST(NULL AS BIGINT) AS corpusid,
                   CAST(NULL AS BIGINT) AS work_id,
                   CAST(NULL AS VARCHAR) AS match_key,
                   CAST(FALSE AS BOOLEAN) AS shared_work
            WHERE FALSE
            """
        )

    # abstracts
    abs_files = _dataset_files(input_dir, "abstracts", selected_files)
    if abs_files:
        abss = _parquet_source_sql(abs_files)
        semi = "SEMI JOIN raw_papers USING (corpusid)" if subset_mode else ""
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE raw_abstracts AS
            SELECT
                CAST(corpusid AS BIGINT) AS corpusid,
                BOOL_OR(LOWER(TRIM(CAST(source AS VARCHAR))) = 's2') AS has_s2_abstract
            FROM {abss}
            {semi}
            GROUP BY corpusid
            """
        )
        input_counts["abstracts"] = _fetch_int(con, "SELECT COUNT(*) FROM raw_abstracts")
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE raw_abstracts AS
            SELECT CAST(NULL AS BIGINT) AS corpusid,
                   CAST(FALSE AS BOOLEAN) AS has_s2_abstract
            WHERE FALSE
            """
        )

    # openalex_works
    oa_files = _dataset_files(input_dir, "openalex_works", selected_files)
    if oa_files:
        oas = _parquet_source_sql(oa_files)
        ocols = _describe_columns(con, oas)
        type_expr = "LOWER(TRIM(CAST(type AS VARCHAR)))" if "type" in ocols else "''"
        lang_expr = "LOWER(TRIM(CAST(language AS VARCHAR)))" if "language" in ocols else "''"
        ret_expr = (
            "CAST(COALESCE(is_retracted, FALSE) AS BOOLEAN)" if "is_retracted" in ocols else "FALSE"
        )
        para_expr = (
            "CAST(COALESCE(is_paratext, FALSE) AS BOOLEAN)" if "is_paratext" in ocols else "FALSE"
        )
        oa_semi = (
            "SEMI JOIN (SELECT DISTINCT work_id FROM raw_xwalk WHERE work_id IS NOT NULL) "
            "USING (work_id)"
            if subset_mode
            else ""
        )
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE raw_oa AS
            SELECT
                CAST(work_id AS BIGINT) AS work_id,
                {type_expr} AS oa_type,
                {lang_expr} AS oa_language,
                {ret_expr} AS oa_is_retracted,
                {para_expr} AS oa_is_paratext
            FROM {oas}
            {oa_semi}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY work_id ORDER BY work_id) = 1
            """
        )
        input_counts["openalex_works"] = _fetch_int(con, "SELECT COUNT(*) FROM raw_oa")
    else:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE raw_oa AS
            SELECT CAST(NULL AS BIGINT) AS work_id,
                   CAST('' AS VARCHAR) AS oa_type,
                   CAST('' AS VARCHAR) AS oa_language,
                   CAST(FALSE AS BOOLEAN) AS oa_is_retracted,
                   CAST(FALSE AS BOOLEAN) AS oa_is_paratext
            WHERE FALSE
            """
        )

    # A shared work is blocking evidence for every listing, but only a unique
    # DOI match may inherit its metadata. Ties leave ownership unresolved.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE oa_owner AS
        SELECT work_id, min(corpusid) AS doi_owner
        FROM raw_xwalk WHERE shared_work AND match_key = 'doi'
        GROUP BY work_id HAVING count(*) = 1
    """)
    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW enriched AS
        SELECT
            p.corpusid,
            p.title,
            p.authors,
            COALESCE(CAST(p.authors_is_null AS BOOLEAN), FALSE) AS authors_is_null,
            p.year,
            p.publicationdate,
            p.venue,
            p.journal,
            COALESCE(CAST(p.journal_is_null AS BOOLEAN), FALSE) AS journal_is_null,
            p.externalids,
            p.publicationtypes,
            COALESCE(CAST(p.publicationtypes_is_null AS BOOLEAN), FALSE)
                AS publicationtypes_is_null,
            COALESCE(CAST(p.citationcount AS BIGINT), 0) AS citationcount,
            x.work_id,
            COALESCE(x.match_key, '') AS match_key,
            COALESCE(a.has_s2_abstract, FALSE) AS has_s2_abstract,
            COALESCE(o.oa_type, '') AS oa_type,
            COALESCE(o.oa_language, '') AS oa_language,
            o.oa_is_retracted,
            COALESCE(o.oa_is_paratext, FALSE) AS oa_is_paratext
        FROM raw_papers p
        LEFT JOIN raw_xwalk x ON p.corpusid = x.corpusid
        LEFT JOIN raw_abstracts a ON p.corpusid = a.corpusid
        LEFT JOIN oa_owner owner ON x.work_id = owner.work_id AND x.shared_work
        LEFT JOIN raw_oa o ON x.work_id = o.work_id
            AND (NOT x.shared_work OR owner.doi_owner = x.corpusid)
        """
    )

    return input_counts


def _paper_record(row: tuple[Any, ...], *, blocking_only: bool = False) -> dict[str, Any]:
    (
        cid,
        title,
        authors_raw,
        authors_is_null,
        year_raw,
        pubdate_raw,
        venue_raw,
        journal_raw,
        journal_is_null,
        ext_raw,
        pubtypes_raw,
        pubtypes_is_null,
        cc,
        work_id,
        match_key,
        has_s2_abs,
        oa_type,
        oa_lang,
        oa_retracted,
        oa_paratext,
    ) = row

    cid_i = int(cid)
    title_s = "" if title is None else str(title)
    authors = parse_authors(authors_raw, bool(authors_is_null))
    j_name, j_vol, j_pages = parse_journal(journal_raw, bool(journal_is_null))
    ext = parse_externalids(ext_raw)
    pubtypes = parse_str_list(pubtypes_raw, bool(pubtypes_is_null))
    venue_s = "" if venue_raw is None else str(venue_raw).strip()
    tn = rules.norm_title(title_s)
    is_notice = bool(rules.NOTICE_PREFIX_RE.match(tn))
    tn_base = strip_notice_prefix(tn) if is_notice else tn

    doi_raw = ext.get("DOI") or ext.get("doi") or ""
    doi = rules.norm_doi(doi_raw)
    arxiv = norm_arxiv(ext.get("ArXiv") or ext.get("arxiv"), doi)
    pmid = (ext.get("PubMed") or ext.get("pubmed") or "").strip()
    mag = (ext.get("MAG") or ext.get("mag") or "").strip()
    is_front = rules.is_front_matter(title_s)
    is_choice = rules.is_choice_review(doi)
    part_masked, part_nums = rules.extract_part_signature(title_s)
    rec: dict[str, Any] = {
        "corpusid": cid_i,
        "title": title_s,
        "tn": tn,
        "tn_base": tn_base,
        "authors": authors,
        "venue": venue_s,
        "journal_name": j_name,
        "pubtypes": pubtypes,
        "doi": doi,
        "arxiv": arxiv,
        "pmid": pmid,
        "mag": mag,
        "work_id": int(work_id) if work_id is not None else None,
        "oa_type": str(oa_type or ""),
        "oa_is_paratext": bool(oa_paratext),
        "is_notice": is_notice,
        "is_front_matter": is_front,
        "is_choice": is_choice,
        "part_nums": part_nums,
    }
    if blocking_only:
        return rec

    pubdate_s = parse_pubdate(pubdate_raw)
    year_i = int(year_raw) if year_raw is not None else None
    dk = rules.doi_kind(doi)
    fa_sns = rules.primary_block_surnames(authors[0] if authors else None)
    pre = bool(dk == 1 or rules.PREPRINT_VENUE_RE.search(venue_s) or (arxiv and not doi))

    filled = sum(
        1
        for cond in (
            bool(authors),
            bool(venue_s),
            bool(j_vol),
            bool(j_pages),
            bool(pubdate_s),
            bool(pubtypes),
        )
        if cond
    )
    pubdate_sort = pubdate_s if pubdate_s else (f"{year_i:04d}-00-00" if year_i else "")
    id_types = sorted(ext.keys())
    rec.update(
        {
            "fa_sns": fa_sns,
            "year": year_i,
            "pubdate": pubdate_s,
            "pubdate_sort": pubdate_sort,
            "journal_volume": j_vol,
            "journal_pages": j_pages,
            "citationcount": int(cc or 0),
            "doi_raw": doi_raw,
            "doi_kind": dk,
            "id_types": id_types,
            "match_key": str(match_key or ""),
            "has_s2_abstract": bool(has_s2_abs),
            "oa_language": str(oa_lang or ""),
            "oa_is_retracted": oa_retracted,
            "pre": pre,
            "part_masked": part_masked,
            "filled_fields": filled,
        }
    )
    return rec


def _content_kind(rec: Mapping[str, Any]) -> str:
    pts = set(rec["pubtypes"])
    if rec["is_front_matter"] or rec["oa_is_paratext"] or rec["oa_type"] == "paratext":
        return "front_matter"
    if rec["is_notice"] or rec["oa_type"] in OA_NOTICE_TYPES:
        return "notice"
    if rec["is_choice"]:
        return "review_of_work"
    if rec["oa_type"] == "dataset":
        return "dataset"
    if rec["oa_type"] == "patent" or "Patent" in pts:
        return "patent"
    if "Abstract" in pts and "JournalArticle" not in pts:
        return "abstract_only"
    return "research"


def _parse_ordinal(rec: Mapping[str, Any]) -> str | None:
    for tok in rec["part_nums"]:
        _, val = str(tok).split(":", 1)
        if val.isdigit():
            return val
    return None


def _insert_batch(con: duckdb.DuckDBPyConnection, table: str, rows: list[tuple[Any, ...]]) -> None:
    """Bind one list per column. Parallel unnest preserves row order and nulls."""
    if rows:
        cols = list(zip(*rows, strict=True))
        select = ", ".join("unnest(?)" for _ in cols)
        con.execute(f"INSERT INTO {table} SELECT {select}", cols)


def _metadata_bytes(rec: Mapping[str, Any]) -> int:
    """Variable-width fields shared by blocking and full records, including author lists."""
    return sum(
        map(
            sys.getsizeof,
            (
                rec["title"],
                rec["tn"],
                rec["venue"],
                rec["journal_name"],
                rec["doi"],
                rec["arxiv"],
                rec["authors"],
                *rec["authors"],
                rec["pubtypes"],
                *rec["pubtypes"],
            ),
        )
    )


def _norm_row(rec: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        rec["corpusid"],
        rec["work_id"],
        rec["doi"],
        rec["arxiv"],
        rec["pmid"],
        rec["mag"],
        rec["tn"],
        rec["tn_base"],
        rec["is_notice"],
        _content_kind(rec),
        _parse_ordinal(rec),
        str(rec["venue"]).lower() or str(rec["journal_name"]).lower(),
        rec["is_front_matter"],
        _metadata_bytes(rec),
    )


def _create_norm(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE OR REPLACE TABLE papers_norm (
            corpusid BIGINT, work_id BIGINT, doi VARCHAR, arxiv VARCHAR, pmid VARCHAR,
            mag VARCHAR, tn VARCHAR, tn_base VARCHAR, is_notice BOOLEAN,
            content_kind VARCHAR, ordinal_value VARCHAR, anchor VARCHAR,
            is_front BOOLEAN, metadata_bytes BIGINT
        )
    """)


def stage_papers(
    con: duckdb.DuckDBPyConnection,
    input_dir: pathlib.Path,
    guard: MemoryGuard | None = None,
    *,
    collect: dict[int, dict[str, Any]] | None = None,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    subset_mode: bool = False,
) -> dict[str, int]:
    """Stage compact blocking and flag inputs. Only small diagnostic callers collect all records."""
    counts = _prepare_export(con, input_dir, selected_files=selected_files, subset_mode=subset_mode)
    _create_norm(con)
    con.execute("CREATE OR REPLACE TABLE p5_keys (corpusid BIGINT, block_key VARCHAR)")
    reader = con.execute(
        "FROM enriched"
        if collect is not None
        else """
        SELECT * REPLACE (NULL AS year, NULL AS publicationdate, NULL AS citationcount,
                          NULL AS match_key, NULL AS has_s2_abstract, NULL AS oa_language,
                          NULL AS oa_is_retracted)
        FROM enriched
        """
    )
    # A second cursor can write ordinary tables without cancelling the streaming SELECT.
    with con.cursor() as writer:

        def stage_batch(
            batch: list[tuple[Any, ...]], measure: Callable[[], int] | None = None
        ) -> None:
            norm_rows: list[tuple[Any, ...]] = []
            p5_rows: list[tuple[int, str]] = []
            for row in batch:
                rec = _paper_record(row, blocking_only=collect is None)
                if collect is not None:
                    collect[int(rec["corpusid"])] = rec
                norm_rows.append(_norm_row(rec))
                first = rec["authors"][0] if rec["authors"] else None
                keys = set(rules.p5_block_keys(first, rec["title"], min_len=25))
                if rec["is_notice"] and len(rec["tn_base"]) >= 25:
                    keys.update(rules.p5_block_keys(first, rec["tn_base"], min_len=25))
                cid_i = int(rec["corpusid"])
                p5_rows.extend((cid_i, key) for key in keys)
            if guard is not None and collect is None:
                if measure is not None:
                    guard.check_batch(len(batch), measure(), min(LOAD_BATCH, counts["papers"]))
                else:
                    width = sum(int(row[-1]) + sys.getsizeof(row[-3]) for row in norm_rows)
                    guard.check_batch(len(batch), width, len(batch))
            _insert_batch(writer, "papers_norm", norm_rows)
            _insert_batch(writer, "p5_keys", p5_rows)

        if guard and counts["papers"]:
            with guard.measure() as used:
                batch = reader.fetchmany(min(LOAD_BATCH, SAMPLE_ROWS))
                sampled = len(batch)
                stage_batch(batch, used if collect is None else None)
                del batch
                if collect is not None:
                    guard.check_papers(sampled, used(), counts["papers"])
        while batch := reader.fetchmany(LOAD_BATCH):
            stage_batch(batch)
            del batch
    return counts


def load_enriched_papers(
    con: duckdb.DuckDBPyConnection,
    input_dir: pathlib.Path,
    guard: MemoryGuard | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    """Small in-memory pilot/fixture API. The detector uses ``stage_papers`` directly."""
    papers: dict[int, dict[str, Any]] = {}
    counts = stage_papers(con, input_dir, guard, collect=papers)
    return papers, counts


# ---------------------------------------------------------------------------
# DuckDB Blocking Passes (P1 - P5)
# ---------------------------------------------------------------------------


def candidate_pair_bound(con: duckdb.DuckDBPyConnection) -> int:
    """Upper bound on P1-P5 pairs from block sizes, counted before any pair is fetched."""
    within = (
        "SELECT COALESCE(SUM(n * (n - 1) // 2), 0) "
        "FROM (SELECT COUNT(*) AS n FROM {t} WHERE {w} GROUP BY {k} "
        "HAVING COUNT(*) BETWEEN 2 AND {cap})"
    )
    parts = [
        within.format(t="papers_norm", w="work_id > 0", k="work_id", cap=50),
        within.format(t="papers_norm", w="doi != ''", k="doi", cap=50),
        within.format(t="papers_norm", w="arxiv != ''", k="arxiv", cap=50),
        within.format(t="papers_norm", w="LENGTH(tn) >= 25", k="tn", cap=20),
        within.format(t="p5_keys", w="TRUE", k="block_key", cap=100),
        """
        SELECT COALESCE(SUM(t.n), 0)
        FROM papers_norm n
        JOIN (SELECT tn, COUNT(*) AS n FROM papers_norm WHERE LENGTH(tn) >= 25 AND NOT is_notice
              GROUP BY tn HAVING COUNT(*) <= 20) t ON n.tn_base = t.tn
        WHERE n.is_notice AND LENGTH(n.tn_base) >= 25 AND n.tn_base != n.tn
        """,
    ]
    return sum(_fetch_int(con, sql) for sql in parts)


def _stage_passes(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard | None = None,
    title_gate: bool = False,
) -> dict[str, Any]:
    """Keep pass hits in DuckDB, in first-seen order for downstream tie breaking."""
    if guard:
        guard.report["candidate_pair_bound"] = candidate_pair_bound(con)
    con.execute("CREATE OR REPLACE TEMP TABLE hits (cid_a BIGINT, cid_b BIGINT, mask UTINYINT)")
    pass_stats: dict[str, Any] = {}

    def _collect(pass_id: int, sql: str) -> int:
        bit = 1 << (pass_id - 1)
        return _fetch_int(con, f"INSERT INTO hits SELECT *, {bit} FROM ({sql})")

    # P1: shared OpenAlex work_id (cap 50)
    p1_over = _fetch_one(
        con,
        """
        SELECT COUNT(*), COALESCE(SUM(n), 0)
        FROM (SELECT work_id, COUNT(*) AS n FROM papers_norm
              WHERE work_id IS NOT NULL AND work_id > 0 GROUP BY work_id HAVING COUNT(*) > 50)
        """,
    )
    p1_n = _collect(
        1,
        """
        WITH blk AS (
            SELECT work_id FROM papers_norm
            WHERE work_id IS NOT NULL AND work_id > 0
            GROUP BY work_id HAVING COUNT(*) BETWEEN 2 AND 50
        )
        SELECT a.corpusid, b.corpusid
        FROM papers_norm a
        JOIN blk ON a.work_id = blk.work_id
        JOIN papers_norm b ON a.work_id = b.work_id AND a.corpusid < b.corpusid
        """,
    )
    pass_stats["P1"] = {
        "raw_pairs": p1_n,
        "dropped_cap50_blocks": int(p1_over[0]),
        "dropped_cap50_papers": int(p1_over[1]),
    }

    # P2: same normalized DOI (cap 50 -> container DOIs)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE container_dois AS
        SELECT doi, COUNT(*) AS n FROM papers_norm
        WHERE doi != ''
        GROUP BY doi HAVING COUNT(*) > 50
        """
    )
    container_stats = _fetch_one(con, "SELECT count(*), coalesce(sum(n), 0) FROM container_dois")
    p2_n = _collect(
        2,
        """
        WITH blk AS (
            SELECT doi FROM papers_norm
            WHERE doi != ''
            GROUP BY doi HAVING COUNT(*) BETWEEN 2 AND 50
        )
        SELECT a.corpusid, b.corpusid
        FROM papers_norm a
        JOIN blk ON a.doi = blk.doi
        JOIN papers_norm b ON a.doi = b.doi AND a.corpusid < b.corpusid
        """,
    )
    pass_stats["P2"] = {
        "raw_pairs": p2_n,
        "dropped_cap50_blocks": int(container_stats[0]),
        "dropped_cap50_papers": int(container_stats[1]),
    }

    # P3: same normalized arXiv ID (cap 50)
    p3_over = _fetch_one(
        con,
        """
        SELECT COUNT(*), COALESCE(SUM(n), 0)
        FROM (SELECT arxiv, COUNT(*) AS n FROM papers_norm
              WHERE arxiv != '' GROUP BY arxiv HAVING COUNT(*) > 50)
        """,
    )
    p3_n = _collect(
        3,
        """
        WITH blk AS (
            SELECT arxiv FROM papers_norm
            WHERE arxiv != ''
            GROUP BY arxiv HAVING COUNT(*) BETWEEN 2 AND 50
        )
        SELECT a.corpusid, b.corpusid
        FROM papers_norm a
        JOIN blk ON a.arxiv = blk.arxiv
        JOIN papers_norm b ON a.arxiv = b.arxiv AND a.corpusid < b.corpusid
        """,
    )
    pass_stats["P3"] = {
        "raw_pairs": p3_n,
        "dropped_cap50_blocks": int(p3_over[0]),
        "dropped_cap50_papers": int(p3_over[1]),
    }

    # P4: exact normalized title >= 25 chars (n > 20 dropped as recurring generic title)
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE generic_titles AS
        SELECT tn, COUNT(*) AS n FROM papers_norm
        WHERE LENGTH(tn) >= 25
        GROUP BY tn HAVING COUNT(*) > 20
        """
    )
    generic_stats = _fetch_one(con, "SELECT count(*), coalesce(sum(n), 0) FROM generic_titles")
    p4_exact = _collect(
        4,
        """
        WITH blk AS (
            SELECT tn FROM papers_norm
            WHERE LENGTH(tn) >= 25
            GROUP BY tn HAVING COUNT(*) BETWEEN 2 AND 20
        )
        SELECT a.corpusid, b.corpusid
        FROM papers_norm a
        JOIN blk ON a.tn = blk.tn
        JOIN papers_norm b ON a.tn = b.tn AND a.corpusid < b.corpusid
        """,
    )
    p4_notice = _collect(
        4,
        """
        WITH valid_targets AS (
            SELECT tn FROM papers_norm
            WHERE LENGTH(tn) >= 25 AND NOT is_notice
            GROUP BY tn HAVING COUNT(*) <= 20
        )
        SELECT LEAST(n.corpusid, t.corpusid) AS cid_a, GREATEST(n.corpusid, t.corpusid) AS cid_b
        FROM papers_norm n
        JOIN valid_targets vt ON n.tn_base = vt.tn
        JOIN papers_norm t ON t.tn = vt.tn AND NOT t.is_notice AND n.corpusid != t.corpusid
        WHERE n.is_notice AND LENGTH(n.tn_base) >= 25 AND n.tn_base != n.tn
        """,
    )
    pass_stats["P4"] = {
        "raw_pairs": p4_exact + p4_notice,
        "raw_exact_pairs": p4_exact,
        "raw_notice_stripped_pairs": p4_notice,
        "dropped_generic_blocks": int(generic_stats[0]),
        "dropped_generic_papers": int(generic_stats[1]),
    }

    # P5: 8-band x 4-hash MinHash LSH over (surname, band_id, band_hash), NO year in key
    p5_over = _fetch_one(
        con,
        """
        SELECT COUNT(*), COALESCE(SUM(n), 0)
        FROM (SELECT block_key, COUNT(*) AS n FROM p5_keys
              GROUP BY block_key HAVING COUNT(*) > 100)
        """,
    )
    p5_n = _collect(
        5,
        """
        WITH blk AS (
            SELECT block_key FROM p5_keys
            GROUP BY block_key HAVING COUNT(*) BETWEEN 2 AND 100
        )
        SELECT DISTINCT a.corpusid, b.corpusid
        FROM p5_keys a
        JOIN blk ON a.block_key = blk.block_key
        JOIN p5_keys b ON a.block_key = b.block_key AND a.corpusid < b.corpusid
        """,
    )
    pass_stats["P5"] = {
        "raw_lsh_pairs": p5_n,
        "dropped_cap100_blocks": int(p5_over[0]),
        "dropped_cap100_papers": int(p5_over[1]),
    }

    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidates AS
        SELECT cid_a, cid_b, bit_or(mask) AS mask, min(rowid) AS pos
        FROM hits GROUP BY cid_a, cid_b
    """)
    con.execute("DROP TABLE hits")
    if title_gate:
        dropped = _drop_p5_title_misses(con)
        if guard:
            guard.report["p5_title_misses"] = dropped
    if guard:
        guard.check_pairs(_fetch_int(con, "SELECT count(*) FROM candidates"))
    return pass_stats


def run_blocking_passes(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard | None = None,
) -> tuple[dict[tuple[int, int], int], dict[str, Any], set[str], set[str]]:
    """Return materialized masks for small diagnostic callers."""
    stats = _stage_passes(con, guard)
    pairs = {
        (int(a), int(b)): int(mask)
        for a, b, mask in con.execute(
            "SELECT cid_a, cid_b, mask FROM candidates ORDER BY pos"
        ).fetchall()
    }
    generic = {str(r[0]) for r in con.execute("SELECT tn FROM generic_titles").fetchall()}
    containers = {str(r[0]) for r in con.execute("SELECT doi FROM container_dois").fetchall()}
    return pairs, stats, generic, containers


STAGED_KEYS = ("work_id", "doi", "arxiv", "pmid", "mag")
STAGED_KEY_BYTES = 1024
EXCLUSION_FILE_BYTES = 64


def _staged_keys(
    con: duckdb.DuckDBPyConnection,
    ids: list[int],
    keys: dict[str, set[str]],
    limit: int,
) -> tuple[dict[int, dict[str, Any]], int]:
    """Identifiers of every staged listing with one of these ids or sharing one of these keys."""
    where: list[str] = ["corpusid IN (SELECT unnest(?::BIGINT[]))"]
    params: list[Any] = [ids]
    for col in (*STAGED_KEYS, "tn"):
        if keys.get(col):
            where.append(f"CAST({col} AS VARCHAR) IN (SELECT unnest(?::VARCHAR[]))")
            params.append(sorted(keys[col]))
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE release_hits AS SELECT corpusid, {', '.join(STAGED_KEYS)} "
        f"FROM papers_norm WHERE {' OR '.join(where)}",
        params,
    )
    try:
        width = " + ".join(f"coalesce(strlen(CAST({c} AS VARCHAR)), 0)" for c in STAGED_KEYS)
        count_row = _fetch_one(con, f"SELECT count(*), coalesce(sum({width}), 0) FROM release_hits")
        count, chars = int(count_row[0]), int(count_row[1])
        need = count * STAGED_KEY_BYTES + 2 * chars
        if need > limit:
            raise ValueError(
                f"Release exclusions need {need:,} bytes for {count:,} staged rows, more than the "
                f"{max(limit, 0):,} bytes left in the Python budget. Check for a widely shared "
                "identifier or adjust --python-memory-budget."
            )
        rows = con.execute(
            f"SELECT corpusid, {', '.join(STAGED_KEYS)} FROM release_hits"
        ).fetchall()
    finally:
        con.execute("DROP TABLE release_hits")
    return {int(r[0]): dict(zip(STAGED_KEYS, r[1:], strict=True)) for r in rows}, need


def _candidate_records(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard,
) -> dict[int, dict[str, Any]]:
    """Re-read full metadata only for IDs that survive blocking."""
    con.execute("""
        CREATE TEMP TABLE candidate_ids AS
        SELECT cid_a AS corpusid FROM candidates UNION SELECT cid_b FROM candidates
    """)
    row_meta = _fetch_one(
        con,
        """
        SELECT count(*), coalesce(sum(metadata_bytes), 0)
        FROM papers_norm SEMI JOIN candidate_ids USING (corpusid)
        """,
    )
    total, payload = int(row_meta[0]), int(row_meta[1])
    guard.report["candidate_papers"] = total
    papers: dict[int, dict[str, Any]] = {}
    if not total:
        guard.check_papers(0, 0, 0)
        return papers
    cur = con.execute("FROM enriched SEMI JOIN candidate_ids USING (corpusid)")
    with guard.measure() as used:
        rows = cur.fetchmany(min(LOAD_BATCH, SAMPLE_ROWS))
        sampled = len(rows)
        papers.update((int(r[0]), _paper_record(r)) for r in rows)
        del rows
        retained = used()
        sample_payload = sum(map(_metadata_bytes, papers.values()))
        extra = max(0, payload - sample_payload * total // sampled)
        guard.check_papers(sampled, retained, total, extra)
    while rows := cur.fetchmany(LOAD_BATCH):
        papers.update((int(r[0]), _paper_record(r)) for r in rows)
        del rows
    return papers


def _page_span(pages: str) -> tuple[int, int] | None:
    """Parse plain print pagination, including abbreviated ends like 644–51 and 199–02."""
    match = re.fullmatch(r"([1-9][0-9]{0,8})(?:\s*[-–—]\s*([0-9]{1,9}))?", pages)
    if not match:
        return None
    first, last = match.groups()
    start = int(first)
    if last is None:
        return start, start
    if len(last) < len(first):
        scale = 10 ** len(last)
        return start, start + (int(last) - start) % scale
    if last.startswith("0") or int(last) < start:
        return None
    return start, int(last)


def _journal_conflict(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Keep ambiguous listings visible even when the identifiers agree."""
    left, right = str(a["journal_pages"]), str(b["journal_pages"])
    if not (left and right and a["journal_name"] and b["journal_name"]) or left == right:
        return False
    if str(a["journal_name"]).casefold() != str(b["journal_name"]).casefold():
        return True
    x, y = _page_span(left), _page_span(right)
    return bool(x and y and min(x[0], y[0]) > 1 and (x[1] < y[0] or y[1] < x[0]))


def _score_candidates(
    con: duckdb.DuckDBPyConnection,
    papers: Mapping[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    if not papers:
        return [], 0

    def overflow(key: str, table: str) -> set[str]:
        return {
            str(r[0])
            for r in con.execute(
                f"""
                SELECT {key} FROM {table} SEMI JOIN (
                    SELECT {key} FROM papers_norm SEMI JOIN candidate_ids USING (corpusid)
                ) USING ({key})
                """
            ).fetchall()
        }

    generic = overflow("tn", "generic_titles")
    containers = overflow("doi", "container_dois")
    cur = con.execute("SELECT cid_a, cid_b, mask FROM candidates ORDER BY pos")
    scored: list[dict[str, Any]] = []
    filtered = 0
    while rows := cur.fetchmany(LOAD_BATCH):
        batch, dropped = score_pairs(
            papers, {(int(a), int(b)): int(mask) for a, b, mask in rows}, generic, containers
        )
        scored.extend(batch)
        filtered += dropped
    return scored, filtered


# ---------------------------------------------------------------------------
# Classification, Subtype, Tier & Evidence Bitmask
# ---------------------------------------------------------------------------


def infer_notice_subtype(tn: str) -> str:
    if RETRACTION_RE.match(tn):
        return "retraction"
    if EOC_RE.match(tn):
        return "expression_of_concern"
    if ERRATUM_RE.match(tn):
        return "erratum"
    if REPLY_RE.match(tn):
        return "reply"
    if COMMENT_RE.match(tn):
        return "comment"
    return "erratum"


def infer_version_kind(rec: Mapping[str, Any]) -> str:
    pts = set(rec["pubtypes"])
    oa_type = rec["oa_type"]
    venue_l = (str(rec["venue"]) + " " + str(rec["journal_name"])).lower()
    if rec["pre"] or oa_type == "preprint":
        return "preprint"
    if oa_type == "dissertation" or "Thesis" in pts:
        return "thesis"
    if oa_type == "patent" or "Patent" in pts:
        return "patent"
    if "cheminform" in venue_l or ("Abstract" in pts and "JournalArticle" not in pts):
        return "abstract"
    if "Conference" in pts and "JournalArticle" not in pts:
        return "conference"
    if (
        "JournalArticle" in pts
        or rec["doi_kind"] == 2
        or oa_type in ("article", "book", "book-chapter", "review")
    ):
        return "published"
    return "unknown"


def infer_version_subtype(
    a: Mapping[str, Any], b: Mapping[str, Any], _res: Mapping[str, Any]
) -> str:
    pts_a, pts_b = set(a["pubtypes"]), set(b["pubtypes"])
    if a["pre"] != b["pre"]:
        return "preprint_published"
    if a["pre"] and b["pre"]:
        return "repost"
    if (
        a["oa_type"] == "patent"
        or b["oa_type"] == "patent"
        or "Patent" in pts_a
        or "Patent" in pts_b
    ):
        return "patent_family"
    if (
        a["oa_type"] == "dissertation"
        or b["oa_type"] == "dissertation"
        or "Thesis" in pts_a
        or "Thesis" in pts_b
    ):
        return "thesis_article"
    va = (str(a["venue"]) + " " + str(a["journal_name"])).lower()
    vb = (str(b["venue"]) + " " + str(b["journal_name"])).lower()
    if "cheminform" in va or "cheminform" in vb:
        return "abstract_reprint"
    if ("Abstract" in pts_a and "JournalArticle" not in pts_a) or (
        "Abstract" in pts_b and "JournalArticle" not in pts_b
    ):
        return "abstract_paper"
    if ("Conference" in pts_a and "JournalArticle" in pts_b and "Conference" not in pts_b) or (
        "Conference" in pts_b and "JournalArticle" in pts_a and "Conference" not in pts_a
    ):
        return "conference_journal"
    if a["oa_language"] and b["oa_language"] and a["oa_language"] != b["oa_language"]:
        return "translation"
    if a["oa_type"] == "book" and b["oa_type"] == "book" and a["year"] != b["year"]:
        return "edition"
    return "reprint"


def p5_title_match(
    tn_a: str,
    tn_b: str,
    base_a: str,
    base_b: str,
    notice_a: bool,
    notice_b: bool,
) -> bool:
    """P5 title gate: near-identical titles, or a notice and its target's base title."""
    return rules.ngram_distance(tn_a, tn_b) < 0.10 or (
        notice_a != notice_b
        and len(base_a) >= 25
        and len(base_b) >= 25
        and rules.ngram_distance(base_a, base_b) < 0.10
    )


def _drop_p5_title_misses(con: duckdb.DuckDBPyConnection) -> int:
    """Apply the scoring gate to P5-only hits in DuckDB, before records reach Python."""
    try:
        con.remove_function("p5_title_match")
    except duckdb.InvalidInputException:
        pass
    con.create_function(  # pyright: ignore[reportUnknownMemberType]
        "p5_title_match",
        p5_title_match,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "BOOLEAN", "BOOLEAN"],
        "BOOLEAN",
        side_effects=False,
    )
    con.execute("""
        CREATE OR REPLACE TEMP TABLE p5_title_misses AS
        SELECT c.cid_a, c.cid_b FROM candidates c
        JOIN papers_norm a ON a.corpusid = c.cid_a
        JOIN papers_norm b ON b.corpusid = c.cid_b
        WHERE c.mask = 16
          AND NOT p5_title_match(a.tn, b.tn, a.tn_base, b.tn_base, a.is_notice, b.is_notice)
    """)
    con.execute(
        "DELETE FROM candidates c USING p5_title_misses m "
        "WHERE c.cid_a = m.cid_a AND c.cid_b = m.cid_b"
    )
    dropped = _fetch_int(con, "SELECT count(*) FROM p5_title_misses")
    con.execute("DROP TABLE p5_title_misses")
    return dropped


def score_pairs(
    papers: Mapping[int, dict[str, Any]],
    pair_passes: Mapping[tuple[int, int], int],
    generic_titles: set[str],
    container_dois: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Classify all deduplicated candidate pairs using ``rules.classify_pair_v2``."""
    scored: list[dict[str, Any]] = []
    p5_lsh_filtered = 0

    for (cid_a, cid_b), mask in pair_passes.items():
        a, b = papers[cid_a], papers[cid_b]
        for p in (1, 2, 3, 4, 5):
            if mask & (1 << (p - 1)):
                primary_pass = p
                break
        else:
            continue

        if mask & 16 and not p5_title_match(
            a["tn"], b["tn"], a["tn_base"], b["tn_base"], a["is_notice"], b["is_notice"]
        ):
            mask &= ~16
            if primary_pass == 5:
                p5_lsh_filtered += 1
                continue

        res = rules.classify_pair_v2(
            pass_id=primary_pass,
            title_a=a["title"],
            title_b=b["title"],
            authors_a=a["authors"],
            authors_b=b["authors"],
            year_a=a["year"],
            year_b=b["year"],
            doi_a=a["doi"],
            doi_b=b["doi"],
            arxiv_a=a["arxiv"],
            arxiv_b=b["arxiv"],
            venue_a=a["venue"],
            venue_b=b["venue"],
            journal_a=a["journal_name"],
            journal_b=b["journal_name"],
            pubtypes_a=a["pubtypes"],
            pubtypes_b=b["pubtypes"],
        )

        cls = res["cls"]
        tdist = res["tdist"]
        jacc = res["jacc"]
        ygap = res["ygap"]

        ev = 0
        if a["work_id"] is not None and a["work_id"] == b["work_id"]:
            ev |= BIT_SAME_WORK
        if res["doi_same"]:
            ev |= BIT_SAME_DOI
        if a["arxiv"] and a["arxiv"] == b["arxiv"]:
            ev |= BIT_SAME_ARXIV
        if a["pmid"] and a["pmid"] == b["pmid"]:
            ev |= BIT_SAME_PMID
        elif a["pmid"] and b["pmid"]:
            ev |= BIT_PMID_CONFLICT
        if a["mag"] and a["mag"] == b["mag"]:
            ev |= BIT_SAME_MAG
        if a["tn"] and a["tn"] == b["tn"]:
            ev |= BIT_EXACT_TITLE
        elif tdist < 0.10:
            ev |= BIT_NEAR_TITLE
        if jacc is not None and jacc >= 0.5:
            ev |= BIT_AUTHOR_MATCH
        if ygap is not None and ygap <= 1:
            ev |= BIT_YEAR_MATCH
        if (a["venue"] and b["venue"] and str(a["venue"]).lower() == str(b["venue"]).lower()) or (
            a["journal_name"]
            and b["journal_name"]
            and str(a["journal_name"]).lower() == str(b["journal_name"]).lower()
        ):
            ev |= BIT_VENUE_MATCH
        if a["journal_pages"] and a["journal_pages"] == b["journal_pages"]:
            ev |= BIT_PAGES_MATCH
        if a["is_notice"] != b["is_notice"]:
            ev |= BIT_NOTICE_PREFIX
        if (a["oa_type"] in OA_NOTICE_TYPES) != (b["oa_type"] in OA_NOTICE_TYPES):
            ev |= BIT_OA_NOTICE_TYPE
        if res["doi_conflict"]:
            ev |= BIT_DOI_CONFLICT
        if res["series_conflict"]:
            ev |= BIT_NUMERAL_CONFLICT
        if jacc is not None and jacc == 0.0:
            ev |= BIT_AUTHOR_CONFLICT
        if (a["doi"] in container_dois) or (b["doi"] in container_dois):
            ev |= BIT_CONTAINER_DOI
        if res["front_matter"] or (a["tn"] in generic_titles) or (b["tn"] in generic_titles):
            ev |= BIT_GENERIC_TITLE

        tier = "below"
        subtype = cls
        source_is_a: bool | None = None
        hide_candidate = False

        if cls == "dup_high":
            tier = "likely"
            subtype = "id_double" if primary_pass <= 3 else "title_double"
            hide_candidate = (
                (primary_pass in (1, 2) or (primary_pass == 3 and res["doi_same"]))
                and not ev
                & (
                    BIT_CONTAINER_DOI
                    | BIT_NUMERAL_CONFLICT
                    | BIT_GENERIC_TITLE
                    | BIT_AUTHOR_CONFLICT
                    | BIT_PMID_CONFLICT
                )
                and not (a["arxiv"] and b["arxiv"] and a["arxiv"] != b["arxiv"])
                and not _journal_conflict(a, b)
            )
        elif cls == "id_translated":
            tier = "likely"
            subtype = "translated_title"
        elif cls == "dup_medium":
            empty_both = (
                not a["authors"]
                and not b["authors"]
                and not a["year"]
                and not b["year"]
                and not a["venue"]
                and not b["venue"]
                and not a["doi"]
                and not b["doi"]
                and not a["arxiv"]
                and not b["arxiv"]
            )
            if empty_both and (len(a["tn"]) < 40 or a["tn"] in generic_titles):
                tier = "below"
                subtype = "title_double"
            else:
                tier = "likely"
                subtype = "id_double" if primary_pass in (1, 2, 3) else "title_double"
        elif cls == "version":
            subtype = infer_version_subtype(a, b, res)
            if subtype == "thesis_article" and (jacc is None or jacc == 0.0):
                cls = "dup_medium"
                subtype = "title_double"
                tier = "likely"
            elif (
                primary_pass in (1, 2, 3)
                or (primary_pass == 4 and (jacc is None or jacc > 0))
                or (tdist < 0.10 and jacc is not None and jacc >= 0.5)
            ):
                tier = "high"
            else:
                tier = "likely"
        elif cls == "companion":
            if a["is_choice"] != b["is_choice"]:
                subtype = "book_review"
                source_is_a = bool(a["is_choice"])
                tier = "likely"
            else:
                source_is_a = bool(a["is_notice"])
                src = a if source_is_a else b
                tgt = b if source_is_a else a
                subtype = infer_notice_subtype(src["tn"])
                base_match = (
                    len(src["tn_base"]) >= 20
                    and rules.ngram_distance(src["tn_base"], tgt["tn_base"]) < 0.05
                )
                if subtype == "retraction" and (
                    tgt["oa_is_retracted"]
                    or (
                        src["oa_type"] == "retraction"
                        and base_match
                        and (jacc is None or jacc >= 0.5)
                    )
                ):
                    tier = "high"
                else:
                    tier = "likely"
        elif cls == "series":
            tier = "below"
            subtype = "recurring_item" if res["front_matter"] else "multipart"
        elif cls == "doi_veto":
            tier = "vetoed"
            subtype = "doi_veto"
        else:
            tier = "below"
            subtype = "different"

        only_via_oa = bool(
            (mask & 1)
            and cls in ("dup_high", "dup_medium", "id_translated")
            and not (
                ev
                & (BIT_SAME_DOI | BIT_SAME_ARXIV | BIT_SAME_PMID | BIT_SAME_MAG | BIT_EXACT_TITLE)
            )
        )

        scored.append(
            {
                "cid_a": cid_a,
                "cid_b": cid_b,
                "primary_pass": primary_pass,
                "hide_candidate": hide_candidate,
                "passes_mask": mask,
                "found_p1": bool(mask & 1),
                "found_p2": bool(mask & 2),
                "found_p3": bool(mask & 4),
                "found_p4": bool(mask & 8),
                "found_p5": bool(mask & 16),
                "only_via_openalex": only_via_oa,
                "mk_a": a["match_key"],
                "mk_b": b["match_key"],
                "cls": cls,
                "tier": tier,
                "subtype": subtype,
                "evidence": ev,
                "tdist": tdist,
                "jacc": jacc,
                "ygap": ygap,
                "doi_same": res["doi_same"],
                "doi_conflict": res["doi_conflict"],
                "pub_doi_conflict": res["pub_doi_conflict"],
                "series_conflict": res["series_conflict"],
                "front_matter": res["front_matter"],
                "source_is_a": source_is_a,
            }
        )

    return scored, p5_lsh_filtered


# ---------------------------------------------------------------------------
# Keep Rule & Version Representative Rule
# ---------------------------------------------------------------------------


def load_prev_keeps(
    con: duckdb.DuckDBPyConnection, prev_groups_path: pathlib.Path | None
) -> set[int]:
    if not prev_groups_path or not prev_groups_path.exists():
        return set()
    return {
        int(row[0])
        for row in con.execute(
            """
            SELECT DISTINCT CAST(record_keep AS BIGINT) FROM read_parquet(?)
            SEMI JOIN candidate_ids ON record_keep = candidate_ids.corpusid
            """,
            [str(prev_groups_path)],
        ).fetchall()
    }


def pick_record_keep(
    members: Sequence[int],
    papers: Mapping[int, dict[str, Any]],
    prev_keeps: set[int],
) -> int:
    """Deterministic keep rule (first difference wins)."""

    def hard_key(cid: int) -> tuple[int, int, int, int]:
        r = papers[cid]
        return (
            1,
            int(r["doi_kind"]),
            MATCH_KEY_RANK.get(str(r["match_key"]), 0),
            1 if r["has_s2_abstract"] else 0,
        )

    def soft_key(cid: int) -> tuple[int, int, str, int]:
        r = papers[cid]
        return (
            int(r["citationcount"]),
            int(r["filled_fields"]),
            str(r["pubdate_sort"]),
            -cid,
        )

    best_hard = max(hard_key(c) for c in members)
    top = [c for c in members if hard_key(c) == best_hard]
    if len(top) == 1:
        return top[0]

    best_non_sticky = max(top, key=soft_key)
    sticky_cands = [c for c in top if c in prev_keeps]
    if len(sticky_cands) == 1:
        sk = sticky_cands[0]
        if sk != best_non_sticky:
            sk_cc = int(papers[sk]["citationcount"])
            rv_cc = int(papers[best_non_sticky]["citationcount"])
            if not (rv_cc >= 2 * sk_cc and rv_cc >= sk_cc + 10):
                return sk

    return best_non_sticky


def pick_work_rep(
    rep_cids: Sequence[int],
    papers: Mapping[int, dict[str, Any]],
    version_kinds: Mapping[int, str],
    is_edition_group: bool,
) -> int:
    """Version representative rule. Retraction never demotes."""

    def rep_key(cid: int) -> tuple[Any, ...]:
        r = papers[cid]
        vk = version_kinds[cid]
        base_4_1 = (
            int(r["doi_kind"]),
            MATCH_KEY_RANK.get(str(r["match_key"]), 0),
            1 if r["has_s2_abstract"] else 0,
            int(r["citationcount"]),
            int(r["filled_fields"]),
            str(r["pubdate_sort"]),
            -cid,
        )
        if is_edition_group:
            return (1, str(r["pubdate_sort"]), int(r["year"] or 0), *base_4_1)
        kind_tier = VERSION_KIND_TIER.get(vk, -1)
        if kind_tier == 3:
            is_journal = 1 if vk == "published" else 0
            return (kind_tier, int(r["citationcount"]), is_journal, *base_4_1)
        return (kind_tier, 0, 0, *base_4_1)

    return max(rep_cids, key=rep_key)


# ---------------------------------------------------------------------------
# Closure Without Chaining -> paper_groups, paper_links, paper_flags
# ---------------------------------------------------------------------------


def _edge_strength(p: Mapping[str, Any]) -> tuple[int, int, int, int]:
    return (
        TIER_RANK.get(str(p["tier"]), 0),
        -int(p["primary_pass"]),
        int(p["evidence"]).bit_count(),
        -int(p["cid_a"]),
    )


def _star_compatible(m_rec: Mapping[str, Any], k_rec: Mapping[str, Any]) -> tuple[bool, int]:
    cbits = 0
    if m_rec["doi_kind"] == 2 and k_rec["doi_kind"] == 2 and m_rec["doi"] != k_rec["doi"]:
        cbits |= BIT_DOI_CONFLICT
    if rules.is_series_part_conflict(m_rec["title"], k_rec["title"]):
        cbits |= BIT_NUMERAL_CONFLICT
    ygap = abs(m_rec["year"] - k_rec["year"]) if (m_rec["year"] and k_rec["year"]) else None
    jacc = rules.author_jaccard(m_rec["authors"], k_rec["authors"])
    if jacc is not None and jacc == 0.0:
        cbits |= BIT_AUTHOR_CONFLICT
    ok = (cbits == 0) and (ygap is None or ygap <= 2)
    return ok, cbits


def _unscored_veto(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether v2 rules veto an unblocked pair on part, DOI or author evidence alone."""
    res = rules.classify_pair_v2(
        pass_id=0,
        title_a=a["title"],
        title_b=b["title"],
        authors_a=a["authors"],
        authors_b=b["authors"],
        year_a=a["year"],
        year_b=b["year"],
        doi_a=a["doi"],
        doi_b=b["doi"],
        arxiv_a=a["arxiv"],
        arxiv_b=b["arxiv"],
        venue_a=a["venue"],
        venue_b=b["venue"],
        journal_a=a["journal_name"],
        journal_b=b["journal_name"],
        pubtypes_a=a["pubtypes"],
        pubtypes_b=b["pubtypes"],
    )
    return (
        res["series_conflict"]
        or res["cls"] == "doi_veto"
        or (res["cls"] == "different" and res["jacc"] == 0)
    )


def build_groups_and_links(
    papers: Mapping[int, dict[str, Any]],
    scored_pairs: Sequence[dict[str, Any]],
    prev_keeps: set[int],
    rule_version: str,
    build_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Apply closure without chaining and deterministic keep/representative rules."""
    sure_edges = [p for p in scored_pairs if p["cls"] == "dup_high" and p["tier"] == "sure"]
    edge_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    rc_dsu = DSU()
    rc_nodes: set[int] = set()
    for e in sure_edges:
        u, v = int(e["cid_a"]), int(e["cid_b"])
        rc_dsu.union(u, v)
        rc_nodes.add(u)
        rc_nodes.add(v)
        edge_lookup[(u, v)] = e
        edge_lookup[(v, u)] = e

    sure_adj: dict[int, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
    for e in sure_edges:
        sure_adj[int(e["cid_a"])].append((int(e["cid_b"]), e))
        sure_adj[int(e["cid_b"])].append((int(e["cid_a"]), e))

    raw_components = rc_dsu.components(rc_nodes)
    split_clusters: list[list[int]] = []
    detached_links: list[dict[str, Any]] = []
    doi_split_clusters = 0

    for comp in raw_components.values():
        pub_dois = {
            str(papers[c]["doi"]) for c in comp if papers[c]["doi_kind"] == 2 and papers[c]["doi"]
        }
        if len(pub_dois) <= 1:
            split_clusters.append(comp)
            continue

        doi_split_clusters += 1
        by_doi: dict[str, list[int]] = collections.defaultdict(list)
        no_pub: list[int] = []
        for c in comp:
            if papers[c]["doi_kind"] == 2 and papers[c]["doi"]:
                by_doi[str(papers[c]["doi"])].append(c)
            else:
                no_pub.append(c)

        unassigned: list[int] = []
        for c in no_pub:
            cand_by_doi: dict[str, tuple[tuple[Any, ...], int, dict[str, Any]]] = {}
            for nb, e in sure_adj[c]:
                if papers[nb]["doi_kind"] == 2 and papers[nb]["doi"]:
                    d = str(papers[nb]["doi"])
                    key = (_edge_strength(e), -nb)
                    if d not in cand_by_doi or key > cand_by_doi[d][0]:
                        cand_by_doi[d] = (key, nb, e)
            if not cand_by_doi:
                unassigned.append(c)
                continue
            ranked = sorted(cand_by_doi.items(), key=lambda kv: kv[1][0], reverse=True)
            if len(ranked) > 1 and ranked[0][1][0][0][:3] == ranked[1][1][0][0][:3]:
                detached = sure_adj[c]
            else:
                by_doi[ranked[0][0]].append(c)
                detached = [(nb, e) for _, (_, nb, e) in ranked[1:]]
            for nb, e in detached:
                conflict = (
                    BIT_DOI_CONFLICT if papers[nb]["doi_kind"] == 2 and papers[nb]["doi"] else 0
                )
                detached_links.append(
                    {
                        "src": c,
                        "tgt": nb,
                        "relation": "also_listed_as",
                        "subtype": e["subtype"],
                        "tier": "likely",
                        "evidence": int(e["evidence"]) | conflict,
                        "directed": False,
                    }
                )

        for grp in by_doi.values():
            if len(grp) >= 2:
                split_clusters.append(grp)
        if len(unassigned) >= 2:
            u_dsu = DSU()
            u_set = set(unassigned)
            for c in unassigned:
                for nb, _ in sure_adj[c]:
                    if nb in u_set:
                        u_dsu.union(c, nb)
            for grp in u_dsu.components(unassigned).values():
                if len(grp) >= 2:
                    split_clusters.append(grp)

    record_clusters: dict[int, list[int]] = {}
    cid_to_keep: dict[int, int] = {}
    quarantined_rc_clusters = 0
    quarantined_rc_papers = 0
    star_detached_members = 0

    for cluster in split_clusters:
        k = len(cluster)
        if k < 2:
            continue
        if oversized_cluster(cluster, papers):
            quarantined_rc_clusters += 1
            quarantined_rc_papers += k
            continue
        if any(
            len({papers[c][key] for c in cluster if papers[c][key]}) > 1
            for key in ("pmid", "arxiv")
        ):
            quarantined_rc_clusters += 1
            quarantined_rc_papers += k
            continue
        if any(
            (u, v) not in edge_lookup
            or rules.is_series_part_conflict(papers[u]["title"], papers[v]["title"])
            for i, u in enumerate(cluster)
            for v in cluster[i + 1 :]
        ):
            quarantined_rc_clusters += 1
            quarantined_rc_papers += k
            continue
        keep = pick_record_keep(cluster, papers, prev_keeps)
        kept_members = [keep]
        for m in cluster:
            if m == keep:
                continue
            ok, cbits = _star_compatible(papers[m], papers[keep])
            if ok:
                kept_members.append(m)
            else:
                star_detached_members += 1
                orig_e = edge_lookup[(m, keep)]
                detached_links.append(
                    {
                        "src": m,
                        "tgt": keep,
                        "relation": "also_listed_as",
                        "subtype": orig_e["subtype"],
                        "tier": "likely",
                        "evidence": int(orig_e["evidence"]) | cbits,
                        "directed": False,
                    }
                )

        if len(kept_members) >= 2:
            kept_members.sort()
            record_clusters[keep] = kept_members
            for m in kept_members:
                cid_to_keep[m] = keep

    def rc_id(cid: int) -> int:
        return cid_to_keep.get(cid, cid)

    for edge in sure_edges:
        if rc_id(int(edge["cid_a"])) != rc_id(int(edge["cid_b"])):
            edge["tier"] = "likely"

    verified_versions: dict[tuple[int, int], dict[str, Any]] = {}
    for p in scored_pairs:
        if p["cls"] == "version" and p["tier"] == "sure":
            ra, rb = rc_id(int(p["cid_a"])), rc_id(int(p["cid_b"]))
            if ra == rb:
                continue
            key = (ra, rb) if ra < rb else (rb, ra)
            if key not in verified_versions or _edge_strength(p) > _edge_strength(
                verified_versions[key]
            ):
                verified_versions[key] = p

    wg_dsu = DSU()
    wg_rcs: set[int] = set(record_clusters.keys())
    for ra, rb in verified_versions:
        wg_dsu.union(ra, rb)
        wg_rcs.add(ra)
        wg_rcs.add(rb)

    raw_wgs = wg_dsu.components(wg_rcs)
    final_wgs: list[tuple[list[int], list[dict[str, Any]]]] = []
    quarantined_wg = 0
    review_wg = 0
    vetoed: set[int] = set()
    scored_keys: set[tuple[int, int]] = (
        {
            (min(int(p["cid_a"]), int(p["cid_b"])), max(int(p["cid_a"]), int(p["cid_b"])))
            for p in scored_pairs
        }
        if verified_versions
        else set()
    )
    for p in scored_pairs:
        if p["cls"] in {"doi_veto", "different", "series"}:
            a, b = rc_id(int(p["cid_a"])), rc_id(int(p["cid_b"]))
            if a != b and a in wg_rcs and b in wg_rcs and wg_dsu.find(a) == wg_dsu.find(b):
                vetoed.add(wg_dsu.find(a))
    for root, members in raw_wgs.items():
        members.sort()
        if len(members) > 20 or root in vetoed:
            edges: list[dict[str, Any]] = []
        else:
            edges = [
                verified_versions[a, b]
                for i, a in enumerate(members)
                for b in members[i + 1 :]
                if (a, b) in verified_versions
            ]
        listings = [record_clusters.get(r, [r]) for r in members]
        if len(edges) != len(members) * (len(members) - 1) // 2 or any(
            (min(u, v), max(u, v)) not in scored_keys and _unscored_veto(papers[u], papers[v])
            for i, left in enumerate(listings)
            for right in listings[i + 1 :]
            for u in left
            for v in right
        ):
            quarantined_wg += 1
            final_wgs.extend(([r], []) for r in members if r in record_clusters)
            continue
        if len(members) > 10:
            review_wg += 1
        final_wgs.append((members, edges))

    sure_retracted_targets: set[int] = set()
    link_map: dict[tuple[int, int, str], dict[str, Any]] = {}

    def _add_link(
        src: int,
        tgt: int,
        relation: str,
        subtype: str,
        tier: str,
        evidence: int,
        directed: bool,
    ) -> None:
        if src == tgt:
            return
        pairs_to_write = (
            [(src, tgt, True), (tgt, src, False)]
            if directed
            else [(src, tgt, False), (tgt, src, False)]
        )
        for a_id, b_id, is_src in pairs_to_write:
            key = (a_id, b_id, relation)
            cand = {
                "corpusid": a_id,
                "other_corpusid": b_id,
                "relation": relation,
                "subtype": subtype,
                "is_source": is_src,
                "tier": tier,
                "evidence": evidence,
                "rule_version": rule_version,
                "build_id": build_id,
            }
            prev = link_map.get(key)
            if prev is None or (TIER_RANK.get(tier, 0), int(evidence).bit_count()) > (
                TIER_RANK.get(str(prev["tier"]), 0),
                int(prev["evidence"]).bit_count(),
            ):
                link_map[key] = cand

    cid_to_wg: dict[int, int] = {}
    wg_records: list[tuple[int, list[int], list[dict[str, Any]]]] = []
    for comp_rcs, comp_edges in final_wgs:
        all_members: list[int] = []
        for r in comp_rcs:
            all_members.extend(record_clusters.get(r, [r]))
        n_versions = len(comp_rcs)
        if n_versions == 1 and len(all_members) == 1:
            continue
        wg_id = min(all_members)
        for m in all_members:
            cid_to_wg[m] = wg_id
        wg_records.append((wg_id, comp_rcs, comp_edges))

    for p in scored_pairs:
        a_id, b_id = int(p["cid_a"]), int(p["cid_b"])
        cls, tier, subtype, ev = (
            str(p["cls"]),
            str(p["tier"]),
            str(p["subtype"]),
            int(p["evidence"]),
        )
        if cls in ("dup_high", "id_translated", "dup_medium") and tier == "likely":
            if rc_id(a_id) != rc_id(b_id) and not (
                ev & BIT_PMID_CONFLICT and ev & BIT_AUTHOR_CONFLICT
            ):
                _add_link(a_id, b_id, "also_listed_as", subtype, tier, ev, directed=False)
        elif cls == "version" and tier in ("likely", "high", "sure"):
            if cid_to_wg.get(a_id, -a_id) != cid_to_wg.get(b_id, -b_id):
                if tier == "sure":
                    p["tier"] = tier = "likely"
                _add_link(a_id, b_id, "possible_version", subtype, tier, ev, directed=False)
        elif cls == "companion" and tier in ("sure", "high", "likely"):
            src = a_id if p["source_is_a"] else b_id
            raw_tgt = b_id if p["source_is_a"] else a_id
            _add_link(src, raw_tgt, "notice", subtype, tier, ev, directed=True)
            if subtype == "retraction" and tier == "sure":
                sure_retracted_targets.add(raw_tgt)

    for dl in detached_links:
        _add_link(
            int(dl["src"]),
            int(dl["tgt"]),
            str(dl["relation"]),
            str(dl["subtype"]),
            str(dl["tier"]),
            int(dl["evidence"]),
            directed=bool(dl["directed"]),
        )

    paper_groups_rows: list[dict[str, Any]] = []
    rc_size_hist: collections.Counter[str] = collections.Counter()
    wg_size_hist: collections.Counter[str] = collections.Counter()
    retracted_wg_count = 0

    def _bucket(n: int) -> str:
        if n <= 3:
            return str(n)
        if n <= 5:
            return "4-5"
        if n <= 10:
            return "6-10"
        return "11-20"

    for wg_id, comp_rcs, comp_edges in wg_records:
        wg_members: list[int] = []
        for r in comp_rcs:
            mems = record_clusters.get(r, [r])
            wg_members.extend(mems)
            if len(mems) >= 2:
                rc_size_hist[_bucket(len(mems))] += 1

        n_versions = len(comp_rcs)
        if n_versions >= 2:
            wg_size_hist[_bucket(n_versions)] += 1

        version_kinds = {r: infer_version_kind(papers[r]) for r in comp_rcs}
        is_edition = bool(comp_edges) and all(e["subtype"] == "edition" for e in comp_edges)
        work_rep = pick_work_rep(comp_rcs, papers, version_kinds, is_edition)

        group_retracted = any(
            papers[m]["oa_is_retracted"] or (m in sure_retracted_targets) for m in wg_members
        )
        if group_retracted:
            retracted_wg_count += 1

        rc_ver_edge: dict[int, dict[str, Any]] = {}
        for e in comp_edges:
            ra, rb = rc_id(int(e["cid_a"])), rc_id(int(e["cid_b"]))
            for r in (ra, rb):
                if r not in rc_ver_edge or _edge_strength(e) > _edge_strength(rc_ver_edge[r]):
                    rc_ver_edge[r] = e

        for r in sorted(comp_rcs):
            mems = sorted(record_clusters.get(r, [r]))
            n_listings = len(mems)
            vk = version_kinds[r]

            for m in mems:
                is_hidden = m != r
                if is_hidden:
                    e = edge_lookup[(m, r)]
                    row_tier = "sure"
                    row_subtype = str(e["subtype"])
                    row_ev = int(e["evidence"])
                elif n_versions >= 2:
                    ve = rc_ver_edge.get(r)
                    row_tier = "sure"
                    row_subtype = str(ve["subtype"]) if ve else "preprint_published"
                    row_ev = int(ve["evidence"]) if ve else 0
                else:
                    best_ce = max((edge_lookup[(c, r)] for c in mems if c != r), key=_edge_strength)
                    row_tier = "sure"
                    row_subtype = str(best_ce["subtype"])
                    row_ev = int(best_ce["evidence"])

                paper_groups_rows.append(
                    {
                        "corpusid": m,
                        "work_group": wg_id,
                        "record_keep": r,
                        "work_rep": work_rep,
                        "is_hidden": is_hidden,
                        "version_kind": infer_version_kind(papers[m]) if is_hidden else vk,
                        "subtype": row_subtype,
                        "tier": row_tier,
                        "evidence": row_ev,
                        "n_listings": n_listings,
                        "n_versions": n_versions,
                        "group_retracted": group_retracted,
                        "rule_version": rule_version,
                        "build_id": build_id,
                    }
                )

    paper_groups_rows.sort(key=lambda r: int(r["corpusid"]))
    paper_links_rows = sorted(
        link_map.values(),
        key=lambda r: (int(r["corpusid"]), str(r["relation"]), int(r["other_corpusid"])),
    )

    closure_stats: dict[str, Any] = {
        "paper_groups_rows": len(paper_groups_rows),
        "hidden_records": sum(1 for r in paper_groups_rows if r["is_hidden"]),
        "record_clusters": len(record_clusters),
        "work_groups": len(wg_records),
        "retracted_work_groups": retracted_wg_count,
        "retracted_papers": sum(1 for r in paper_groups_rows if r["group_retracted"]),
        "record_cluster_size_histogram": dict(sorted(rc_size_hist.items())),
        "work_group_size_histogram": dict(sorted(wg_size_hist.items())),
        "quarantined_record_clusters": quarantined_rc_clusters,
        "quarantined_record_papers": quarantined_rc_papers,
        "quarantined_work_groups": quarantined_wg,
        "review_work_groups_gt10": review_wg,
        "star_detached_members": star_detached_members,
        "doi_split_clusters": doi_split_clusters,
    }

    return paper_groups_rows, paper_links_rows, closure_stats


def _pair_series(
    papers: Mapping[int, dict[str, Any]], scored_pairs: Sequence[Mapping[str, Any]]
) -> Iterable[tuple[int, str, str]]:
    """Emit both members of each series pair under the key of its lower id."""
    for p in scored_pairs:
        if p["cls"] not in ("series", "doi_veto"):
            continue
        a, b = papers[int(p["cid_a"])], papers[int(p["cid_b"])]
        if p["cls"] == "series":
            if p["front_matter"]:
                for rec in (a, b):
                    anchor = str(rec["venue"]).lower() or str(rec["journal_name"]).lower()
                    yield int(rec["corpusid"]), "recurring_item", f"{rec['tn']}|{anchor}"
            elif a["oa_type"] == "dataset" or b["oa_type"] == "dataset":
                anchor = a["fa_sns"][0] if a["fa_sns"] else (str(a["venue"]).lower() or "")
                key = f"{a['part_masked'] or a['tn']}|{anchor}"
                for rec in (a, b):
                    yield int(rec["corpusid"]), "dataset_series", key
            else:
                anchor = (
                    (a["fa_sns"][0] if a["fa_sns"] else "")
                    or str(a["venue"]).lower()
                    or str(a["journal_name"]).lower()
                )
                key = f"{a['part_masked'] or a['tn']}|{anchor}"
                for rec in (a, b):
                    yield int(rec["corpusid"]), "multipart", key
        elif (
            len(a["tn"]) >= 25
            and a["tn"] == b["tn"]
            and a["year"]
            and b["year"]
            and a["year"] != b["year"]
        ):
            for rec in (a, b):
                yield int(rec["corpusid"]), "reference_entry", str(a["tn"])


def _insert_rows(
    con: duckdb.DuckDBPyConnection, table: str, rows: Iterable[tuple[Any, ...]]
) -> None:
    iterator = iter(rows)
    while batch := list(islice(iterator, LOAD_BATCH)):
        _insert_batch(con, table, batch)


def _stage_flags(
    con: duckdb.DuckDBPyConnection,
    papers: Mapping[int, dict[str, Any]],
    scored_pairs: Sequence[Mapping[str, Any]],
    rule_version: str,
    build_id: int,
) -> None:
    """Combine pair-derived series with all recurring items, including unpaired papers."""
    con.execute("""
        CREATE TEMP TABLE pair_series (corpusid BIGINT, series_type VARCHAR, skey VARCHAR)
    """)
    _insert_rows(con, "pair_series", _pair_series(papers, scored_pairs))
    con.execute("CREATE TABLE series_ids (corpusid BIGINT, series_id UBIGINT)")
    con.execute("""
        CREATE TEMP TABLE best_series AS
        WITH memberships AS (
            SELECT corpusid, 'recurring_item' AS series_type, tn || '|' || anchor AS skey
            FROM papers_norm WHERE (is_front AND tn != '') OR tn IN (SELECT tn FROM generic_titles)
            UNION ALL FROM pair_series
        ), unique_members AS (
            SELECT DISTINCT * FROM memberships
        ), sized AS (
            SELECT *, count(*) OVER (PARTITION BY series_type, skey) AS n
            FROM unique_members
        )
        SELECT corpusid, series_type || '|' || skey AS hash_input,
               series_type, n::UINTEGER AS series_size
        FROM sized WHERE n >= 2
        QUALIFY row_number() OVER (PARTITION BY corpusid ORDER BY
            CASE series_type WHEN 'multipart' THEN 4 WHEN 'dataset_series' THEN 3
                 WHEN 'reference_entry' THEN 2 ELSE 1 END DESC,
            n DESC, skey) = 1
    """)
    with con.cursor() as writer:
        cur = con.execute("SELECT corpusid, hash_input FROM best_series")
        while batch := cur.fetchmany(LOAD_BATCH):
            _insert_batch(
                writer, "series_ids", [(int(cid), stable_u64(str(key))) for cid, key in batch]
            )
    con.execute(
        """
        CREATE TEMP TABLE out_paper_flags AS
        SELECT corpusid::UBIGINT AS corpusid, content_kind, series_id, series_type,
               CASE WHEN series_id IS NOT NULL THEN ordinal_value::INTEGER END AS series_ordinal,
               series_size, ?::VARCHAR AS rule_version, ?::UINTEGER AS build_id
        FROM papers_norm
        LEFT JOIN best_series USING (corpusid)
        LEFT JOIN series_ids USING (corpusid)
        WHERE content_kind != 'research' OR series_id IS NOT NULL
        ORDER BY corpusid
        """,
        [rule_version, build_id],
    )


def build_tables(
    papers: Mapping[int, dict[str, Any]],
    scored_pairs: Sequence[dict[str, Any]],
    generic_titles: set[str],
    prev_keeps: set[int],
    rule_version: str,
    build_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Small in-memory fixture API using the same closure and series rules as the engine."""
    groups, links, stats = build_groups_and_links(
        papers, scored_pairs, prev_keeps, rule_version, build_id
    )
    with duckdb.connect() as con:
        _create_norm(con)
        _insert_rows(con, "papers_norm", (_norm_row(r) for r in papers.values()))
        con.execute("CREATE TEMP TABLE generic_titles (tn VARCHAR)")
        _insert_rows(con, "generic_titles", ((t,) for t in generic_titles))
        _stage_flags(con, papers, scored_pairs, rule_version, build_id)
        cur = con.execute("FROM out_paper_flags")
        desc = cur.description or []
        names = [str(col[0]) for col in desc]
        flags = [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
    return groups, links, flags, stats


# ---------------------------------------------------------------------------
# Parquet writers (via DuckDB) + counts.json + judge_sample.jsonl
# ---------------------------------------------------------------------------


def write_parquet_via_duckdb(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    schema_sql: str,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    out_path: pathlib.Path,
) -> None:
    con.execute(f"CREATE OR REPLACE TEMP TABLE {table_name} ({schema_sql})")
    _insert_rows(con, table_name, (tuple(r[c] for c in columns) for r in rows))
    con.execute(
        f"COPY {table_name} TO '{sql_quote_path(out_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def _ws(x: Any) -> Any:  # noqa: ANN401
    return " ".join(x.split()) if isinstance(x, str) else x


def _judge_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Format one paper matching ok-dup-v1 judge fields."""
    authors = [_ws(a) for a in rec["authors"][:8]]
    if len(rec["authors"]) > 8:
        authors.append(f"... ({len(rec['authors'])} authors in total)")
    j_parts = [
        _ws(rec["journal_name"]),
        f"vol. {_ws(rec['journal_volume'])}" if rec["journal_volume"] else "",
        f"pp. {_ws(rec['journal_pages'])}" if rec["journal_pages"] else "",
    ]
    journal_str = ", ".join(x for x in j_parts if x) or None
    return {
        "title": _ws(rec["title"]),
        "authors": authors,
        "year": rec["year"],
        "venue": _ws(rec["venue"]) or None,
        "journal": journal_str,
        "publication_types": rec["pubtypes"] or None,
        "external_id_types": rec["id_types"],
        "doi": rec["doi_raw"] or rec["doi"] or None,
        "arxiv": rec["arxiv"] or None,
        "citation_count": rec["citationcount"],
    }


def write_judge_sample(
    papers: Mapping[int, dict[str, Any]],
    scored_pairs: Sequence[Mapping[str, Any]],
    output_dir: pathlib.Path,
    seed: int,
) -> dict[str, dict[str, int]]:
    """Write seeded stratified blind ``judge_sample.jsonl`` (+ ``judge_sample_key.tsv``)."""
    rng = random.Random(seed)
    strata: dict[tuple[int, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for p in scored_pairs:
        if p["cls"] != "different" and not p["hide_candidate"]:
            strata[(int(p["primary_pass"]), str(p["cls"]))].append(p)

    used_qids: set[str] = set()
    stratum_summary: dict[str, dict[str, int]] = {}
    sample_path = output_dir / "judge_sample.jsonl"
    key_path = output_dir / "judge_sample_key.tsv"

    with sample_path.open("w", encoding="utf-8") as fj, key_path.open("w", encoding="utf-8") as fk:
        fk.write("qid\tpair_id\tpass\tcls\ttier\tsubtype\tswapped\n")
        for (ps, cls), lst in sorted(strata.items()):
            lst.sort(key=lambda r: (int(r["cid_a"]), int(r["cid_b"])))
            n = len(lst)
            target = 50 if n >= 5000 else 25 if n >= 500 else 12
            k = min(n, target)
            picks = rng.sample(lst, k)
            stratum_summary[f"P{ps}:{cls}"] = {"candidates": n, "sampled": k}
            for p in picks:
                while True:
                    qid = f"{rng.getrandbits(24):06x}"
                    if qid not in used_qids:
                        used_qids.add(qid)
                        break
                swapped = rng.random() < 0.5
                rec_a = _judge_record(papers[int(p["cid_a"])])
                rec_b = _judge_record(papers[int(p["cid_b"])])
                ra, rb = (rec_b, rec_a) if swapped else (rec_a, rec_b)
                fj.write(json.dumps({"qid": qid, "a": ra, "b": rb}, ensure_ascii=False) + "\n")
                pid = f"{p['cid_a']}-{p['cid_b']}"
                fk.write(
                    f"{qid}\t{pid}\t{ps}\t{cls}\t{p['tier']}\t{p['subtype']}\t{int(swapped)}\n"
                )

    return stratum_summary


def build_counts(
    build_id: int,
    rule_version: str,
    input_counts: Mapping[str, int],
    pass_stats: Mapping[str, Any],
    p5_lsh_filtered: int,
    scored_pairs: Sequence[Mapping[str, Any]],
    closure_stats: Mapping[str, Any],
    paper_links_rows: Sequence[Mapping[str, Any]],
    flag_counts: Mapping[str, Any],
    judge_summary: Mapping[str, dict[str, int]],
) -> dict[str, Any]:
    by_pass_cls: collections.Counter[str] = collections.Counter()
    by_tier_pairs: collections.Counter[str] = collections.Counter()
    papers_by_pass: dict[str, set[int]] = collections.defaultdict(set)
    papers_by_tier: dict[str, set[int]] = collections.defaultdict(set)

    oa_only_pairs = 0
    oa_only_papers: set[int] = set()
    oa_only_by_cls: collections.Counter[str] = collections.Counter()
    oa_only_by_mk_pair: collections.Counter[str] = collections.Counter()
    oa_only_by_mk_paper: dict[str, set[int]] = collections.defaultdict(set)

    for p in scored_pairs:
        a, b = int(p["cid_a"]), int(p["cid_b"])
        pk = f"P{p['primary_pass']}"
        by_pass_cls[f"{pk}:{p['cls']}"] += 1
        by_tier_pairs[str(p["tier"])] += 1
        papers_by_pass[pk].update((a, b))
        papers_by_tier[str(p["tier"])].update((a, b))

        if p["only_via_openalex"]:
            oa_only_pairs += 1
            oa_only_papers.update((a, b))
            oa_only_by_cls[str(p["cls"])] += 1
            mka = str(p["mk_a"] or "unknown")
            mkb = str(p["mk_b"] or "unknown")
            mk_pair = "+".join(sorted((mka, mkb)))
            oa_only_by_mk_pair[mk_pair] += 1
            oa_only_by_mk_paper[mka].add(a)
            oa_only_by_mk_paper[mkb].add(b)

    pass_stats_out = dict(pass_stats)
    pass_stats_out["P5"] = {**pass_stats_out["P5"], "filtered_lsh_non_matches": p5_lsh_filtered}

    link_by_rel: collections.Counter[str] = collections.Counter()
    link_by_sub: collections.Counter[str] = collections.Counter()
    link_by_tier: collections.Counter[str] = collections.Counter()
    for lr in paper_links_rows:
        link_by_rel[str(lr["relation"])] += 1
        link_by_sub[f"{lr['relation']}:{lr['subtype']}"] += 1
        link_by_tier[str(lr["tier"])] += 1

    return {
        "build_id": build_id,
        "rule_version": rule_version,
        "input_counts": dict(input_counts),
        "pass_stats": pass_stats_out,
        "dedup_pairs": {
            "total": len(scored_pairs),
            "by_pass_cls": dict(sorted(by_pass_cls.items())),
            "by_tier_pairs": dict(sorted(by_tier_pairs.items())),
            "papers_by_pass": {k: len(v) for k, v in sorted(papers_by_pass.items())},
            "papers_by_tier": {k: len(v) for k, v in sorted(papers_by_tier.items())},
        },
        "only_via_openalex": {
            "total_pairs": oa_only_pairs,
            "total_papers": len(oa_only_papers),
            "by_cls": dict(sorted(oa_only_by_cls.items())),
            "by_match_key_pair": dict(sorted(oa_only_by_mk_pair.items())),
            "by_match_key_papers": {k: len(v) for k, v in sorted(oa_only_by_mk_paper.items())},
        },
        "groups": dict(closure_stats),
        "links": {
            "bidirectional_rows": len(paper_links_rows),
            "unique_pairs": len(paper_links_rows) // 2,
            "by_relation_rows": dict(sorted(link_by_rel.items())),
            "by_subtype_rows": dict(sorted(link_by_sub.items())),
            "by_tier_rows": dict(sorted(link_by_tier.items())),
        },
        "flags": dict(flag_counts),
        "judge_sample": dict(judge_summary),
    }


# ---------------------------------------------------------------------------
# Release staging helpers & engine runner
# ---------------------------------------------------------------------------


def _stage_release_output(final: pathlib.Path) -> pathlib.Path:
    """Write a release run to a private sibling, so a failed run exposes no drawn samples."""
    if (
        not final.name
        or final.is_symlink()
        or (
            final.exists()
            and (not final.is_dir() or any(final.iterdir()) or final.samefile(os.getcwd()))
        )
    ):
        raise DetectionRefused(
            f"Release runs need a new or empty --output-dir other than the current one: {final}"
        )
    final.parent.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(tempfile.mkdtemp(prefix=f".{final.name}.", dir=final.parent))


def _publish_release_output(staged: pathlib.Path, final: pathlib.Path) -> None:
    """Expose every file at once and only ever replace an empty directory."""
    if final.is_symlink() or (final.exists() and (not final.is_dir() or any(final.iterdir()))):
        raise DetectionRefused(f"Release output changed during the run, nothing published: {final}")
    if final.exists():
        mode = final.stat().st_mode & 0o7777
    else:
        mask = os.umask(0)
        os.umask(mask)
        mode = 0o777 & ~mask
    staged.chmod(mode)
    try:
        os.rename(staged, final)
    except OSError as exc:
        staged.chmod(0o700)
        raise DetectionRefused(
            f"Release output changed during the run, nothing published: {exc}"
        ) from exc


def _remove_staged(staged: pathlib.Path, identity: tuple[int, int]) -> None:
    """Remove the private staging directory, never another one created under its name."""
    try:
        st = staged.lstat()
    except FileNotFoundError:
        return
    if (st.st_dev, st.st_ino) == identity:
        shutil.rmtree(staged)


def run_detection(options: DetectOptions) -> DetectResult:
    """Run full, subset, or check-sample duplicate detection and return structured telemetry."""
    if (options.output_dir is None) == (not options.check_sample):
        raise DetectionRefused("Give exactly one of output_dir or check_sample")
    if (options.judgments or options.human_answers) and not options.manifest_sha256:
        raise DetectionRefused(
            "Reviews require --manifest-sha256 so staged parts are verified before hiding"
        )
    if options.check_sample and (
        options.judgments
        or options.human_answers
        or options.prior_items
        or options.release_exclusions
        or options.prev_groups
    ):
        raise DetectionRefused("--check-sample cannot use reviews, exclusions or previous groups")
    if options.max_papers_parts is not None and (
        options.judgments or options.human_answers or options.release_exclusions
    ):
        raise DetectionRefused("--max-papers-parts cannot use reviews or release exclusions")

    threads = 2 if (options.check_sample and options.threads is None) else options.threads
    memory_limit = options.memory_limit or "512MB" if options.check_sample else options.memory_limit
    python_budget = (
        options.python_memory_budget or "128MB"
        if options.check_sample
        else options.python_memory_budget
    )

    started = time.perf_counter()
    phases: dict[str, float] = {}
    spill_peak = 0
    managed_temp: tempfile.TemporaryDirectory[str] | None = None
    duck_temp_path: pathlib.Path | None = None

    if not options.check_sample:
        if options.temp_dir is not None:
            options.temp_dir.mkdir(parents=True, exist_ok=True)
        managed_temp = tempfile.TemporaryDirectory(
            prefix="ok-dup-duckdb-",
            dir=str(options.temp_dir) if options.temp_dir is not None else None,
        )
        duck_temp_path = pathlib.Path(managed_temp.name)

    def _sample_spill() -> None:
        nonlocal spill_peak
        if duck_temp_path is not None:
            spill_peak = max(spill_peak, _dir_bytes(duck_temp_path))

    final: pathlib.Path | None = None
    staged: pathlib.Path | None = None
    identity: tuple[int, int] | None = None
    work_output_dir = options.output_dir

    if work_output_dir is not None and options.release_exclusions is None:
        work_output_dir.mkdir(parents=True, exist_ok=True)

    duck_config: dict[str, str | bool | int | float | list[str]] = {
        "temp_directory": "" if options.check_sample else str(duck_temp_path)
    }
    con = duckdb.connect(config=duck_config)
    try:
        if work_output_dir is not None and options.release_exclusions is not None:
            final = pathlib.Path(os.path.abspath(work_output_dir))
            staged = work_output_dir = _stage_release_output(final)
            st = staged.stat()
            identity = (st.st_dev, st.st_ino)
        if memory_limit:
            con.execute("SET memory_limit = ?", [memory_limit])
        if threads is not None:
            con.execute(f"SET threads = {int(threads)}")

        t0 = time.perf_counter()
        try:
            export = verify_export(
                con,
                options.input_dir,
                options.build_id,
                pinned_sha256=options.manifest_sha256,
                max_papers_parts=options.max_papers_parts,
            )
        except ValueError as exc:
            raise DetectionRefused(f"Invalid duplicate export: {exc}") from exc
        phases["verify_export"] = round(time.perf_counter() - t0, 3)

        build_id = int(export["export_id"])
        manifest_sha256 = str(export["manifest_sha256"])
        selected_files: dict[str, list[str]] = export["selected_files"]
        subset_mode = bool(export["subset_mode"])
        papers_parts_used = int(export["papers_parts_used"])
        papers_parts_total = int(export["papers_parts_total"])
        manifest_papers_total = int(export["rows"]["papers"])

        row_check_source = export["selected_rows"] if subset_mode else export["rows"]
        if options.check_sample and max(row_check_source.values()) > CHECK_MAX_ROWS:
            raise DetectionRefused(
                f"--check-sample requires at most {CHECK_MAX_ROWS:,} rows per dataset"
            )

        try:
            guard = MemoryGuard.beside_duckdb(con, python_budget)
        except ValueError as exc:
            raise DetectionRefused(f"Invalid --python-memory-budget: {exc}") from exc

        t0 = time.perf_counter()
        try:
            input_counts = stage_papers(
                con,
                options.input_dir,
                guard,
                selected_files=selected_files,
                subset_mode=subset_mode,
            )
        except ValueError as exc:
            raise DetectionRefused(f"Invalid duplicate export: {exc}") from exc
        phases["stage_papers"] = round(time.perf_counter() - t0, 3)
        _sample_spill()

        t0 = time.perf_counter()
        pass_stats = _stage_passes(con, guard, title_gate=True)
        con.execute("DROP TABLE p5_keys")
        phases["blocking_passes"] = round(time.perf_counter() - t0, 3)
        _sample_spill()

        t0 = time.perf_counter()
        papers = _candidate_records(con, guard)
        phases["candidate_records"] = round(time.perf_counter() - t0, 3)
        _sample_spill()

        t0 = time.perf_counter()
        scored_pairs, p5_lsh_filtered = _score_candidates(con, papers)
        p5_lsh_filtered += int(guard.report.get("p5_title_misses", 0))
        phases["score_candidates"] = round(time.perf_counter() - t0, 3)
        _sample_spill()

        subset_papers = int(input_counts["papers"])
        scale_factor = (
            round(manifest_papers_total / subset_papers, 4)
            if subset_mode and subset_papers > 0
            else None
        )
        subset_info = DetectSubsetInfo(
            enabled=subset_mode,
            max_papers_parts=options.max_papers_parts,
            papers_parts_used=papers_parts_used,
            papers_parts_total=papers_parts_total,
            manifest_papers_total=manifest_papers_total,
            subset_papers=subset_papers,
            corpus_scale_factor=scale_factor,
        )

        if options.check_sample:
            spill_end = _dir_bytes(duck_temp_path)
            spill_peak = max(spill_peak, spill_end)
            total_wall = round(time.perf_counter() - started, 3)
            phases["total"] = total_wall
            rss = _peak_rss_bytes()
            telemetry = DetectTelemetry(
                phases_seconds=phases,
                peak_rss_bytes=rss,
                duckdb_spill_peak_bytes=spill_peak,
                duckdb_spill_end_bytes=spill_end,
                candidate_counts=DetectCandidateCounts(
                    papers_loaded=subset_papers,
                    candidate_papers=int(guard.report.get("candidate_papers", 0)),
                    candidate_pairs_bound=int(guard.report.get("candidate_pair_bound", 0)),
                    candidate_pairs=int(guard.report.get("candidate_pairs", 0)),
                    scored_pairs=len(scored_pairs),
                    p5_lsh_filtered=p5_lsh_filtered,
                ),
                subset=subset_info,
            )
            return DetectResult(
                export_id=str(export["export_id"]),
                rule_version=options.rule_version,
                check_sample=True,
                subset_mode=subset_mode,
                papers_parts_used=papers_parts_used,
                papers_parts_total=papers_parts_total,
                papers=subset_papers,
                scored_pairs=len(scored_pairs),
                filtered_lsh_non_matches=p5_lsh_filtered,
                wall_seconds=total_wall,
                peak_rss_bytes=rss,
                duckdb_spill_peak_bytes=spill_peak,
                output_dir=None,
                telemetry=telemetry,
            )

        assert work_output_dir is not None
        prev_keeps = load_prev_keeps(con, options.prev_groups)
        room = max(guard.budget - int(guard.report.get("total_bytes_projected", 0)), 0)

        def lookup(ids: list[int], keys: dict[str, set[str]]) -> dict[int, dict[str, Any]]:
            used = int(guard.report.setdefault("release_lookup_bytes", 0))
            found, need = _staged_keys(con, ids, keys, room - used)
            guard.report["release_lookup_bytes"] = used + need
            return found

        t0 = time.perf_counter()
        gate_config = GateConfig(
            output_dir=work_output_dir,
            build_id=build_id,
            rule_version=options.rule_version,
            sample_seed=options.sample_seed,
            manifest_sha256=manifest_sha256,
            prior_items=options.prior_items,
            release_exclusions=options.release_exclusions,
            judgments=options.judgments,
            human_answers=options.human_answers,
        )
        try:
            if options.release_exclusions is not None:
                charge = options.release_exclusions.stat().st_size * EXCLUSION_FILE_BYTES
                guard.report.update(release_lookup_byte_limit=room, release_lookup_bytes=charge)
                if charge > room:
                    raise ValueError(
                        f"Release exclusions need about {charge:,} bytes to parse, more than the "
                        f"{room:,} bytes left in the Python budget"
                    )
            gate = apply_gate(papers, scored_pairs, gate_config, _judge_record, lookup)
        except (ValueError, OSError) as exc:
            raise DetectionRefused(f"Quality gate failed: {exc}") from exc
        phases["quality_gate"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        paper_groups_rows, paper_links_rows, closure_stats = build_groups_and_links(
            papers=papers,
            scored_pairs=scored_pairs,
            prev_keeps=prev_keeps,
            rule_version=options.rule_version,
            build_id=build_id,
        )
        if options.release_exclusions is not None and options.judgments and options.human_answers:
            gate["final_audit"] = final_audit(papers, paper_groups_rows, gate_config)
        phases["closure"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        pairs_out_rows = (
            dict(p, rule_version=options.rule_version, build_id=build_id) for p in scored_pairs
        )
        write_parquet_via_duckdb(
            con,
            "out_pairs_all",
            """
            cid_a BIGINT, cid_b BIGINT, primary_pass UTINYINT, passes_mask UTINYINT,
            found_p1 BOOLEAN, found_p2 BOOLEAN, found_p3 BOOLEAN, found_p4 BOOLEAN,
            found_p5 BOOLEAN, only_via_openalex BOOLEAN, mk_a VARCHAR, mk_b VARCHAR,
            cls VARCHAR, tier VARCHAR, subtype VARCHAR, evidence UINTEGER, hide_candidate BOOLEAN,
            tdist DOUBLE, jacc DOUBLE, ygap INTEGER,
            doi_same BOOLEAN, doi_conflict BOOLEAN, pub_doi_conflict BOOLEAN,
            series_conflict BOOLEAN, front_matter BOOLEAN,
            rule_version VARCHAR, build_id UINTEGER
            """,
            [
                "cid_a",
                "cid_b",
                "primary_pass",
                "passes_mask",
                "found_p1",
                "found_p2",
                "found_p3",
                "found_p4",
                "found_p5",
                "only_via_openalex",
                "mk_a",
                "mk_b",
                "cls",
                "tier",
                "subtype",
                "evidence",
                "hide_candidate",
                "tdist",
                "jacc",
                "ygap",
                "doi_same",
                "doi_conflict",
                "pub_doi_conflict",
                "series_conflict",
                "front_matter",
                "rule_version",
                "build_id",
            ],
            pairs_out_rows,
            work_output_dir / "pairs_all.parquet",
        )

        write_parquet_via_duckdb(
            con,
            "out_paper_groups",
            """
            corpusid UBIGINT, work_group UBIGINT, record_keep UBIGINT, work_rep UBIGINT,
            is_hidden BOOLEAN, version_kind VARCHAR, subtype VARCHAR, tier VARCHAR,
            evidence UINTEGER, n_listings USMALLINT, n_versions USMALLINT,
            group_retracted BOOLEAN, rule_version VARCHAR, build_id UINTEGER
            """,
            [
                "corpusid",
                "work_group",
                "record_keep",
                "work_rep",
                "is_hidden",
                "version_kind",
                "subtype",
                "tier",
                "evidence",
                "n_listings",
                "n_versions",
                "group_retracted",
                "rule_version",
                "build_id",
            ],
            paper_groups_rows,
            work_output_dir / "paper_groups.parquet",
        )

        write_parquet_via_duckdb(
            con,
            "out_paper_links",
            """
            corpusid UBIGINT, other_corpusid UBIGINT, relation VARCHAR, subtype VARCHAR,
            is_source BOOLEAN, tier VARCHAR, evidence UINTEGER,
            rule_version VARCHAR, build_id UINTEGER
            """,
            [
                "corpusid",
                "other_corpusid",
                "relation",
                "subtype",
                "is_source",
                "tier",
                "evidence",
                "rule_version",
                "build_id",
            ],
            paper_links_rows,
            work_output_dir / "paper_links.parquet",
        )

        _stage_flags(con, papers, scored_pairs, options.rule_version, build_id)
        con.execute(
            "COPY out_paper_flags TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
            [str(work_output_dir / "paper_flags.parquet")],
        )
        flag_totals = _fetch_one(
            con, "SELECT count(*), count(DISTINCT series_id) FROM out_paper_flags"
        )
        total_flags, unique_series = int(flag_totals[0]), int(flag_totals[1])
        flag_counts = {
            "total_rows": total_flags,
            "by_content_kind": {
                str(k): int(v)
                for k, v in con.execute(
                    "SELECT content_kind, count(*) FROM out_paper_flags GROUP BY 1 ORDER BY 1"
                ).fetchall()
            },
            "by_series_type_rows": {
                str(k): int(v)
                for k, v in con.execute(
                    "SELECT series_type, count(*) FROM out_paper_flags "
                    "WHERE series_type IS NOT NULL GROUP BY 1 ORDER BY 1"
                ).fetchall()
            },
            "unique_series": unique_series,
        }

        judge_summary = write_judge_sample(
            papers, scored_pairs, work_output_dir, options.sample_seed
        )
        phases["write_outputs"] = round(time.perf_counter() - t0, 3)
        _sample_spill()
        spill_end = _dir_bytes(duck_temp_path)
        spill_peak = max(spill_peak, spill_end)
        total_wall = round(time.perf_counter() - started, 3)
        phases["total"] = total_wall
        rss = _peak_rss_bytes()

        telemetry = DetectTelemetry(
            phases_seconds=phases,
            peak_rss_bytes=rss,
            duckdb_spill_peak_bytes=spill_peak,
            duckdb_spill_end_bytes=spill_end,
            candidate_counts=DetectCandidateCounts(
                papers_loaded=subset_papers,
                candidate_papers=int(guard.report.get("candidate_papers", 0)),
                candidate_pairs_bound=int(guard.report.get("candidate_pair_bound", 0)),
                candidate_pairs=int(guard.report.get("candidate_pairs", 0)),
                scored_pairs=len(scored_pairs),
                p5_lsh_filtered=p5_lsh_filtered,
                hidden_records=int(closure_stats["hidden_records"]),
                work_groups=int(closure_stats["work_groups"]),
                links_rows=len(paper_links_rows),
                flags_rows=total_flags,
            ),
            subset=subset_info,
        )

        counts = build_counts(
            build_id=build_id,
            rule_version=options.rule_version,
            input_counts=input_counts,
            pass_stats=pass_stats,
            p5_lsh_filtered=p5_lsh_filtered,
            scored_pairs=scored_pairs,
            closure_stats=closure_stats,
            paper_links_rows=paper_links_rows,
            flag_counts=flag_counts,
            judge_summary=judge_summary,
        )
        export_summary = {k: v for k, v in export.items() if k != "selected_files"}
        counts["export"] = export_summary
        counts["memory_preflight"] = guard.report
        counts["quality_gate"] = gate
        counts["telemetry"] = telemetry.model_dump(mode="json")
        (work_output_dir / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

        log.info(
            "[ok-dup-v2] build_id=%s rule_version=%s subset=%s papers=%s pairs=%s "
            "groups_rows=%s links_rows=%s flags_rows=%s wall_s=%.2f rss_mib=%.1f spill_mib=%.1f",
            build_id,
            options.rule_version,
            subset_mode,
            subset_papers,
            len(scored_pairs),
            len(paper_groups_rows),
            len(paper_links_rows),
            total_flags,
            total_wall,
            rss / 2**20,
            spill_peak / 2**20,
        )

        if staged is not None and final is not None:
            _publish_release_output(staged, final)
            staged = None

        published_dir = final if final is not None else work_output_dir
        return DetectResult(
            export_id=str(export["export_id"]),
            rule_version=options.rule_version,
            check_sample=False,
            subset_mode=subset_mode,
            papers_parts_used=papers_parts_used,
            papers_parts_total=papers_parts_total,
            papers=subset_papers,
            scored_pairs=len(scored_pairs),
            filtered_lsh_non_matches=p5_lsh_filtered,
            paper_groups_rows=len(paper_groups_rows),
            paper_links_rows=len(paper_links_rows),
            paper_flags_rows=total_flags,
            hidden_records=int(closure_stats["hidden_records"]),
            wall_seconds=total_wall,
            peak_rss_bytes=rss,
            duckdb_spill_peak_bytes=spill_peak,
            output_dir=str(published_dir),
            telemetry=telemetry,
        )
    except MemoryBudgetError:
        raise
    except duckdb.OutOfMemoryException as exc:
        if not options.check_sample:
            raise
        raise DetectionMemoryError(
            f"Sample exceeded DuckDB's {memory_limit} limit with disk spill disabled. "
            "Use a smaller staged export or adjust --memory-limit."
        ) from exc
    finally:
        con.close()
        if staged is not None and identity is not None:
            _remove_staged(staged, identity)
        if managed_temp is not None:
            managed_temp.cleanup()


class DuckDbDuplicateDetector:
    """Adapter implementing ``openknowledge_core.duplicates.ports.DuplicateDetector``."""

    async def detect(self, options: DetectOptions) -> DetectResult:
        return await asyncio.to_thread(run_detection, options)
