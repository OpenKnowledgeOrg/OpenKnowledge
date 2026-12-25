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
import gc
import hashlib
import json
import logging
import multiprocessing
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import islice
from typing import Any, cast

import duckdb
import pyarrow as pa
from duckdb.func import ARROW

from openknowledge_adapters.duckdb.export_guard import verify_export
from openknowledge_core.duplicates import rules
from openknowledge_core.duplicates.commands import DetectResult
from openknowledge_core.duplicates.errors import DetectionMemoryError, DetectionRefused
from openknowledge_core.duplicates.models import (
    DetectCandidateCounts,
    DetectionProgress,
    DetectOptions,
    DetectSubsetInfo,
    DetectTelemetry,
)
from openknowledge_core.duplicates.quality_gate import (
    EXCLUSION_COLUMNS,
    GateConfig,
    apply_gate_streaming,
    final_audit_streaming,
    oversized_cluster,
    parse_exclusion_seeds,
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
    # fetchone() would leave the result open, and DuckDB 2 then refuses create_function().
    rows = (con.execute(sql, list(params)) if params is not None else con.execute(sql)).fetchall()
    if len(rows) != 1:
        raise RuntimeError(f"Expected a single row from DuckDB query: {sql[:120]}")
    return rows[0]


def _fetch_int(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Sequence[Any] | None = None,
) -> int:
    return int(_fetch_one(con, sql, params)[0])


def _rusage_maxrss_bytes(who: int) -> int:
    rss = resource.getrusage(who).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _worker_peak_rss_bytes() -> int:
    """Max single-child peak RSS reported by POSIX ``RUSAGE_CHILDREN``."""
    return _rusage_maxrss_bytes(resource.RUSAGE_CHILDREN)


def _peak_rss_bytes() -> int:
    """Parent peak RSS (``RUSAGE_SELF``) plus max single-child peak RSS (``RUSAGE_CHILDREN``).

    Note: POSIX ``RUSAGE_CHILDREN`` reports the maximum ``ru_maxrss`` across all reaped child
    processes rather than the sum of concurrently running workers.
    """
    return _rusage_maxrss_bytes(resource.RUSAGE_SELF) + _worker_peak_rss_bytes()


def _file_sha256(path: pathlib.Path) -> str:
    """Compute lowercase hex SHA-256 of a file using bounded 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
PROGRESS_PAIRS = 250_000
SAMPLE_ROWS = 512
CHECK_MAX_ROWS = 100_000  # per dataset, checked on verified Parquet footers
PARALLEL_STAGE_MIN_ROWS = 4_096
MAX_AUTO_STAGE_WORKERS = 16
WORKER_MIN_MEMORY_BYTES = 256 * 2**20
WORKER_FLOOR_MEMORY_BYTES = 64 * 2**20
REC_CACHE_MAX = 16_384
CLOSURE_BATCH_PAPERS = 20_000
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

    def check_streaming_batch(
        self,
        sampled: int,
        sample_bytes: int,
        rows: int,
        *,
        extra_bytes: int = 0,
        key: str = "scoring_batch_bytes",
    ) -> None:
        need = sample_bytes * rows // max(sampled, 1) + extra_bytes
        prev = int(self.report.get("total_bytes_projected", 0))
        norm = int(self.report.get("normalization_batch_bytes", 0))
        projected = max(prev, norm, need)
        self.report.update({key: need, "total_bytes_projected": projected, "streaming_mode": True})
        if projected > self.budget:
            raise MemoryBudgetError(
                f"Streaming batch of {rows} rows needs about {_size(projected)} in Python. "
                f"Budget {_size(self.budget)}. Reduce the sample or adjust --python-memory-budget."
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
            SEMI JOIN raw_xwalk USING (work_id)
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
    # Keep shared_work inside the join key in all three lookups. A separate AND
    # predicate produces a quadratic BLOCKWISE_NL_JOIN in DuckDB 1.5.6.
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
        LEFT JOIN oa_owner owner ON (CASE WHEN x.shared_work THEN x.work_id END) = owner.work_id
        LEFT JOIN raw_oa o ON (
            CASE WHEN NOT x.shared_work OR owner.doi_owner = x.corpusid THEN x.work_id END
        ) = o.work_id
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


_CSV_NULL_SENTINEL = "__OK_NULL__"


def _csv_encode_rows(rows: list[tuple[Any, ...]]) -> bytes | None:
    """Encode scalar tuples into strict CSV bytes, returning ``None`` if a NUL byte is present."""
    lines: list[str] = []
    for row in rows:
        parts: list[str] = []
        for v in row:
            if v is None:
                parts.append(_CSV_NULL_SENTINEL)
            elif isinstance(v, bool):
                parts.append("true" if v else "false")
            elif isinstance(v, (int, float)):
                parts.append(str(v))
            else:
                s = str(v)
                if "\x00" in s:
                    return None
                parts.append('"' + s.replace('"', '""') + '"')
        lines.append(",".join(parts))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _insert_batch(
    con: duckdb.DuckDBPyConnection,
    table: str,
    rows: list[tuple[Any, ...]],
    *,
    temp_dir: pathlib.Path | str | None = None,
) -> None:
    """Bulk-insert scalar rows via DuckDB's C++ CSV COPY reader (avoids slow Python list bind)."""
    if not rows:
        return
    payload = _csv_encode_rows(rows)
    if payload is None:
        cols = list(zip(*rows, strict=True))
        select = ", ".join("unnest(?)" for _ in cols)
        con.execute(f"INSERT INTO {table} SELECT {select}", cols)
        return
    with tempfile.NamedTemporaryFile(
        "wb",
        suffix=".csv",
        prefix="ok-dup-ins-",
        dir=str(temp_dir) if temp_dir is not None else None,
    ) as fh:
        fh.write(payload)
        fh.flush()
        con.execute(
            f"COPY {table} FROM '{sql_quote_path(fh.name)}' "
            "(FORMAT CSV, HEADER FALSE, DELIMITER ',', QUOTE '\"', ESCAPE '\"', "
            f"NEW_LINE '\\n', NULL '{_CSV_NULL_SENTINEL}', ALLOW_QUOTED_NULLS FALSE, "
            "STRICT_MODE TRUE, PARALLEL FALSE)"
        )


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


def _resolve_stage_workers(
    requested: int | None,
    *,
    total_papers: int,
    threads: int | None,
    check_sample: bool,
    collect_enabled: bool,
) -> int:
    if collect_enabled or check_sample or total_papers <= 1:
        return 1
    if requested is not None:
        if requested < 1:
            raise ValueError("stage_workers must be >= 1")
        return min(requested, total_papers)
    if total_papers < PARALLEL_STAGE_MIN_ROWS:
        return 1
    if threads is not None and threads <= 1:
        return 1
    cap = threads if threads is not None else (os.cpu_count() or 1)
    return max(1, min(cap, MAX_AUTO_STAGE_WORKERS, total_papers))


def _build_stage_tasks(
    con: duckdb.DuckDBPyConnection,
    papers_files: Sequence[str],
    workers: int,
) -> list[tuple[int, str, int | None, int | None]]:
    """Partition input paper Parquet files into deterministic ordered worker tasks."""
    if len(papers_files) >= workers:
        return [(idx, path, None, None) for idx, path in enumerate(papers_files)]

    file_rows: list[tuple[str, int]] = []
    for path in papers_files:
        n = _fetch_int(
            con,
            "SELECT COALESCE(SUM(num_rows), 0) "
            f"FROM parquet_file_metadata('{sql_quote_path(path)}')",
        )
        file_rows.append((path, n))

    total = sum(n for _, n in file_rows)
    if total <= 1:
        return [(idx, path, None, None) for idx, path in enumerate(papers_files)]

    # Split files proportionally so we get ~workers contiguous tasks in exact input order.
    tasks: list[tuple[int, str, int | None, int | None]] = []
    task_idx = 0
    for path, n in file_rows:
        if n <= 0:
            continue
        k = max(1, round(workers * n / total))
        k = min(k, n)
        if k == 1:
            tasks.append((task_idx, path, None, None))
            task_idx += 1
        else:
            step = (n + k - 1) // k
            for start in range(0, n, step):
                stop = min(n, start + step)
                tasks.append((task_idx, path, start, stop))
                task_idx += 1
    return tasks


def _plan_parallel_worker_memory(
    duckdb_limit_bytes: int, requested_workers: int
) -> tuple[int, int, int]:
    """Partition ``duckdb_limit_bytes`` between the parent and staging workers without overcommit.

    Returns ``(effective_workers, worker_mem_bytes, parent_mem_bytes)`` such that
    ``parent_mem_bytes + effective_workers * worker_mem_bytes <= duckdb_limit_bytes``.
    Workers receive at most half of ``duckdb_limit_bytes``; concurrency is clamped down when
    the total budget cannot accommodate ``WORKER_FLOOR_MEMORY_BYTES`` per worker.
    """
    n_req = max(requested_workers, 1)
    worker_pool_budget = max(2**20, duckdb_limit_bytes // 2)
    max_fit = max(1, worker_pool_budget // WORKER_FLOOR_MEMORY_BYTES)
    effective_workers = min(n_req, max_fit)
    raw_per_worker = worker_pool_budget // effective_workers
    worker_mib = max(1, raw_per_worker // 2**20)
    worker_mem_bytes = worker_mib * 2**20
    # Never let rounding push parent + workers above duckdb_limit_bytes.
    if effective_workers * worker_mem_bytes >= duckdb_limit_bytes:
        effective_workers = 1
        worker_mem_bytes = max(2**20, (duckdb_limit_bytes // 2 // 2**20) * 2**20)
    parent_mib = max(1, (duckdb_limit_bytes - effective_workers * worker_mem_bytes) // 2**20)
    parent_mem_bytes = parent_mib * 2**20
    return effective_workers, worker_mem_bytes, parent_mem_bytes


def _open_worker_connection(
    memory_limit: str,
    temp_dir: pathlib.Path,
) -> duckdb.DuckDBPyConnection:
    """Open a single-threaded worker DuckDB connection capped in RAM and spilling to scratch."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(
        config={
            "threads": 1,
            "memory_limit": memory_limit,
            "temp_directory": str(temp_dir),
        }
    )
    con.execute("SET memory_limit = ?", [memory_limit])
    con.execute("SET temp_directory = ?", [str(temp_dir)])
    return con


def _stage_papers_chunk_worker(
    task: tuple[int, str, int | None, int | None, str, str, int, str, str],
) -> tuple[int, int, int, int]:
    """Process one Parquet file (or contiguous row slice) into staged norm + P5 key Parquet."""
    (
        task_idx,
        parquet_path,
        row_start,
        row_stop,
        out_norm_path,
        out_p5_path,
        load_batch,
        worker_memory_limit,
        worker_temp_dir,
    ) = task
    worker_tmp = pathlib.Path(worker_temp_dir)
    con = _open_worker_connection(worker_memory_limit, worker_tmp)
    try:
        quoted = sql_quote_path(parquet_path)
        pcols = _describe_columns(con, f"read_parquet('{quoted}')")

        def opt_col(name: str, default_sql: str = "NULL") -> str:
            return name if name in pcols else f"{default_sql} AS {name}"

        if row_start is not None and row_stop is not None:
            scan_sql = f"read_parquet('{quoted}', file_row_number=true)"
            where_sql = (
                f"WHERE file_row_number >= {int(row_start)} AND file_row_number < {int(row_stop)}"
            )
        else:
            scan_sql = f"read_parquet('{quoted}')"
            where_sql = ""

        con.execute("""
            CREATE TABLE chunk_norm (
                corpusid BIGINT, doi VARCHAR, arxiv VARCHAR, pmid VARCHAR, mag VARCHAR,
                tn VARCHAR, tn_base VARCHAR, is_notice BOOLEAN, is_front BOOLEAN,
                is_choice BOOLEAN, has_patent_pt BOOLEAN, is_abstract_only_pt BOOLEAN,
                ordinal_value VARCHAR, anchor VARCHAR, metadata_bytes BIGINT
            )
        """)
        con.execute("CREATE TABLE chunk_p5 (corpusid BIGINT, block_key VARCHAR)")

        reader = con.execute(
            f"""
            SELECT
                CAST(corpusid AS BIGINT) AS corpusid,
                {opt_col("title")},
                {opt_col("authors")},
                {opt_col("authors_is_null", "FALSE")},
                {opt_col("venue")},
                {opt_col("journal")},
                {opt_col("journal_is_null", "FALSE")},
                {opt_col("externalids")},
                {opt_col("publicationtypes")},
                {opt_col("publicationtypes_is_null", "FALSE")}
            FROM {scan_sql}
            {where_sql}
            """
        )

        total_rows = 0
        max_batch_width = 0
        with con.cursor() as writer:
            while batch := reader.fetchmany(load_batch):
                norm_rows: list[tuple[Any, ...]] = []
                p5_rows: list[tuple[int, str]] = []
                batch_width = 0
                for (
                    cid,
                    title,
                    authors_raw,
                    authors_is_null,
                    venue_raw,
                    journal_raw,
                    journal_is_null,
                    ext_raw,
                    pubtypes_raw,
                    pubtypes_is_null,
                ) in batch:
                    cid_i = int(cid)
                    title_s = "" if title is None else str(title)
                    authors = parse_authors(authors_raw, bool(authors_is_null))
                    j_name, _, _ = parse_journal(journal_raw, bool(journal_is_null))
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
                    _, part_nums = rules.extract_part_signature(title_s)

                    ordinal: str | None = None
                    for tok in part_nums:
                        _, val = str(tok).split(":", 1)
                        if val.isdigit():
                            ordinal = val
                            break

                    pts = set(pubtypes)
                    has_patent_pt = "Patent" in pts
                    is_abstract_only_pt = "Abstract" in pts and "JournalArticle" not in pts
                    anchor = venue_s.lower() or j_name.lower()
                    meta_bytes = sum(
                        map(
                            sys.getsizeof,
                            (
                                title_s,
                                tn,
                                venue_s,
                                j_name,
                                doi,
                                arxiv,
                                authors,
                                *authors,
                                pubtypes,
                                *pubtypes,
                            ),
                        )
                    )
                    batch_width += meta_bytes + sys.getsizeof(anchor)
                    norm_rows.append(
                        (
                            cid_i,
                            doi,
                            arxiv,
                            pmid,
                            mag,
                            tn,
                            tn_base,
                            is_notice,
                            is_front,
                            is_choice,
                            has_patent_pt,
                            is_abstract_only_pt,
                            ordinal,
                            anchor,
                            meta_bytes,
                        )
                    )
                    first = authors[0] if authors else None
                    keys = set(rules.p5_block_keys(first, title_s, min_len=25))
                    if is_notice and len(tn_base) >= 25:
                        keys.update(rules.p5_block_keys(first, tn_base, min_len=25))
                    p5_rows.extend((cid_i, key) for key in keys)

                if batch_width > max_batch_width:
                    max_batch_width = batch_width
                total_rows += len(batch)
                _insert_batch(writer, "chunk_norm", norm_rows, temp_dir=worker_tmp)
                _insert_batch(writer, "chunk_p5", p5_rows, temp_dir=worker_tmp)

        con.execute(
            f"COPY chunk_norm TO '{sql_quote_path(out_norm_path)}' "
            "(FORMAT PARQUET, COMPRESSION SNAPPY)"
        )
        con.execute("DROP TABLE chunk_norm")
        con.execute(
            f"COPY chunk_p5 TO '{sql_quote_path(out_p5_path)}' (FORMAT PARQUET, COMPRESSION SNAPPY)"
        )
        con.execute("DROP TABLE chunk_p5")
        return task_idx, total_rows, max_batch_width, _rusage_maxrss_bytes(resource.RUSAGE_SELF)
    finally:
        con.close()
        shutil.rmtree(worker_tmp, ignore_errors=True)


def _stage_papers_parallel(
    con: duckdb.DuckDBPyConnection,
    papers_files: Sequence[str],
    total_papers: int,
    workers: int,
    guard: MemoryGuard | None,
    temp_dir: pathlib.Path | None,
    progress: DetectionProgress | None,
) -> None:
    """Stage ``papers_norm`` and ``p5_keys`` across a bounded spawn process pool."""
    if guard is not None and total_papers > 0:
        # Measure one sample batch in-process before spawning workers so tiny budgets fail fast.
        reader = con.execute(
            """
            SELECT * REPLACE (NULL AS year, NULL AS publicationdate, NULL AS citationcount,
                              NULL AS match_key, NULL AS has_s2_abstract, NULL AS oa_language,
                              NULL AS oa_is_retracted)
            FROM enriched
            LIMIT ?
            """,
            [min(LOAD_BATCH, SAMPLE_ROWS)],
        )
        with guard.measure() as used:
            batch = reader.fetchall()
            norm_sample: list[tuple[Any, ...]] = []
            p5_sample: list[tuple[int, str]] = []
            for row in batch:
                rec = _paper_record(row, blocking_only=True)
                norm_sample.append(_norm_row(rec))
                first = rec["authors"][0] if rec["authors"] else None
                keys = set(rules.p5_block_keys(first, rec["title"], min_len=25))
                if rec["is_notice"] and len(rec["tn_base"]) >= 25:
                    keys.update(rules.p5_block_keys(first, rec["tn_base"], min_len=25))
                cid_i = int(rec["corpusid"])
                p5_sample.extend((cid_i, key) for key in keys)
            if batch:
                guard.check_batch(
                    len(batch),
                    used(),
                    min(LOAD_BATCH, total_papers) * workers,
                )
            del batch, norm_sample, p5_sample

    tasks_raw = _build_stage_tasks(con, papers_files, workers)
    if not tasks_raw:
        _create_norm(con)
        con.execute("CREATE OR REPLACE TABLE p5_keys (corpusid BIGINT, block_key VARCHAR)")
        return

    requested_pool = min(workers, len(tasks_raw))
    original_parent_limit = str(_fetch_one(con, "SELECT current_setting('memory_limit')")[0])
    duckdb_limit_bytes = (
        int(guard.report["duckdb_limit_bytes"])
        if guard is not None and "duckdb_limit_bytes" in guard.report
        else parse_size(original_parent_limit)
    )
    pool_workers, worker_mem_bytes, parent_mem_bytes = _plan_parallel_worker_memory(
        duckdb_limit_bytes, requested_pool
    )
    worker_memory_limit = f"{max(1, worker_mem_bytes // 2**20)}MiB"
    parent_stage_limit = f"{max(1, parent_mem_bytes // 2**20)}MiB"
    if guard is not None:
        guard.report["worker_pool_size"] = pool_workers
        guard.report["worker_duckdb_memory_limit_bytes"] = worker_mem_bytes
        guard.report["parent_stage_memory_limit_bytes"] = parent_mem_bytes

    with tempfile.TemporaryDirectory(
        prefix="ok-dup-stage-",
        dir=str(temp_dir) if temp_dir is not None else None,
    ) as stage_dir_str:
        stage_dir = pathlib.Path(stage_dir_str)
        worker_args: list[tuple[int, str, int | None, int | None, str, str, int, str, str]] = []
        norm_paths: list[str] = []
        p5_paths: list[str] = []
        for task_idx, path, r_start, r_stop in tasks_raw:
            np_path = str(stage_dir / f"stage_norm_{task_idx:05d}.parquet")
            p5_path = str(stage_dir / f"stage_p5_{task_idx:05d}.parquet")
            worker_tmp = str(stage_dir / f"worker-{task_idx:05d}")
            norm_paths.append(np_path)
            p5_paths.append(p5_path)
            worker_args.append(
                (
                    task_idx,
                    path,
                    r_start,
                    r_stop,
                    np_path,
                    p5_path,
                    LOAD_BATCH,
                    worker_memory_limit,
                    worker_tmp,
                )
            )

        ctx = multiprocessing.get_context("spawn")
        max_worker_width = 0
        max_worker_rss = 0
        con.execute("SET memory_limit = ?", [parent_stage_limit])
        try:
            with ProcessPoolExecutor(max_workers=pool_workers, mp_context=ctx) as pool:
                futures = [pool.submit(_stage_papers_chunk_worker, arg) for arg in worker_args]
                try:
                    for fut in as_completed(futures):
                        idx, rows, batch_width, worker_rss = fut.result()
                        if progress:
                            progress(f"worker_{idx}", rows, None)
                        if batch_width > max_worker_width:
                            max_worker_width = batch_width
                        if worker_rss > max_worker_rss:
                            max_worker_rss = worker_rss
                except BaseException:
                    for fut in futures:
                        fut.cancel()
                    raise
        finally:
            con.execute("SET memory_limit = ?", [original_parent_limit])

        if guard is not None:
            peak_single_worker_rss = max(max_worker_rss, _worker_peak_rss_bytes())
            guard.report["worker_peak_rss_bytes"] = peak_single_worker_rss
            guard.report["estimated_workers_peak_rss_bytes"] = pool_workers * peak_single_worker_rss
        if guard is not None and max_worker_width > 0:
            guard.check_batch(1, max_worker_width, pool_workers)

        if progress:
            progress("join_owners", _fetch_int(con, "SELECT count(*) FROM oa_owner"), None)
        norm_src = _parquet_source_sql(norm_paths)
        p5_src = _parquet_source_sql(p5_paths)
        con.execute(
            f"""
            CREATE OR REPLACE TABLE papers_norm AS
            SELECT
                s.corpusid,
                x.work_id,
                s.doi,
                s.arxiv,
                s.pmid,
                s.mag,
                s.tn,
                s.tn_base,
                s.is_notice,
                CASE
                    WHEN s.is_front
                         OR COALESCE(o.oa_is_paratext, FALSE)
                         OR COALESCE(o.oa_type, '') = 'paratext' THEN 'front_matter'
                    WHEN s.is_notice
                         OR COALESCE(o.oa_type, '') IN ('erratum', 'retraction', 'corrigendum')
                        THEN 'notice'
                    WHEN s.is_choice THEN 'review_of_work'
                    WHEN COALESCE(o.oa_type, '') = 'dataset' THEN 'dataset'
                    WHEN COALESCE(o.oa_type, '') = 'patent' OR s.has_patent_pt THEN 'patent'
                    WHEN s.is_abstract_only_pt THEN 'abstract_only'
                    ELSE 'research'
                END AS content_kind,
                s.ordinal_value,
                s.anchor,
                s.is_front,
                s.metadata_bytes
            FROM {norm_src} s
            LEFT JOIN raw_xwalk x ON s.corpusid = x.corpusid
            LEFT JOIN oa_owner owner ON (CASE WHEN x.shared_work THEN x.work_id END) = owner.work_id
            LEFT JOIN raw_oa o ON (
                CASE WHEN NOT x.shared_work OR owner.doi_owner = x.corpusid THEN x.work_id END
            ) = o.work_id
            """
        )
        con.execute(
            f"""
            CREATE OR REPLACE TABLE p5_keys AS
            SELECT corpusid, block_key FROM {p5_src}
            """
        )


def stage_papers(
    con: duckdb.DuckDBPyConnection,
    input_dir: pathlib.Path,
    guard: MemoryGuard | None = None,
    *,
    collect: dict[int, dict[str, Any]] | None = None,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    subset_mode: bool = False,
    stage_workers: int | None = None,
    threads: int | None = None,
    temp_dir: pathlib.Path | None = None,
    check_sample: bool = False,
    progress: DetectionProgress | None = None,
) -> dict[str, int]:
    """Stage compact blocking and flag inputs. Only small diagnostic callers collect all records."""
    counts = _prepare_export(con, input_dir, selected_files=selected_files, subset_mode=subset_mode)
    if progress:
        progress("normalize", counts["papers"], None)
    effective_workers = _resolve_stage_workers(
        stage_workers,
        total_papers=counts["papers"],
        threads=threads,
        check_sample=check_sample,
        collect_enabled=collect is not None,
    )
    if guard is not None:
        guard.report["stage_workers"] = effective_workers

    if effective_workers > 1 and collect is None:
        papers_files = _dataset_files(input_dir, "papers", selected_files)
        _stage_papers_parallel(
            con,
            papers_files,
            counts["papers"],
            effective_workers,
            guard,
            temp_dir,
            progress,
        )
        return counts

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


def _checkpoint(
    con: duckdb.DuckDBPyConnection,
    progress: DetectionProgress,
    scratch: pathlib.Path,
    name: str,
    rows: int,
    query: str,
) -> None:
    """Finish and persist one diagnostic artifact before its inputs can be dropped."""
    path = scratch / f"{name}.parquet"
    con.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)])
    progress(name, rows, path)
    path.unlink()


def _stage_passes(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard | None = None,
    title_gate: bool = False,
    *,
    streaming: bool = False,
    progress: DetectionProgress | None = None,
    scratch: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Keep pass hits in DuckDB, in first-seen order for downstream tie breaking."""

    def save_pass(pass_id: int, rows: int) -> None:
        if progress and scratch:
            _checkpoint(
                con,
                progress,
                scratch,
                f"p{pass_id}",
                rows,
                f"SELECT cid_a, cid_b, mask FROM hits WHERE mask = {1 << (pass_id - 1)}",
            )

    con.execute("CREATE OR REPLACE TEMP TABLE hits (cid_a BIGINT, cid_b BIGINT, mask UTINYINT)")
    pass_stats: dict[str, Any] = {}

    def _collect(pass_id: int, sql: str) -> int:
        bit = 1 << (pass_id - 1)
        return _fetch_int(con, f"INSERT INTO hits SELECT *, {bit} FROM ({sql})")

    if progress:
        progress("blocking_p1", None, None)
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

    save_pass(1, p1_n)
    if progress:
        progress("blocking_p2", None, None)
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
        WHERE a.doi != ''
        """,
    )
    pass_stats["P2"] = {
        "raw_pairs": p2_n,
        "dropped_cap50_blocks": int(container_stats[0]),
        "dropped_cap50_papers": int(container_stats[1]),
    }

    save_pass(2, p2_n)
    if progress:
        progress("blocking_p3", None, None)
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
        WHERE a.arxiv != ''
        """,
    )
    pass_stats["P3"] = {
        "raw_pairs": p3_n,
        "dropped_cap50_blocks": int(p3_over[0]),
        "dropped_cap50_papers": int(p3_over[1]),
    }

    save_pass(3, p3_n)
    if progress:
        progress("blocking_p4", None, None)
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

    save_pass(4, p4_exact + p4_notice)
    if progress:
        progress("blocking_p5", None, None)
    # P5: 8-band x 4-hash MinHash LSH over (surname, band_id, band_hash), NO year in key
    # Keep only repeated keys. Reuse the grouping for the bound, caps and join.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE p5_blocks AS
        SELECT block_key, count(*) AS n FROM p5_keys GROUP BY block_key HAVING count(*) >= 2
    """)
    over, memberships, bound = _fetch_one(
        con,
        """
        SELECT count(*) FILTER (WHERE n > 100),
               coalesce(sum(n) FILTER (WHERE n > 100), 0),
               coalesce(sum(n * (n - 1) // 2) FILTER (WHERE n <= 100), 0)
        FROM p5_blocks
    """,
    )
    if guard:
        guard.report["candidate_pair_bound"] = (
            p1_n + p2_n + p3_n + p4_exact + p4_notice + int(bound)
        )
    if progress:
        progress("join_p5", int(bound), None)
    p5_n = _collect(
        5,
        """
        WITH eligible AS MATERIALIZED (
            SELECT corpusid, block_key FROM p5_keys JOIN p5_blocks USING (block_key)
            WHERE n <= 100
        )
        SELECT DISTINCT a.corpusid, b.corpusid
        FROM eligible a JOIN eligible b ON a.block_key = b.block_key AND a.corpusid < b.corpusid
        """,
    )
    con.execute("DROP TABLE p5_blocks")
    pass_stats["P5"] = {
        "raw_lsh_pairs": p5_n,
        "dropped_cap100_blocks": int(over),
        "dropped_cap100_memberships": int(memberships),
    }
    save_pass(5, p5_n)
    if progress:
        progress("combine_hits", None, None)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidates AS
        SELECT cid_a, cid_b, bit_or(mask) AS mask, min(rowid) AS pos
        FROM hits GROUP BY cid_a, cid_b
    """)
    con.execute("DROP TABLE hits")
    if title_gate:
        if progress:
            progress(
                "title_filter",
                _fetch_int(con, "SELECT count(*) FROM candidates WHERE mask=16"),
                None,
            )
        dropped = _drop_p5_title_misses(con)
        if guard:
            guard.report["p5_title_misses"] = dropped
    if guard:
        cand_count = _fetch_int(con, "SELECT count(*) FROM candidates")
        if progress and scratch:
            _checkpoint(
                con, progress, scratch, "candidates", cand_count, "SELECT * FROM candidates"
            )
        if streaming:
            guard.report["candidate_pairs"] = cand_count
            guard.report["streaming_mode"] = True
        else:
            guard.check_pairs(cand_count)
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


def _candidate_records(  # pyright: ignore[reportUnusedFunction]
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


def _overflow_keys(con: duckdb.DuckDBPyConnection, key: str, table: str) -> set[str]:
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


def _fetch_paper_records(
    con: duckdb.DuckDBPyConnection,
    corpusids: Iterable[int],
) -> dict[int, dict[str, Any]]:
    """Load full parsed paper records for a bounded subset of candidate IDs."""
    ids = sorted({int(c) for c in corpusids})
    if not ids:
        return {}
    out: dict[int, dict[str, Any]] = {}
    for start in range(0, len(ids), LOAD_BATCH):
        chunk = ids[start : start + LOAD_BATCH]
        rows = con.execute(
            "SELECT * FROM candidate_papers_raw WHERE corpusid IN (SELECT unnest(?::BIGINT[]))",
            [chunk],
        ).fetchall()
        for row in rows:
            out[int(row[0])] = _paper_record(row)
    return out


def _materialize_candidate_papers(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard,
) -> int:
    """Materialize candidate paper rows inside DuckDB instead of holding all in Python RAM."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidate_ids AS
        SELECT cid_a AS corpusid FROM candidates
        UNION
        SELECT cid_b AS corpusid FROM candidates
    """)
    total = _fetch_int(con, "SELECT COUNT(*) FROM candidate_ids")
    guard.report["candidate_papers"] = total
    guard.report["streaming_mode"] = True
    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidate_papers_raw AS
        WITH cand_p AS (
            SELECT p.*
            FROM raw_papers p
            SEMI JOIN candidate_ids c ON p.corpusid = c.corpusid
        )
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
        FROM cand_p p
        LEFT JOIN raw_xwalk x ON p.corpusid = x.corpusid
        LEFT JOIN raw_abstracts a ON p.corpusid = a.corpusid
        LEFT JOIN oa_owner owner ON (CASE WHEN x.shared_work THEN x.work_id END) = owner.work_id
        LEFT JOIN raw_oa o ON (
            CASE WHEN NOT x.shared_work OR owner.doi_owner = x.corpusid THEN x.work_id END
        ) = o.work_id
    """)
    return total


def _score_candidates(  # pyright: ignore[reportUnusedFunction]
    con: duckdb.DuckDBPyConnection,
    papers: Mapping[int, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    if not papers:
        return [], 0

    generic = _overflow_keys(con, "tn", "generic_titles")
    containers = _overflow_keys(con, "doi", "container_dois")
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


def _near_title(a: str, b: str) -> bool:
    """Exact shortcut for rules.ngram_distance(a, b) < 0.10 on character 4-grams."""
    if a == b:
        return True
    if len(a) > len(b):
        a, b = b, a
    short, long = len(a) - 3, len(b) - 3
    if short <= 0 or 10 * (long - short) >= short + long:
        return False

    # L1 distance starts at the length gap. Each unmatched gram on the shorter
    # side adds two. Consume each occurrence once so repeated grams count.
    diff = long - short
    counts = collections.Counter([b[i : i + 4] for i in range(long)])
    for i in range(short):
        gram = a[i : i + 4]
        if remaining := counts.get(gram):
            counts[gram] = remaining - 1
        else:
            diff += 2
            if 10 * diff >= short + long:
                return False
    return True


def p5_title_match(
    tn_a: str,
    tn_b: str,
    base_a: str,
    base_b: str,
    notice_a: bool,
    notice_b: bool,
) -> bool:
    """P5 title gate: near-identical titles, or a notice and its target's base title."""
    return _near_title(tn_a, tn_b) or (
        notice_a != notice_b
        and len(base_a) >= 25
        and len(base_b) >= 25
        and _near_title(base_a, base_b)
    )


# DuckDB inspects annotations at runtime. Arrow's scalar generics are stub-only.
type _Titles = pa.ChunkedArray[pa.StringScalar]
type _Notices = pa.ChunkedArray[pa.BooleanScalar]


def _p5_title_matches(
    tn_a: _Titles,
    tn_b: _Titles,
    base_a: _Titles,
    base_b: _Titles,
    notice_a: _Notices,
    notice_b: _Notices,
) -> list[bool]:
    """Cross the DuckDB/Python boundary once per vector instead of once per pair."""
    columns = (tn_a, tn_b, base_a, base_b, notice_a, notice_b)
    # DuckDB's default null handling excludes null inputs before calling the UDF.
    rows = zip(*(col.to_pylist() for col in columns), strict=True)
    return [
        p5_title_match(*row) for row in cast(Iterable[tuple[str, str, str, str, bool, bool]], rows)
    ]


def _drop_p5_title_misses(con: duckdb.DuckDBPyConnection) -> int:
    """Apply the scoring gate to P5-only hits in DuckDB, before records reach Python."""
    try:
        con.remove_function("p5_title_match")
    except duckdb.InvalidInputException:
        pass
    con.create_function(  # pyright: ignore[reportUnknownMemberType]
        "p5_title_match",
        _p5_title_matches,
        ["VARCHAR", "VARCHAR", "VARCHAR", "VARCHAR", "BOOLEAN", "BOOLEAN"],
        "BOOLEAN",
        type=ARROW,
        side_effects=False,
    )
    # Store the verdict: as a WHERE filter, DuckDB 2 runs it inside the join on tiny batches.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE p5_title_checks AS
        SELECT c.cid_a, c.cid_b,
               p5_title_match(a.tn, b.tn, a.tn_base, b.tn_base, a.is_notice, b.is_notice) AS ok
        FROM candidates c
        JOIN papers_norm a ON a.corpusid = c.cid_a
        JOIN papers_norm b ON b.corpusid = c.cid_b
        WHERE c.mask = 16
    """)
    con.execute(
        "DELETE FROM candidates c USING p5_title_checks t "
        "WHERE NOT t.ok AND c.cid_a = t.cid_a AND c.cid_b = t.cid_b"
    )
    dropped = _fetch_int(con, "SELECT count(*) FROM p5_title_checks WHERE NOT ok")
    con.execute("DROP TABLE p5_title_checks")
    return dropped


def _score_one_pair(
    cid_a: int,
    cid_b: int,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    mask: int,
    generic_titles: set[str],
    container_dois: set[str],
) -> tuple[dict[str, Any] | None, bool]:
    """Score one candidate pair. Returns ``(scored_dict_or_none, was_p5_filtered)``."""
    for p in (1, 2, 3, 4, 5):
        if mask & (1 << (p - 1)):
            primary_pass = p
            break
    else:
        return None, False

    if mask & 16 and not p5_title_match(
        a["tn"], b["tn"], a["tn_base"], b["tn_base"], a["is_notice"], b["is_notice"]
    ):
        mask &= ~16
        if primary_pass == 5:
            return None, True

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
    elif a["tn"] and b["tn"] and tdist < 0.10:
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
            and rules.has_hide_support(
                title_a=a["tn"],
                title_b=b["tn"],
                authors_a=a["authors"],
                authors_b=b["authors"],
                year_gap=ygap,
                independent_id=(
                    ev & (BIT_SAME_DOI | BIT_SAME_ARXIV | BIT_SAME_PMID | BIT_SAME_MAG)
                ).bit_count()
                >= 2,
            )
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
                or (src["oa_type"] == "retraction" and base_match and (jacc is None or jacc >= 0.5))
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
            ev & (BIT_SAME_DOI | BIT_SAME_ARXIV | BIT_SAME_PMID | BIT_SAME_MAG | BIT_EXACT_TITLE)
        )
    )

    return (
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
        },
        False,
    )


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
        item, was_filtered = _score_one_pair(
            cid_a, cid_b, papers[cid_a], papers[cid_b], mask, generic_titles, container_dois
        )
        if was_filtered:
            p5_lsh_filtered += 1
        elif item is not None:
            scored.append(item)

    return scored, p5_lsh_filtered


def _create_scored_pairs_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE OR REPLACE TABLE scored_pairs (
            pos BIGINT,
            cid_a BIGINT,
            cid_b BIGINT,
            primary_pass UTINYINT,
            passes_mask UTINYINT,
            found_p1 BOOLEAN,
            found_p2 BOOLEAN,
            found_p3 BOOLEAN,
            found_p4 BOOLEAN,
            found_p5 BOOLEAN,
            only_via_openalex BOOLEAN,
            mk_a VARCHAR,
            mk_b VARCHAR,
            cls VARCHAR,
            tier VARCHAR,
            subtype VARCHAR,
            evidence UINTEGER,
            hide_candidate BOOLEAN,
            tdist DOUBLE,
            jacc DOUBLE,
            ygap INTEGER,
            doi_same BOOLEAN,
            doi_conflict BOOLEAN,
            pub_doi_conflict BOOLEAN,
            series_conflict BOOLEAN,
            front_matter BOOLEAN,
            source_is_a BOOLEAN
        )
    """)
    con.execute("""
        CREATE OR REPLACE TABLE pair_series (
            corpusid BIGINT,
            series_type VARCHAR,
            skey VARCHAR
        )
    """)


def _scored_pair_tuple(pos: int, p: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        pos,
        p["cid_a"],
        p["cid_b"],
        p["primary_pass"],
        p["passes_mask"],
        p["found_p1"],
        p["found_p2"],
        p["found_p3"],
        p["found_p4"],
        p["found_p5"],
        p["only_via_openalex"],
        p["mk_a"],
        p["mk_b"],
        p["cls"],
        p["tier"],
        p["subtype"],
        p["evidence"],
        p["hide_candidate"],
        p["tdist"],
        p["jacc"],
        p["ygap"],
        p["doi_same"],
        p["doi_conflict"],
        p["pub_doi_conflict"],
        p["series_conflict"],
        p["front_matter"],
        p["source_is_a"],
    )


def _score_candidates_streaming(
    con: duckdb.DuckDBPyConnection,
    guard: MemoryGuard,
    progress: DetectionProgress | None = None,
) -> tuple[int, int]:
    """Stream candidate pairs through Python in bounded batches into DuckDB ``scored_pairs``."""
    _create_scored_pairs_tables(con)
    total_pairs = _fetch_int(con, "SELECT COUNT(*) FROM candidates")
    if not total_pairs:
        return 0, 0

    generic = _overflow_keys(con, "tn", "generic_titles")
    containers = _overflow_keys(con, "doi", "container_dois")

    reader = con.execute("""
        SELECT
            c.pos, c.cid_a, c.cid_b, c.mask,
            a.corpusid, a.title, a.authors, a.authors_is_null, a.year, a.publicationdate,
            a.venue, a.journal, a.journal_is_null, a.externalids, a.publicationtypes,
            a.publicationtypes_is_null, a.citationcount, a.work_id, a.match_key,
            a.has_s2_abstract, a.oa_type, a.oa_language, a.oa_is_retracted, a.oa_is_paratext,
            b.corpusid, b.title, b.authors, b.authors_is_null, b.year, b.publicationdate,
            b.venue, b.journal, b.journal_is_null, b.externalids, b.publicationtypes,
            b.publicationtypes_is_null, b.citationcount, b.work_id, b.match_key,
            b.has_s2_abstract, b.oa_type, b.oa_language, b.oa_is_retracted, b.oa_is_paratext
        FROM candidates c
        JOIN candidate_papers_raw a ON a.corpusid = c.cid_a
        JOIN candidate_papers_raw b ON b.corpusid = c.cid_b
    """)

    rec_cache: dict[int, dict[str, Any]] = {}
    scored_count = 0
    filtered = 0

    with con.cursor() as writer:

        def process_batch(
            rows: list[tuple[Any, ...]], measure: Callable[[], int] | None = None
        ) -> None:
            nonlocal scored_count, filtered
            pair_rows: list[tuple[Any, ...]] = []
            series_rows: list[tuple[int, str, str]] = []
            for row in rows:
                pos = int(row[0])
                cid_a = int(row[1])
                cid_b = int(row[2])
                mask = int(row[3])
                rec_a = rec_cache.get(cid_a)
                if rec_a is None:
                    rec_a = _paper_record(row[4:24])
                    rec_cache[cid_a] = rec_a
                rec_b = rec_cache.get(cid_b)
                if rec_b is None:
                    rec_b = _paper_record(row[24:44])
                    rec_cache[cid_b] = rec_b

                item, was_filtered = _score_one_pair(
                    cid_a, cid_b, rec_a, rec_b, mask, generic, containers
                )
                if was_filtered:
                    filtered += 1
                elif item is not None:
                    pair_rows.append(_scored_pair_tuple(pos, item))
                    cls = str(item["cls"])
                    if cls in ("series", "doi_veto"):
                        series_rows.extend(
                            _pair_series_for_one(rec_a, rec_b, cls, bool(item["front_matter"]))
                        )
            if measure is not None and rows:
                guard.check_streaming_batch(
                    len(rows),
                    measure(),
                    min(LOAD_BATCH, total_pairs),
                    key="scoring_batch_bytes",
                )
            scored_count += len(pair_rows)
            _insert_batch(writer, "scored_pairs", pair_rows)
            _insert_batch(writer, "pair_series", series_rows)
            if len(rec_cache) > REC_CACHE_MAX:
                rec_cache.clear()

        with guard.measure() as used:
            first_batch = reader.fetchmany(min(LOAD_BATCH, SAMPLE_ROWS))
            if first_batch:
                process_batch(first_batch, used)
            del first_batch

        reported = 0
        while batch := reader.fetchmany(LOAD_BATCH):
            process_batch(batch)
            del batch
            done = scored_count + filtered
            if progress and done - reported >= PROGRESS_PAIRS:
                progress("scoring", done, None)
                reported = done

    rec_cache.clear()
    con.execute("DROP TABLE candidates")
    gc.collect()
    return scored_count, filtered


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


def _pair_series_for_one(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    cls: str,
    front_matter: bool,
) -> list[tuple[int, str, str]]:
    """Emit series memberships for one scored pair of class ``series`` or ``doi_veto``."""
    out: list[tuple[int, str, str]] = []
    if cls == "series":
        if front_matter:
            for rec in (a, b):
                anchor = str(rec["venue"]).lower() or str(rec["journal_name"]).lower()
                out.append((int(rec["corpusid"]), "recurring_item", f"{rec['tn']}|{anchor}"))
        elif a["oa_type"] == "dataset" or b["oa_type"] == "dataset":
            anchor = a["fa_sns"][0] if a["fa_sns"] else (str(a["venue"]).lower() or "")
            key = f"{a['part_masked'] or a['tn']}|{anchor}"
            for rec in (a, b):
                out.append((int(rec["corpusid"]), "dataset_series", key))
        else:
            anchor = (
                (a["fa_sns"][0] if a["fa_sns"] else "")
                or str(a["venue"]).lower()
                or str(a["journal_name"]).lower()
            )
            key = f"{a['part_masked'] or a['tn']}|{anchor}"
            for rec in (a, b):
                out.append((int(rec["corpusid"]), "multipart", key))
    elif (
        cls == "doi_veto"
        and len(a["tn"]) >= 25
        and a["tn"] == b["tn"]
        and a["year"]
        and b["year"]
        and a["year"] != b["year"]
    ):
        for rec in (a, b):
            out.append((int(rec["corpusid"]), "reference_entry", str(a["tn"])))
    return out


def _pair_series(
    papers: Mapping[int, dict[str, Any]], scored_pairs: Sequence[Mapping[str, Any]]
) -> Iterable[tuple[int, str, str]]:
    """Emit both members of each series pair under the key of its lower id."""
    for p in scored_pairs:
        cls = str(p["cls"])
        if cls not in ("series", "doi_veto"):
            continue
        a, b = papers[int(p["cid_a"])], papers[int(p["cid_b"])]
        yield from _pair_series_for_one(a, b, cls, bool(p["front_matter"]))


def _insert_rows(
    con: duckdb.DuckDBPyConnection, table: str, rows: Iterable[tuple[Any, ...]]
) -> None:
    iterator = iter(rows)
    while batch := list(islice(iterator, LOAD_BATCH)):
        _insert_batch(con, table, batch)


def _stage_flags_from_db(
    con: duckdb.DuckDBPyConnection,
    rule_version: str,
    build_id: int,
) -> None:
    """Build ``out_paper_flags`` directly from DuckDB ``papers_norm`` and ``pair_series``."""
    con.execute("CREATE OR REPLACE TABLE series_ids (corpusid BIGINT, series_id UBIGINT)")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE best_series AS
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
        CREATE OR REPLACE TEMP TABLE out_paper_flags AS
        SELECT corpusid::UBIGINT AS corpusid, content_kind, series_id, series_type,
               CASE
                   WHEN series_id IS NOT NULL THEN TRY_CAST(ordinal_value AS INTEGER)
               END AS series_ordinal,
               series_size, ?::VARCHAR AS rule_version, ?::UINTEGER AS build_id
        FROM papers_norm
        LEFT JOIN best_series USING (corpusid)
        LEFT JOIN series_ids USING (corpusid)
        WHERE content_kind != 'research' OR series_id IS NOT NULL
        ORDER BY corpusid
        """,
        [rule_version, build_id],
    )


def _stage_flags(
    con: duckdb.DuckDBPyConnection,
    papers: Mapping[int, dict[str, Any]],
    scored_pairs: Sequence[Mapping[str, Any]],
    rule_version: str,
    build_id: int,
) -> None:
    """Combine pair-derived series with all recurring items, including unpaired papers."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE pair_series (
            corpusid BIGINT, series_type VARCHAR, skey VARCHAR
        )
    """)
    _insert_rows(con, "pair_series", _pair_series(papers, scored_pairs))
    _stage_flags_from_db(con, rule_version, build_id)


# ---------------------------------------------------------------------------
# Streaming DuckDB-backed Quality Gate, Closure, Judge Sample & Counts
# ---------------------------------------------------------------------------


def _resolve_prior_families_streaming(
    con: duckdb.DuckDBPyConnection,
    config: GateConfig,
    guard: MemoryGuard,
    room: int,
) -> tuple[dict[int, str], str | None]:
    """Resolve prior-review and release-exclusion families against DuckDB tables."""
    blocked, keys, titles, digest = parse_exclusion_seeds(config)
    if not blocked and not keys and not titles:
        return blocked, digest

    def _lookup_staged(
        ids: list[int], query_keys: dict[str, set[str]]
    ) -> dict[int, dict[str, Any]]:
        used = int(guard.report.setdefault("release_lookup_bytes", 0))
        found, need = _staged_keys(con, ids, query_keys, room - used)
        guard.report["release_lookup_bytes"] = used + need
        return found

    staged_cache: dict[int, dict[str, Any]] = {}
    if config.release_exclusions is not None and (keys or titles):
        if keys:
            id_hits = _lookup_staged([], dict(keys))
            staged_cache.update(id_hits)
            for cid in id_hits:
                blocked.setdefault(cid, "identifier")
        if titles:
            title_hits = _lookup_staged([], {"tn": titles})
            cand_matches: set[int] = (
                {
                    int(r[0])
                    for r in con.execute(
                        "SELECT corpusid FROM candidate_ids "
                        "WHERE corpusid IN (SELECT unnest(?::BIGINT[]))",
                        [sorted(title_hits)],
                    ).fetchall()
                }
                if title_hits
                else set()
            )
            for cid, rec in title_hits.items():
                staged_cache.setdefault(cid, rec)
                blocked.setdefault(cid, "title" if cid in cand_matches else "identifier")

    pending = set(blocked)
    while pending:
        added: set[int] = set()
        if config.release_exclusions is not None:
            missing = sorted(pending - staged_cache.keys())
            if missing:
                staged_cache.update(_lookup_staged(missing, {}))
            fresh: dict[str, set[str]] = collections.defaultdict(set)
            for cid in pending:
                if rec := staged_cache.get(cid):
                    for col in EXCLUSION_COLUMNS.values():
                        val = rec.get(col)
                        if val and val != "0" and str(val) not in keys[col]:
                            keys[col].add(str(val))
                            fresh[col].add(str(val))
            if any(fresh.values()):
                for cid, rec in _lookup_staged([], dict(fresh)).items():
                    staged_cache.setdefault(cid, rec)
                    if cid not in blocked:
                        added.add(cid)

        pending_list = sorted(pending)
        if pending_list:
            rows = con.execute(
                """
                WITH p AS (SELECT unnest(?::BIGINT[]) AS cid)
                SELECT s.cid_b FROM scored_pairs s JOIN p ON s.cid_a = p.cid
                WHERE s.hide_candidate
                   OR s.cls IN ('dup_high', 'dup_medium', 'id_translated', 'version')
                UNION
                SELECT s.cid_a FROM scored_pairs s JOIN p ON s.cid_b = p.cid
                WHERE s.hide_candidate
                   OR s.cls IN ('dup_high', 'dup_medium', 'id_translated', 'version')
                """,
                [pending_list],
            ).fetchall()
            for (nb,) in rows:
                nb_i = int(nb)
                if nb_i not in blocked:
                    added.add(nb_i)

        blocked.update(dict.fromkeys(added, "related"))
        pending = added
    return blocked, digest


def _run_quality_gate_streaming(
    con: duckdb.DuckDBPyConnection,
    config: GateConfig,
    guard: MemoryGuard,
    room: int,
) -> dict[str, Any]:
    """Run quality gate without materializing all papers/pairs and update ``scored_pairs.tier``."""
    blocked, exclusions_sha = _resolve_prior_families_streaming(con, config, guard, room)

    def _iter_hide_candidates() -> Generator[tuple[int, int, int], None, None]:
        cur = con.execute(
            """
            SELECT primary_pass, cid_a, cid_b
            FROM scored_pairs
            WHERE hide_candidate
            ORDER BY primary_pass, cid_a, cid_b
            """
        )
        while batch := cur.fetchmany(LOAD_BATCH):
            for ps, cid_a, cid_b in batch:
                yield int(ps), int(cid_a), int(cid_b)

    report, passed_passes, rejected = apply_gate_streaming(
        _iter_hide_candidates(),
        lambda cids: _fetch_paper_records(con, cids),
        blocked,
        exclusions_sha,
        config,
        _judge_record,
    )

    con.execute("UPDATE scored_pairs SET tier = 'likely' WHERE hide_candidate")
    if passed_passes:
        excluded_ids = sorted(set(blocked.keys()) | rejected)
        con.execute("CREATE OR REPLACE TEMP TABLE gate_excluded_ids (corpusid BIGINT)")
        if excluded_ids:
            _insert_rows(con, "gate_excluded_ids", ((cid,) for cid in excluded_ids))
        for ps in sorted(passed_passes):
            con.execute(
                """
                UPDATE scored_pairs
                SET tier = 'sure'
                WHERE hide_candidate
                  AND primary_pass = ?
                  AND cid_a NOT IN (SELECT corpusid FROM gate_excluded_ids)
                  AND cid_b NOT IN (SELECT corpusid FROM gate_excluded_ids)
                """,
                [ps],
            )
        con.execute("DROP TABLE gate_excluded_ids")
    return report


def _chunk_components(
    components: Iterable[list[int]],
    max_papers: int | None = None,
) -> Generator[list[list[int]], None, None]:
    limit = CLOSURE_BATCH_PAPERS if max_papers is None else max_papers
    batch: list[list[int]] = []
    size = 0
    for comp in components:
        if batch and size + len(comp) > limit:
            yield batch
            batch = []
            size = 0
        batch.append(comp)
        size += len(comp)
    if batch:
        yield batch


def _build_groups_and_links_streaming(
    con: duckdb.DuckDBPyConnection,
    prev_keeps: set[int],
    rule_version: str,
    build_id: int,
) -> dict[str, Any]:
    """Run closure without chaining in bounded component batches and build links in DuckDB SQL."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE out_paper_groups (
            corpusid UBIGINT, work_group UBIGINT, record_keep UBIGINT, work_rep UBIGINT,
            is_hidden BOOLEAN, version_kind VARCHAR, subtype VARCHAR, tier VARCHAR,
            evidence UINTEGER, n_listings USMALLINT, n_versions USMALLINT,
            group_retracted BOOLEAN, rule_version VARCHAR, build_id UINTEGER
        )
    """)
    con.execute("CREATE OR REPLACE TEMP TABLE cid_to_keep (corpusid BIGINT, record_keep BIGINT)")
    con.execute("CREATE OR REPLACE TEMP TABLE cid_to_wg (corpusid BIGINT, work_group BIGINT)")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE detached_links (
            ord BIGINT, src BIGINT, tgt BIGINT, relation VARCHAR,
            subtype VARCHAR, tier VARCHAR, evidence UINTEGER, directed BOOLEAN
        )
    """)

    sure_dup_count = _fetch_int(
        con, "SELECT COUNT(*) FROM scored_pairs WHERE cls = 'dup_high' AND tier = 'sure'"
    )
    sure_ver_count = _fetch_int(
        con, "SELECT COUNT(*) FROM scored_pairs WHERE cls = 'version' AND tier = 'sure'"
    )

    rc_size_hist: collections.Counter[str] = collections.Counter()
    wg_size_hist: collections.Counter[str] = collections.Counter()
    record_clusters: dict[int, list[int]] = {}
    cid_to_keep_map: dict[int, int] = {}
    rc_member_edge: dict[int, tuple[str, int]] = {}
    rc_keep_edge: dict[int, tuple[str, int]] = {}
    quarantined_rc_clusters = 0
    quarantined_rc_papers = 0
    star_detached_members = 0
    doi_split_clusters = 0
    quarantined_wg = 0
    review_wg = 0
    retracted_wg_count = 0
    work_groups_count = 0
    paper_groups_count = 0
    hidden_records_count = 0
    retracted_papers_count = 0
    detached_ord = 0

    def _bucket(n: int) -> str:
        if n <= 3:
            return str(n)
        if n <= 5:
            return "4-5"
        if n <= 10:
            return "6-10"
        return "11-20"

    if sure_dup_count > 0 or sure_ver_count > 0:
        # 1. Record-cluster closure in bounded component batches.
        if sure_dup_count > 0:
            rc_dsu = DSU()
            rc_nodes: set[int] = set()
            cur = con.execute(
                "SELECT cid_a, cid_b FROM scored_pairs "
                "WHERE cls = 'dup_high' AND tier = 'sure' ORDER BY pos"
            )
            while batch := cur.fetchmany(LOAD_BATCH):
                for u_raw, v_raw in batch:
                    u, v = int(u_raw), int(v_raw)
                    rc_dsu.union(u, v)
                    rc_nodes.add(u)
                    rc_nodes.add(v)

            raw_components = rc_dsu.components(rc_nodes)
            del rc_dsu, rc_nodes

            for comp_batch in _chunk_components(raw_components.values()):
                batch_cids = sorted({c for comp in comp_batch for c in comp})
                batch_papers = _fetch_paper_records(con, batch_cids)

                edge_lookup: dict[tuple[int, int], dict[str, Any]] = {}
                sure_adj: dict[int, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(
                    list
                )
                for start in range(0, len(batch_cids), LOAD_BATCH):
                    chunk = batch_cids[start : start + LOAD_BATCH]
                    erows = con.execute(
                        """
                        SELECT cid_a, cid_b, primary_pass, subtype, evidence
                        FROM scored_pairs
                        WHERE cls = 'dup_high'
                          AND tier = 'sure'
                          AND cid_a IN (SELECT unnest(?::BIGINT[]))
                        ORDER BY pos
                        """,
                        [chunk],
                    ).fetchall()
                    for cid_a, cid_b, pp, sub, ev in erows:
                        u, v = int(cid_a), int(cid_b)
                        ed: dict[str, Any] = {
                            "cid_a": u,
                            "cid_b": v,
                            "primary_pass": int(pp),
                            "tier": "sure",
                            "subtype": str(sub),
                            "evidence": int(ev),
                        }
                        edge_lookup[(u, v)] = ed
                        edge_lookup[(v, u)] = ed
                        sure_adj[u].append((v, ed))
                        sure_adj[v].append((u, ed))

                batch_detached: list[tuple[Any, ...]] = []
                split_clusters: list[list[int]] = []

                for comp in comp_batch:
                    pub_dois = {
                        str(batch_papers[c]["doi"])
                        for c in comp
                        if batch_papers[c]["doi_kind"] == 2 and batch_papers[c]["doi"]
                    }
                    if len(pub_dois) <= 1:
                        split_clusters.append(comp)
                        continue

                    doi_split_clusters += 1
                    by_doi: dict[str, list[int]] = collections.defaultdict(list)
                    no_pub: list[int] = []
                    for c in comp:
                        if batch_papers[c]["doi_kind"] == 2 and batch_papers[c]["doi"]:
                            by_doi[str(batch_papers[c]["doi"])].append(c)
                        else:
                            no_pub.append(c)

                    unassigned: list[int] = []
                    for c in no_pub:
                        cand_by_doi: dict[str, tuple[tuple[Any, ...], int, dict[str, Any]]] = {}
                        for nb, e in sure_adj[c]:
                            if batch_papers[nb]["doi_kind"] == 2 and batch_papers[nb]["doi"]:
                                d = str(batch_papers[nb]["doi"])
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
                                BIT_DOI_CONFLICT
                                if batch_papers[nb]["doi_kind"] == 2 and batch_papers[nb]["doi"]
                                else 0
                            )
                            detached_ord += 1
                            batch_detached.append(
                                (
                                    detached_ord,
                                    c,
                                    nb,
                                    "also_listed_as",
                                    e["subtype"],
                                    "likely",
                                    int(e["evidence"]) | conflict,
                                    False,
                                )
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

                for cluster in split_clusters:
                    k = len(cluster)
                    if k < 2:
                        continue
                    if oversized_cluster(cluster, batch_papers):
                        quarantined_rc_clusters += 1
                        quarantined_rc_papers += k
                        continue
                    if any(
                        len({batch_papers[c][key] for c in cluster if batch_papers[c][key]}) > 1
                        for key in ("pmid", "arxiv")
                    ):
                        quarantined_rc_clusters += 1
                        quarantined_rc_papers += k
                        continue
                    if any(
                        (u, v) not in edge_lookup
                        or rules.is_series_part_conflict(
                            batch_papers[u]["title"], batch_papers[v]["title"]
                        )
                        for i, u in enumerate(cluster)
                        for v in cluster[i + 1 :]
                    ):
                        quarantined_rc_clusters += 1
                        quarantined_rc_papers += k
                        continue
                    keep = pick_record_keep(cluster, batch_papers, prev_keeps)
                    kept_members = [keep]
                    for m in cluster:
                        if m == keep:
                            continue
                        ok, cbits = _star_compatible(batch_papers[m], batch_papers[keep])
                        if ok:
                            kept_members.append(m)
                        else:
                            star_detached_members += 1
                            orig_e = edge_lookup[(m, keep)]
                            detached_ord += 1
                            batch_detached.append(
                                (
                                    detached_ord,
                                    m,
                                    keep,
                                    "also_listed_as",
                                    orig_e["subtype"],
                                    "likely",
                                    int(orig_e["evidence"]) | cbits,
                                    False,
                                )
                            )

                    if len(kept_members) >= 2:
                        kept_members.sort()
                        record_clusters[keep] = kept_members
                        for m in kept_members:
                            cid_to_keep_map[m] = keep
                            if m != keep:
                                e_mk = edge_lookup[(m, keep)]
                                rc_member_edge[m] = (str(e_mk["subtype"]), int(e_mk["evidence"]))
                        best_ce = max(
                            (edge_lookup[(c, keep)] for c in kept_members if c != keep),
                            key=_edge_strength,
                        )
                        rc_keep_edge[keep] = (str(best_ce["subtype"]), int(best_ce["evidence"]))

                if batch_detached:
                    _insert_rows(con, "detached_links", batch_detached)
                del batch_papers, edge_lookup, sure_adj, batch_detached

            del raw_components

            if cid_to_keep_map:
                _insert_rows(con, "cid_to_keep", cid_to_keep_map.items())

            con.execute("""
                CREATE OR REPLACE TEMP TABLE demoted_sure_dups AS
                SELECT s.pos
                FROM scored_pairs s
                LEFT JOIN cid_to_keep ka ON ka.corpusid = s.cid_a
                LEFT JOIN cid_to_keep kb ON kb.corpusid = s.cid_b
                WHERE s.cls = 'dup_high'
                  AND s.tier = 'sure'
                  AND COALESCE(ka.record_keep, s.cid_a) != COALESCE(kb.record_keep, s.cid_b)
            """)
            con.execute("""
                UPDATE scored_pairs
                SET tier = 'likely'
                WHERE pos IN (SELECT pos FROM demoted_sure_dups)
            """)
            con.execute("DROP TABLE demoted_sure_dups")

        def rc_id(cid: int) -> int:
            return cid_to_keep_map.get(cid, cid)

        # 2. Work-group closure over record clusters + verified sure versions.
        verified_versions: dict[tuple[int, int], dict[str, Any]] = {}
        if sure_ver_count > 0:
            vcur = con.execute("""
                SELECT cid_a, cid_b, primary_pass, subtype, evidence
                FROM scored_pairs
                WHERE cls = 'version' AND tier = 'sure'
                ORDER BY pos
            """)
            while vbatch := vcur.fetchmany(LOAD_BATCH):
                for cid_a, cid_b, pp, sub, ev in vbatch:
                    a_i, b_i = int(cid_a), int(cid_b)
                    ra, rb = rc_id(a_i), rc_id(b_i)
                    if ra == rb:
                        continue
                    key = (ra, rb) if ra < rb else (rb, ra)
                    ed: dict[str, Any] = {
                        "cid_a": a_i,
                        "cid_b": b_i,
                        "primary_pass": int(pp),
                        "tier": "sure",
                        "subtype": str(sub),
                        "evidence": int(ev),
                    }
                    if key not in verified_versions or _edge_strength(ed) > _edge_strength(
                        verified_versions[key]
                    ):
                        verified_versions[key] = ed

        wg_dsu = DSU()
        wg_rcs: set[int] = set(record_clusters.keys())
        for ra, rb in verified_versions:
            wg_dsu.union(ra, rb)
            wg_rcs.add(ra)
            wg_rcs.add(rb)

        raw_wgs = wg_dsu.components(wg_rcs)
        vetoed: set[int] = set()
        if verified_versions:
            con.execute(
                "CREATE OR REPLACE TEMP TABLE wg_node_root "
                "(corpusid BIGINT, rc BIGINT, wg_root BIGINT)"
            )
            wg_root_rows = (
                (m, r, root)
                for root, members in raw_wgs.items()
                if len(members) > 1
                for r in members
                for m in record_clusters.get(r, [r])
            )
            _insert_rows(con, "wg_node_root", wg_root_rows)
            vetoed = {
                int(row[0])
                for row in con.execute("""
                    SELECT DISTINCT a.wg_root
                    FROM scored_pairs s
                    JOIN wg_node_root a ON a.corpusid = s.cid_a
                    JOIN wg_node_root b ON b.corpusid = s.cid_b
                    WHERE s.cls IN ('doi_veto', 'different', 'series')
                      AND a.rc != b.rc
                      AND a.wg_root = b.wg_root
                """).fetchall()
            }
            con.execute("DROP TABLE wg_node_root")
        del wg_dsu, wg_rcs

        sure_retracted_targets: set[int] = {
            int(row[0])
            for row in con.execute("""
                SELECT CASE WHEN source_is_a THEN cid_b ELSE cid_a END
                FROM scored_pairs
                WHERE cls = 'companion' AND subtype = 'retraction' AND tier = 'sure'
            """).fetchall()
        }

        # Batch work-group components by member paper count so Python RAM stays bounded.
        wg_items = list(raw_wgs.items())
        del raw_wgs

        batch_wgs: list[tuple[int, list[int]]] = []
        batch_paper_count = 0

        def _flush_wg_batch() -> None:
            nonlocal quarantined_wg, review_wg, retracted_wg_count
            nonlocal work_groups_count, paper_groups_count, hidden_records_count
            nonlocal retracted_papers_count, batch_wgs, batch_paper_count
            if not batch_wgs:
                return

            needed_cids: set[int] = set()
            mv_cids: set[int] = set()
            for root, members in batch_wgs:
                members.sort()
                for r in members:
                    mems = record_clusters.get(r, [r])
                    needed_cids.update(mems)
                    if len(members) > 1 and len(members) <= 20 and root not in vetoed:
                        mv_cids.update(mems)

            batch_papers = _fetch_paper_records(con, needed_cids)
            scored_keys: set[tuple[int, int]] = set()
            if mv_cids:
                mv_list = sorted(mv_cids)
                for row in con.execute(
                    """
                    SELECT LEAST(cid_a, cid_b), GREATEST(cid_a, cid_b)
                    FROM scored_pairs
                    WHERE cid_a IN (SELECT unnest(?::BIGINT[]))
                      AND cid_b IN (SELECT unnest(?::BIGINT[]))
                    """,
                    [mv_list, mv_list],
                ).fetchall():
                    scored_keys.add((int(row[0]), int(row[1])))

            final_wgs_batch: list[tuple[list[int], list[dict[str, Any]]]] = []
            for root, members in batch_wgs:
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
                    (min(u, v), max(u, v)) not in scored_keys
                    and _unscored_veto(batch_papers[u], batch_papers[v])
                    for i, left in enumerate(listings)
                    for right in listings[i + 1 :]
                    for u in left
                    for v in right
                ):
                    quarantined_wg += 1
                    final_wgs_batch.extend(([r], []) for r in members if r in record_clusters)
                    continue
                if len(members) > 10:
                    review_wg += 1
                final_wgs_batch.append((members, edges))

            group_rows_batch: list[tuple[Any, ...]] = []
            wg_map_batch: list[tuple[int, int]] = []
            for comp_rcs, comp_edges in final_wgs_batch:
                wg_members: list[int] = []
                for r in comp_rcs:
                    wg_members.extend(record_clusters.get(r, [r]))
                n_versions = len(comp_rcs)
                if n_versions == 1 and len(wg_members) == 1:
                    continue
                wg_id = min(wg_members)
                work_groups_count += 1
                for m in wg_members:
                    wg_map_batch.append((m, wg_id))

                for r in comp_rcs:
                    mems_r = record_clusters.get(r, [r])
                    if len(mems_r) >= 2:
                        rc_size_hist[_bucket(len(mems_r))] += 1
                if n_versions >= 2:
                    wg_size_hist[_bucket(n_versions)] += 1

                version_kinds = {r: infer_version_kind(batch_papers[r]) for r in comp_rcs}
                is_edition = bool(comp_edges) and all(e["subtype"] == "edition" for e in comp_edges)
                work_rep = pick_work_rep(comp_rcs, batch_papers, version_kinds, is_edition)

                group_retracted = any(
                    batch_papers[m]["oa_is_retracted"] or (m in sure_retracted_targets)
                    for m in wg_members
                )
                if group_retracted:
                    retracted_wg_count += 1

                rc_ver_edge: dict[int, dict[str, Any]] = {}
                for e in comp_edges:
                    ra, rb = rc_id(int(e["cid_a"])), rc_id(int(e["cid_b"]))
                    for r in (ra, rb):
                        if r not in rc_ver_edge or _edge_strength(e) > _edge_strength(
                            rc_ver_edge[r]
                        ):
                            rc_ver_edge[r] = e

                for r in sorted(comp_rcs):
                    mems = sorted(record_clusters.get(r, [r]))
                    n_listings = len(mems)
                    vk = version_kinds[r]
                    for m in mems:
                        is_hidden = m != r
                        if is_hidden:
                            row_subtype, row_ev = rc_member_edge[m]
                            row_tier = "sure"
                        elif n_versions >= 2:
                            ve = rc_ver_edge.get(r)
                            row_tier = "sure"
                            row_subtype = str(ve["subtype"]) if ve else "preprint_published"
                            row_ev = int(ve["evidence"]) if ve else 0
                        else:
                            row_subtype, row_ev = rc_keep_edge[r]
                            row_tier = "sure"
                        paper_groups_count += 1
                        if is_hidden:
                            hidden_records_count += 1
                        if group_retracted:
                            retracted_papers_count += 1
                        group_rows_batch.append(
                            (
                                m,
                                wg_id,
                                r,
                                work_rep,
                                is_hidden,
                                infer_version_kind(batch_papers[m]) if is_hidden else vk,
                                row_subtype,
                                row_tier,
                                row_ev,
                                n_listings,
                                n_versions,
                                group_retracted,
                                rule_version,
                                build_id,
                            )
                        )

            if group_rows_batch:
                _insert_rows(con, "out_paper_groups", group_rows_batch)
            if wg_map_batch:
                _insert_rows(con, "cid_to_wg", wg_map_batch)
            batch_wgs = []
            batch_paper_count = 0

        for root, members in wg_items:
            est = sum(len(record_clusters.get(r, [r])) for r in members)
            if batch_wgs and batch_paper_count + est > CLOSURE_BATCH_PAPERS:
                _flush_wg_batch()
            batch_wgs.append((root, members))
            batch_paper_count += est
        _flush_wg_batch()
        del wg_items, verified_versions

        if sure_ver_count > 0:
            con.execute("""
                CREATE OR REPLACE TEMP TABLE demoted_sure_vers AS
                SELECT s.pos
                FROM scored_pairs s
                LEFT JOIN cid_to_wg wa ON wa.corpusid = s.cid_a
                LEFT JOIN cid_to_wg wb ON wb.corpusid = s.cid_b
                WHERE s.cls = 'version'
                  AND s.tier = 'sure'
                  AND COALESCE(wa.work_group, -s.cid_a) != COALESCE(wb.work_group, -s.cid_b)
            """)
            con.execute("""
                UPDATE scored_pairs
                SET tier = 'likely'
                WHERE pos IN (SELECT pos FROM demoted_sure_vers)
            """)
            con.execute("DROP TABLE demoted_sure_vers")

    record_clusters_count = len(record_clusters)
    record_clusters.clear()
    cid_to_keep_map.clear()
    rc_member_edge.clear()
    rc_keep_edge.clear()
    gc.collect()

    # 3. Materialize deduplicated bidirectional paper_links in pure DuckDB SQL.
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE out_paper_links AS
        WITH pair_links AS (
            SELECT
                0::UTINYINT AS src_ord,
                s.pos AS ord,
                s.cid_a AS src,
                s.cid_b AS tgt,
                'also_listed_as'::VARCHAR AS relation,
                s.subtype,
                s.tier,
                s.evidence,
                FALSE AS directed
            FROM scored_pairs s
            LEFT JOIN cid_to_keep ka ON ka.corpusid = s.cid_a
            LEFT JOIN cid_to_keep kb ON kb.corpusid = s.cid_b
            WHERE s.cls IN ('dup_high', 'id_translated', 'dup_medium')
              AND s.tier = 'likely'
              AND s.cid_a != s.cid_b
              AND COALESCE(ka.record_keep, s.cid_a) != COALESCE(kb.record_keep, s.cid_b)
              AND NOT ((s.evidence & {BIT_PMID_CONFLICT}) != 0
                       AND (s.evidence & {BIT_AUTHOR_CONFLICT}) != 0)
            UNION ALL
            SELECT
                0::UTINYINT AS src_ord,
                s.pos AS ord,
                s.cid_a AS src,
                s.cid_b AS tgt,
                'possible_version'::VARCHAR AS relation,
                s.subtype,
                s.tier,
                s.evidence,
                FALSE AS directed
            FROM scored_pairs s
            LEFT JOIN cid_to_wg wa ON wa.corpusid = s.cid_a
            LEFT JOIN cid_to_wg wb ON wb.corpusid = s.cid_b
            WHERE s.cls = 'version'
              AND s.tier IN ('likely', 'high', 'sure')
              AND s.cid_a != s.cid_b
              AND COALESCE(wa.work_group, -s.cid_a) != COALESCE(wb.work_group, -s.cid_b)
            UNION ALL
            SELECT
                0::UTINYINT AS src_ord,
                s.pos AS ord,
                CASE WHEN s.source_is_a THEN s.cid_a ELSE s.cid_b END AS src,
                CASE WHEN s.source_is_a THEN s.cid_b ELSE s.cid_a END AS tgt,
                'notice'::VARCHAR AS relation,
                s.subtype,
                s.tier,
                s.evidence,
                TRUE AS directed
            FROM scored_pairs s
            WHERE s.cls = 'companion'
              AND s.tier IN ('sure', 'high', 'likely')
              AND s.cid_a != s.cid_b
            UNION ALL
            SELECT
                1::UTINYINT AS src_ord,
                d.ord AS ord,
                d.src,
                d.tgt,
                d.relation,
                d.subtype,
                d.tier,
                d.evidence,
                d.directed
            FROM detached_links d
            WHERE d.src != d.tgt
        ),
        expanded AS (
            SELECT src_ord, ord, src AS corpusid, tgt AS other_corpusid,
                   relation, subtype, directed AS is_source, tier, evidence
            FROM pair_links
            UNION ALL
            SELECT src_ord, ord, tgt AS corpusid, src AS other_corpusid,
                   relation, subtype, FALSE AS is_source, tier, evidence
            FROM pair_links
        )
        SELECT
            corpusid::UBIGINT AS corpusid,
            other_corpusid::UBIGINT AS other_corpusid,
            relation,
            subtype,
            is_source,
            tier,
            evidence::UINTEGER AS evidence,
            ?::VARCHAR AS rule_version,
            ?::UINTEGER AS build_id
        FROM expanded
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY corpusid, other_corpusid, relation
            ORDER BY
                CASE tier WHEN 'sure' THEN 3 WHEN 'high' THEN 2 WHEN 'likely' THEN 1 ELSE 0 END
                    DESC,
                bit_count(evidence::UINTEGER) DESC,
                src_ord ASC,
                ord ASC
        ) = 1
        ORDER BY corpusid, relation, other_corpusid
        """,
        [rule_version, build_id],
    )
    con.execute("DROP TABLE detached_links")
    con.execute("DROP TABLE cid_to_keep")
    con.execute("DROP TABLE cid_to_wg")

    return {
        "paper_groups_rows": paper_groups_count,
        "hidden_records": hidden_records_count,
        "record_clusters": record_clusters_count,
        "work_groups": work_groups_count,
        "retracted_work_groups": retracted_wg_count,
        "retracted_papers": retracted_papers_count,
        "record_cluster_size_histogram": dict(sorted(rc_size_hist.items())),
        "work_group_size_histogram": dict(sorted(wg_size_hist.items())),
        "quarantined_record_clusters": quarantined_rc_clusters,
        "quarantined_record_papers": quarantined_rc_papers,
        "quarantined_work_groups": quarantined_wg,
        "review_work_groups_gt10": review_wg,
        "star_detached_members": star_detached_members,
        "doi_split_clusters": doi_split_clusters,
    }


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


def _write_judge_sample_streaming(
    con: duckdb.DuckDBPyConnection,
    output_dir: pathlib.Path,
    seed: int,
) -> dict[str, dict[str, int]]:
    """Streaming equivalent of ``write_judge_sample`` loading <=50 pairs per stratum."""
    rng = random.Random(seed)
    strata_keys = [
        (int(ps), str(cls), int(n))
        for ps, cls, n in con.execute("""
            SELECT primary_pass, cls, COUNT(*)
            FROM scored_pairs
            WHERE cls != 'different' AND NOT hide_candidate
            GROUP BY primary_pass, cls
            ORDER BY primary_pass, cls
        """).fetchall()
    ]

    used_qids: set[str] = set()
    stratum_summary: dict[str, dict[str, int]] = {}
    drawn: list[tuple[str, int, int, int, str, str, str, bool]] = []

    for ps, cls, n in strata_keys:
        target = 50 if n >= 5000 else 25 if n >= 500 else 12
        k = min(n, target)
        stratum_summary[f"P{ps}:{cls}"] = {"candidates": n, "sampled": k}
        chosen_indices = rng.sample(range(n), k)
        idx_set = set(chosen_indices)
        picked_by_idx: dict[int, tuple[int, int, str, str]] = {}
        cur = con.execute(
            """
            SELECT cid_a, cid_b, tier, subtype
            FROM scored_pairs
            WHERE primary_pass = ? AND cls = ? AND NOT hide_candidate
            ORDER BY cid_a, cid_b
            """,
            [ps, cls],
        )
        pos = 0
        while batch := cur.fetchmany(LOAD_BATCH):
            for cid_a, cid_b, tier, subtype in batch:
                if pos in idx_set:
                    picked_by_idx[pos] = (int(cid_a), int(cid_b), str(tier), str(subtype))
                pos += 1
        for idx in chosen_indices:
            cid_a, cid_b, tier, subtype = picked_by_idx[idx]
            while True:
                qid = f"{rng.getrandbits(24):06x}"
                if qid not in used_qids:
                    used_qids.add(qid)
                    break
            swapped = rng.random() < 0.5
            drawn.append((qid, cid_a, cid_b, ps, cls, tier, subtype, swapped))

    needed_cids = {cid for _, a, b, _, _, _, _, _ in drawn for cid in (a, b)}
    papers_sub = _fetch_paper_records(con, needed_cids) if needed_cids else {}

    sample_path = output_dir / "judge_sample.jsonl"
    key_path = output_dir / "judge_sample_key.tsv"
    with sample_path.open("w", encoding="utf-8") as fj, key_path.open("w", encoding="utf-8") as fk:
        fk.write("qid\tpair_id\tpass\tcls\ttier\tsubtype\tswapped\n")
        for qid, cid_a, cid_b, ps, cls, tier, subtype, swapped in drawn:
            rec_a = _judge_record(papers_sub[cid_a])
            rec_b = _judge_record(papers_sub[cid_b])
            ra, rb = (rec_b, rec_a) if swapped else (rec_a, rec_b)
            fj.write(json.dumps({"qid": qid, "a": ra, "b": rb}, ensure_ascii=False) + "\n")
            pid = f"{cid_a}-{cid_b}"
            fk.write(f"{qid}\t{pid}\t{ps}\t{cls}\t{tier}\t{subtype}\t{int(swapped)}\n")

    return stratum_summary


def _build_counts_from_db(
    con: duckdb.DuckDBPyConnection,
    build_id: int,
    rule_version: str,
    input_counts: Mapping[str, int],
    pass_stats: Mapping[str, Any],
    p5_lsh_filtered: int,
    closure_stats: Mapping[str, Any],
    flag_counts: Mapping[str, Any],
    judge_summary: Mapping[str, dict[str, int]],
) -> tuple[dict[str, Any], int]:
    """Compute ``counts.json`` aggregates directly in DuckDB over ``scored_pairs`` and links."""
    total_pairs = _fetch_int(con, "SELECT COUNT(*) FROM scored_pairs")
    by_pass_cls = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT 'P' || primary_pass || ':' || cls, COUNT(*) "
            "FROM scored_pairs GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    by_tier_pairs = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT tier, COUNT(*) FROM scored_pairs GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    papers_by_pass = {
        str(k): int(v)
        for k, v in con.execute("""
            SELECT 'P' || primary_pass, COUNT(DISTINCT cid)
            FROM (
                SELECT primary_pass, cid_a AS cid FROM scored_pairs
                UNION ALL
                SELECT primary_pass, cid_b AS cid FROM scored_pairs
            )
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    }
    papers_by_tier = {
        str(k): int(v)
        for k, v in con.execute("""
            SELECT tier, COUNT(DISTINCT cid)
            FROM (
                SELECT tier, cid_a AS cid FROM scored_pairs
                UNION ALL
                SELECT tier, cid_b AS cid FROM scored_pairs
            )
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    }

    oa_only_pairs = _fetch_int(con, "SELECT COUNT(*) FROM scored_pairs WHERE only_via_openalex")
    oa_only_papers = _fetch_int(
        con,
        """
        SELECT COUNT(DISTINCT cid) FROM (
            SELECT cid_a AS cid FROM scored_pairs WHERE only_via_openalex
            UNION ALL
            SELECT cid_b AS cid FROM scored_pairs WHERE only_via_openalex
        )
        """,
    )
    oa_only_by_cls = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT cls, COUNT(*) FROM scored_pairs WHERE only_via_openalex GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    oa_only_by_mk_pair = {
        str(k): int(v)
        for k, v in con.execute("""
            WITH mks AS (
                SELECT
                    COALESCE(NULLIF(mk_a, ''), 'unknown') AS mka,
                    COALESCE(NULLIF(mk_b, ''), 'unknown') AS mkb
                FROM scored_pairs
                WHERE only_via_openalex
            )
            SELECT LEAST(mka, mkb) || '+' || GREATEST(mka, mkb), COUNT(*)
            FROM mks
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    }
    oa_only_by_mk_paper = {
        str(k): int(v)
        for k, v in con.execute("""
            SELECT mk, COUNT(DISTINCT cid)
            FROM (
                SELECT COALESCE(NULLIF(mk_a, ''), 'unknown') AS mk, cid_a AS cid
                FROM scored_pairs WHERE only_via_openalex
                UNION ALL
                SELECT COALESCE(NULLIF(mk_b, ''), 'unknown') AS mk, cid_b AS cid
                FROM scored_pairs WHERE only_via_openalex
            )
            GROUP BY 1 ORDER BY 1
        """).fetchall()
    }

    pass_stats_out = dict(pass_stats)
    pass_stats_out["P5"] = {**pass_stats_out["P5"], "filtered_lsh_non_matches": p5_lsh_filtered}

    links_rows = _fetch_int(con, "SELECT COUNT(*) FROM out_paper_links")
    link_by_rel = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT relation, COUNT(*) FROM out_paper_links GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    link_by_sub = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT relation || ':' || subtype, COUNT(*) FROM out_paper_links GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    link_by_tier = {
        str(k): int(v)
        for k, v in con.execute(
            "SELECT tier, COUNT(*) FROM out_paper_links GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }

    counts = {
        "build_id": build_id,
        "rule_version": rule_version,
        "input_counts": dict(input_counts),
        "pass_stats": pass_stats_out,
        "dedup_pairs": {
            "total": total_pairs,
            "by_pass_cls": by_pass_cls,
            "by_tier_pairs": by_tier_pairs,
            "papers_by_pass": papers_by_pass,
            "papers_by_tier": papers_by_tier,
        },
        "only_via_openalex": {
            "total_pairs": oa_only_pairs,
            "total_papers": oa_only_papers,
            "by_cls": oa_only_by_cls,
            "by_match_key_pair": oa_only_by_mk_pair,
            "by_match_key_papers": oa_only_by_mk_paper,
        },
        "groups": dict(closure_stats),
        "links": {
            "bidirectional_rows": links_rows,
            "unique_pairs": links_rows // 2,
            "by_relation_rows": link_by_rel,
            "by_subtype_rows": link_by_sub,
            "by_tier_rows": link_by_tier,
        },
        "flags": dict(flag_counts),
        "judge_sample": dict(judge_summary),
    }
    return counts, links_rows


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


# The gate mutates scored_pairs. Persist its original state and just the tables
# needed for review, exclusions, closure and flags, never SQL or a live database.
_REVIEW_TABLES = (
    "scored_pairs",
    "pair_series",
    "candidate_papers_raw",
    "papers_norm",
    "generic_titles",
)


def _review_context(options: DetectOptions) -> dict[str, Any]:
    return {
        "manifest_sha256": options.manifest_sha256,
        "rule_version": options.rule_version,
        "sample_seed": options.sample_seed,
        "duckdb": duckdb.__version__,
        "detector_sha256": _file_sha256(pathlib.Path(__file__)),
        "rules_sha256": _file_sha256(pathlib.Path(rules.__file__)),
        "prior_items": [_file_sha256(p) for p in options.prior_items],
        "exclusions": _file_sha256(options.release_exclusions)
        if options.release_exclusions
        else None,
    }


def _save_review(
    con: duckdb.DuckDBPyConnection,
    root: pathlib.Path,
    options: DetectOptions,
    stats: dict[str, Any],
) -> str:
    hashes: dict[str, str] = {}
    for table in _REVIEW_TABLES:
        path = root / f"{table}.parquet"
        con.execute(f"COPY {table} TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(path)])
        hashes[table] = _file_sha256(path)
    body = json.dumps(
        {"context": _review_context(options), "sha256": hashes, "stats": stats}
    ).encode()
    receipt = root / "receipt.json"
    receipt.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def _restore_review(
    con: duckdb.DuckDBPyConnection, root: pathlib.Path, options: DetectOptions, pin: str
) -> dict[str, Any]:
    try:
        body = (root / "receipt.json").read_bytes()
        if hashlib.sha256(body).hexdigest() != pin.lower():
            raise DetectionRefused("Checkpoint receipt SHA-256 mismatch")
        receipt = json.loads(body)
        if receipt["context"] != _review_context(options):
            raise DetectionRefused("Checkpoint inputs, rules or review exclusions changed")
        for table in _REVIEW_TABLES:
            path = root / f"{table}.parquet"
            if path.is_symlink() or _file_sha256(path) != receipt["sha256"][table]:
                raise DetectionRefused(f"Checkpoint SHA-256 mismatch for {table}")
            con.execute(f"CREATE TEMP TABLE {table} AS FROM read_parquet(?)", [str(path)])
        con.execute("CREATE TEMP TABLE candidate_ids AS SELECT corpusid FROM candidate_papers_raw")
        return cast(dict[str, Any], receipt["stats"])
    except (OSError, KeyError, ValueError, TypeError, duckdb.InvalidInputException) as exc:
        raise DetectionRefused(f"Invalid review checkpoint: {exc}") from exc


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

    checkpoint = options.checkpoint_dir
    checkpoint_pin = options.checkpoint_sha256
    if checkpoint_pin is not None and checkpoint is None:
        raise DetectionRefused("--checkpoint-sha256 requires --checkpoint-dir")
    if checkpoint is not None:
        if (
            options.max_papers_parts is not None
            or options.check_sample
            or not options.manifest_sha256
        ):
            raise DetectionRefused(
                "Review checkpoints require full detection with --manifest-sha256"
            )
        if (
            options.output_dir is None
            or checkpoint.resolve().is_relative_to(options.output_dir.resolve())
            or options.output_dir.resolve().is_relative_to(checkpoint.resolve())
        ):
            raise DetectionRefused("Use separate checkpoint and output directories")
        if checkpoint.resolve().is_relative_to(options.input_dir.resolve()):
            raise DetectionRefused("Keep review checkpoints outside the input directory")
        if checkpoint_pin is None and checkpoint.exists():
            raise DetectionRefused("Choose a new --checkpoint-dir or pin its --checkpoint-sha256")
    progress = options.progress
    started = time.perf_counter()
    phases: dict[str, float] = {}
    phase_peak_rss_mb: dict[str, float] = {}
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

    def _record_phase_rss(name: str) -> None:
        phase_peak_rss_mb[name] = round(_peak_rss_bytes() / 2**20, 2)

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

        if progress:
            progress("verify_export", None, None)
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
        _record_phase_rss("verify_export")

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

        if checkpoint and checkpoint_pin:
            t0 = time.perf_counter()
            stats = _restore_review(con, checkpoint, options, checkpoint_pin)
            input_counts = stats["input_counts"]
            pass_stats = stats["pass_stats"]
            scored_pairs_count = _fetch_int(con, "SELECT count(*) FROM scored_pairs")
            p5_lsh_filtered = int(stats["filtered"])
            guard.report.update(
                candidate_papers=_fetch_int(con, "SELECT count(*) FROM candidate_ids"),
                candidate_pairs=stats["pairs"],
                candidate_pair_bound=stats["bound"],
            )
            stage_workers_used = 0
            phases["restore_checkpoint"] = round(time.perf_counter() - t0, 3)
            _sample_spill()
            _record_phase_rss("restore_checkpoint")
        else:
            if checkpoint:
                try:
                    checkpoint.mkdir(mode=0o700, parents=True, exist_ok=False)
                except OSError as exc:
                    raise DetectionRefused(f"Cannot create review checkpoint: {exc}") from exc
            if progress:
                progress("prepare_export", None, None)
            t0 = time.perf_counter()
            try:
                input_counts = stage_papers(
                    con,
                    options.input_dir,
                    guard,
                    selected_files=selected_files,
                    subset_mode=subset_mode,
                    stage_workers=options.stage_workers,
                    threads=threads,
                    temp_dir=duck_temp_path,
                    check_sample=options.check_sample,
                    progress=progress,
                )
            except ValueError as exc:
                raise DetectionRefused(f"Invalid duplicate export: {exc}") from exc
            stage_workers_used = int(guard.report.get("stage_workers", 1))
            phases["stage_papers"] = round(time.perf_counter() - t0, 3)
            _sample_spill()
            _record_phase_rss("stage_papers")

            t0 = time.perf_counter()
            pass_stats = _stage_passes(
                con,
                guard,
                title_gate=True,
                streaming=True,
                progress=progress,
                scratch=duck_temp_path,
            )
            con.execute("DROP TABLE p5_keys")
            phases["blocking_passes"] = round(time.perf_counter() - t0, 3)
            _sample_spill()
            _record_phase_rss("blocking_passes")

            if progress:
                progress("candidate_records", None, None)
            t0 = time.perf_counter()
            _materialize_candidate_papers(con, guard)
            phases["candidate_records"] = round(time.perf_counter() - t0, 3)
            _sample_spill()
            _record_phase_rss("candidate_records")

            if progress:
                progress("score_candidates", None, None)
            t0 = time.perf_counter()
            scored_pairs_count, p5_lsh_filtered = _score_candidates_streaming(con, guard, progress)
            p5_lsh_filtered += int(guard.report.get("p5_title_misses", 0))
            phases["score_candidates"] = round(time.perf_counter() - t0, 3)
            _sample_spill()
            _record_phase_rss("score_candidates")

            if progress and duck_temp_path:
                _checkpoint(
                    con,
                    progress,
                    duck_temp_path,
                    "scored",
                    scored_pairs_count,
                    "SELECT * FROM scored_pairs",
                )
            if checkpoint:
                t0 = time.perf_counter()
                checkpoint_pin = _save_review(
                    con,
                    checkpoint,
                    options,
                    {
                        "input_counts": input_counts,
                        "pass_stats": pass_stats,
                        "filtered": p5_lsh_filtered,
                        "pairs": guard.report["candidate_pairs"],
                        "bound": guard.report["candidate_pair_bound"],
                    },
                )
                phases["save_checkpoint"] = round(time.perf_counter() - t0, 3)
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
            worker_rss = max(
                _worker_peak_rss_bytes(),
                int(guard.report.get("worker_peak_rss_bytes", 0)),
            )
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
                    scored_pairs=scored_pairs_count,
                    p5_lsh_filtered=p5_lsh_filtered,
                ),
                subset=subset_info,
                stage_workers=stage_workers_used,
                phase_peak_rss_mb=phase_peak_rss_mb,
                worker_peak_rss_bytes=worker_rss,
            )
            return DetectResult(
                export_id=str(export["export_id"]),
                rule_version=options.rule_version,
                check_sample=True,
                subset_mode=subset_mode,
                papers_parts_used=papers_parts_used,
                papers_parts_total=papers_parts_total,
                papers=subset_papers,
                scored_pairs=scored_pairs_count,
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

        if progress:
            progress("quality_gate", None, None)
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
            gate = _run_quality_gate_streaming(con, gate_config, guard, room)
        except (ValueError, OSError) as exc:
            raise DetectionRefused(f"Quality gate failed: {exc}") from exc
        phases["quality_gate"] = round(time.perf_counter() - t0, 3)
        _sample_spill()
        _record_phase_rss("quality_gate")

        if progress:
            progress("closure", None, None)
        t0 = time.perf_counter()
        closure_stats = _build_groups_and_links_streaming(
            con=con,
            prev_keeps=prev_keeps,
            rule_version=options.rule_version,
            build_id=build_id,
        )
        release_mode = bool(
            options.manifest_sha256 is not None
            and options.release_exclusions is not None
            and options.judgments is not None
            and options.human_answers is not None
            and not subset_mode
            and not options.check_sample
        )
        if release_mode:
            hidden_cur = con.execute(
                "SELECT corpusid, record_keep FROM out_paper_groups "
                "WHERE is_hidden ORDER BY corpusid"
            )

            def _iter_hidden() -> Generator[tuple[int, int], None, None]:
                while hbatch := hidden_cur.fetchmany(LOAD_BATCH):
                    for cid_h, rk_h in hbatch:
                        yield int(cid_h), int(rk_h)

            gate["final_audit"] = final_audit_streaming(
                _iter_hidden(),
                lambda cids: _fetch_paper_records(con, cids),
                gate_config,
            )
        phases["closure"] = round(time.perf_counter() - t0, 3)
        _sample_spill()
        _record_phase_rss("closure")

        if progress:
            progress("write_outputs", None, None)
        t0 = time.perf_counter()
        con.execute(
            f"""
            COPY (
                SELECT
                    cid_a, cid_b, primary_pass, passes_mask,
                    found_p1, found_p2, found_p3, found_p4, found_p5,
                    only_via_openalex, mk_a, mk_b,
                    cls, tier, subtype, evidence, hide_candidate,
                    tdist, jacc, ygap,
                    doi_same, doi_conflict, pub_doi_conflict,
                    series_conflict, front_matter,
                    ?::VARCHAR AS rule_version, ?::UINTEGER AS build_id
                FROM scored_pairs
                ORDER BY pos
            ) TO '{sql_quote_path(work_output_dir / "pairs_all.parquet")}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [options.rule_version, build_id],
        )

        con.execute(
            f"""
            COPY (SELECT * FROM out_paper_groups ORDER BY corpusid)
            TO '{sql_quote_path(work_output_dir / "paper_groups.parquet")}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        con.execute(
            f"""
            COPY out_paper_links
            TO '{sql_quote_path(work_output_dir / "paper_links.parquet")}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        _stage_flags_from_db(con, options.rule_version, build_id)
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

        judge_summary = _write_judge_sample_streaming(con, work_output_dir, options.sample_seed)
        counts, paper_links_count = _build_counts_from_db(
            con=con,
            build_id=build_id,
            rule_version=options.rule_version,
            input_counts=input_counts,
            pass_stats=pass_stats,
            p5_lsh_filtered=p5_lsh_filtered,
            closure_stats=closure_stats,
            flag_counts=flag_counts,
            judge_summary=judge_summary,
        )
        phases["write_outputs"] = round(time.perf_counter() - t0, 3)
        _sample_spill()
        _record_phase_rss("write_outputs")

        spill_end = _dir_bytes(duck_temp_path)
        spill_peak = max(spill_peak, spill_end)
        total_wall = round(time.perf_counter() - started, 3)
        phases["total"] = total_wall
        rss = _peak_rss_bytes()
        worker_rss = max(
            _worker_peak_rss_bytes(),
            int(guard.report.get("worker_peak_rss_bytes", 0)),
        )
        paper_groups_count = int(closure_stats["paper_groups_rows"])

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
                scored_pairs=scored_pairs_count,
                p5_lsh_filtered=p5_lsh_filtered,
                hidden_records=int(closure_stats["hidden_records"]),
                work_groups=int(closure_stats["work_groups"]),
                links_rows=paper_links_count,
                flags_rows=total_flags,
            ),
            subset=subset_info,
            stage_workers=stage_workers_used,
            phase_peak_rss_mb=phase_peak_rss_mb,
            worker_peak_rss_bytes=worker_rss,
        )

        output_sha256: dict[str, str] = {
            name: _file_sha256(work_output_dir / name)
            for name in (
                "pairs_all.parquet",
                "paper_groups.parquet",
                "paper_links.parquet",
                "paper_flags.parquet",
            )
        }
        final_items_path = work_output_dir / "final_items.json"
        if "final_audit" in gate and final_items_path.is_file():
            output_sha256["final_items.json"] = _file_sha256(final_items_path)

        strata_obj: object = gate.get("strata")
        any_stratum_passed = isinstance(strata_obj, Mapping) and any(
            isinstance(entry, Mapping) and cast(Mapping[str, object], entry).get("passed") is True
            for entry in cast(Mapping[str, object], strata_obj).values()
        )
        human_required = int(gate.get("human_required", 0))
        human_answered = int(gate.get("human_answered", 0))
        human_complete = human_required > 0 and human_answered == human_required

        export_summary = {k: v for k, v in export.items() if k != "selected_files"}
        counts["release_ready"] = bool(
            release_mode
            and not subset_mode
            and not options.check_sample
            and "final_audit" in gate
            and human_complete
            and any_stratum_passed
        )
        counts["output_sha256"] = output_sha256
        counts["export"] = export_summary
        counts["memory_preflight"] = guard.report
        counts["quality_gate"] = gate
        if checkpoint_pin:
            counts["checkpoint_sha256"] = checkpoint_pin
        counts["telemetry"] = telemetry.model_dump(mode="json")
        (work_output_dir / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")

        log.info(
            "[ok-dup-v2] build_id=%s rule_version=%s subset=%s workers=%s papers=%s pairs=%s "
            "groups_rows=%s links_rows=%s flags_rows=%s wall_s=%.2f rss_mib=%.1f spill_mib=%.1f",
            build_id,
            options.rule_version,
            subset_mode,
            stage_workers_used,
            subset_papers,
            scored_pairs_count,
            paper_groups_count,
            paper_links_count,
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
            scored_pairs=scored_pairs_count,
            filtered_lsh_non_matches=p5_lsh_filtered,
            paper_groups_rows=paper_groups_count,
            paper_links_rows=paper_links_count,
            paper_flags_rows=total_flags,
            hidden_records=int(closure_stats["hidden_records"]),
            wall_seconds=total_wall,
            peak_rss_bytes=rss,
            duckdb_spill_peak_bytes=spill_peak,
            checkpoint_sha256=checkpoint_pin,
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
