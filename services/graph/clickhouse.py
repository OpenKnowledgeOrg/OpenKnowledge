"""Read-only ClickHouse subgraph loader for graph exploration.

Reads only ``papers_slim``, ``citation_edges_out``, ``citation_edges_in`` and ``applied``.
Abstracts and TLDRs are never present in these tables, keeping public labels safe.
"""

from __future__ import annotations

import asyncio
import json
import ssl
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal

import httpx
from pydantic import TypeAdapter, ValidationError

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.datasets import ReleaseId
from openknowledge_contracts.graph import Direction, GraphExploreRequest
from services.graph.explore import LoadedCitation, LoadedPaper, Subgraph

TIMEOUT_EXCEEDED = "159"
TOO_SLOW = "160"
MAX_QUERY_BYTES = 16 * 1024 * 1024
DEFAULT_QUERY_SECONDS = 8.0
RELEASE_TTL_SECONDS = 60.0
PEER_SAMPLE = 256
MAX_RANK_ROUNDS = 3

TABLES: tuple[str, ...] = ("citation_edges_in", "citation_edges_out", "papers_slim")

RELEASE_SQL = (
    "SELECT target, toString(argMax(release, applied_at)) AS release FROM applied "
    "WHERE (target, target_uuid) IN (SELECT name, uuid FROM system.tables "
    "WHERE database = currentDatabase() AND name IN ("
    + ", ".join(f"'{table}'" for table in TABLES)
    + ")) GROUP BY target"
)

METADATA_SQL = (
    "SELECT corpusid, title, year, venue, citationcount FROM papers_slim "
    "WHERE corpusid IN ids ORDER BY corpusid"
)

EDGES_SQL = (
    "SELECT citing, cited, max(isinfluential) AS isinfluential "
    "FROM citation_edges_out "
    "WHERE citing IN ids AND cited IN ids AND citing != cited "
    "GROUP BY citing, cited "
    "ORDER BY isinfluential DESC, citing, cited "
    "LIMIT {limit:UInt32}"
)

ATTACH_EDGES_SQL = (
    "SELECT citing, cited, max(isinfluential) AS isinfluential FROM ("
    "SELECT citing, cited, isinfluential FROM citation_edges_out "
    "WHERE citing IN candidates AND cited IN all_ids AND citing != cited "
    "UNION ALL "
    "SELECT citing, cited, isinfluential FROM citation_edges_in "
    "WHERE cited IN candidates AND citing IN existing AND citing != cited"
    ") GROUP BY citing, cited "
    "ORDER BY isinfluential DESC, citing, cited "
    "LIMIT {limit:UInt32}"
)

_RELEASE = TypeAdapter(ReleaseId)


class ClickHouseError(Exception):
    """Sanitized ClickHouse failure. Never includes upstream URLs or response bodies."""

    def __init__(self, message: str, *, status: int = 503, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def build_tls(ca_pem: str | None, *, url_scheme: str) -> ssl.SSLContext | None:
    if ca_pem is None:
        return None
    if url_scheme != "https":
        raise ValueError("CLICKHOUSE_CA_PEM requires an HTTPS CLICKHOUSE_URL")
    if "PRIVATE KEY" in ca_pem:
        raise ValueError("Only CA certificates belong in CLICKHOUSE_CA_PEM")
    try:
        return ssl.create_default_context(cadata=ca_pem)
    except (ssl.SSLError, ValueError):
        raise ValueError("Invalid CLICKHOUSE_CA_PEM") from None


def neighbors_sql(direction: Direction, mode: Literal["sample", "rank", "probe"] = "sample") -> str:
    """Probe for one live neighbor, sample peers by stable ID hash, or rank the frontier.

    Sample and rank can return IDs missing from papers_slim. Rank counts distinct frontier
    papers first, then citations in either direction with the sample.
    """
    branches: list[str] = []
    for way in ("out", "in") if direction == "both" else (direction,):
        key, neighbor = ("citing", "cited") if way == "out" else ("cited", "citing")
        branches.append(
            f"SELECT {neighbor} AS neighbor, {key} AS source, '{way}' AS kind "
            f"FROM citation_edges_{way} WHERE {key} IN frontier"
        )
    edges = " UNION ALL ".join(branches)
    candidates = f"SELECT DISTINCT neighbor FROM ({edges}) WHERE neighbor NOT IN visited"
    if mode == "probe":
        return f"SELECT corpusid FROM papers_slim WHERE corpusid IN ({candidates}) LIMIT 1"
    if mode == "sample":
        return candidates + " ORDER BY cityHash64(neighbor), neighbor LIMIT {limit:UInt32}"

    # Filter before grouping: a popular peer can have many citers outside this hop.
    return (
        f"WITH eligible AS ({candidates}) "
        "SELECT neighbor, countIf(kind = 'out') > 0 AS is_reference "
        f"FROM ({edges} "
        "UNION ALL SELECT cited, citing, 'peer_out' FROM citation_edges_out "
        "WHERE citing IN peers AND cited IN eligible AND citing != cited "
        "UNION ALL SELECT citing, cited, 'peer_in' FROM citation_edges_in "
        "WHERE cited IN peers AND citing IN eligible AND citing != cited) "
        "WHERE neighbor NOT IN visited GROUP BY neighbor "
        "ORDER BY uniqExactIf(source, kind IN ('out', 'in')) DESC, "
        "uniqExactIf(source, kind = 'peer_out') + uniqExactIf(source, kind = 'peer_in') DESC, "
        "cityHash64(neighbor), neighbor LIMIT {limit:UInt32} BY is_reference"
    )


@dataclass(frozen=True, slots=True)
class ClickHouseConfig:
    url: str
    user: str
    password: str
    database: str = "default"
    query_seconds: float = DEFAULT_QUERY_SECONDS
    max_response_bytes: int = MAX_QUERY_BYTES


class ClickHouseClient:
    """Minimal read-only ClickHouse HTTP client with bounded uncompressed payloads."""

    def __init__(self, config: ClickHouseConfig, client: httpx.AsyncClient) -> None:
        self._config = config
        self._client = client

    async def query(
        self,
        sql: str,
        parameters: Mapping[str, str] | None = None,
        tables: Mapping[str, Sequence[int]] | None = None,
        *,
        seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Run one read-only query.

        The server profile pins ``max_execution_time`` in readonly mode, so deadlines close the
        HTTP stream instead of overriding query settings.
        """
        params: dict[str, str] = {
            "database": self._config.database,
            "cancel_http_readonly_queries_on_client_close": "1",
            "wait_end_of_query": "1",
            "output_format_json_quote_64bit_integers": "0",
            **(parameters or {}),
        }
        query = f"{sql} FORMAT JSONEachRow"
        files = None
        if tables:
            params["query"] = query
            files = {
                name: (
                    f"{name}.tsv",
                    "".join(f"{value}\n" for value in ids).encode(),
                    "application/octet-stream",
                )
                for name, ids in tables.items()
            }
            params.update({f"{name}_structure": "id UInt64" for name in tables})
        limit = seconds if seconds is not None else self._config.query_seconds
        try:
            async with (
                asyncio.timeout(limit),
                self._client.stream(
                    "POST",
                    self._config.url,
                    params=params,
                    headers={"Accept-Encoding": "identity"},
                    auth=(self._config.user, self._config.password),
                    content=None if tables else query,
                    files=files,
                ) as response,
            ):
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ClickHouseError("Compressed ClickHouse response refused", status=503)
                chunks = bytearray()
                async for chunk in response.aiter_raw():
                    if len(chunks) + len(chunk) > self._config.max_response_bytes:
                        raise ClickHouseError("ClickHouse response exceeded limit", status=503)
                    chunks.extend(chunk)
                status = response.status_code
                code = response.headers.get("X-ClickHouse-Exception-Code")
        except TimeoutError:
            raise ClickHouseError(
                "ClickHouse query timed out", status=504, code=TIMEOUT_EXCEEDED
            ) from None
        except httpx.TimeoutException:
            raise ClickHouseError("ClickHouse query timed out", status=504) from None
        except httpx.HTTPError:
            raise ClickHouseError("ClickHouse unavailable", status=503) from None

        if status != 200:
            if code in {TIMEOUT_EXCEEDED, TOO_SLOW} or status == 504:
                raise ClickHouseError("ClickHouse query timed out", status=504, code=code)
            raise ClickHouseError("ClickHouse rejected query", status=503, code=code)
        try:
            # Split explicitly on LF: ClickHouse emits literal U+0085 inside JSON strings, which
            # Python's str.splitlines() treats as a line boundary.
            text = chunks.decode("utf-8")
            rows = [json.loads(line) for line in text.split("\n") if line]
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ClickHouseError("Invalid ClickHouse response", status=503) from None
        if any(not isinstance(row, dict) for row in rows):
            raise ClickHouseError("Invalid ClickHouse row shape", status=503)
        return rows


class ClickHouseSubgraphLoader:
    """Implements ``SubgraphLoader`` over ClickHouse ``papers_slim`` and ``citation_edges_*``."""

    def __init__(
        self, client: ClickHouseClient, *, release_ttl_seconds: float = RELEASE_TTL_SECONDS
    ) -> None:
        self._db = client
        self._release_ttl = release_ttl_seconds
        self._releases_expires = 0.0
        self._releases: dict[str, str | None] = dict.fromkeys(TABLES)
        self._release_lock = asyncio.Lock()

    async def releases(self) -> dict[str, str | None]:
        async with self._release_lock:
            if monotonic() >= self._releases_expires:
                rows = await self._db.query(RELEASE_SQL)
                found: dict[str, str | None] = dict.fromkeys(TABLES)
                for row in rows:
                    target = row.get("target")
                    if not isinstance(target, str) or target not in found:
                        continue
                    try:
                        found[target] = _RELEASE.validate_python(row.get("release"), strict=True)
                    except ValidationError:
                        raise ClickHouseError("Invalid release metadata", status=503) from None
                self._releases = found
                self._releases_expires = monotonic() + self._release_ttl
            return dict(self._releases)

    async def load(self, request: GraphExploreRequest) -> Subgraph:
        releases = await self.releases()
        seed_ints = [int(seed) for seed in request.seeds]
        seed_rows = await self._fetch_metadata(seed_ints)
        if not seed_rows:
            return Subgraph(papers=(), citations=(), releases=releases)

        # Only seeds present in papers_slim enter the graph, preserving contract invariants.
        metadata: dict[int, dict[str, Any]] = dict(seed_rows)
        visited: dict[int, int] = {seed: 0 for seed in seed_ints if seed in metadata}
        frontier = list(visited)
        nodes_truncated = False

        for hop in range(1, request.k + 1):
            if not frontier:
                break
            room = request.max_nodes - len(visited)
            # Even when room is 0 (e.g. seeds or an exact-fill hop filled max_nodes), probe for
            # one live unvisited neighbor so nodes_truncated is accurate.
            rows, nodes_truncated = await self._neighbors(
                request.direction, frontier, list(visited), room
            )
            if not rows:
                break
            next_frontier: list[int] = []
            for row in rows:
                cid = int(row["corpusid"])
                metadata[cid] = row
                visited[cid] = hop
                next_frontier.append(cid)
            frontier = next_frontier
            if nodes_truncated:
                break

        edges: tuple[LoadedCitation, ...] = ()
        edges_truncated = False
        if len(visited) > 1:
            # Always query max_edges + 1 (so max_edges=0 still probes whether edges were omitted).
            edge_rows = await self._db.query(
                EDGES_SQL,
                {"param_limit": str(request.max_edges + 1)},
                tables={"ids": list(visited)},
            )
            edges_truncated = len(edge_rows) > request.max_edges
            edges = tuple(
                LoadedCitation(
                    citing=str(int(row["citing"])),
                    cited=str(int(row["cited"])),
                    is_influential=bool(row["isinfluential"]),
                )
                for row in edge_rows[: request.max_edges]
            )

        papers = tuple(_loaded_paper(cid, hop, metadata[cid]) for cid, hop in visited.items())
        return Subgraph(
            papers=papers,
            citations=edges,
            releases=releases,
            nodes_truncated=nodes_truncated,
            edges_truncated=edges_truncated,
        )

    async def _neighbors(
        self, direction: Direction, frontier: list[int], visited: list[int], room: int
    ) -> tuple[list[dict[str, Any]], bool]:
        tables = {"frontier": frontier, "visited": visited}
        if not room:
            probe = await self._db.query(neighbors_sql(direction, "probe"), tables=tables)
            return [], bool(probe)
        limit = max(PEER_SAMPLE, room + 1)
        sample = await self._db.query(
            neighbors_sql(direction), {"param_limit": str(limit)}, tables=tables
        )
        candidates = [int(row["neighbor"]) for row in sample]
        if len(candidates) <= room:
            return list((await self._fetch_metadata(candidates)).values()), False

        # LIMIT BY keeps enough of each kind even when all references rank below the citers.
        tables["peers"] = candidates[:PEER_SAMPLE]
        metadata: dict[int, dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        for _ in range(MAX_RANK_ROUNDS):
            ranked = await self._db.query(
                neighbors_sql(direction, "rank"), {"param_limit": str(limit)}, tables=tables
            )
            ids = [int(row["neighbor"]) for row in ranked]
            metadata.update(await self._fetch_metadata([cid for cid in ids if cid not in metadata]))
            refs = [int(row["neighbor"]) for row in ranked if row["is_reference"]]
            live_refs = [cid for cid in refs if cid in metadata]
            live = [cid for cid in ids if cid in metadata]
            order = dict.fromkeys(live_refs[: room // 2] + live)
            rows = [metadata[cid] for cid in list(order)[:room]]

            # A full page may hide more live papers of that kind behind tombstones.
            if len(refs) < limit and len(ids) - len(refs) < limit:
                return rows, len(live) > room
            # Only the first limit rows are guaranteed to be in global rank order.
            enough_refs = len(refs) < limit or len(live_refs) >= room // 2
            if (
                len(live) > room
                and enough_refs
                and sum(cid in metadata for cid in ids[:limit]) >= room
            ):
                return rows, True
            visited.extend(cid for cid in ids if cid not in metadata)
        return rows, True

    async def attach(
        self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[CorpusId]
    ) -> Subgraph:
        if not candidates:
            return Subgraph(papers=(), citations=())
        existing_ids = {int(paper.id) for paper in subgraph.papers}
        candidate_ints = list(
            dict.fromkeys(int(cid) for cid in candidates if int(cid) not in existing_ids)
        )
        if not candidate_ints:
            return Subgraph(papers=(), citations=())
        meta = await self._fetch_metadata(candidate_ints)
        live = [cid for cid in candidate_ints if cid in meta]
        if not live:
            return Subgraph(papers=(), citations=())

        # Select only the candidates that fit within max_nodes before loading their edges, so
        # discarded candidates never displace edges belonging to retained papers.
        node_room = max(0, request.max_nodes - len(subgraph.papers))
        nodes_truncated = len(live) > node_room
        kept = live[:node_room]
        if not kept:
            return Subgraph(papers=(), citations=(), nodes_truncated=nodes_truncated)

        edge_room = max(0, request.max_edges - len(subgraph.citations))
        all_ids = sorted(existing_ids | set(kept))
        edge_rows = await self._db.query(
            ATTACH_EDGES_SQL,
            {"param_limit": str(edge_room + 1)},
            tables={
                "candidates": kept,
                "existing": sorted(existing_ids),
                "all_ids": all_ids,
            },
        )
        edges_truncated = len(edge_rows) > edge_room
        edges = tuple(
            LoadedCitation(
                citing=str(int(row["citing"])),
                cited=str(int(row["cited"])),
                is_influential=bool(row["isinfluential"]),
            )
            for row in edge_rows[:edge_room]
        )
        papers = tuple(_loaded_paper(cid, 1, meta[cid]) for cid in kept)
        return Subgraph(
            papers=papers,
            citations=edges,
            nodes_truncated=nodes_truncated,
            edges_truncated=edges_truncated,
        )

    async def _fetch_metadata(self, ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        rows = await self._db.query(METADATA_SQL, tables={"ids": ids})
        return {int(row["corpusid"]): row for row in rows}


def _loaded_paper(corpusid: int, hop: int, row: Mapping[str, Any]) -> LoadedPaper:
    raw_year = row.get("year")
    year = (
        int(raw_year)
        if isinstance(raw_year, int) and not isinstance(raw_year, bool) and 0 <= raw_year <= 9999
        else None
    )
    raw_count = row.get("citationcount")
    citation_count = (
        int(raw_count)
        if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0
        else None
    )
    title = row.get("title")
    venue = row.get("venue")
    return LoadedPaper(
        id=str(corpusid),
        hop=hop,
        title=title if isinstance(title, str) else None,
        year=year,
        venue=venue if isinstance(venue, str) else None,
        citation_count=citation_count,
    )
