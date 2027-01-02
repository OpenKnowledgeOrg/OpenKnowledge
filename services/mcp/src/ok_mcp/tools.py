"""Small, paged views of the private paper API."""

import logging
import re
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from time import monotonic
from typing import Annotated, Literal
from urllib.parse import quote, urlencode

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, WithJsonSchema
from starlette.concurrency import run_in_threadpool

from ok_mcp.graph import ClusterPage, GraphCache, Overview, cluster_page, prepare
from ok_mcp.limits import ToolLimiter
from ok_mcp.models import Batch, Checked, Citation, Page, Record, fit, public
from ok_mcp.settings import Settings
from ok_mcp.upstream import explore, search
from openknowledge_contracts.api import (
    MAX_PAGE,
    CorpusId,
    Flow,
    PaperLookup,
    RankedSearchResponse,
    SearchRequest,
    SearchResponse,
)
from openknowledge_contracts.graph import MAX_HOPS, MAX_LAYERS, Direction, GraphExploreRequest
from openknowledge_contracts.resolve import (
    ARXIV,
    MAX_REFERENCES,
    Reference,
    Resolution,
    ResolveRequest,
    ResolveResponse,
)

_APP = "https://app.openknowledgehub.app/"
_WINDOW = 200
# Match the minimum title overlap for candidates in services/search/resolve.py.
_SIMILAR = 0.7
_LOG = logging.getLogger("uvicorn.error")
# Expose the contract to clients but validate each element separately inside the tool.
Item = Annotated[JsonValue, WithJsonSchema(Reference.model_json_schema())]


@contextmanager
def _call(name: str) -> Generator[None]:
    start = monotonic()
    outcome = "cancelled"
    try:
        yield
        outcome = "ok"
    except ToolError as exc:
        outcome = str(exc).partition(":")[0]
        raise
    except ValidationError:
        outcome = "invalid_parameter"
        if name == "explore_graph":
            raise ToolError(
                "invalid_parameter: supply distinct Corpus IDs, at most max_nodes seeds."
            ) from None
        raise ToolError(
            "invalid_parameter: check identifiers, query length and filter ranges."
        ) from None
    except Exception:
        outcome = "internal_error"
        raise ToolError("internal_error: could not complete the request.") from None
    finally:
        _LOG.info("tool=%s outcome=%s elapsed_ms=%d", name, outcome, (monotonic() - start) * 1000)


def _fingerprint(req: SearchRequest, response: RankedSearchResponse) -> str:
    fields = req.model_dump_json(exclude={"offset", "limit"})
    key = f"{fields}|{response.meta.snapshot}|{response.ranking}"
    return sha256(key.encode()).hexdigest()[:16]


def _page(
    req: SearchRequest,
    response: RankedSearchResponse,
    preview: bool,
    cap: int,
    hidden: frozenset[str],
    cursor: str | None,
) -> ToolResult:
    meta = response.meta
    key = _fingerprint(req, response)
    if cursor and cursor != f"{req.offset}.{key}":
        raise ToolError("invalid_cursor: query, index or ranking changed. Restart the search.")
    params = req.model_dump(exclude={"limit"}, exclude_none=True)
    if req.open_access is not None:
        params["open_access"] = str(req.open_access).lower()
    page = Page(
        query=req.q,
        flow=req.flow,
        interpretation=meta.interpretation,
        preview=preview,
        total=meta.total,
        total_relation=meta.total_relation,
        snapshot=meta.snapshot,
        rerun_url=f"{_APP}#{urlencode(params)}",
        papers=[public(paper, hidden) for paper in response.data],
    )
    while True:
        end = req.offset + len(page.papers)
        more = page.truncated_for_size or meta.next_offset is not None
        page.window_exhausted = more and end >= _WINDOW
        page.next_cursor = f"{end}.{key}" if more and not preview and end < _WINDOW else None
        if result := fit(page, cap):
            return result
        if len(page.papers) <= 1:
            raise ToolError("response_too_large: one search hit or the query exceeds the limit.")
        page.papers.pop()
        page.truncated_for_size = True


def _words(title: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", title)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).casefold()
    return re.findall(r"\w+", plain)


def _check(i: int, ref: Reference, answer: Resolution, hidden: frozenset[str]) -> Checked:
    papers = [public(p, hidden) for p in answer.papers]
    item = Checked(
        index=i, status=answer.status, matched_by=answer.by, papers=papers, match_confidence="none"
    )
    notes: list[str] = []
    if answer.status == "not_checked":
        item.match_confidence = "unknown"
    elif answer.status == "uncertain":
        item.match_confidence = "low"
        if len(papers) > 1:
            notes.append("Several possible papers. Check the identifiers and title before citing.")
        elif ref.doi or ref.arxiv:
            notes.append("The supplied identifiers did not establish a match. Check the candidate.")
    elif answer.by == "title":
        item.match_confidence = "medium"
    elif answer.by:
        item.match_confidence = "high"
        if ref.title:
            given, found = _words(ref.title), _words(papers[0].title or "")
            left, right = set(given), set(found)
            if not given or not found:
                notes.append("Could not compare the supplied title with the indexed title.")
            elif len(left & right) / len(left | right) < _SIMILAR:
                item.status = "uncertain"
                item.match_confidence = "low"
                notes.append("The identifier appears to belong to another paper. Check the title.")
            elif given != found:
                notes.append("The titles are similar but differ. Check the wording before citing.")
    if answer.status == "matched":
        ids = papers[0].ids
        if ref.doi and not ids.doi:
            notes.append("The index has no DOI for this paper. The supplied DOI is unverified.")
        if ref.arxiv and not ids.arxiv:
            notes.append("The index has no arXiv ID for this paper. The supplied ID is unverified.")
        if notes and item.match_confidence == "high":
            item.match_confidence = "medium"
    item.note = " ".join(notes) or None
    return item


def register_tools(mcp: FastMCP, config: Settings) -> None:
    limiter = ToolLimiter()
    hidden = config.ok_hidden_author_ids or frozenset()
    # FastMCP attaches server name and version under _meta after the tool returns.
    cap = config.ok_mcp_max_response_bytes - 256

    @mcp.tool(output_schema=Page.model_json_schema())
    async def search_papers(
        query: Annotated[str, Field(min_length=1, max_length=500)],
        flow: Flow = "paper",
        year_from: Annotated[int | None, Field(ge=1000, le=9999)] = None,
        year_to: Annotated[int | None, Field(ge=1000, le=9999)] = None,
        open_access: bool | None = None,
        citation_min: int | None = None,
        citation_max: int | None = None,
        sort: Literal["relevance", "year_desc", "citations_desc"] = "relevance",
        preview: bool = False,
        limit: Annotated[int, Field(ge=1, le=MAX_PAGE)] = 10,
        cursor: str | None = None,
    ) -> ToolResult:
        """Find a paper by title or identifier, or use flow=topic for literature search.

        Preview returns a count and up to three hits. Otherwise reuse next_cursor with the
        same query and inclusive filters for up to 200 hits. total_relation=gte is a lower
        bound. Semantic Scholar (s2) supplies the first five authors, citation_count (citing
        papers), reference_count (outgoing references), open_access and release. Snapshot is
        the search index. Null retracted means unknown.
        """
        with _call("search_papers"):
            offset = 0
            if cursor is not None:
                if preview or not re.fullmatch(r"[1-9][0-9]{0,2}\.[0-9a-f]{16}", cursor):
                    raise ToolError("invalid_cursor: use next_cursor without preview.")
                offset = int(cursor.split(".")[0])
                if offset >= _WINDOW:
                    raise ToolError("invalid_cursor: outside the first 200 results.")
            req = SearchRequest(
                q=query,
                flow=flow,
                offset=offset,
                limit=3 if preview else min(limit, _WINDOW - offset),
                year_from=year_from,
                year_to=year_to,
                open_access=open_access,
                citation_min=citation_min,
                citation_max=citation_max,
                sort=sort,
            )
            with limiter.hold(1 if preview else 2):
                response = await search(config, "", RankedSearchResponse, req)
            return _page(req, response, preview, cap, hidden, cursor)

    @mcp.tool(output_schema=Record.model_json_schema())
    async def get_paper(id: Annotated[str, Field(min_length=1, max_length=256)]) -> ToolResult:
        """Look up a Corpus ID, DOI, arXiv ID or pmid:12345. Check identifier_match_note.

        Semantic Scholar supplies citation_count (citing papers), reference_count (outgoing
        references), open_access and release. Citation sentences are unavailable. Null
        retracted means unknown. Citation authors may be limited, compare author_count.
        """
        with _call("get_paper"), limiter.hold(1):
            value = id.strip()
            lookup = None
            if value.isascii() and value.isdigit():
                corpus_id = TypeAdapter(CorpusId).validate_python(value)
            else:
                q = f"arxiv:{value}" if ARXIV.fullmatch(value) else value
                lookup = await search(config, "", SearchResponse, SearchRequest(q=q, limit=1))
                if lookup.meta.interpretation not in {"DOI", "ArXiv", "PubMed", "corpusid"}:
                    raise ToolError("invalid_parameter: use search_papers for titles.")
                if not lookup.data:
                    raise ToolError("paper_not_found: no matching identifier.")
                corpus_id = lookup.data[0].id
            detail = (await search(config, f"/{corpus_id}", PaperLookup)).data
            if detail is None:
                raise ToolError("paper_not_found: no matching record.")
            if detail.id != corpus_id or (lookup and lookup.meta.snapshot != detail.snapshot):
                raise ToolError("upstream_unavailable: inconsistent search results, retry.")
            citation = None
            if detail.citation:
                citation = Citation.model_validate(detail.citation, from_attributes=True)
                if citation.author_ids:
                    citation.author_ids = [None if a in hidden else a for a in citation.author_ids]
            ids = detail.ids
            record = Record(
                **public(detail, hidden).model_dump(),
                snapshot=detail.snapshot,
                citation=citation,
                openknowledge_url=f"{_APP}#paper={corpus_id}",
                doi_url=f"https://doi.org/{quote(ids.doi)}" if ids.doi else None,
                arxiv_url=f"https://arxiv.org/abs/{quote(ids.arxiv)}" if ids.arxiv else None,
                pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{quote(ids.pmid)}/"
                if ids.pmid
                else None,
            )
            if lookup and lookup.meta.total > 1:
                record.identifier_match_note = (
                    "Identifier matches several papers. Showing the top hit."
                )
            if result := fit(record, cap):
                return result
            raise ToolError("response_too_large: use search_papers for compact metadata.")

    @mcp.tool(output_schema=Batch.model_json_schema())
    async def resolve_references(
        references: Annotated[list[Item], Field(min_length=1, max_length=MAX_REFERENCES)],
    ) -> ToolResult:
        """Check up to 25 structured references, in order. Supply DOI, arXiv ID or title.

        Start with 10 references per call. Larger batches may exceed the response limit.
        Include title even with an identifier to catch conflicts. A title match also needs
        year and first author's family name. High confidence indicates an identifier match.
        Medium indicates a title match or a detail to check. Read the notes before citing.
        A missing result does not prove fabrication.
        Semantic Scholar supplies citation and reference counts and open access. Null retracted
        means unknown.
        """
        with _call("resolve_references"):
            valid: dict[int, Reference] = {}
            items: list[Checked] = []
            for i, raw in enumerate(references):
                items.append(Checked(index=i, status="invalid", match_confidence="none", papers=[]))
                try:
                    valid[i] = Reference.model_validate(raw, strict=True)
                except ValidationError:
                    items[i].note = "Check fields and supply a valid DOI, arXiv ID or title."
            batch = Batch(snapshot=None, results=items)
            if valid:
                with limiter.hold(4):
                    response = await search(
                        config,
                        "/resolve",
                        ResolveResponse,
                        ResolveRequest(references=list(valid.values())),
                    )
                batch.snapshot = response.snapshot
                for (i, ref), answer in zip(valid.items(), response.data, strict=True):
                    batch.results[i] = _check(i, ref, answer, hidden)
            if result := fit(batch, cap):
                return result
            raise ToolError("response_too_large: split the batch into smaller groups.")

    if not config.ok_graph_url:
        return
    cache = GraphCache()

    @mcp.tool(output_schema=Overview.model_json_schema())
    async def explore_graph(
        seeds: Annotated[list[CorpusId], Field(min_length=1, max_length=10)],
        k: Annotated[int, Field(ge=1, le=MAX_HOPS)] = 2,
        layers: Annotated[int, Field(ge=1, le=MAX_LAYERS)] = 2,
        direction: Direction = "both",
        max_nodes: Annotated[int, Field(ge=1, le=2000)] = 500,
    ) -> ToolResult:
        """Map citations around distinct Corpus IDs from search_papers. Costs 10 units.

        Follow k hops out to references, in to citing papers, or both. Layers are a maximum.
        If nodes_truncated, hops kept only a subset. Its topics may not represent the full field.
        Seeds absent from seed_nodes were missing. If edges_truncated, counts of links and
        references within the graph are partial.
        Depth 0 is coarsest. Each layer has cluster IDs 0 to total_clusters minus one, largest
        first, even when only a sample fits. Use get_cluster with the handle, depth and ID.
        Labels and keyphrases come from titles. Top papers map IDs to the graph service's
        balanced OK-Score (0–5 ranking within this graph). Bridges map sibling IDs to counts
        of citations in either direction. A handle lasts at most ten minutes in this session.
        """
        with _call("explore_graph"):
            request = GraphExploreRequest(
                seeds=tuple(seeds),
                k=k,
                layers=layers,
                direction=direction,
                max_nodes=max_nodes,
                max_edges=10 * max_nodes,
            )
            with limiter.hold(10, graph=True) as token:
                graph = await explore(config, request)
                handle, data, result = await run_in_threadpool(prepare, request, graph, cap)
                cache.put(token, handle, data)
                return result

    @mcp.tool(output_schema=ClusterPage.model_json_schema())
    async def get_cluster(
        graph_handle: Annotated[str, Field(min_length=1, max_length=100)],
        cluster_id: Annotated[int, Field(ge=0)],
        depth: Annotated[int, Field(ge=0, lt=MAX_LAYERS)] = 0,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> ToolResult:
        """Read a cluster in graph rank order. Pass next_offset unchanged until null.

        child_ids lists up to ten largest subclusters at depth + 1. Each paper's cluster_path
        gives its cluster ID at every depth.
        cites samples outgoing Corpus IDs from this graph. Labels and titles may end in an
        ellipsis. Use get_paper for details. Top papers, bridges and keyphrases are samples.
        """
        with _call("get_cluster"):
            async with limiter.page() as token:
                data = cache.get(token, graph_handle)
                return await run_in_threadpool(
                    cluster_page, data, depth, cluster_id, offset, limit, cap
                )
