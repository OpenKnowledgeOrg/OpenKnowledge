"""Public metadata allowlist. Extra search fields stay private."""

from datetime import date
from typing import Literal

from fastmcp.tools import ToolResult
from mcp.types import CallToolResult
from pydantic import BaseModel

from openknowledge_contracts.api import Flow, Paper


class Identifiers(BaseModel):
    doi: str | None
    arxiv: str | None
    pmid: str | None


class Hit(BaseModel):
    id: str
    ids: Identifiers
    title: str | None
    authors: list[str | None] | None
    author_ids: list[str | None] | None
    author_count: int | None
    year: int | None
    venue: str | None
    citation_count: int | None
    reference_count: int | None
    open_access: bool | None
    retracted: bool | None
    source: str
    release: str | None
    licence: str | None


class Citation(BaseModel):
    authors: list[str | None]
    author_ids: list[str | None] | None
    journal: str | None
    volume: str | None
    pages: str | None
    publication_date: date | None
    publication_types: list[str]


def public(paper: Paper, hidden: frozenset[str]) -> Hit:
    hit = Hit.model_validate(paper, from_attributes=True)
    if hit.author_ids:
        hit.author_ids = [None if a in hidden else a for a in hit.author_ids]
    return hit


class Page(BaseModel):
    query: str
    flow: Flow
    interpretation: str
    preview: bool
    total: int
    total_relation: Literal["eq", "gte"]
    snapshot: str | None
    rerun_url: str
    papers: list[Hit]
    next_cursor: str | None = None
    truncated_for_size: bool = False
    window_exhausted: bool = False


class Record(Hit):
    snapshot: str
    citation: Citation | None
    citation_sentences_count: None = None
    openknowledge_url: str
    doi_url: str | None
    arxiv_url: str | None
    pubmed_url: str | None
    identifier_match_note: str | None = None


class Checked(BaseModel):
    index: int
    status: Literal["matched", "uncertain", "not_found", "not_checked", "invalid"]
    match_confidence: Literal["high", "medium", "low", "none", "unknown"]
    matched_by: Literal["doi", "arxiv", "title"] | None = None
    papers: list[Hit]
    note: str | None = None


class Batch(BaseModel):
    snapshot: str | None
    results: list[Checked]


def fit(value: BaseModel, cap: int) -> ToolResult | None:
    # Count both representations, including JSON escaping inside the text block.
    result = ToolResult(
        content=value.model_dump_json(), structured_content=value.model_dump(mode="json")
    )
    wire = CallToolResult(content=result.content, structured_content=result.structured_content)
    if len(wire.model_dump_json(by_alias=True, exclude_none=True).encode()) > cap:
        return None
    return result
