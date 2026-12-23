"""Allowlist the paper fields returned by the papers v2 and v3 indices."""

from typing import Literal

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

from openknowledge_contracts.api import (
    WINDOW,
    Flow,
    Identifier,
    Paper,
    PaperIds,
    SearchMeta,
    SearchRequest,
    SearchResponse,
)
from openknowledge_contracts.datasets import ReleaseId
from services.http import Problem


class ExternalIds(BaseModel):
    DOI: str | None = None
    ArXiv: str | None = None
    PubMed: str | None = None


class Source(BaseModel):
    contract_version: Literal[2, 3] | None = None
    corpusid: str | NonNegativeInt
    title: str | None = None
    abstract: str | None = None
    abstract_source: str | None = None
    tldr: str | None = None
    referencecount: NonNegativeInt | None = None
    venue: str | None = None
    year: int | None = None
    citationcount: NonNegativeInt | None = None
    isopenaccess: bool | None = None
    externalids: ExternalIds | None = None
    source_release: ReleaseId | None = None
    authors: list[str | None] | None = Field(default=None, max_length=5)
    author_count: NonNegativeInt | None = None


class Fields(BaseModel):
    paper: list[Source] = Field(min_length=1, max_length=1)


def excerpt(text: str | None, limit: int) -> str | None:
    return text[: limit - 1] + "…" if text and len(text) > limit else text


class Hit(BaseModel):
    index: str = Field(alias="_index", pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")
    fields: Fields

    @property
    def source(self) -> Source:
        return self.fields.paper[0]

    def paper(self) -> Paper:
        s = self.source
        ids = s.externalids or ExternalIds()
        # v3 added OpenAlex fallback abstracts. Withhold text of unknown provenance.
        origin = s.abstract_source
        if origin is None and s.contract_version == 2:
            origin = "s2"
        if not s.abstract or origin not in ("s2", "openalex"):
            origin = None
        return Paper(
            id=str(s.corpusid),
            ids=PaperIds(doi=ids.DOI, arxiv=ids.ArXiv, pmid=ids.PubMed),
            title=s.title,
            reference_count=s.referencecount,
            abstract=excerpt(s.abstract, 600) if origin else None,
            abstract_source=origin,
            tldr=excerpt(s.tldr, 400),
            venue=s.venue,
            year=s.year,
            citation_count=s.citationcount,
            authors=s.authors,
            author_count=s.author_count,
            open_access=s.isopenaccess,
            retracted=None,
            source="s2",
            release=s.source_release,
            licence=None,
        )


class Total(BaseModel):
    value: NonNegativeInt
    relation: Literal["eq", "gte"]


class Hits(BaseModel):
    total: Total
    hits: list[Hit]


class Shards(BaseModel):
    total: PositiveInt
    successful: NonNegativeInt
    failed: NonNegativeInt


class Correction(BaseModel):
    text: str
    score: float


class Word(BaseModel):
    text: str
    options: list[Correction]


class Suggest(BaseModel):
    spelling: list[Word]


class Reply(BaseModel):
    timed_out: bool
    terminated_early: bool = False
    shards: Shards = Field(alias="_shards")
    hits: Hits
    suggest: Suggest | None = None

    def fixes(self) -> dict[str, str]:
        """The likely spelling of each word that few titles have."""
        words = self.suggest.spelling if self.suggest else []
        return {w.text: w.options[0].text for w in words if w.options and w.options[0].score >= 0.8}

    def page(self, request: SearchRequest, interpretation: Flow | Identifier) -> SearchResponse:
        if self.timed_out:
            raise Problem(504, "upstream_timeout")
        if (
            self.terminated_early
            or self.shards.failed
            or self.shards.successful != self.shards.total
        ):
            raise Problem(503, "upstream_unavailable")
        hits, total = self.hits.hits, self.hits.total
        indices = {hit.index for hit in hits}
        minimum = min(request.limit, max(total.value - request.offset, 0))
        maximum = minimum if total.relation == "eq" else request.limit
        if not minimum <= len(hits) <= maximum or len(indices) > 1:
            raise Problem(503, "upstream_unavailable")
        end = request.offset + len(hits)
        more = len(hits) == request.limit and (total.relation == "gte" or end < total.value)
        return SearchResponse(
            data=[hit.paper() for hit in hits],
            meta=SearchMeta(
                flow=request.flow,
                interpretation=interpretation,
                total=total.value,
                total_relation=total.relation,
                limit=request.limit,
                offset=request.offset,
                next_offset=end if more and end + request.limit <= WINDOW else None,
                snapshot=next(iter(indices), None),
            ),
        )
