"""Allowlist the paper fields returned by the papers v2 and v3 indices."""

from collections import Counter
from datetime import date
from typing import Literal

from pydantic import AliasPath, BaseModel, Field, NonNegativeInt, PositiveInt

from openknowledge_contracts.api import (
    MAX_CITED_AUTHORS,
    WINDOW,
    AuthorLookup,
    AuthorPage,
    AuthorRequest,
    AuthorYear,
    Citation,
    CitedPaper,
    Flow,
    Identifier,
    PageMeta,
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
    author_ids: list[str | None] | None = Field(default=None, max_length=5)
    author_name: str | None = None
    author_count: NonNegativeInt | None = None
    # Only in lookups for references.
    cited_authors: list[str | None] | None = Field(default=None, max_length=MAX_CITED_AUTHORS)
    cited_author_ids: list[str | None] | None = Field(default=None, max_length=MAX_CITED_AUTHORS)
    journal: str | None = None
    volume: str | None = None
    pages: str | None = None
    publicationdate: str | None = None
    publicationtypes: list[str] | None = Field(default=None, max_length=16)


class Fields(BaseModel):
    paper: list[Source] = Field(min_length=1, max_length=1)


def excerpt(text: str | None, limit: int) -> str | None:
    return text[: limit - 1] + "…" if text and len(text) > limit else text


def _author_ids(ids: list[str | None] | None) -> list[str | None] | None:
    if ids is None:
        return None
    return [a if a and a.isascii() and a.isdigit() else None for a in ids]


class Hit(BaseModel):
    index: str = Field(alias="_index", pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")
    fields: Fields
    matched_queries: list[str] = []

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
            matched_author_name=s.author_name,
            author_ids=_author_ids(s.author_ids),
            author_count=s.author_count,
            open_access=s.isopenaccess,
            retracted=None,
            source="s2",
            release=s.source_release,
            licence=None,
        )

    def citation(self) -> Citation:
        s = self.source
        if s.cited_authors is None or s.publicationtypes is None:
            raise Problem(503, "upstream_unavailable")
        try:
            published = date.fromisoformat(s.publicationdate or "")
        except ValueError:
            published = None
        return Citation(
            authors=s.cited_authors,
            author_ids=_author_ids(s.cited_author_ids),
            journal=s.journal,
            volume=s.volume,
            pages=s.pages,
            publication_date=published,
            publication_types=s.publicationtypes,
        )

    def cited(self) -> CitedPaper:
        return CitedPaper(**self.paper().model_dump(), citation=self.citation())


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


class SampleSource(BaseModel):
    venue: str | None = None
    s2fieldsofstudy: list[dict[str, str | None]] | None = None


class LabelBucket(BaseModel):
    key: str
    source: SampleSource = Field(validation_alias=AliasPath("sample", "hits", "hits", 0, "_source"))

    def label(self) -> str:
        if venue := excerpt(self.source.venue, 512):
            return venue
        values = (f.get("category") for f in self.source.s2fieldsofstudy or [])
        return next((v for v in values if v and v.lower() == self.key), self.key)


class YearBucket(BaseModel):
    key: float = Field(allow_inf_nan=False)
    doc_count: NonNegativeInt


class Buckets[T](BaseModel):
    buckets: list[T]


class NameSample(BaseModel):
    papers: list[Hit] = Field(validation_alias=AliasPath("names", "hits", "hits"))


class Summary(BaseModel):
    years: Buckets[YearBucket]
    citations: float = Field(
        ge=0, allow_inf_nan=False, validation_alias=AliasPath("citations", "value")
    )
    fields: Buckets[LabelBucket]
    venues: Buckets[LabelBucket]


class Reply(BaseModel):
    timed_out: bool
    terminated_early: bool = False
    shards: Shards = Field(alias="_shards")
    hits: Hits
    suggest: Suggest | None = None
    aggregations: Summary | NameSample | None = None

    def fixes(self) -> dict[str, str]:
        """The likely spelling of each word that few titles have."""
        words = self.suggest.spelling if self.suggest else []
        return {w.text: w.options[0].text for w in words if w.options and w.options[0].score >= 0.8}

    def _complete(self) -> None:
        if (
            self.terminated_early
            or self.shards.failed
            or self.shards.successful != self.shards.total
        ):
            raise Problem(503, "upstream_unavailable")
        if self.timed_out:
            raise Problem(504, "upstream_timeout")

    def found(self, ids: list[str]) -> list[CitedPaper]:
        """The papers of a lookup by ID, in the order of ``ids``."""
        self._complete()
        hits, total = self.hits.hits, self.hits.total
        papers = {paper.id: paper for paper in (hit.cited() for hit in hits)}
        if (
            total.relation != "eq"
            or total.value != len(hits)
            or len(papers) != len(hits)
            or not papers.keys() <= set(ids)
            or len({hit.index for hit in hits}) > 1
        ):
            raise Problem(503, "upstream_unavailable")
        return [papers[i] for i in ids if i in papers]

    def check_window(self, limit: int, offset: int = 0) -> str | None:
        self._complete()
        hits, total = self.hits.hits, self.hits.total
        indices = {hit.index for hit in hits}
        minimum = min(limit, max(total.value - offset, 0))
        maximum = minimum if total.relation == "eq" else limit
        if not minimum <= len(hits) <= maximum or len(indices) > 1:
            raise Problem(503, "upstream_unavailable")
        return next(iter(indices), None)

    def _meta(self, request: SearchRequest | AuthorRequest) -> PageMeta:
        snapshot = self.check_window(request.limit, request.offset)
        hits, total = self.hits.hits, self.hits.total
        end = request.offset + len(hits)
        more = len(hits) == request.limit and (total.relation == "gte" or end < total.value)
        return PageMeta(
            limit=request.limit,
            offset=request.offset,
            next_offset=end if more and end + request.limit <= WINDOW else None,
            snapshot=snapshot,
        )

    def author(self, author_id: str, request: AuthorRequest) -> AuthorLookup:
        meta = self._meta(request)
        total = self.hits.total
        sample = self.aggregations
        if total.relation != "eq" or not isinstance(sample, NameSample):
            raise Problem(503, "upstream_unavailable")
        if not total.value:
            return AuthorLookup(data=None)
        hits = self.hits.hits
        counts = Counter(h.source.author_name for h in sample.papers if h.source.author_name)
        names = [name for name, _ in counts.most_common()]
        return AuthorLookup(
            data=AuthorPage(
                id=author_id,
                name=names[0] if names else None,
                names=names,
                paper_count=total.value,
                years=[],
                fields=[],
                venues=[],
                papers=[hit.paper() for hit in hits],
                meta=meta,
            )
        )

    def add_summary(self, page: AuthorPage) -> None:
        self._complete()
        summary = self.aggregations
        if (
            not isinstance(summary, Summary)
            or self.hits.total.relation != "eq"
            or self.hits.total.value != page.paper_count
            or not self.hits.hits
            or self.hits.hits[0].index != page.meta.snapshot
        ):
            raise Problem(503, "upstream_unavailable")
        page.years = [AuthorYear(year=int(b.key), count=b.doc_count) for b in summary.years.buckets]
        page.first_year = page.years[0].year if page.years else None
        page.last_year = page.years[-1].year if page.years else None
        page.fields = [b.label() for b in summary.fields.buckets]
        page.venues = [b.label() for b in summary.venues.buckets]
        page.citation_count = int(summary.citations)

    def page(self, request: SearchRequest, interpretation: Flow | Identifier) -> SearchResponse:
        meta = self._meta(request)
        hits, total = self.hits.hits, self.hits.total
        return SearchResponse(
            data=[hit.paper() for hit in hits],
            meta=SearchMeta(
                flow=request.flow,
                interpretation=interpretation,
                total=total.value,
                total_relation=total.relation,
                **meta.model_dump(),
            ),
        )
