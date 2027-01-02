"""The v1 paper API shared by the app and search, independent of the index mapping."""

import re
from datetime import date
from typing import Annotated, Literal, Self
from unicodedata import category, east_asian_width, name
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    field_validator,
    model_validator,
)

from openknowledge_contracts.datasets import ReleaseId

type Flow = Literal["paper", "topic"]
type Identifier = Literal[
    "DOI", "ArXiv", "PubMed", "PubMedCentral", "MAG", "ACL", "DBLP", "corpusid"
]
MAX_PAGE = 20
WINDOW = 10_000
MAX_WORDS = 100
# Bytes of a JSON search request: 500 escaped Unicode characters plus the filters.
MAX_SEARCH_BODY = 8192
# Reads that search runs at once. It refuses more, so the app shares these out.
CONCURRENT_READS = 4
# Search ends every read, with its work in the store, within this time.
READ_SECONDS = 15

# Written without spaces, so the tokenizer keeps a run whole but starts a term where it meets
# another script.
_UNSPACED = ("THAI", "LAO", "KHMER", "MYANMAR", "TAI ", "NEW TAI")
_HANGUL = ("HANGUL", "HALFWIDTH HANGUL")
_TERM = re.compile(r"1m*|[wm]+|[tm]+")


def _role(c: str) -> str:
    """1: a term of its own, w: part of a word, t: the same without spaces, m: joins either."""
    kind = category(c)
    if (kind[0] == "S" and not c.isascii()) or c in "‼⁉〰〽":
        return "1"
    if kind[0] == "M" or c in "\u200c\u200d":
        return "m"
    if kind[0] == "L" or kind in ("Nd", "Nl"):
        script = name(c, "")
        if east_asian_width(c) in "WH" and not script.startswith(_HANGUL):
            return "1"
        return "t" if script.startswith(_UNSPACED) else "w"
    return " "


def estimated_words(q: str) -> int:
    """Count the terms Lucene's standard tokenizer makes of a query, or somewhat more.

    Each Han and Hiragana character and each emoji is a term. Katakana, emoji sequences, other
    symbols and words with inner punctuation (3.14, don't) count higher than their terms. Only
    rare characters newer than Lucene's Unicode version can count lower.
    """
    return len(_TERM.findall("".join(map(_role, q))))


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    q: str = Field(min_length=1, max_length=500)
    flow: Flow = "paper"
    limit: int = Field(default=10, ge=1, le=MAX_PAGE)
    offset: int = Field(default=0, ge=0, lt=WINDOW)
    year_from: int | None = Field(default=None, ge=0, le=9999)
    year_to: int | None = Field(default=None, ge=0, le=9999)
    open_access: bool | None = None
    sort: Literal["relevance", "year_desc", "citations_desc"] = "relevance"
    citation_min: int | None = Field(default=None, ge=0, le=2**32 - 1)
    citation_max: int | None = Field(default=None, ge=0, le=2**32 - 1)

    @field_validator("q")
    @classmethod
    def query(cls, value: str) -> str:
        if any(ord(c) < 32 for c in value):
            raise ValueError("control character in query")
        if estimated_words(value) > MAX_WORDS:
            raise ValueError("too many words in query")
        return value

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.limit + self.offset > WINDOW:
            raise ValueError("page outside search window")
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("inverted year range")
        if (
            self.citation_min is not None
            and self.citation_max is not None
            and self.citation_min > self.citation_max
        ):
            raise ValueError("inverted citation range")
        return self


class PaperIds(BaseModel):
    doi: str | None
    arxiv: str | None
    pmid: str | None


def _uint64(value: str) -> str:
    if int(value) >= 2**64:
        raise ValueError("invalid corpus ID")
    return value


CorpusId = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,19})$"), AfterValidator(_uint64)]


AuthorId = Annotated[str, Field(pattern=r"^[0-9]{1,12}$")]


class Paper(BaseModel):
    id: CorpusId
    ids: PaperIds
    title: str | None
    abstract: str | None = Field(max_length=600)
    abstract_source: Literal["s2", "openalex"] | None
    tldr: str | None = Field(max_length=400)
    # The abstract and TLDR are withheld, whether or not this paper has them.
    text_hidden: bool = False
    reference_count: NonNegativeInt | None
    authors: list[str | None] | None = Field(max_length=5)
    author_ids: list[AuthorId | None] | None = Field(default=None, max_length=5)
    matched_author_name: str | None = None
    author_count: NonNegativeInt | None
    venue: str | None
    year: int | None
    citation_count: NonNegativeInt | None
    open_access: bool | None
    retracted: bool | None
    source: Literal["s2"]
    release: ReleaseId | None
    licence: str | None

    @model_validator(mode="after")
    def align_authors(self) -> Self:
        # Older search services send only names.
        if self.author_ids is None and self.authors is not None:
            self.author_ids = [None for _ in self.authors]
        elif self.author_ids is not None and (
            self.authors is None or len(self.author_ids) != len(self.authors)
        ):
            self.author_ids = None
        return self


MAX_ABSTRACT = 65_536
MAX_TLDR = 8_192
# Authors of a reference, in order. The search service sends at most OK_CITED_AUTHORS (50) of them.
# Of 2,000 sampled papers, none had more than 34.
MAX_CITED_AUTHORS = 100
# Papers in one batch lookup, so that its answer stays far below 2 MiB.
MAX_LOOKUP = 10


class Citation(BaseModel):
    """What a reference needs beyond a search hit. Unknown values are null or empty."""

    authors: list[str | None] = Field(max_length=MAX_CITED_AUTHORS)
    author_ids: list[AuthorId | None] | None = Field(default=None, max_length=MAX_CITED_AUTHORS)
    journal: str | None = Field(max_length=512)
    volume: str | None = Field(max_length=64)
    pages: str | None = Field(max_length=64)
    publication_date: date | None
    publication_types: list[Annotated[str, Field(max_length=64)]] = Field(max_length=16)

    @model_validator(mode="after")
    def align_authors(self) -> Self:
        if self.author_ids is not None and len(self.author_ids) != len(self.authors):
            self.author_ids = None
        return self


class CitedPaper(Paper):
    citation: Citation


class PaperDetail(Paper):
    # Always sent by the search service. None only from one that is older than the app, so that
    # either service can be deployed first.
    citation: Citation | None = None
    snapshot: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")
    abstract: str | None = Field(max_length=MAX_ABSTRACT)
    tldr: str | None = Field(max_length=MAX_TLDR)
    abstract_truncated: bool
    tldr_truncated: bool


class PaperLookup(BaseModel):
    data: PaperDetail | None


class PaperBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: list[CorpusId] = Field(min_length=1, max_length=MAX_LOOKUP)

    @field_validator("ids")
    @classmethod
    def distinct(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("repeated paper ID")
        return value


class PaperBatch(BaseModel):
    """The papers that were found, in the order asked for. Missing ones are left out."""

    data: list[CitedPaper] = Field(max_length=MAX_LOOKUP)


class PageMeta(BaseModel):
    limit: int = Field(ge=1, le=MAX_PAGE)
    offset: NonNegativeInt
    next_offset: NonNegativeInt | None
    snapshot: str | None


class SearchMeta(PageMeta):
    flow: Flow
    interpretation: Flow | Identifier
    total: NonNegativeInt
    total_relation: Literal["eq", "gte"]


class SearchResponse(BaseModel):
    data: list[Paper] = Field(max_length=MAX_PAGE)
    meta: SearchMeta
    links: dict[str, str] = Field(default_factory=dict)


class RankedSearchResponse(SearchResponse):
    """Private search response. The ranking identifies the query that produced this page."""

    ranking: str = Field(pattern=r"^[0-9a-f]{64}$")


class AuthorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sort: Literal["citations", "year"] = "citations"
    limit: int = Field(default=10, ge=1, le=MAX_PAGE)
    offset: int = Field(default=0, ge=0, lt=WINDOW)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.limit + self.offset > WINDOW:
            raise ValueError("page outside search window")
        return self


class AuthorYear(BaseModel):
    year: int
    count: NonNegativeInt


class AuthorPage(BaseModel):
    id: AuthorId
    name: str | None
    names: list[str]
    paper_count: NonNegativeInt
    # Summary statistics are only computed on the first page.
    citation_count: NonNegativeInt | None = None
    first_year: int | None = None
    last_year: int | None = None
    years: list[AuthorYear]
    fields: list[str] = Field(max_length=5)
    venues: list[str] = Field(max_length=5)
    papers: list[Paper] = Field(max_length=MAX_PAGE)
    meta: PageMeta


class AuthorLookup(BaseModel):
    data: AuthorPage | None


type LoginMode = Literal["disabled", "dev", "workos"]


# What a browser may know about its account. "unavailable": it could not be checked right now.
type AccountState = Literal["anonymous", "active", "unavailable"]


class LoginRequest(BaseModel):
    """Other parameters are ignored, since the provider may add some when it sends people here."""

    screen: Literal["sign-in", "sign-up"] = "sign-in"
    invitation_token: str | None = Field(default=None, min_length=1, max_length=512, repr=False)
    # Stay signed in after the browser closes.
    remember: bool = False
    # Come back to the library instead of the home page.
    library: bool = False


class LogoutResponse(BaseModel):
    redirect_url: str


class SessionResponse(BaseModel):
    mode: LoginMode
    zotero: bool = False
    # Search and paper pages work without login.
    public_search: bool
    # POST /feedback stores what the form sends.
    feedback: bool = False
    # There is a session, even if its account could not be checked.
    authenticated: bool
    account: AccountState
    # Show the introduction, until POST /introduction closes it.
    introduction: bool
    csrf_token: str | None = Field(default=None, repr=False)


class ProblemDetail(BaseModel):
    status: int = Field(ge=400, le=599)
    code: str = Field(pattern=r"^[a-z_]+$")
    title: str
    request_id: str
    connection: UUID | None = None
