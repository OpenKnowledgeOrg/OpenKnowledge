"""The v1 paper API shared by the app and search, independent of the index mapping."""

import re
from typing import Annotated, Literal, Self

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
# Reads that search runs at once. It refuses more, so the app shares these out.
CONCURRENT_READS = 4

# The standard tokenizer (Unicode UAX #29) makes a term of each Han and Hiragana character,
# but keeps a Korean word whole. Katakana runs are counted by character to stay on the high side.
_CJK = (
    r"\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f"  # Kana
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"  # Han
)
_WORD = re.compile(rf"[{_CJK}]|[^\W_{_CJK}]+")


def estimated_words(q: str) -> int:
    """Estimate how many terms an analyzer makes of a query, erring on the high side."""
    return len(_WORD.findall(q))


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
    author_count: NonNegativeInt | None
    venue: str | None
    year: int | None
    citation_count: NonNegativeInt | None
    open_access: bool | None
    retracted: bool | None
    source: Literal["s2"]
    release: ReleaseId | None
    licence: str | None


MAX_ABSTRACT = 65_536
MAX_TLDR = 8_192


class PaperDetail(Paper):
    snapshot: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")
    abstract: str | None = Field(max_length=MAX_ABSTRACT)
    tldr: str | None = Field(max_length=MAX_TLDR)
    abstract_truncated: bool
    tldr_truncated: bool


class PaperLookup(BaseModel):
    data: PaperDetail | None


class SearchMeta(BaseModel):
    flow: Flow
    interpretation: Flow | Identifier
    total: NonNegativeInt
    total_relation: Literal["eq", "gte"]
    limit: int = Field(ge=1, le=MAX_PAGE)
    offset: NonNegativeInt
    next_offset: NonNegativeInt | None
    snapshot: str | None


class SearchResponse(BaseModel):
    data: list[Paper] = Field(max_length=MAX_PAGE)
    meta: SearchMeta
    links: dict[str, str] = Field(default_factory=dict)


type LoginMode = Literal["disabled", "dev", "workos"]


class LoginRequest(BaseModel, extra="forbid"):
    screen: Literal["sign-in", "sign-up"] = "sign-in"


class CallbackRequest(BaseModel, extra="forbid"):
    state: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    code: str = Field(min_length=1, max_length=2048, repr=False)


class LogoutRequest(BaseModel, extra="forbid"):
    pass


class LogoutResponse(BaseModel):
    redirect_url: str


class SessionResponse(BaseModel):
    mode: LoginMode
    authenticated: bool
    csrf_token: str | None = Field(default=None, repr=False)


class ProblemDetail(BaseModel):
    status: int = Field(ge=400, le=599)
    code: str = Field(pattern=r"^[a-z_]+$")
    title: str
    request_id: str
