"""Matching a reference list to papers, shared by the app and search.

A browser reads the list, such as a BibTeX file, and sends only these fields, a few at a time.
"""

import re
from typing import Literal, Self
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openknowledge_contracts.api import MAX_WORDS, Paper, estimated_words

# References per request. Each costs one small search, and a request holds one search slot.
MAX_REFERENCES = 25
# Bytes of a request: 25 references with every field full and escaped.
MAX_RESOLVE_BODY = 96 * 1024
# Papers shown for an uncertain reference.
MAX_CANDIDATES = 3

# Printable: no spaces or control characters.
DOI = re.compile(r"10\.\d{4,9}/[^\s\x00-\x1f\x7f]+")
ARXIV = re.compile(r"(\d{4}\.\d{4,5}|[a-z][a-z.-]{0,31}/\d{7})(v[1-9]\d*)?", re.I)
# How reference lists often write them, as a link or with a prefix.
_DOI_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", re.I)
_ARXIV_PREFIX = re.compile(r"^(https?://arxiv\.org/abs/|arxiv:\s*)", re.I)
# The DOI that arXiv gives every preprint names the arXiv identifier, not a published article.
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(.+)", re.I)


def arxiv_id(value: str | None) -> str | None:
    """The identifier without version, case or the subject class of an old one."""
    match = ARXIV.fullmatch(value or "")
    return re.sub(r"\..*/", "/", match[1]).casefold() if match else None


class Reference(BaseModel):
    """What a reference says about its paper. ``author`` is the first author's family name."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doi: str | None = Field(default=None, max_length=256)
    arxiv: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, min_length=1, max_length=500)
    author: str | None = Field(default=None, min_length=1, max_length=200)
    year: int | None = Field(default=None, ge=0, le=9999)

    @field_validator("doi")
    @classmethod
    def doi_form(cls, value: str | None) -> str | None:
        if value is not None:
            link = _DOI_PREFIX.match(value)
            value = value[link.end() :] if link else value
            # A link may escape characters such as parentheses.
            if link and link[0].lower().startswith("http"):
                value = unquote(value)
            if not DOI.fullmatch(value):
                raise ValueError("not a DOI")
        return value

    @field_validator("arxiv")
    @classmethod
    def arxiv_form(cls, value: str | None) -> str | None:
        if value is not None:
            link = _ARXIV_PREFIX.match(value)
            value = value[link.end() :] if link else value
            if link and link[0].lower().startswith("http"):
                value = value.removesuffix("/")
            if not ARXIV.fullmatch(value):
                raise ValueError("not an arXiv identifier")
        return value

    @field_validator("title", "author")
    @classmethod
    def text(cls, value: str | None) -> str | None:
        if value is not None and (
            any(ord(c) < 32 for c in value) or estimated_words(value) > MAX_WORDS
        ):
            raise ValueError("unsearchable text")
        return value

    @model_validator(mode="after")
    def findable(self) -> Self:
        if self.doi and (preprint := _ARXIV_DOI.fullmatch(self.doi)):
            # Compared as a DOI it would differ from the article's and hide a sure title match.
            if identifier := arxiv_id(preprint[1]):
                if self.arxiv and arxiv_id(self.arxiv) != identifier:
                    raise ValueError("conflicting arXiv identifiers")
                self.arxiv = self.arxiv or preprint[1]
            self.doi = None
        if not (self.doi or self.arxiv or self.title):
            raise ValueError("a reference needs a DOI, an arXiv identifier or a title")
        return self


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    references: list[Reference] = Field(min_length=1, max_length=MAX_REFERENCES)


class Resolution(BaseModel):
    """``matched``: one paper, found by ``by``. ``uncertain``: papers that may be it.

    ``not_checked``: its search failed or ran out of time, so the paper may still be in the index.
    """

    status: Literal["matched", "uncertain", "not_found", "not_checked"]
    by: Literal["doi", "arxiv", "title"] | None = None
    papers: list[Paper] = Field(max_length=MAX_CANDIDATES)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        expected = {"matched": 1, "not_found": 0, "not_checked": 0}.get(self.status)
        if (expected is not None and len(self.papers) != expected) or (
            self.status == "uncertain" and not self.papers
        ):
            raise ValueError("papers do not fit the status")
        if (self.by is not None) != (self.status == "matched"):
            raise ValueError("only a match names how it was found")
        return self


class ResolveResponse(BaseModel):
    """One resolution per reference, in order."""

    data: list[Resolution] = Field(max_length=MAX_REFERENCES)
    snapshot: str | None = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,254}$")
