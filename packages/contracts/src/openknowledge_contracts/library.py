"""The library of a signed-in account: saved papers with a note each, folders and searches."""

from datetime import datetime
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    StringConstraints,
    model_validator,
)

from openknowledge_contracts.api import Citation, CitedPaper, CorpusId, PaperIds, SearchRequest

MAX_SAVED_PAPERS = 2_000
MAX_FOLDERS = 50
MAX_SAVED_SEARCHES = 50
MAX_NOTE = 10_000
MAX_NAME = 100
MAX_LIBRARY_PAGE = 100
# Bytes of a request body: a note of escaped Unicode characters, or a saved search.
MAX_LIBRARY_BODY = 65_536

type Colour = Literal["grey", "red", "orange", "yellow", "green", "blue", "purple", "pink"]
type ExportFormat = Literal["bibtex", "ris", "csl-json"]


def _no_controls(value: str, allowed: str = "") -> str:
    if any((ord(c) < 32 or 127 <= ord(c) < 160) and c not in allowed for c in value):
        raise ValueError("control character")
    return value


def _text(value: str) -> str:
    return _no_controls(value, "\n\t")


Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_NAME),
    AfterValidator(_no_controls),
]
# Line breaks and tabs are kept.
Note = Annotated[str, Field(max_length=MAX_NOTE), AfterValidator(_text)]


class Reference(Citation):
    """A paper as it was when it was saved, with what a reference needs."""

    id: CorpusId
    ids: PaperIds
    title: str | None
    author_count: NonNegativeInt | None
    venue: str | None
    year: int | None

    @classmethod
    def of(cls, paper: CitedPaper) -> Self:
        return cls.model_validate(paper.model_dump() | paper.citation.model_dump())


class SavedPaper(BaseModel):
    paper: Reference
    note: str
    folders: list[UUID]
    saved_at: datetime


class LibraryMeta(BaseModel):
    total: NonNegativeInt
    limit: int = Field(ge=1, le=MAX_LIBRARY_PAGE)
    offset: NonNegativeInt
    next_offset: NonNegativeInt | None


class SavedPapers(BaseModel):
    """Newest first."""

    data: list[SavedPaper] = Field(max_length=MAX_LIBRARY_PAGE)
    meta: LibraryMeta


class LibraryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: UUID | None = None
    limit: int = Field(default=50, ge=1, le=MAX_LIBRARY_PAGE)
    offset: int = Field(default=0, ge=0, lt=MAX_SAVED_PAPERS)


class NoteChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: Note


class NewFolder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    colour: Colour = "blue"


class FolderChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    colour: Colour | None = None

    @model_validator(mode="after")
    def something(self) -> Self:
        if self.name is None and self.colour is None:
            raise ValueError("nothing to change")
        return self


class Folder(BaseModel):
    id: UUID
    name: str
    colour: Colour
    paper_count: NonNegativeInt
    created_at: datetime


class Folders(BaseModel):
    """Oldest first."""

    data: list[Folder] = Field(max_length=MAX_FOLDERS)


class NewSavedSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    request: SearchRequest


class SavedSearch(BaseModel):
    id: UUID
    name: str
    request: SearchRequest
    created_at: datetime


class SavedSearches(BaseModel):
    """Newest first."""

    data: list[SavedSearch] = Field(max_length=MAX_SAVED_SEARCHES)


class ExportQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: ExportFormat
    folder: UUID | None = None
