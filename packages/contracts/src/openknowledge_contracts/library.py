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

# Highest maximums an operator may set. The app's settings hold the ones in use.
MAX_SAVED_PAPERS = 10_000
MAX_FOLDERS = 200
MAX_SAVED_SEARCHES = 200
MAX_NOTE = 20_000
MAX_NAME = 100
MAX_FILTER = 100
MAX_LIBRARY_PAGE = 100
# Paper IDs in one question about which of them are saved, as many as a page of search results.
MAX_SAVED_LOOKUP = 100
# Bytes of a request body. A note fits however it is written: a character outside the BMP that a
# client escapes as a surrogate pair takes 12 bytes.
MAX_LIBRARY_BODY = 262_144

# "accent" is the colour of the web app's folders, the others are hues next to it.
type Colour = Literal["accent", "grey", "red", "orange", "yellow", "green", "blue", "pink"]
type ExportFormat = Literal["bibtex", "ris", "csl-json"]


def _no_controls(value: str, allowed: str = "") -> str:
    if any((ord(c) < 32 or 127 <= ord(c) < 160) and c not in allowed for c in value):
        raise ValueError("control character")
    return value


def _distinct(value: list[str]) -> list[str]:
    if len(set(value)) != len(value):
        raise ValueError("repeated paper ID")
    return value


def _text(value: str) -> str:
    return _no_controls(value, "\n\t")


Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_NAME),
    AfterValidator(_no_controls),
]
Filter = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_FILTER),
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
    # Stored in a form that no longer fits, so the paper has only its ID. It can still be removed.
    outdated: bool = False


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


class LibraryFilter(LibraryQuery):
    """Papers whose title, author names or note contain q, ignoring case."""

    q: Filter | None = None


class SavedLookup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ids: Annotated[
        list[CorpusId],
        Field(min_length=1, max_length=MAX_SAVED_LOOKUP),
        AfterValidator(_distinct),
    ]


class SavedIds(BaseModel):
    """The saved ones of the IDs asked for, in their order."""

    ids: list[CorpusId] = Field(max_length=MAX_SAVED_LOOKUP)


class NoteChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: Note
    previous: Note = ""


class NewFolder(BaseModel):
    """The client chooses the ID, so that it can repeat a creation whose answer got lost."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    name: Name
    colour: Colour = "accent"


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
    """The client chooses the ID, as for a folder."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    name: Name
    request: SearchRequest


class SavedSearch(BaseModel):
    id: UUID
    name: str
    # None if it no longer fits the search. It can still be deleted.
    request: SearchRequest | None
    created_at: datetime


class SavedSearches(BaseModel):
    """Newest first."""

    data: list[SavedSearch] = Field(max_length=MAX_SAVED_SEARCHES)


class ExportQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: ExportFormat
    folder: UUID | None = None
    # Notes are private, so only exported when asked for.
    notes: bool = False
