"""Saved papers as BibTeX, RIS and CSL-JSON, with their notes if these are asked for."""

import json
import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import NamedTuple

from openknowledge_contracts.library import ExportFormat, Reference

# BibTeX keeps Unicode as it is. Biber and bibtex8 read it, and LaTeX with inputenc.
# Braces only as commands, since BibTeX counts every brace, also after a backslash.
_LATEX = {
    "\\": r"\textbackslash{}",
    "{": r"\textbraceleft{}",
    "}": r"\textbraceright{}",
    "$": r"\$",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "^": r"\^{}",
    "~": r"\~{}",
}
_SPECIAL = re.compile("|".join(map(re.escape, _LATEX)))
_ENTRY = {
    "JournalArticle": ("article", "JOUR", "article-journal"),
    "Review": ("article", "JOUR", "article-journal"),
    "Conference": ("inproceedings", "CPAPER", "paper-conference"),
    "Book": ("book", "BOOK", "book"),
    "BookSection": ("incollection", "CHAP", "chapter"),
}
_OTHER = ("misc", "GEN", "article")
_VENUE = {"article": "journal", "inproceedings": "booktitle", "incollection": "booktitle"}
_SPACE = frozenset(("Cc", "Zs", "Zl", "Zp"))


class Entry(NamedTuple):
    reference: Reference
    # Empty when there is none or it stays out.
    note: str


def _plain(text: str | None) -> str:
    """One line without control characters. Every run of white space is one space."""
    text = "".join(" " if unicodedata.category(c) in _SPACE else c for c in text or "")
    return " ".join(text.split())


def _latex(text: str) -> str:
    return _SPECIAL.sub(lambda m: _LATEX[m[0]], _plain(text))


def _name(author: str) -> tuple[str, str]:
    """Family and given names, split before the last word, as BibTeX would.

    A name with a comma stays whole, as the family name.
    """
    name = _plain(author)
    given, _, family = ("", "", name) if "," in name else name.rpartition(" ")
    return family, given


def _kind(reference: Reference) -> tuple[str, str, str]:
    for kind in reference.publication_types:
        if kind in _ENTRY:
            return _ENTRY[kind]
    return _ENTRY["JournalArticle"] if reference.journal else _OTHER


def _authors(reference: Reference) -> list[tuple[str, str]]:
    return [name for author in reference.authors if author and (name := _name(author))[0]]


def _pages(reference: Reference, dash: str) -> str:
    return re.sub(r"\s*[-‐‑‒–—]+\s*", dash, _plain(reference.pages))


def _ascii(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", folded.lower())


def _keys(references: list[Reference]) -> list[str]:
    """Like doe2024attention, made unique with a letter or the paper ID."""
    taken: set[str] = set()
    keys: list[str] = []
    for reference in references:
        authors = _authors(reference)
        words = (_ascii(word) for word in _plain(reference.title).split())
        base = "".join(
            (
                _ascii(authors[0][0]) if authors else "",
                str(reference.year or ""),
                next((word for word in words if len(word) > 3), ""),
            )
        )
        base = base if base[:1].isalpha() else f"paper{base}"
        candidates = (f"{base}{suffix}" for suffix in ("", *"abcdefghijklmnopqrstuvwxyz"))
        key = next((k for k in candidates if k not in taken), f"{base}-{reference.id}")
        taken.add(key)
        keys.append(key)
    return keys


def _bibtex_name(family: str, given: str) -> str:
    if not given:
        # Taken whole, also with commas or the word "and".
        return f"{{{_latex(family)}}}"
    # A literal "and" would split the name. Braces keep it.
    family, given = (re.sub(r"\band\b", "{and}", _latex(p), flags=re.I) for p in (family, given))
    return f"{family}, {given}"


def bibtex(entries: list[Entry]) -> str:
    written = ["% Encoding: UTF-8\n"]
    references = [entry.reference for entry in entries]
    for key, (reference, note) in zip(_keys(references), entries, strict=True):
        names = [_bibtex_name(*name) for name in _authors(reference)]
        if names and (reference.author_count or 0) > len(reference.authors):
            names.append("others")
        doi = _plain(reference.ids.doi)
        kind = _kind(reference)[0]
        fields = {
            "author": " and ".join(names),
            "title": _latex(reference.title or ""),
            _VENUE.get(kind, "howpublished"): _latex(reference.journal or reference.venue or ""),
            "year": str(reference.year or ""),
            "volume": _latex(reference.volume or ""),
            "pages": _latex(_pages(reference, "--")),
            # Read verbatim, so only left out when it could break the entry.
            "doi": "" if re.search(r"[{}\\]", doi) else doi,
            "eprint": _latex(reference.ids.arxiv or ""),
            # Read as a note by Zotero, JabRef and BibDesk. One line, like every other field.
            "annote": _latex(note),
        }
        if fields["eprint"]:
            fields["archiveprefix"] = "arXiv"
        lines = [f"  {name} = {{{value}}}," for name, value in fields.items() if value]
        written.append(f"@{kind}{{{key},\n" + "\n".join(lines) + "\n}\n")
    return "\n".join(written)


def ris(entries: list[Entry]) -> str:
    records: list[str] = []
    references = [entry.reference for entry in entries]
    for key, (reference, note) in zip(_keys(references), entries, strict=True):
        lines = [("TY", _kind(reference)[1]), ("ID", key)]
        lines += [("AU", ", ".join(p for p in name if p)) for name in _authors(reference)]
        start, _, end = _pages(reference, "-").partition("-")
        lines += [
            ("TI", _plain(reference.title)),
            ("T2", _plain(reference.journal or reference.venue)),
            ("PY", str(reference.year or "")),
            ("DA", f"{published:%Y/%m/%d}" if (published := reference.publication_date) else ""),
            ("VL", _plain(reference.volume)),
            ("SP", start),
            ("EP", end),
            ("DO", _plain(reference.ids.doi)),
            ("N1", _plain(note)),
        ]
        records.append(
            "".join(f"{tag}  - {value}\r\n" for tag, value in lines if value) + "ER  - \r\n"
        )
    return "\r\n".join(records)


def _csl(key: str, reference: Reference, note: str) -> dict[str, object]:
    item: dict[str, object] = {"id": key, "type": _kind(reference)[2]}
    names = [
        {"family": family, "given": given} if given else {"literal": family}
        for family, given in _authors(reference)
    ]
    published = reference.publication_date
    parts = [published.year, published.month, published.day] if published else [reference.year]
    values: Iterable[tuple[str, object]] = (
        ("title", _plain(reference.title)),
        ("author", names),
        ("issued", {"date-parts": [parts]} if parts[0] else None),
        ("container-title", _plain(reference.journal or reference.venue)),
        ("volume", _plain(reference.volume)),
        ("page", _pages(reference, "-")),
        ("DOI", _plain(reference.ids.doi)),
        ("PMID", reference.ids.pmid),
        # Line breaks kept, as JSON can hold them.
        ("note", note),
    )
    item.update((name, value) for name, value in values if value)
    return item


def csl_json(entries: list[Entry]) -> str:
    keys = _keys([entry.reference for entry in entries])
    items = [_csl(key, *entry) for key, entry in zip(keys, entries, strict=True)]
    return json.dumps(items, ensure_ascii=False, indent=2) + "\n"


type Writer = Callable[[list[Entry]], str]

# Writer, media type and file extension.
WRITERS: dict[ExportFormat, tuple[Writer, str, str]] = {
    "bibtex": (bibtex, "application/x-bibtex; charset=utf-8", "bib"),
    "ris": (ris, "application/x-research-info-systems; charset=utf-8", "ris"),
    "csl-json": (csl_json, "application/vnd.citationstyles.csl+json; charset=utf-8", "json"),
}
