"""Library exports of awkward records, read back by other parsers."""

import json
import re
from datetime import date
from typing import Any, cast

import pybtex.database  # pyright: ignore[reportMissingTypeStubs]

from openknowledge_contracts.api import PaperIds
from openknowledge_contracts.library import Reference
from services.app.export import Entry, bibtex, csl_json, ris

TITLE = "A {b} \\c $&%#_^~ 50%\nof\ttitles: 量子 مرحبا 🧬"
_UNDO = {
    r"\textbackslash{}": "\\",
    r"\textbraceleft{}": "{",
    r"\textbraceright{}": "}",
    r"\^{}": "^",
    r"\~{}": "~",
    **{f"\\{c}": c for c in "$&%#_"},
}


def reference(paper_id: str, **values: object) -> Reference:
    fields: dict[str, object] = dict(
        id=paper_id,
        ids=PaperIds(doi=None, arxiv=None, pmid=None),
        title=TITLE,
        authors=["Jane Doe"],
        author_count=1,
        venue=None,
        year=None,
        journal=None,
        volume=None,
        pages=None,
        publication_date=None,
        publication_types=[],
    )
    return Reference.model_validate(fields | values)


REFERENCES = [
    reference("1"),
    # The same author, year and title, so only the key tells them apart.
    reference("2"),
    reference(
        "3",
        title="Smith and Wesson {",
        authors=["Mary and Ann Smith", "Doe, Jr.", "张伟", None, "Ann  O'Neil"],
        author_count=60,
        ids=PaperIds(doi="10.1000/a_b%{c}", arxiv="hep-th/9901001", pmid="7"),
        year=2024,
        journal="J. Things & Stuff",
        volume="3",
        pages="10 – 20",
        publication_date=date(2024, 2, 29),
        publication_types=["Conference"],
    ),
    reference("4", title=None, authors=[], author_count=None),
]
# A note as awkward as the title on the first, and none on the others.
ENTRIES = [Entry(r, TITLE if r.id == "1" else "") for r in REFERENCES]


def _undo(text: str) -> str:
    return re.sub("|".join(map(re.escape, _UNDO)), lambda m: _UNDO[m[0]], text)


def plain(text: str) -> str:
    return " ".join(text.split())


def read_bibtex(text: str) -> list[tuple[str, str, dict[str, str], list[str]]]:
    """Key, type, fields and authors of each entry, as pybtex reads them."""
    entries: Any = cast(Any, pybtex.database).parse_string(text, "bibtex").entries
    return [
        (key, e.type, dict(e.fields), [str(p) for p in e.persons.get("author", [])])
        for key, e in entries.items()
    ]


def test_bibtex_reads_back() -> None:
    entries = read_bibtex(bibtex(ENTRIES))
    keys = [key for key, *_ in entries]
    assert len(set(keys)) == 4 and keys[:2] == ["doetitles", "doetitlesa"]
    (_, _, first, authors), _, (_, kind, third, others), (_, _, fourth, none) = entries
    assert _undo(first["title"]) == plain(TITLE) and authors == ["Doe, Jane"]
    assert _undo(first["annote"]) == plain(TITLE) and "annote" not in third
    assert kind == "inproceedings" and third["booktitle"] == r"J. Things \& Stuff"
    assert others == ["Smith, Mary {and} Ann", "{Doe, Jr.}", "{张伟}", "O'Neil, Ann", "others"]
    assert third["pages"] == "10--20" and third["year"] == "2024"
    assert "doi" not in third and third["eprint"] == "hep-th/9901001"
    assert "title" not in fourth and not none


def test_bibtex_keys_stay_unique_with_a_year_bc() -> None:
    papers = [
        reference("100", title=None, authors=["X"], year=-1),
        *(reference(str(n), title=None, authors=["X"]) for n in range(2, 29)),
        reference("1", title=None, authors=["X"]),
    ]
    keys = [key for key, *_ in read_bibtex(bibtex([Entry(p, "") for p in papers]))]
    assert len(set(keys)) == len(papers) and keys[0] == "x1"


def test_ris_reads_back() -> None:
    records = ris(ENTRIES).split("ER  - \r\n")
    assert records.pop().strip() == "" and len(records) == 4
    parsed: list[dict[str, list[str]]] = []
    for record in records:
        fields: dict[str, list[str]] = {}
        for line in record.strip("\r\n").split("\r\n"):
            tag, value = re.fullmatch(r"([A-Z][A-Z0-9])  - (.+)", line).groups()  # pyright: ignore[reportOptionalMemberAccess]
            fields.setdefault(tag, []).append(value)
        parsed.append(fields)
    assert parsed[0]["TI"] == [plain(TITLE)] and parsed[0]["AU"] == ["Doe, Jane"]
    assert parsed[0]["N1"] == [plain(TITLE)] and "N1" not in parsed[1]
    assert parsed[2]["TY"] == ["CPAPER"] and parsed[2]["DA"] == ["2024/02/29"]
    assert (parsed[2]["SP"], parsed[2]["EP"]) == (["10"], ["20"])
    assert parsed[2]["DO"] == ["10.1000/a_b%{c}"] and len(parsed[2]["AU"]) == 4
    assert len({fields["ID"][0] for fields in parsed}) == 4


def test_csl_json_reads_back() -> None:
    items = json.loads(csl_json(ENTRIES))
    assert [item["title"] for item in items[:3]] == [plain(TITLE)] * 2 + ["Smith and Wesson {"]
    assert len({item["id"] for item in items}) == 4
    assert items[0]["note"] == TITLE and "note" not in items[1]
    assert items[2]["author"][:3] == [
        {"family": "Smith", "given": "Mary and Ann"},
        {"literal": "Doe, Jr."},
        {"literal": "张伟"},
    ]
    assert items[2]["issued"] == {"date-parts": [[2024, 2, 29]]}
    assert "issued" not in items[0] and items[3] == {"id": items[3]["id"], "type": "article"}
