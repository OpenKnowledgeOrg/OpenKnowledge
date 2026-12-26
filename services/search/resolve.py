"""Match references to papers: exact identifiers first, a title only when nothing else differs.

A wrong match is worse than none, so a title alone never matches. Its year and first author must
agree too, no other paper may have the same title and year, and anything less certain is answered
as uncertain, with the papers it may be.
"""

import re
import unicodedata
from typing import Literal

from pydantic import JsonValue, ValidationError

from openknowledge_contracts.api import Paper
from openknowledge_contracts.resolve import (
    ARXIV,
    MAX_CANDIDATES,
    Reference,
    Resolution,
    ResolveResponse,
)
from services.http import Problem
from services.search.query import paper_fields
from services.search.result import Reply

# Searches of one request that run at once. One request at a time may resolve, so the store runs at
# most one more search than the slots of the search service.
CONCURRENT_SEARCHES = 2
# Hits looked at for one reference, enough to see the papers that share its title and year.
_LOOK = 10
# Share of title words that a paper must have to be a candidate at all.
_SIMILAR = 0.7
# Scores of the tiers, above anything the title and author words can score.
_ID_TIER = 1_000_000
_TITLE_TIER = 10_000


def _words(text: str | None) -> tuple[str, ...]:
    """Lowercase words without accents. Only this comparison ignores accents, not the search."""
    plain = unicodedata.normalize("NFKD", text or "")
    plain = "".join(c for c in plain if not unicodedata.combining(c)).casefold()
    return tuple(re.findall(r"\w+", plain))


def _similarity(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def _arxiv(value: str | None) -> str | None:
    """The identifier without version, case or the subject class of an old one."""
    match = ARXIV.fullmatch(value or "")
    return re.sub(r"\..*/", "/", match[1]).casefold() if match else None


def search(reference: Reference, seconds: float) -> dict[str, JsonValue]:
    """One search ranked in tiers: the same identifier, the same title and year, then the rest.

    The middle tier lets ``judge`` tell when it has seen every paper with that title and year.
    """
    tiers: list[JsonValue] = []
    for field, value in (("DOI", reference.doi), ("ArXiv", _arxiv(reference.arxiv))):
        if value:
            term: JsonValue = {f"externalids.{field}": {"value": value, "case_insensitive": True}}
            tiers.append({"constant_score": {"filter": {"term": term}, "boost": _ID_TIER}})
    hints: list[JsonValue] = []
    if reference.title:
        if reference.year is not None:
            same: JsonValue = {
                "bool": {
                    "must": [{"match_phrase": {"title.exact": reference.title}}],
                    "filter": [{"term": {"year": reference.year}}],
                }
            }
            tiers.append({"constant_score": {"filter": same, "boost": _TITLE_TIER}})
            hints.append({"term": {"year": reference.year}})
        match: JsonValue = {"query": reference.title, "minimum_should_match": "3<80%"}
        tiers.append({"match": {"title": match}})
        if reference.author:
            hints.append({"match": {"authors.name": reference.author}})
    either: JsonValue = {"bool": {"should": tiers, "minimum_should_match": 1}}
    return {
        "query": {"bool": {"must": [either], "should": hints}},
        "size": _LOOK,
        "track_total_hits": _LOOK + 1,
        "_source": False,
        "script_fields": paper_fields(),
        "timeout": f"{seconds * 1000:.0f}ms",
    }


def _first_author(reference: Reference, paper: Paper) -> bool:
    family = _words(reference.author)
    first = paper.authors[0] if paper.authors else None
    return bool(family) and set(family) <= set(_words(first))


def _conflict(reference: Reference, paper: Paper) -> bool:
    """Both name a DOI or an arXiv ID and they differ, as for a preprint and its article."""
    doi, arxiv = reference.doi, _arxiv(reference.arxiv)
    return bool(
        (doi and paper.ids.doi and doi.casefold() != paper.ids.doi.casefold())
        or (arxiv and paper.ids.arxiv and arxiv != _arxiv(paper.ids.arxiv))
    )


def judge(reference: Reference, papers: list[Paper], *, more: bool) -> Resolution:
    """Judge by the hits of ``search``. ``more``: the store has hits beyond ``papers``."""
    doi, arxiv = (reference.doi or "").casefold(), _arxiv(reference.arxiv)
    by_doi = [p for p in papers if doi and (p.ids.doi or "").casefold() == doi]
    by_arxiv = [p for p in papers if arxiv and _arxiv(p.ids.arxiv) == arxiv]
    found = list({p.id: p for p in by_doi + by_arxiv}.values())
    # An identifier is sure only if it names one paper and the reference's other one does not
    # differ from that paper's, nor name another paper.
    if len(found) == 1 and not _conflict(reference, found[0]):
        by: Literal["doi", "arxiv"] = "doi" if by_doi else "arxiv"
        return Resolution(status="matched", by=by, papers=found)
    if found:
        return Resolution(status="uncertain", papers=found[:MAX_CANDIDATES])
    title = _words(reference.title)
    candidates = [p for p in papers if _similarity(title, _words(p.title)) >= _SIMILAR]
    same = [p for p in candidates if _words(p.title) == title and p.year == reference.year]
    # Papers with the same title and year rank first, so a hit of another year shows them all.
    seen_all = not more or any(p.year != reference.year for p in papers)
    if (
        reference.year is not None
        and seen_all
        and len(same) == 1
        and _first_author(reference, same[0])
        and not _conflict(reference, same[0])
    ):
        return Resolution(status="matched", by="title", papers=same)
    if candidates:
        return Resolution(status="uncertain", papers=candidates[:MAX_CANDIDATES])
    return Resolution(status="not_found", papers=[])


def _answer(reference: Reference, payload: bytes | None) -> tuple[Resolution, set[str]]:
    """A search that failed, timed out or answered in part leaves its reference not checked."""
    unchecked = Resolution(status="not_checked", papers=[])
    if payload is None:
        return unchecked, set()
    try:
        reply = Reply.model_validate_json(payload, strict=True)
    except ValidationError:
        return unchecked, set()
    if (
        reply.timed_out
        or reply.terminated_early
        or reply.shards.failed
        or reply.shards.successful != reply.shards.total
        or len(reply.hits.hits) > _LOOK
    ):
        return unchecked, set()
    more = reply.hits.total.value > len(reply.hits.hits)
    try:
        papers = [hit.paper() for hit in reply.hits.hits]
    except ValidationError:
        return unchecked, set()
    return judge(reference, papers, more=more), {hit.index for hit in reply.hits.hits}


def resolutions(references: list[Reference], payloads: list[bytes | None]) -> ResolveResponse:
    """One resolution per reference, from the reply to its search, or None if it had none."""
    answers = [_answer(r, p) for r, p in zip(references, payloads, strict=True)]
    if all(resolution.status == "not_checked" for resolution, _ in answers):
        raise Problem(503, "upstream_unavailable")
    indices = set[str]().union(*(found for _, found in answers))
    # The alias moved to another index between two searches.
    if len(indices) > 1:
        raise Problem(503, "upstream_unavailable")
    return ResolveResponse(
        data=[resolution for resolution, _ in answers], snapshot=next(iter(indices), None)
    )
