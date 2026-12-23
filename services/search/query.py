"""Paper and topic search policies, without caller-controlled ranking or scripts."""

import re
from collections.abc import Mapping
from urllib.parse import unquote

from pydantic import JsonValue

from openknowledge_contracts.api import (
    MAX_ABSTRACT,
    MAX_TLDR,
    Flow,
    Identifier,
    SearchRequest,
    estimated_words,
)
from services.http import Problem

_PREFIXES: dict[str, Identifier] = {
    "doi": "DOI",
    "arxiv": "ArXiv",
    "pubmed": "PubMed",
    "pmid": "PubMed",
    "pubmedcentral": "PubMedCentral",
    "pmc": "PubMedCentral",
    "mag": "MAG",
    "acl": "ACL",
    "dblp": "DBLP",
    "corpusid": "corpusid",
}
_CITATION_PRIOR = (
    "double c = doc['citationcount'].size() == 0 ? 0.0 : "
    "Math.max(0.0, (double) doc['citationcount'].value); "
    "return 1.0 + 0.5 * (c / (c + 100.0));"
)
# title.exact repeats most of title. Left out of the first pass, the store can skip weak papers.
_MATCH = ["title^5", "tldr^2", "abstract", "authors.name^3"]
_SCORE = [*_MATCH, "title.exact^5"]
# Lucene's English stop words, which title and abstract drop anyway, and three question words.
_STOP = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then"
    " there these they this to was will with how does what".split()
)

# Per shard: correct only words in few titles, and only to words in many.
_SPELLING: dict[str, JsonValue] = {
    "field": "title.exact",
    "size": 1,
    "suggest_mode": "popular",
    "prefix_length": 1,
    "max_term_freq": 200,
    "min_doc_freq": 1000,
}


def _arxiv_id(value: str) -> str:
    # The index stores the article identifier, not the revision in the citation.
    match = re.fullmatch(
        r"([0-9]{4}\.[0-9]{4,5}|[A-Za-z][A-Za-z.-]{0,31}/[0-9]{7})[vV][1-9][0-9]*", value
    )
    return match[1] if match else value


def identifier(q: str) -> tuple[Identifier, str] | None:
    # The inspector links should round-trip as exact lookups, without fetching the URLs.
    if match := re.fullmatch(r"https?://arxiv\.org/abs/([^?#\s]+?)/?(?:[?#]\S*)?", q, re.I):
        return "ArXiv", _arxiv_id(match[1])
    if (article := _arxiv_id(q)) != q:
        return "ArXiv", article
    if match := re.fullmatch(r"https?://pubmed\.ncbi\.nlm\.nih\.gov/([0-9]+)/?", q, re.I):
        return "PubMed", match[1]
    prefix, _, value = q.partition(":")
    kind = _PREFIXES.get(prefix.lower()) if ":" in q else None
    doi = re.match(r"^https?://(?:dx\.)?doi\.org/", q, re.I)
    if doi:
        kind, value = "DOI", q[doi.end() :]
    elif re.fullmatch(r"10\.\d{4,9}/\S+", q):
        kind, value = "DOI", q
    if kind is None:
        return None
    if kind == "DOI":
        value = unquote(value)
        if match := re.fullmatch(r"10\.48550/arxiv\.(\S+)", value.strip(), re.I):
            return "ArXiv", _arxiv_id(match[1])
    value = value.strip()
    if not value or not value.isprintable():
        raise Problem(400, "invalid_identifier")
    return kind, _arxiv_id(value) if kind == "ArXiv" else value


def _term(kind: Identifier, value: str, boost: int = 50) -> JsonValue:
    field = "corpusid" if kind == "corpusid" else f"externalids.{kind}"
    return {"term": {field: {"value": value, "case_insensitive": True, "boost": boost}}}


# For valid publisher records, even 20 hits with fully escaped text fit below 2 MiB.
# Fetch one extra code point for the API's excerpt and detail truncation flags.
_PROJECT = """
String prefix(String s, int n) {
    if (s == null || s.length() <= n ||
        (s.length() < 2*n && s.codePointCount(0, s.length()) <= n)) return s;
    return s.substring(0, s.offsetByCodePoints(0, n));
}
String label(String s, int n) {
    String part = prefix(s, n);
    return part == s ? s : prefix(part, n-1) + '…';
}
String identifier(String s, int n) {
    return s != null && s.length() <= n ? s : null;
}
def d = params._source;
def ids = d.externalids;
def origin = d.abstract_source;
// Only an absent v2 field can imply S2. Never turn malformed provenance into null.
if (d.containsKey('abstract_source') && !(origin instanceof String && origin.length() <= 16)) {
    origin = 'unknown';
}
def authors = null;
if (d.authors != null) {
    authors = [];
    for (int i = 0; i < 5 && i < d.authors.size(); ++i) {
        authors.add(label(d.authors[i]?.name, 256));
    }
}
return [
    'corpusid': d.corpusid, 'contract_version': d.contract_version,
    'title': label(d.title, 2048), 'venue': label(d.venue, 512),
    'authors': authors, 'author_count': d.authors == null ? null : d.authors.size(),
    'abstract': prefix(d.abstract, params.abstract_limit),
    'abstract_source': origin,
    'tldr': prefix(d.tldr, params.tldr_limit),
    'year': d.year, 'citationcount': d.citationcount, 'referencecount': d.referencecount,
    'isopenaccess': d.isopenaccess, 'source_release': d.source_release,
    'externalids': ['DOI': identifier(ids?.DOI, 1024), 'ArXiv': identifier(ids?.ArXiv, 128),
                    'PubMed': identifier(ids?.PubMed, 32)]
];
"""


def _content(q: str) -> str:
    return " ".join(w for w in q.split() if w.strip(",.:;?!").lower() not in _STOP)


def _best_field(text: str, fields: list[str], required: str = "1") -> JsonValue:
    match: dict[str, JsonValue] = {"query": text, "type": "best_fields", "fields": list(fields)}
    return {"multi_match": {**match, "minimum_should_match": required}}


def _rescore(window: int, mode: str, query: JsonValue, *, keep: int = 1) -> JsonValue:
    rescore = {"rescore_query": query, "score_mode": mode, "query_weight": keep}
    return {"window_size": window, "query": rescore}


def build_query(
    request: SearchRequest, *, detail: bool = False, fixes: Mapping[str, str] | None = None
) -> tuple[Flow | Identifier, dict[str, JsonValue]]:
    """Build the store's search. ``fixes`` maps misspelled words to their likely spelling."""
    q = request.q
    fixed = re.sub(r"\w+", lambda m: (fixes or {}).get(m[0].lower(), m[0]), q)
    filters: list[JsonValue] = []
    for field, low, high in (
        ("year", request.year_from, request.year_to),
        ("citationcount", request.citation_min, request.citation_max),
    ):
        bounds: dict[str, JsonValue] = {}
        if low is not None:
            bounds["gte"] = low
        if high is not None:
            bounds["lte"] = high
        if bounds:
            filters.append({"range": {field: bounds}})
    if request.open_access is not None:
        filters.append({"term": {"isopenaccess": request.open_access}})

    exact = identifier(q)
    text = q
    clauses: list[JsonValue] = []
    if exact:
        clauses.append(_term(*exact))
    else:
        if request.flow == "topic":
            clauses.append(
                {
                    "multi_match": {
                        "query": q,
                        "type": "most_fields",
                        "fields": ["title", "tldr", "abstract"],
                        "minimum_should_match": "1",
                    }
                }
            )
        else:
            # Only title.exact keeps stop words, so a title of nothing else needs it here.
            fields = _MATCH if (text := _content(q)) else _SCORE
            text = text or q
            required = "1"
            if estimated_words(q) >= 8:
                # Probably a whole title: a field needs all but one word, so correct the others.
                text, required = _content(fixed) or q, "-1"
            elif fixes:
                # A rare word can also be a name, so keep it next to the correction.
                text = " ".join([text, *fixes.values()])
            clauses.append(_best_field(text, fields, required))
        if not any(c.isspace() for c in q):
            for kind in dict.fromkeys(_PREFIXES.values()):
                if kind not in ("DOI", "corpusid"):
                    clauses.append(_term(kind, q, 20))
            if q.isascii() and q.isdigit():
                clauses.append(_term("corpusid", q))

    query: JsonValue = {"bool": {"minimum_should_match": 1, "should": clauses, "filter": filters}}
    order: dict[str, JsonValue] = {}
    if request.sort == "relevance" and request.flow == "paper" and not exact:
        # Scoring every match by phrase and citations takes seconds on common words, so only each
        # shard's best matches get it. Many titles tie on one word: citations need more of them.
        end = request.offset + request.limit
        window = 10_000 if len(q.split()) == 1 or end > 1_000 else 1_000
        phrase: JsonValue = {"match_phrase": {"title": {"query": fixed, "boost": 8}}}
        scored: JsonValue = {"bool": {"should": [_best_field(text, _SCORE), phrase, *clauses[1:]]}}
        prior: JsonValue = {
            "function_score": {
                "script_score": {"script": {"source": _CITATION_PRIOR}},
                "boost_mode": "replace",
            }
        }
        order["rescore"] = [
            _rescore(window, "total", scored, keep=0),
            _rescore(window, "multiply", prior),
        ]
    else:
        sort: JsonValue = {"_score": "desc"}
        if request.sort != "relevance":
            field = "year" if request.sort == "year_desc" else "citationcount"
            sort = {field: {"order": "desc", "missing": "_last"}}
        order["sort"] = [sort, {"corpusid": "asc"}]
    if request.flow == "paper" and not exact and fixes is None:
        order["suggest"] = {"spelling": {"text": q, "term": _SPELLING}}

    if detail and request.limit != 1:
        raise ValueError("detail requires one hit")
    return exact[0] if exact else request.flow, {
        "query": query,
        "from": request.offset,
        "size": request.limit,
        "timeout": "4s",
        **order,
        "track_total_hits": 1000,
        "_source": False,
        "script_fields": {
            "paper": {
                "script": {
                    "source": _PROJECT,
                    "params": {
                        "abstract_limit": (MAX_ABSTRACT if detail else 600) + 1,
                        "tldr_limit": (MAX_TLDR if detail else 400) + 1,
                    },
                }
            },
        },
    }
