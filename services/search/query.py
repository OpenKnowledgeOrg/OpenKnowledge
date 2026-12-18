"""DevTool's default paper and topic policies, without caller-controlled ranking or scripts."""

import re
from urllib.parse import unquote

from pydantic import JsonValue

from openknowledge_contracts.api import MAX_ABSTRACT, MAX_TLDR, Flow, Identifier, SearchRequest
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


def build_query(
    request: SearchRequest, *, detail: bool = False
) -> tuple[Flow | Identifier, dict[str, JsonValue]]:
    q = request.q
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
    required: dict[str, JsonValue] = {"minimum_should_match": 1}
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
            # Five fields at 25 expansions per term approach 1,024 clauses at eight
            # words. Count punctuation-separated words too, as an analyzer estimate.
            match: dict[str, JsonValue] = {
                "query": q,
                "type": "best_fields",
                "fields": ["title^5", "title.exact^5", "tldr^2", "abstract", "authors.name^3"],
            }
            if len(re.findall(r"[^\W_]+", q)) >= 8:
                # Require all but one term in a field. The phrase can boost the
                # match, but scoring it independently times out on common words.
                match["minimum_should_match"] = "-1"
                required = {"must": [{"multi_match": match}]}
            else:
                match.update(
                    fuzziness="AUTO", prefix_length=1, max_expansions=25, minimum_should_match="1"
                )
                clauses.append({"multi_match": match})
            clauses.append({"match_phrase": {"title": {"query": q, "boost": 8}}})
        if not any(c.isspace() for c in q):
            for kind in dict.fromkeys(_PREFIXES.values()):
                if kind not in ("DOI", "corpusid"):
                    clauses.append(_term(kind, q, 20))
            if q.isascii() and q.isdigit():
                clauses.append(_term("corpusid", q))

    query: JsonValue = {"bool": {**required, "should": clauses, "filter": filters}}
    sort: JsonValue = {"_score": "desc"}
    if request.sort != "relevance":
        field = "year" if request.sort == "year_desc" else "citationcount"
        sort = {field: {"order": "desc", "missing": "_last"}}
    elif not exact and request.flow == "paper":
        query = {
            "function_score": {
                "query": query,
                "script_score": {"script": {"source": _CITATION_PRIOR}},
                "boost_mode": "multiply",
            }
        }

    if detail and request.limit != 1:
        raise ValueError("detail requires one hit")
    return exact[0] if exact else request.flow, {
        "query": query,
        "from": request.offset,
        "size": request.limit,
        "timeout": "4s",
        "sort": [sort, {"corpusid": "asc"}],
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
