"""Paper and topic search policies, without caller-controlled ranking or scripts."""

import re
import unicodedata
from collections.abc import Mapping
from urllib.parse import unquote

from pydantic import JsonValue

from openknowledge_contracts.api import (
    MAX_ABSTRACT,
    MAX_CITED_AUTHORS,
    MAX_TLDR,
    WINDOW,
    AuthorRequest,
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
# Added in the rescore when every word of a short search is in the title or the authors.
_COVER_BOOST = 30
_COVER_WORDS = 7
# A word as the index splits it, about.
_WORD = re.compile(r"\w+(?:['’]\w+)*")
# Question words that the text fields keep, and Lucene's English stop words, which they drop.
_QUESTION = frozenset("how does what".split())
_STOP = _QUESTION | frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then"
    " there these they this to was will with".split()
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
_FUZZY: dict[str, JsonValue] = {"fuzziness": "AUTO", "prefix_length": 1, "max_expansions": 25}
# The store refuses a query of more than 1,024 clauses, and each similar word is one per field.
_FUZZY_CLAUSES = 1000


_ARXIV = re.compile(r"([0-9]{4}\.[0-9]{4,5}|[A-Za-z][A-Za-z.-]{0,31}/[0-9]{7})(?:[vV][1-9][0-9]*)?")


def _arxiv_id(value: str) -> str:
    # The index stores the article identifier, not the revision in the citation.
    match = _ARXIV.fullmatch(value)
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


def is_topic(request: SearchRequest) -> bool:
    # Bare arXiv and numeric IDs can also match as text in the keyword search.
    return (
        request.flow == "topic"
        and request.sort == "relevance"
        and not request.q.isdecimal()
        and not _ARXIV.fullmatch(request.q)
        and not re.fullmatch(r"[a-z]\d{2}-\d{4}|\d{4}\.[\w-]+\.\d+", request.q, re.I)
        and not re.fullmatch(r"(?:dblp:)?[a-z]+/\S+/\S+", request.q, re.I)
        and identifier(request.q) is None
    )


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
// The source often holds empty strings for unknown values.
String given(def s) {
    return s instanceof String && !s.trim().isEmpty() ? s.trim() : null;
}
def d = params._source;
def authorName = null;
if (params.author_id != null && d.authors != null) {
    for (def a : d.authors) {
        if (a?.authorId == params.author_id && given(a.name) != null) {
            authorName = label(given(a.name), 256);
            break;
        }
    }
}
if (params.name_only == true) return ['corpusid': d.corpusid, 'author_name': authorName];
def ids = d.externalids;
def origin = d.abstract_source;
// Only an absent v2 field can imply S2. Never turn malformed provenance into null.
if (d.containsKey('abstract_source') && !(origin instanceof String && origin.length() <= 16)) {
    origin = 'unknown';
}
def authors = null;
def authorIds = null;
if (d.authors != null) {
    authors = [];
    authorIds = [];
    for (int i = 0; i < 5 && i < d.authors.size(); ++i) {
        authors.add(label(d.authors[i]?.name, 256));
        authorIds.add(identifier(given(d.authors[i]?.authorId), 12));
    }
}
def paper = [
    'corpusid': d.corpusid, 'contract_version': d.contract_version,
    'title': label(d.title, 2048), 'venue': label(d.venue, 512),
    'authors': authors, 'author_ids': authorIds, 'author_name': authorName,
    'author_count': d.authors == null ? null : d.authors.size(),
    'abstract': prefix(d.abstract, params.abstract_limit),
    'abstract_source': origin,
    'tldr': prefix(d.tldr, params.tldr_limit),
    'year': d.year, 'citationcount': d.citationcount, 'referencecount': d.referencecount,
    'isopenaccess': d.isopenaccess, 'source_release': d.source_release,
    'externalids': ['DOI': identifier(ids?.DOI, 1024), 'ArXiv': identifier(ids?.ArXiv, 128),
                    'PubMed': identifier(ids?.PubMed, 32)]
];
if (params.citation) {
    def cited = [];
    def citedIds = [];
    for (int i = 0; d.authors != null && i < params.authors_limit && i < d.authors.size(); ++i) {
        cited.add(label(d.authors[i]?.name, 256));
        citedIds.add(identifier(given(d.authors[i]?.authorId), 12));
    }
    def types = [];
    if (d.publicationtypes instanceof List) {
        for (def t : d.publicationtypes) {
            if (types.size() >= 16) break;
            String kept = given(t);
            if (kept != null && kept.length() <= 64) types.add(kept);
        }
    }
    def journal = d.journal instanceof Map ? d.journal : [:];
    def published = given(d.publicationdate);
    paper.cited_authors = cited;
    paper.cited_author_ids = citedIds;
    paper.journal = label(given(journal.name), 512);
    paper.volume = identifier(given(journal.volume), 64);
    paper.pages = identifier(given(journal.pages), 64);
    paper.publicationdate = published != null && published.length() == 10 ? published : null;
    paper.publicationtypes = types;
}
return paper;
"""


def is_title(q: str) -> bool:
    """Whether the search is so long that it is probably a whole title."""
    return estimated_words(q) >= 8


def _without(words: frozenset[str], q: str) -> str:
    def keep(match: re.Match[str]) -> str:
        return "" if re.sub(r"['’]s$", "", match[0].lower()) in words else match[0]

    return _WORD.sub(keep, q)


def _best_field(
    q: str, added: list[str], *, exact: bool, options: dict[str, JsonValue]
) -> JsonValue:
    """Score a paper by its best field, with the ``added`` words next to those of ``q``."""
    whole = " ".join([q, *added])
    # Long texts are full of question words, which makes them slow to search and says little.
    topic = " ".join([_without(_QUESTION, q), *added])
    fields = {
        "title": (whole, 5),
        "tldr": (topic, 2),
        "abstract": (topic, 1),
        "authors.name": (whole, 3),
    }
    if exact:
        fields["title.exact"] = whole, 5
    return {
        "dis_max": {
            "queries": [
                {"match": {field: {"query": text, "boost": boost, **options}}}
                for field, (text, boost) in fields.items()
            ]
        }
    }


def _all_words(
    q: str,
    fixes: Mapping[str, str],
    fields: list[JsonValue],
    *,
    sorted_search: bool = False,
    empty_retry: bool = False,
) -> JsonValue | None:
    """Each meaningful word must occur in a field, as written or corrected."""
    # Short misspellings can have many close terms. Only expand this far on an empty sort.
    expansions = min(50, _FUZZY_CLAUSES // (len(fields) * max(1, estimated_words(q))))

    def match(text: str, *, fuzzy: bool = False) -> JsonValue:
        settings = {**_FUZZY, "max_expansions": expansions} if fuzzy else {}
        return {"multi_match": {"query": text, "fields": fields, "operator": "and", **settings}}

    def stop(word: str) -> bool:
        return re.sub(r"['’]s$", "", word.lower()) in _STOP

    def kept(word: str) -> bool:
        # A word corrected to a stop word ("teh" to "the") counts as one, as the title drops it.
        return not stop(word) and not stop(fixes.get(word.lower(), word))

    # Some scripts split into many more words than they hold; the bonus stays at a short search.
    minimum = 1 if sorted_search else 2
    if is_title(q) or not minimum <= sum(map(kept, _WORD.findall(q))) <= _COVER_WORDS:
        return None
    every: list[JsonValue] = []
    # One clause per piece between spaces, so the index's analyzer splits it as it split the
    # title: "3.14" stays one term, and "神经" becomes two that must both be there.
    for piece in q.split():
        written = _WORD.sub(lambda m: m[0] if kept(m[0]) else " ", piece)
        if not _WORD.search(written):
            continue
        fixed = _WORD.sub(lambda m: fixes.get(m[0].lower(), m[0]) if kept(m[0]) else " ", piece)
        if sorted_search and (
            year := re.fullmatch(r"\W*([0-9]{4})(?:[-–]([0-9]{4}))?\W*", written)
        ):
            start, end = year.groups()
            published: JsonValue = (
                {"range": {"year": {"gte": int(start), "lte": int(end)}}}
                if end
                else {"term": {"year": int(start)}}
            )
            every.append({"bool": {"should": [match(written), published]}})
        elif fixed != written:
            every.append({"bool": {"should": [match(written), match(fixed)]}})
        else:
            every.append(match(written, fuzzy=empty_retry))
    return {"bool": {"must": every}}


def _cover(q: str, fixes: Mapping[str, str]) -> JsonValue | None:
    cover = _all_words(q, fixes, ["title", "authors.name"])
    if cover is None:
        return None
    return {"constant_score": {"filter": cover, "boost": _COVER_BOOST}}


def _rescore(mode: str, query: JsonValue, *, keep: int = 1) -> JsonValue:
    rescore = {"rescore_query": query, "score_mode": mode, "query_weight": keep}
    # No page reaches past WINDOW, so paging never mixes two scores.
    return {"window_size": WINDOW, "query": rescore}


def build_query(
    request: SearchRequest,
    *,
    detail: bool = False,
    fixes: Mapping[str, str] | None = None,
    empty_retry: bool = False,
    authors: int = MAX_CITED_AUTHORS,
) -> tuple[Flow | Identifier, dict[str, JsonValue]]:
    """Build the store's search.

    The second search for a request gets ``fixes``, misspelled words with their likely spelling.
    Without any it looks for similar words, which is slow on common words. A detail carries at
    most ``authors`` authors for its reference.
    """
    q = request.q
    exact = identifier(q)
    sorted_search = request.sort != "relevance"
    if sorted_search and not exact:
        # Keep numeric commas as the analyzer does, including in 1,2-dichloroethane.
        q = re.sub(r";|(?<![0-9]),|,(?![0-9])", " ", unicodedata.normalize("NFC", q))
        q = re.sub(r"(?<=\s)et\s+al\b\.?", " ", q, flags=re.I)
    fixed = _WORD.sub(lambda m: (fixes or {}).get(m[0].lower(), m[0]), q)
    added = [*(fixes or {}).values()]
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

    options: dict[str, JsonValue] = {}
    clauses: list[JsonValue] = []
    if exact:
        clauses.append(_term(*exact))
    else:
        if request.flow == "topic":
            required_terms = "1"
            if sorted_search and is_title(q):
                required_terms = "-2" if empty_retry else "-1"
            clauses.append(
                {
                    "multi_match": {
                        "query": fixed if sorted_search else q,
                        "type": "most_fields",
                        "fields": ["title", "tldr", "abstract"],
                        "minimum_should_match": required_terms,
                    }
                }
            )
        else:
            if is_title(q):
                # A field may miss one word and one of each corrected pair.
                options["minimum_should_match"] = str(-1 - len(added))
            elif fixes is not None and not added:
                options = _FUZZY
            # title.exact repeats most of title. Without it the store can skip weak papers, but
            # only it can find a title of nothing but stop words.
            only_stop = not _WORD.search(_without(_STOP, q))
            clauses.append(_best_field(q, added, exact=only_stop, options=options))
        if sorted_search and not is_title(q):
            # Sorting discards the score, so a weak match cannot be demoted later.
            fields: list[JsonValue] = ["title", "tldr", "abstract"]
            if request.flow == "paper":
                fields.append("authors.name")
            required = _all_words(
                q, fixes or {}, fields, sorted_search=True, empty_retry=empty_retry
            )
            if required is not None:
                clauses[0] = required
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
        # shard's best matches get it.
        phrases: list[JsonValue] = [
            {"match_phrase": {"title": {"query": title, "boost": 8}}}
            for title in dict.fromkeys((q, fixed))
        ]
        text = _best_field(q, added, exact=True, options=options)
        cover = _cover(q, fixes or {})
        bonus = [cover] if cover is not None else []
        scored: JsonValue = {"bool": {"should": [text, *phrases, *clauses[1:], *bonus]}}
        prior: JsonValue = {
            "function_score": {
                "script_score": {"script": {"source": _CITATION_PRIOR}},
                "boost_mode": "replace",
            }
        }
        order["rescore"] = [
            _rescore("total", scored, keep=0),
            _rescore("multiply", prior),
        ]
    else:
        sort: JsonValue = {"_score": "desc"}
        if request.sort != "relevance":
            field = "year" if request.sort == "year_desc" else "citationcount"
            sort = {field: {"order": "desc", "missing": "_last"}}
        order["sort"] = [sort, {"corpusid": "asc"}]
    if (request.flow == "paper" or sorted_search) and not exact and fixes is None:
        order["suggest"] = {"spelling": {"text": q, "term": _SPELLING}}

    if detail and request.limit != 1:
        raise ValueError("detail requires one hit")
    return exact[0] if exact else request.flow, {
        "query": query,
        "from": request.offset,
        "size": request.limit,
        **order,
        "track_total_hits": 1000,
        **_projection(detail=detail, citation=detail, authors=authors),
    }


def build_lookup(ids: list[str], authors: int = MAX_CITED_AUTHORS) -> dict[str, JsonValue]:
    """Find papers by corpus ID, each with what a reference needs."""
    return {
        "query": {"bool": {"filter": [{"terms": {"corpusid": list[JsonValue](ids)}}]}},
        "size": len(ids),
        "track_total_hits": True,
        **_projection(detail=False, citation=True, authors=authors),
    }


def author_query(author_id: str, query: AuthorRequest) -> dict[str, JsonValue]:
    field = "year" if query.sort == "year" else "citationcount"
    # A fixed sample keeps the heading independent of page size, offset and sort.
    sample: dict[str, JsonValue] = {
        "size": 5,
        "sort": [{"citationcount": {"order": "desc", "missing": "_last"}}, {"corpusid": "asc"}],
        "_source": False,
        "script_fields": _name_fields(author_id),
    }
    return {
        "query": {"bool": {"filter": {"term": {"authors.authorId": author_id}}}},
        "sort": [{field: {"order": "desc", "missing": "_last"}}, {"corpusid": "asc"}],
        "track_total_hits": True,
        "from": query.offset,
        "size": query.limit,
        "aggs": {"names": {"top_hits": sample}},
        **_projection(detail=False, citation=False, authors=MAX_CITED_AUTHORS, author_id=author_id),
    }


def _name_fields(author_id: str) -> JsonValue:
    params: dict[str, JsonValue] = {"author_id": author_id, "name_only": True}
    return {"paper": {"script": {"source": _PROJECT, "params": params}}}


def author_summary(author_id: str) -> dict[str, JsonValue]:
    return {
        "query": {"bool": {"filter": {"term": {"authors.authorId": author_id}}}},
        # OpenSearch 3.9 can flag size zero as terminated_early. One small hit also
        # tells us whether the papers alias changed between the two requests.
        "size": 1,
        "_source": False,
        "script_fields": _name_fields(author_id),
        "track_total_hits": True,
        "aggs": {
            "citations": {"sum": {"field": "citationcount"}},
            "years": {"histogram": {"field": "year", "interval": 1, "min_doc_count": 1}},
            "fields": _top("s2fieldsofstudy.category"),
            "venues": _top("venue"),
        },
    }


def _top(field: str) -> JsonValue:
    # Avoid building global ordinals for every venue. Read one original spelling per bucket.
    return {
        "terms": {"field": field, "size": 5, "exclude": [""], "execution_hint": "map"},
        "aggs": {"sample": {"top_hits": {"size": 1, "_source": [field]}}},
    }


def _projection(
    *, detail: bool, citation: bool, authors: int, author_id: str | None = None
) -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {
        "abstract_limit": (MAX_ABSTRACT if detail else 600) + 1,
        "tldr_limit": (MAX_TLDR if detail else 400) + 1,
        "citation": citation,
        "authors_limit": authors,
    }
    if author_id is not None:
        params["author_id"] = author_id
    return {
        "_source": False,
        "script_fields": {"paper": {"script": {"source": _PROJECT, "params": params}}},
    }


def paper_fields() -> JsonValue:
    """The script fields of a search page's paper, for other lookups."""
    return _projection(detail=False, citation=False, authors=MAX_CITED_AUTHORS)["script_fields"]
