"""Ordinary known papers, drawn at random, and their queries by fixed rules.

The 32 famous papers are among the most cited there are, so a stronger citation prior has to look
good on them. These papers show what it does to ordinary ones:

- **Draw:** random corpus IDs, ``random.Random(SEED)``, uniform over 1 to 300,000,000 (above the
  highest ID in the index), looked up in batches of 500 in the order drawn. A record counts if it
  has a DOI or arXiv ID, a year, a first author with a surname, and a real title (3 to 30 words,
  mostly Latin letters, not all capitals, not front matter, an erratum or the like). Each is put in
  its bucket by citation count (0-5, 6-50, 51-500) until the bucket holds 20, at most 4 per first
  field of study in a bucket so that fields spread. Inside a bucket the papers alternate between
  half ``a`` and half ``b``: ranking changes are chosen on ``a`` and confirmed on ``b``.
- **Queries:** clean title; typo (in the title's longest word of 6 or more letters, the third and
  fourth letters swapped); partial title (the words that are not stop words, without the first and
  after the sixth, for titles with 4 or more); first author's surname and year; surname and the
  title's longest word that is not a stop word.
- **Overlaps:** the famous papers in an order shuffled with the same seed; for the first 10 that
  have one, the best title match with at most 50 citations, a DOI or arXiv ID, a real title and
  other words than the famous title. The query is that paper's clean title; it should come first.

Expected papers are the drawn records themselves, so ranking played no part in choosing them,
except in finding the overlaps. Run ``python -m tests.search_quality sample`` once; it rewrites the
ordinary part of ``queries.json``.
"""

import random
import re
import sys
import time
from typing import Any, cast

import httpx

from services.search import query
from services.search.papers import Settings

SEED = 20261225
BUCKETS = {"c0_5": (0, 5), "c6_50": (6, 50), "c51_500": (51, 500)}
PER_BUCKET = 20
PER_FIELD = 4
OVERLAPS = 10
IDS = ("DOI", "ArXiv")
# Between searches, so that the check never competes with people for the store.
PAUSE_SECONDS = 0.5
_STOP: frozenset[str] = query._STOP  # pyright: ignore[reportPrivateUsage]
_WORD: re.Pattern[str] = query._WORD  # pyright: ignore[reportPrivateUsage]
_JUNK = re.compile(
    r"^(front|back) matter|^(table of )?contents|^index\b|^errat|^corrigend|^correction|^editorial"
    r"|^preface|^abstracts?\b|^reviewers|^announcement|^issue information|^book review|^untitled"
    r"|^cover\b|^in this issue|^retraction",
    re.IGNORECASE,
)
_SOURCE = [
    "corpusid",
    "title",
    "year",
    "citationcount",
    "externalids",
    "authors",
    "s2fieldsofstudy",
]


def real_title(title: str | None) -> bool:
    if not title:
        return False
    words = _WORD.findall(title)
    letters = [c for c in title if c.isalpha()]
    latin = [c for c in letters if c < "\u0250"]
    return (
        3 <= len(words) <= 30
        and len(latin) >= 0.9 * len(letters) > 0
        and not title.isupper()
        and not _JUNK.search(title.strip())
    )


def surname(doc: dict[str, Any]) -> str | None:
    authors = cast(list[dict[str, Any]], doc.get("authors") or [])
    name = str((authors[0].get("name") if authors else None) or "")
    last = (name.split() or [""])[-1].strip(".,").lower()
    return last if len(last) >= 2 and last.isalpha() else None


def _content(title: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(title) if w.lower() not in _STOP]


def _typo(title: str) -> str | None:
    words = [w for w in _WORD.findall(title) if w.isalpha() and len(w) >= 6]
    if not words:
        return None
    word = max(words, key=len)
    if word[2].lower() == word[3].lower():
        return None
    word = word.lower()
    return title.lower().replace(word, word[:2] + word[3] + word[2] + word[4:], 1)


def queries(key: str, doc: dict[str, Any]) -> list[dict[str, Any]]:
    title: str = doc["title"].strip()
    content = _content(title)
    name = surname(doc)
    longest = max(content, key=len) if content else None
    made = [("title", title), ("typo", _typo(title))]
    made.append(("partial", " ".join(content[1:6]) if len(content) >= 4 else None))
    made.append(("author_year", f"{name} {doc['year']}" if name else None))
    made.append(("author_word", f"{name} {longest}" if name and longest else None))
    return [{"q": q, "kind": kind, "expect": [key]} for kind, q in made if q]


def _ids(doc: dict[str, Any]) -> str | None:
    ids = cast(dict[str, str], doc.get("externalids") or {})
    if ids.get("DOI"):
        return f"doi:{ids['DOI']}"
    return f"arxiv:{ids['ArXiv']}" if ids.get("ArXiv") else None


def _field(doc: dict[str, Any]) -> str:
    fields = cast(list[dict[str, str]], doc.get("s2fieldsofstudy") or [])
    return fields[0].get("category", "none") if fields else "none"


def _search(client: httpx.Client, body: dict[str, Any]) -> list[dict[str, Any]]:
    reply = client.post("/papers/_search", json=body | {"timeout": "10s", "_source": _SOURCE})
    reply.raise_for_status()
    time.sleep(PAUSE_SECONDS)
    found = reply.json()
    # A partial answer would draw other papers than a full one.
    if found.get("timed_out") or found.get("_shards", {}).get("failed"):
        sys.exit("the store answered only in part; draw again later")
    return [h["_source"] for h in found["hits"]["hits"]]


def draw(client: httpx.Client) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(SEED)
    chosen: dict[str, list[dict[str, Any]]] = {b: [] for b in BUCKETS}
    seen: set[str] = set()
    for _ in range(100):
        batch = [str(rng.randint(1, 300_000_000)) for _ in range(500)]
        found = {
            d["corpusid"]: d
            for d in _search(client, {"size": 500, "query": {"terms": {"corpusid": batch}}})
        }
        for doc in (found[i] for i in batch if i in found):
            c = doc.get("citationcount") or 0
            bucket = next((b for b, (lo, hi) in BUCKETS.items() if lo <= c <= hi), None)
            if (
                bucket is None
                or doc["corpusid"] in seen
                or len(chosen[bucket]) >= PER_BUCKET
                or not (
                    _ids(doc) and doc.get("year") and surname(doc) and real_title(doc.get("title"))
                )
                or sum(_field(d) == _field(doc) for d in chosen[bucket]) >= PER_FIELD
            ):
                continue
            chosen[bucket].append(doc)
            seen.add(doc["corpusid"])
        print({b: len(d) for b, d in chosen.items()}, file=sys.stderr)
        if all(len(d) >= PER_BUCKET for d in chosen.values()):
            return chosen
    sys.exit("not enough papers drawn")


def overlap(client: httpx.Client, famous: dict[str, str]) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(SEED)
    found: list[tuple[str, dict[str, Any]]] = []
    for key in rng.sample(sorted(famous), len(famous)):
        title = famous[key]
        body = {
            "size": 20,
            "query": {
                "bool": {
                    "must": {"match": {"title": title}},
                    "filter": [
                        {"range": {"citationcount": {"lte": 50}}},
                        {
                            "bool": {
                                "should": [{"exists": {"field": f"externalids.{k}"}} for k in IDS]
                            }
                        },
                    ],
                }
            },
        }
        for doc in _search(client, body):
            other = _content(doc["title"] or "") != _content(title)
            if other and real_title(doc["title"]) and _ids(doc):
                found.append((key, doc))
                break
        if len(found) == OVERLAPS:
            break
    return found


def sample(data: dict[str, Any]) -> dict[str, Any]:
    """The query set with its ordinary part drawn again."""
    papers = {k: p for k, p in data["papers"].items() if p.get("group", "famous") == "famous"}
    kept = [q for q in data["queries"] if all(k in papers for k in q.get("expect", []))]
    # The service's own store settings, so a private CA works here too.
    store = Settings()
    if not (store.opensearch_url and store.opensearch_username and store.opensearch_password):
        sys.exit("OPENSEARCH_URL, OPENSEARCH_USERNAME and OPENSEARCH_PASSWORD are needed")
    auth = (store.opensearch_username, store.opensearch_password.get_secret_value())
    tls = store.store_tls() or True
    with httpx.Client(
        base_url=str(store.opensearch_url), auth=auth, timeout=30, verify=tls, trust_env=False
    ) as client:
        drawn = draw(client)
        overlaps = overlap(client, {k: p["title"] for k, p in papers.items()})
    added: list[dict[str, Any]] = []
    for bucket, docs in drawn.items():
        for i, doc in enumerate(docs):
            key = f"o{doc['corpusid']}"
            papers[key] = _paper(doc, bucket, "ab"[i % 2])
            added += queries(key, doc)
    for famous, doc in overlaps:
        key = f"o{doc['corpusid']}"
        if key in papers:
            sys.exit(f"{key} is both drawn and an overlap, or two overlaps; check by hand")
        papers[key] = _paper(doc, f"overlap:{famous}", None)
        added.append({"q": doc["title"].strip(), "kind": "overlap", "expect": [key]})
    every = [(q["q"], q["kind"]) for q in kept + added]
    if twice := {k for k in every if every.count(k) > 1}:
        sys.exit(f"queries that two papers share, check by hand: {sorted(twice)}")
    return {"papers": papers, "queries": kept + added}


def _paper(doc: dict[str, Any], bucket: str, half: str | None) -> dict[str, Any]:
    paper = {
        "id": _ids(doc),
        "title": doc["title"].strip(),
        "corpusids": [doc["corpusid"]],
        "group": "ordinary",
        "bucket": bucket,
        "citations": doc.get("citationcount") or 0,
        "year": doc.get("year"),
        "field": _field(doc),
    }
    return paper | ({"half": half} if half else {})
