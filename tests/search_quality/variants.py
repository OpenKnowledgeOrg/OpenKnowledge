"""Ranking experiments: each changes the body that the service's own query builder made."""

import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TypedDict, cast

from pydantic import JsonValue

from openknowledge_contracts.api import Flow, Identifier, SearchRequest
from services.search import query
from services.search.query import build_query, is_title

# The service's own prior and word rules, so that the experiments change only what they say.
_CITATION_PRIOR: str = query._CITATION_PRIOR  # pyright: ignore[reportPrivateUsage]
_WORD: re.Pattern[str] = query._WORD  # pyright: ignore[reportPrivateUsage]

type Built = tuple[Flow | Identifier, dict[str, JsonValue]]


class BuildArgs(TypedDict, total=False):
    """What the service passes to ``build_query``; a second search carries the spelling fixes."""

    detail: bool
    fixes: Mapping[str, str] | None
    empty_retry: bool
    authors: int


type Change = Callable[[SearchRequest, Built, BuildArgs], Built]
# Not part of a number such as the arXiv ID 1810.04805.
_YEAR = re.compile(r"(?<!\w)(?<!\d\.)(1[89][0-9]{2}|20[0-4][0-9])(?!\w)(?!\.\d)")


def _nodes(value: Any, key: str) -> Iterator[dict[str, Any]]:  # noqa: ANN401
    """Every object under ``key`` anywhere in the body."""
    if isinstance(value, dict):
        for k, v in cast(dict[str, Any], value).items():
            if k == key and isinstance(v, dict):
                yield cast(dict[str, Any], v)
            yield from _nodes(v, key)
    elif isinstance(value, list):
        for v in cast(list[Any], value):
            yield from _nodes(v, key)


def _ranked(built: Built) -> bool:
    return built[0] == "paper" and "rescore" in built[1]


def _rescore_should(body: dict[str, JsonValue]) -> list[JsonValue]:
    rescore = cast(list[dict[str, Any]], body["rescore"])
    return rescore[0]["query"]["rescore_query"]["bool"]["should"]


def tie_breaker(share: float) -> Change:
    """A paper's other fields count too, so an author and a title word add up."""

    def change(request: SearchRequest, built: Built, args: BuildArgs) -> Built:
        if built[0] == "paper":
            for node in _nodes(built[1], "dis_max"):
                node["tie_breaker"] = share
        return built

    return change


def year(boost: float) -> Change:
    """A year next to other words in a short search is the paper's year, not a title word."""

    def change(request: SearchRequest, built: Built, args: BuildArgs) -> Built:
        found = _YEAR.findall(request.q)
        rest = _YEAR.sub(" ", request.q).strip()
        if not (_ranked(built) and found and _WORD.search(rest) and not is_title(request.q)):
            return built
        # The rest gets the service's whole ranking, the cover bonus among it.
        rebuilt = build_query(request.model_copy(update={"q": rest}), **args)
        # Without the year the rest can be an identifier, which has no ranking to add to.
        if not _ranked(rebuilt):
            return built
        bonus: JsonValue = {
            "constant_score": {"filter": {"terms": {"year": found}}, "boost": boost}
        }
        _rescore_should(rebuilt[1]).append(bonus)
        return rebuilt

    return change


def prior(weight: float, pivot: float) -> Change:
    """A stronger or weaker citation prior: 1 + weight * c / (c + pivot)."""
    source = _CITATION_PRIOR.replace("0.5 * (c / (c + 100.0))", f"{weight} * (c / (c + {pivot}))")
    assert source != _CITATION_PRIOR

    def change(request: SearchRequest, built: Built, args: BuildArgs) -> Built:
        for node in _nodes(built[1], "script"):
            if node.get("source") == _CITATION_PRIOR:
                node["source"] = source
        return built

    return change


def both(
    *changes: Change,
) -> Change:
    def change(request: SearchRequest, built: Built, args: BuildArgs) -> Built:
        for c in changes:
            built = c(request, built, args)
        return built

    return change


# The service ranks with the cover bonus since it was measured here as "cover"; these change that
# ranking. Before it, "year", "year_p1k" and "year_p2k" were "cover_year", "all_p1k" and "all".
VARIANTS: dict[str, Change] = {
    "tie03": tie_breaker(0.3),
    "prior1": prior(1.0, 100),
    "prior2k": prior(2.0, 1000),
    "year": year(30),
    # The year change builds the body again, so it comes first.
    "year_p1k": both(year(30), prior(1.0, 1000)),
    "year_p2k": both(year(30), prior(2.0, 1000)),
}
