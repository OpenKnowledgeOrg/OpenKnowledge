import pytest

from openknowledge_contracts.api import SearchRequest
from services.http import Problem
from services.search.query import identifier
from services.search.result import Hit, Reply


def test_arxiv_revision_is_only_removed_for_article_lookups() -> None:
    for q in ("https://arxiv.org/abs/1706.03762v7", "1706.03762v7", "10.48550/arXiv.1706.03762v7"):
        assert identifier(q) == ("ArXiv", "1706.03762")
    assert identifier("arxiv:hep-th/9901001v12") == ("ArXiv", "hep-th/9901001")
    assert identifier("a" + "-" * 480 + "/9901001v2") is None
    assert identifier("doi:10.1234/examplev7") == ("DOI", "10.1234/examplev7")


def test_only_v2_can_imply_the_abstract_source() -> None:
    for version in (None, 2, 3):
        source = {"corpusid": "42", "abstract": "Text", "contract_version": version}
        paper = Hit.model_validate({"_index": "papers", "fields": {"paper": [source]}}).paper()
        expected = ("Text", "s2") if version == 2 else (None, None)
        assert (paper.abstract, paper.abstract_source) == expected


def test_partial_pages_must_respect_the_reported_total() -> None:
    reply = Reply.model_validate(
        {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {"total": {"relation": "eq", "value": 5}, "hits": []},
        }
    )
    beyond = SearchRequest(q="example", offset=6)
    assert reply.page(beyond, "paper").data == []
    for relation in ("eq", "gte"):
        reply.hits.total.relation = relation
        with pytest.raises(Problem):
            reply.page(SearchRequest(q="example"), "paper")
    reply.hits.hits.append(
        Hit.model_validate({"_index": "papers", "fields": {"paper": [{"corpusid": "1"}]}})
    )
    assert len(reply.page(beyond, "paper").data) == 1
    reply.hits.total.relation = "eq"
    with pytest.raises(Problem):
        reply.page(beyond, "paper")
