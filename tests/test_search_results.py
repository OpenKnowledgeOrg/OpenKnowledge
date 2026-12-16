from services.search.result import Hit


def test_only_v2_can_imply_the_abstract_source() -> None:
    for version in (None, 2, 3):
        source = {"corpusid": "42", "abstract": "Text", "contract_version": version}
        paper = Hit.model_validate({"_index": "papers", "_source": source}).paper()
        expected = ("Text", "s2") if version == 2 else (None, None)
        assert (paper.abstract, paper.abstract_source) == expected
