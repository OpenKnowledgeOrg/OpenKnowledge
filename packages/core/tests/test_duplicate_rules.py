"""Unit tests for canonical v2 duplicate-detection rules (pure core, zero vendor imports)."""

from __future__ import annotations

import collections
import random
from typing import Any

import pytest

from openknowledge_core.duplicates import rules


def _classify(**overrides: Any) -> rules.PairClassification:  # noqa: ANN401
    base: dict[str, Any] = {
        "pass_id": 4,
        "title_a": (
            "Adaptive Finite Element Methods for Nonlinear Elliptic Partial Differential Equations"
        ),
        "title_b": (
            "Adaptive Finite Element Methods for Nonlinear Elliptic Partial Differential Equations"
        ),
        "authors_a": ["John A. Smith", "Maria Lopez"],
        "authors_b": ["J. A. Smith", "M. Lopez"],
        "year_a": 2021,
        "year_b": 2021,
        "doi_a": None,
        "doi_b": None,
        "arxiv_a": None,
        "arxiv_b": None,
        "venue_a": "Journal of Computational Physics",
        "venue_b": "Journal of Computational Physics",
        "journal_a": "Journal of Computational Physics",
        "journal_b": "Journal of Computational Physics",
        "pubtypes_a": ["JournalArticle"],
        "pubtypes_b": ["JournalArticle"],
    }
    base.update(overrides)
    return rules.classify_pair_v2(**base)


class TestFix1VetoAndRescue:
    def test_publisher_doi_conflict_hard_veto(self) -> None:
        res = _classify(pass_id=4, doi_a="10.1000/journal.a", doi_b="10.1000/journal.b")
        assert res["cls"] == "doi_veto"
        assert res["pub_doi_conflict"] is True

    def test_preprint_vs_publisher_doi_is_version_not_veto(self) -> None:
        res = _classify(
            pass_id=4,
            doi_a="10.48550/arXiv.2101.01234",
            doi_b="10.1016/j.jcp.2021.110001",
            venue_a="arXiv",
            venue_b="Journal of Computational Physics",
        )
        assert res["cls"] == "version"
        assert res["pub_doi_conflict"] is False

    def test_two_preprint_dois_is_version(self) -> None:
        res = _classify(
            pass_id=4,
            doi_a="10.1101/2021.01.01.123456",
            doi_b="10.21203/rs.3.rs-99999/v1",
            venue_a="bioRxiv",
            venue_b="Research Square",
        )
        assert res["cls"] == "version"

    def test_same_publisher_doi_exact_title_is_dup_high(self) -> None:
        res = _classify(
            pass_id=4,
            doi_a="https://doi.org/10.1016/J.JCP.2021.110001",
            doi_b="10.1016/j.jcp.2021.110001",
        )
        assert res["cls"] == "dup_high"
        assert res["doi_same"] is True

    def test_choice_book_review_is_companion(self) -> None:
        res = _classify(
            pass_id=4,
            doi_a="10.5860/choice.50-1234",
            doi_b="10.1093/oso/9780198812345.001.0001",
        )
        assert res["cls"] == "companion"

    def test_notice_prefix_xor_always_companion_even_with_same_doi(self) -> None:
        res = _classify(
            pass_id=1,
            title_a="Adaptive Finite Element Methods for Nonlinear Elliptic Equations",
            title_b="Erratum: Adaptive Finite Element Methods for Nonlinear Elliptic Equations",
            doi_a="10.1016/j.jcp.2021.110001",
            doi_b="10.1016/j.jcp.2021.110001",
        )
        assert res["cls"] == "companion"

    def test_front_matter_veto(self) -> None:
        res = _classify(
            pass_id=4,
            title_a="Editorial Board Vol. 42 Issue 3",
            title_b="Editorial Board Vol. 42 Issue 3",
            doi_a=None,
            doi_b=None,
        )
        assert res["cls"] == "series"
        assert res["front_matter"] is True

    @pytest.mark.parametrize(
        ("ta", "tb"),
        [
            (
                "Studies on Marine Crustaceans of the North Pacific Part I",
                "Studies on Marine Crustaceans of the North Pacific Part II",
            ),
            (
                "Annual Survey of European Monetary Policy 2015",
                "Annual Survey of European Monetary Policy 2016",
            ),
            (
                "Quantum Transport in Mesoscopic Systems Volume 1",
                "Quantum Transport in Mesoscopic Systems Volume 2",
            ),
        ],
    )
    def test_series_part_numeral_veto(self, ta: str, tb: str) -> None:
        shared = _classify(
            pass_id=2, title_a=ta, title_b=tb, doi_a="10.1234/book", doi_b="10.1234/book"
        )
        assert shared["cls"] == "series"
        res = _classify(pass_id=5, title_a=ta, title_b=tb)
        assert res["cls"] == "series"
        assert res["series_conflict"] is True

    def test_bilingual_p1_id_rescue(self) -> None:
        res = _classify(
            pass_id=1,
            title_a=(
                "On the Stability of Nonlinear Stochastic Differential Equations in Hilbert Spaces"
            ),
            title_b=(
                "Sur la stabilite des equations differentielles stochastiques "
                "non lineaires dans les espaces de Hilbert"
            ),
            authors_a=["Jean-Luc Moreau", "Anna Weber"],
            authors_b=["J. L. Moreau", "A. Weber"],
            doi_a="10.1007/s00440-021-01001-x",
            doi_b="10.1007/s00440-021-01001-x",
        )
        assert res["cls"] == "id_translated"
        assert res["tdist"] >= 0.30

    def test_clickhouse_multiset_dice_ngram_parity(self) -> None:
        a = rules.norm_title("Deep Learning for Medical Image Segmentation in Clinical Radiology")
        b = rules.norm_title(
            "Deep Learning for Medical Image Segmentation in Clinical Radiology Practice"
        )
        d = rules.ngram_distance(a, b)
        assert 0.0 < d < 0.10

    def test_part_marker_preserves_long_report_numbers_for_conflict_detection(self) -> None:
        masked_a, nums_a = rules.extract_part_signature("Technical report no 2019000123 on soils")
        masked_b, nums_b = rules.extract_part_signature("Technical report no 2019000124 on soils")
        assert masked_a == masked_b == "technical report <PART> on soils"
        assert nums_a == ("p:2019000123",)
        assert nums_b == ("p:2019000124",)
        assert rules.is_series_part_conflict(
            "Technical report no 2019000123 on soils",
            "Technical report no 2019000124 on soils",
        )


class TestFix2PubMedSurnames:
    def test_standard_and_comma_names(self) -> None:
        assert rules.extract_surname_keys("John A. Smith") == {"smith"}
        assert rules.extract_surname_keys("J. A. Smith") == {"smith"}
        assert rules.extract_surname_keys("Smith, John A.") == {"smith"}
        assert rules.extract_surname_keys("Smith J") == {"smith"}
        assert rules.extract_surname_keys("Smith J.") == {"smith"}
        assert rules.extract_surname_keys("John Smith Jr.") == {"smith"}
        assert rules.extract_surname_keys("Hans-Peter Müller") == {"muller"}

    def test_pubmed_consonant_initials_never_false_collide(self) -> None:
        assert rules.extract_surname_keys("Willis Rb") == {"willis"}
        assert rules.extract_surname_keys("Jones Rb") == {"jones"}
        assert rules.extract_surname_keys("Chen Jrb") == {"chen"}
        assert rules.author_jaccard(["Willis Rb"], ["Jones Rb"]) == 0.0

    def test_pubmed_vowel_initials_and_east_asian_names(self) -> None:
        assert rules.extract_surname_keys("Smith Ja") == {"smith", "ja"}
        assert (
            rules.author_jaccard(["Smith Ja", "Lopez M"], ["John A. Smith", "Maria Lopez"]) == 1.0
        )
        assert rules.extract_surname_keys("Wei Li") == {"wei", "li"}
        assert rules.author_jaccard(["Wei Li"], ["Li Wei"]) == 1.0

    def test_dotted_short_surname_not_polluted_by_first_name(self) -> None:
        assert rules.extract_surname_keys("J. Li") == {"li"}


def test_hiding_requires_nonempty_titles_and_corroboration() -> None:
    def supported(a: str, b: str, gap: int | None = None, shared: bool = False) -> bool:
        return rules.has_hide_support(
            title_a=a, title_b=b, authors_a=[], authors_b=[], year_gap=gap, independent_id=shared
        )

    title = "an analysis of brca1 gene expression"
    assert not supported("", "", 0, shared=True)
    assert not supported(title, title)
    assert supported(title, title, 1)
    assert supported(title, title, shared=True)
    assert not supported(title, title.replace("brca1", "brca2"), 0, shared=True)
    assert not supported(title + " 1a", title + " 1b", 0)
    assert not supported(title + " ii", title + " iii", 0)


def test_hiding_requires_more_than_shared_ambiguous_initials() -> None:
    def supported(a: str, b: str, gap: int | None = None) -> bool:
        return rules.has_hide_support(
            title_a="a common title",
            title_b="a common title",
            authors_a=[a],
            authors_b=[b],
            year_gap=gap,
            independent_id=False,
        )

    assert not supported("Smith Ja", "Brown Ja", 0)
    assert supported("Smith Ja", "J. Smith")
    assert supported("Wei Li", "Li Wei")


class TestFix3MinHashLSH:
    def test_minhash_matches_original_unsigned_bands(self, monkeypatch: pytest.MonkeyPatch) -> None:
        title = "Análisis de Redes neuronales en imágenes médicas – Ⅳ"
        expected = list(
            enumerate(
                [
                    14250137554118043491,
                    2838884209402857326,
                    160391524415721714,
                    17751060218411526618,
                    4371753701838148551,
                    5765236112489227815,
                    1980951513630102531,
                    2809401606781330753,
                ]
            )
        )
        assert rules.title_minhash_bands(title) == expected
        monkeypatch.setattr(rules, "_USE_NUMPY", False)
        assert rules.title_minhash_bands(title) == expected

    def test_year_plus_minus_one_blocking_without_year_in_key(self) -> None:
        ka = set(
            rules.p5_block_keys(
                "Wang Ym",
                "High-Resolution Climate Modeling of East Asian Monsoon Variability",
            )
        )
        kb = set(
            rules.p5_block_keys(
                "Yuming Wang",
                "High Resolution Climate Modeling of East Asian Monsoon Variability Study",
            )
        )
        assert ka & kb

    def test_wang_megablock_zero_drop_and_high_recall(self) -> None:
        rng = random.Random(20261207)
        stop_words = ["of", "the", "in", "for", "and", "with", "on", "using", "from", "based"]
        syll_a = [
            "al",
            "ar",
            "ba",
            "be",
            "bi",
            "bo",
            "ca",
            "ce",
            "ci",
            "co",
            "da",
            "de",
            "di",
            "do",
            "el",
            "en",
            "ep",
            "ex",
            "fa",
            "fe",
            "fi",
            "fo",
            "ga",
            "ge",
            "gi",
            "go",
            "ha",
            "he",
            "hi",
            "ho",
            "in",
            "ir",
            "ka",
            "ke",
            "ki",
            "la",
            "le",
            "li",
            "lo",
            "ma",
            "me",
            "mi",
            "mo",
            "na",
            "ne",
            "ni",
            "no",
            "ol",
            "op",
            "or",
            "pa",
            "pe",
            "pi",
            "po",
            "qu",
            "ra",
            "re",
            "ri",
            "ro",
            "sa",
            "se",
            "si",
            "so",
            "ta",
            "te",
            "ti",
            "to",
            "ul",
            "va",
            "ve",
        ]
        syll_b = [
            "bar",
            "ben",
            "cal",
            "cor",
            "dan",
            "del",
            "fer",
            "gen",
            "hal",
            "kal",
            "lan",
            "mar",
            "mer",
            "nal",
            "ner",
            "pan",
            "par",
            "pel",
            "rad",
            "ran",
            "rel",
            "sal",
            "ser",
            "tal",
            "ter",
            "val",
            "var",
            "vel",
            "xen",
            "zan",
            "zyl",
            "pyr",
            "gly",
            "cyt",
            "hem",
            "lip",
        ]
        syll_c = [
            "ic",
            "al",
            "in",
            "on",
            "um",
            "is",
            "os",
            "ar",
            "or",
            "er",
            "en",
            "an",
            "id",
            "ed",
            "us",
            "ix",
            "ax",
            "ox",
            "ex",
            "at",
            "et",
            "it",
            "ot",
            "ut",
            "as",
            "es",
        ]
        vocab = sorted(
            {
                f"{rng.choice(syll_a)}{rng.choice(syll_b)}{rng.choice(syll_a)}{rng.choice(syll_c)}"
                for _ in range(4_000)
            }
        )[:2_500]
        titles: list[tuple[int, str, str]] = []
        cid = 1
        for _ in range(1_960):
            words = rng.sample(vocab, 7)
            stops = rng.choices(stop_words, k=3)
            title = (
                f"{words[0]} {words[1]} {stops[0]} {words[2]} {words[3]} "
                f"{stops[1]} {words[4]} {stops[2]} {words[5]} {words[6]}"
            ).title()
            fa = rng.choice(["Wei Wang", "J. Wang", "Wang Xm", "Y. Wang", "Li Wang"])
            titles.append((cid, fa, title))
            cid += 1

        planted: list[tuple[int, int]] = []
        for idx in range(20):
            words = rng.sample(vocab, 8)
            stops = rng.choices(stop_words, k=3)
            t1 = (
                f"{words[0]} {words[1]} {stops[0]} {words[2]} {words[3]} "
                f"{stops[1]} {words[4]} {stops[2]} {words[5]} {words[6]} {words[7]}"
            ).title()
            t2 = t1 + " Analysis" if idx % 2 == 0 else t1[:-2] + "es"
            assert rules.ngram_distance(rules.norm_title(t1), rules.norm_title(t2)) < 0.10
            titles.append((cid, "Yuming Wang", t1))
            titles.append((cid + 1, "Wang Ym", t2))
            planted.append((cid, cid + 1))
            cid += 2

        buckets: dict[str, list[int]] = collections.defaultdict(list)
        indexed = 0
        for pcid, fa, title in titles:
            keys = rules.p5_block_keys(fa, title)
            if keys:
                indexed += 1
            for k in keys:
                buckets[k].append(pcid)
        assert indexed == len(titles)
        assert max(len(v) for v in buckets.values()) <= 20
        cand_pairs: set[tuple[int, int]] = set()
        for members in buckets.values():
            if len(members) > 1:
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        a, b = members[i], members[j]
                        cand_pairs.add((a, b) if a < b else (b, a))
        hits = sum(1 for pair in planted if pair in cand_pairs)
        assert hits / len(planted) >= 0.95
