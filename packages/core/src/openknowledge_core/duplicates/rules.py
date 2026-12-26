"""Canonical v2 duplicate-detection rules.

Fixes the three ok-dup-v1 bugs:
1. DOI-conflict veto (+ series/part-numeral/front-matter veto + bilingual ID rescue).
2. PubMed-safe surname parser ('Smith Ja', 'Willis Rb', 'Wei Li', diacritics).
3. MinHash LSH blocking for P5 near-title (8 bands x 4 hashes over title 5-grams),
   eliminating the >300-paper (surname, year) cap that dropped 34% of S2.
"""

from __future__ import annotations

import collections
import hashlib
import re
import struct
import unicodedata
from collections.abc import Iterable, Sequence
from typing import TypedDict

import numpy as np
import numpy.typing as npt

# --- Normalization -----------------------------------------------------------

SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v", "jun", "sen", "phd", "md"})
PREPRINT_DOI_RE = re.compile(r"^10\.(48550|1101|2139|21203|20944|31219|31234|36227|26434)/")
CHOICE_REVIEW_DOI_RE = re.compile(r"^10\.5860/choice\.")
PREPRINT_VENUE_RE = re.compile(
    r"arxiv|biorxiv|medrxiv|ssrn|research square|preprints|chemrxiv|psyarxiv|techrxiv",
    re.I,
)
NOTICE_PREFIX_RE = re.compile(
    r"^(erratum|errata|corrigendum|corrigenda|correction|corrections|retraction|"
    r"retracted|retraction note|withdrawn|withdrawal|notice of retraction|"
    r"expression of concern|addendum|comment on|comments on|commentary on|"
    r"reply to|response to|reply|in reply|authors reply|author s reply|"
    r"letter to the editor|editorial comment)( |$)"
)
FRONT_MATTER_RE = re.compile(
    r"^(editorial board|table of contents|contents|author index|subject index|"
    r"keyword index|cumulative index|index to volume|front matter|back matter|"
    r"masthead|issue information|list of contributors|list of reviewers|"
    r"cover picture|inside cover|inside front cover|inside back cover|"
    r"announcements|books received|acknowledgment to reviewers|"
    r"acknowledgement to reviewers|editorial|preface|foreword|errata|corrigenda)$"
)

ROMAN_MAP: dict[str, str] = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
    "xi": "11",
    "xii": "12",
    "xiii": "13",
    "xiv": "14",
    "xv": "15",
}
PART_MARKER_RE = re.compile(
    r"\b(?:part|pt|teil|band|bd|vol|volume|no|nr|num|number|issue|chapter|ch|"
    r"section|sec|book|bk|paper|report|study|series|episode|fascicle|tome)\s+"
    r"([0-9]+|[ivx]{1,4})\b"
)
TRAILING_NUM_RE = re.compile(r"(?:\s+|:\s*|\s*\()([0-9]{1,4}|[ivx]{1,4})\)?$")
YEAR_TOKEN_RE = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")


class PairClassification(TypedDict):
    cls: str
    tdist: float
    jacc: float | None
    ygap: int | None
    doi_same: bool
    doi_conflict: bool
    pub_doi_conflict: bool
    series_conflict: bool
    front_matter: bool


def norm_title(title: str | None) -> str:
    if not title:
        return ""
    s = unicodedata.normalize("NFKC", title).lower()
    s = re.sub(r"[^\w]+|_", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    s = doi.strip().lower()
    s = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", s)
    return s


def doi_kind(doi: str | None) -> int:
    """Return 0 for empty, 1 for preprint registrar DOI, or 2 for publisher DOI."""
    d = norm_doi(doi)
    if not d:
        return 0
    return 1 if PREPRINT_DOI_RE.match(d) else 2


def is_choice_review(doi: str | None) -> bool:
    return bool(CHOICE_REVIEW_DOI_RE.match(norm_doi(doi)))


def is_front_matter(title: str | None) -> bool:
    nt = norm_title(title)
    if not nt:
        return False
    if FRONT_MATTER_RE.match(nt):
        return True
    stripped = re.sub(r"\b(vol|volume|no|issue|pp|pages|[0-9]+)\b", "", nt)
    stripped = " ".join(stripped.split())
    return bool(FRONT_MATTER_RE.match(stripped))


def _canon_num(tok: str) -> str:
    t = tok.lower()
    if t in ROMAN_MAP:
        return ROMAN_MAP[t]
    return t.lstrip("0") or "0"


def extract_part_signature(title: str | None) -> tuple[str, tuple[str, ...]]:
    """Return (masked_title, tuple_of_part_numbers_or_years)."""
    nt = norm_title(title)
    if not nt:
        return "", ()
    nums: list[str] = []

    def _sub_part(m: re.Match[str]) -> str:
        nums.append(f"p:{_canon_num(m.group(1))}")
        return " <PART> "

    masked = PART_MARKER_RE.sub(_sub_part, nt)
    m_end = TRAILING_NUM_RE.search(masked)
    if m_end:
        nums.append(f"end:{_canon_num(m_end.group(1))}")
        masked = masked[: m_end.start()].strip() + " <END>"
    years = YEAR_TOKEN_RE.findall(masked)
    if years:
        for y in years:
            nums.append(f"yr:{y}")
        masked = YEAR_TOKEN_RE.sub("<YR>", masked)
    masked = " ".join(masked.split())
    return masked, tuple(nums)


def is_series_part_conflict(title_a: str | None, title_b: str | None) -> bool:
    """Return True when two titles differ in explicit part/volume/year/roman numerals."""
    ma, na = extract_part_signature(title_a)
    mb, nb = extract_part_signature(title_b)
    if not na and not nb:
        return False
    if na == nb:
        return False
    if ma == mb and len(ma) >= 12:
        return True
    return bool(na and nb) and ngram_distance(norm_title(title_a), norm_title(title_b)) < 0.25


# --- Fix 2: PubMed-safe surname extraction -----------------------------------


def _strip_accents(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _alpha_tokens(name: str) -> list[str]:
    part = name.split(",", 1)[0] if "," in name else name
    clean = _strip_accents(part).lower()
    raw = re.findall(r"[a-z]+", clean)
    return [w for w in raw if len(w) >= 2 and w not in SUFFIXES]


def extract_surname_keys(name: str | None) -> set[str]:
    """Extract candidate surname keys for one author name.

    Handles:
      - 'John A. Smith' / 'J. A. Smith' -> {'smith'}
      - 'Smith, John A.' -> {'smith'}
      - 'Smith J' / 'Smith J.' -> {'smith'}
      - PubMed 'Smith Ja' -> {'smith', 'ja'} (keeps East Asian 'Wei Li' -> {'wei', 'li'})
      - PubMed 'Willis Rb' / 'Chen Jrb' (consonant-only 2-3 char initials) -> {'willis'} / {'chen'}
        (prevents false collisions between 'Willis Rb' and 'Jones Rb')
    """
    if not name:
        return set()
    has_comma = "," in name
    has_dot = "." in name
    toks = _alpha_tokens(name)
    if not toks:
        return set()
    if has_comma:
        return {toks[-1]}
    last = toks[-1]
    if len(toks) >= 2 and len(last) <= 3:
        has_vowel = any(c in "aeiouy" for c in last)
        if not has_vowel:
            return {toks[0]}
        if has_dot:
            return {last}
        return {last, toks[0]}
    return {last}


def primary_block_surnames(first_author: str | None) -> list[str]:
    """Surnames used for P5 blocking (at most 2 keys per paper, sorted)."""
    return sorted(extract_surname_keys(first_author))


def _author_keys(authors: Sequence[str]) -> list[set[str]]:
    selected = list(authors[:10]) + (list(authors[-2:]) if len(authors) > 12 else [])
    return [keys for name in selected if (keys := extract_surname_keys(name))]


def author_jaccard(authors_a: Sequence[str], authors_b: Sequence[str]) -> float | None:
    """Symmetric surname Jaccard over first 10 + last 2 authors using PubMed-safe keys."""
    ka, kb = _author_keys(authors_a), _author_keys(authors_b)
    if not ka or not kb:
        return None
    ua = set[str]().union(*ka)
    ub = set[str]().union(*kb)
    ca = sum(1 for k in ka if k & ub)
    cb = sum(1 for k in kb if k & ua)
    c = min(ca, cb)
    denom = len(ka) + len(kb) - c
    return c / denom if denom > 0 else 0.0


def has_hide_support(
    *,
    title_a: str,
    title_b: str,
    authors_a: Sequence[str],
    authors_b: Sequence[str],
    year_gap: int | None,
    independent_id: bool,
) -> bool:
    """Require corroboration for hiding an ID-backed match with normalized titles."""
    if not title_a or not title_b:
        return False
    if title_a != title_b:
        numbers = r"\b\w*\d\w*|\b[ivx]{1,4}\b"
        if re.findall(numbers, title_a) != re.findall(numbers, title_b):
            return False
    left, right = _author_keys(authors_a), _author_keys(authors_b)
    if left and right:
        # A partial intersection of two ambiguous keys can be just initials (Smith Ja / Brown Ja).
        return any(a <= b or b <= a for a in left for b in right)
    return independent_id or year_gap in (0, 1)


# --- Title n-gram distance & Fix 3: MinHash LSH blocking ---------------------


def char_ngrams(s: str, n: int = 4) -> set[str]:
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def ngram_distance(a: str, b: str, n: int = 4) -> float:
    """ClickHouse-parity 4-gram L1/Dice multiset distance (0.0 identical, 1.0 disjoint).

    Matches ClickHouse ``ngramDistanceCaseInsensitiveUTF8`` (``sum(|cA - cB|) / (|A| + |B|)``),
    where Dice distance 0.10 corresponds to Jaccard distance ~0.182.
    """
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0
    if len(a) < n or len(b) < n:
        return 0.0 if a == b else 1.0
    ca = collections.Counter(a[i : i + n] for i in range(len(a) - n + 1))
    cb = collections.Counter(b[i : i + n] for i in range(len(b) - n + 1))
    total = sum(ca.values()) + sum(cb.values())
    if total == 0:
        return 0.0
    diff = sum(abs(ca[g] - cb[g]) for g in set(ca) | set(cb))
    return diff / total


# 8 bands x 4 hashes = 32 deterministic seeds over 5-char title shingles.
MINHASH_SHINGLE_N = 5
MINHASH_BANDS = 8
MINHASH_ROWS = 4
MINHASH_SEEDS: tuple[int, ...] = tuple(
    struct.unpack(
        "<Q",
        hashlib.blake2b(f"ok-dup-v2-minhash-seed-{i}".encode("ascii"), digest_size=8).digest(),
    )[0]
    for i in range(MINHASH_BANDS * MINHASH_ROWS)
)
_MASK64 = (1 << 64) - 1
_MIX_MULT = 0xBF58476D1CE4E5B9
_SEEDS_U64: npt.NDArray[np.uint64] = np.asarray(MINHASH_SEEDS, dtype=np.uint64)
_USE_NUMPY = True


def _shingle_base_hash64(shingle: bytes) -> int:
    return int(struct.unpack("<Q", hashlib.blake2b(shingle, digest_size=8).digest())[0])


def title_minhash_bands(title: str | None, min_len: int = 25) -> list[tuple[int, int]]:
    """Return MINHASH_BANDS ``(band_id, band_hash)`` tuples for normalized title >= ``min_len``."""
    nt = norm_title(title)
    if len(nt) < min_len:
        return []
    base = [_shingle_base_hash64(g.encode("utf-8")) for g in char_ngrams(nt, MINHASH_SHINGLE_N)]
    if not base:
        return []
    # uint64 multiplication wraps exactly like the scalar mask. Cap scratch at 1 MiB.
    if _USE_NUMPY and len(base) <= 4096:
        mixed = np.asarray(base, dtype=np.uint64)[:, None] ^ _SEEDS_U64
        mixed *= np.uint64(_MIX_MULT)
        mins: list[int] = [int(v) for v in mixed.min(axis=0).tolist()]
    else:
        mins = [min((((h ^ seed) * _MIX_MULT) & _MASK64) for h in base) for seed in MINHASH_SEEDS]
    bands: list[tuple[int, int]] = []
    pack_fmt = f"<{MINHASH_ROWS}Q"
    for b in range(MINHASH_BANDS):
        chunk = mins[b * MINHASH_ROWS : (b + 1) * MINHASH_ROWS]
        bhash = int(
            struct.unpack(
                "<Q", hashlib.blake2b(struct.pack(pack_fmt, *chunk), digest_size=8).digest()
            )[0]
        )
        bands.append((b, bhash))
    return bands


def p5_block_keys(first_author: str | None, title: str | None, min_len: int = 25) -> list[str]:
    """Emit ``(surname, band_id, band_hash)`` keys for P5 near-title blocking.

    No year in the key catches year +/- 1 automatically without >300 surname drops.
    """
    surnames = primary_block_surnames(first_author)
    if not surnames:
        return []
    bands = title_minhash_bands(title, min_len=min_len)
    if not bands:
        return []
    return [f"{sn}|{b}|{bh:016x}" for sn in surnames for b, bh in bands]


# --- Fix 1: v2 Classification Rule -------------------------------------------


def classify_pair_v2(
    *,
    pass_id: int,
    title_a: str | None,
    title_b: str | None,
    authors_a: Sequence[str],
    authors_b: Sequence[str],
    year_a: int | None,
    year_b: int | None,
    doi_a: str | None,
    doi_b: str | None,
    arxiv_a: str | None,
    arxiv_b: str | None,
    venue_a: str | None,
    venue_b: str | None,
    journal_a: str | None,
    journal_b: str | None,
    pubtypes_a: Iterable[str],
    pubtypes_b: Iterable[str],
) -> PairClassification:
    """Classify a candidate pair under the fixed v2 rules."""
    nta, ntb = norm_title(title_a), norm_title(title_b)
    tdist = ngram_distance(nta, ntb)
    jacc = author_jaccard(authors_a, authors_b)
    ygap = abs(year_a - year_b) if (year_a and year_b) else None

    da, db = norm_doi(doi_a), norm_doi(doi_b)
    dka, dkb = doi_kind(da), doi_kind(db)
    doi_same = bool(da and da == db)
    doi_conflict = bool(da and db and da != db)
    pub_doi_conflict = bool(dka == 2 and dkb == 2 and da != db)

    arxa = re.sub(r"v[0-9]+$", "", (arxiv_a or "").strip().lower())
    arxb = re.sub(r"v[0-9]+$", "", (arxiv_b or "").strip().lower())
    arx_same = bool(arxa and arxa == arxb)

    pre_a = bool(dka == 1 or PREPRINT_VENUE_RE.search(venue_a or "") or (arxa and not da))
    pre_b = bool(dkb == 1 or PREPRINT_VENUE_RE.search(venue_b or "") or (arxb and not db))

    not_a = bool(NOTICE_PREFIX_RE.match(nta))
    not_b = bool(NOTICE_PREFIX_RE.match(ntb))

    ta = {x for x in (pubtypes_a or []) if x}
    tb = {x for x in (pubtypes_b or []) if x}
    venue_same = bool(venue_a and venue_b and venue_a.strip().lower() == venue_b.strip().lower())
    journal_same = bool(
        journal_a and journal_b and journal_a.strip().lower() == journal_b.strip().lower()
    )
    conf_journal = (
        (
            ("Conference" in ta and "JournalArticle" in tb and "Conference" not in tb)
            or ("Conference" in tb and "JournalArticle" in ta and "Conference" not in ta)
        )
        and not venue_same
        and not journal_same
        and not doi_same
    )

    front_matter = is_front_matter(title_a) or is_front_matter(title_b)
    series_conflict = is_series_part_conflict(title_a, title_b)
    choice_review = is_choice_review(da) != is_choice_review(db)

    def _out(cls: str) -> PairClassification:
        return {
            "cls": cls,
            "tdist": round(tdist, 4),
            "jacc": None if jacc is None else round(jacc, 4),
            "ygap": ygap,
            "doi_same": doi_same,
            "doi_conflict": doi_conflict,
            "pub_doi_conflict": pub_doi_conflict,
            "series_conflict": series_conflict,
            "front_matter": front_matter,
        }

    # 1. Choice book reviews & explicit notice prefixes (even when S2 copies the same DOI!)
    if choice_review:
        return _out("companion")
    if not_a != not_b:
        return _out("companion")

    # 2. Recurring front matter (never grouped as same_record unless exact same DOI)
    if front_matter and not doi_same:
        return _out("series")

    # 3. Series/part numeral conflict (e.g. Part I vs Part II, 2015 vs 2016)
    if series_conflict:
        return _out("series")

    # 4. Preprint vs published version (or conference vs journal with distinct DOIs)
    if pre_a != pre_b and not doi_same:
        if jacc == 0 and not arx_same and pass_id not in (1, 3):
            return _out("different")
        return _out("version")
    if conf_journal:
        return _out("version")

    # 5. HARD DOI-CONFLICT VETO (Fix 1): two different publisher DOIs are NEVER same_record!
    if pub_doi_conflict:
        return _out("doi_veto")
    if doi_conflict and dka == 1 and dkb == 1:
        return _out("version")

    # 6. Author disjointness check (using fixed PubMed-safe surname overlap)
    if jacc is not None and jacc == 0 and not doi_same:
        return _out("different")

    # 7. Pass-specific classification
    if pass_id in (1, 2):
        # ID-backed passes: DO NOT reject on tdist >= 0.30 (bilingual/translated titles!)
        if tdist < 0.10 and (jacc is None or jacc >= 0.5) and (ygap is None or ygap <= 1):
            return _out("dup_high")
        if tdist >= 0.30 and (doi_same or (jacc is not None and jacc > 0)):
            return _out("id_translated")
        return _out("dup_medium")

    if pass_id == 3:
        if doi_same or (
            tdist < 0.10 and (jacc is None or jacc >= 0.5) and (ygap is None or ygap <= 1)
        ):
            return _out("dup_high")
        return _out("version")

    # Title passes (P4 exact title, P5 near title)
    if ygap is not None and ygap > 3:
        return _out("different")
    if pass_id == 5 and tdist >= 0.10:
        return _out("different")
    if tdist < 0.10 and (jacc is None or jacc >= 0.5) and (ygap is None or ygap <= 1):
        return _out("dup_high")
    return _out("dup_medium")
