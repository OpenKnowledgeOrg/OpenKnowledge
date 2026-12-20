"""Local same-record audit. Only completed, build-specific reviews can enable hiding."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import re
from array import array
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openknowledge_core.duplicates.rules import norm_title

LABELS = {"same_record", "version", "companion", "different", "unsure", "uncertain"}
MIN_LOWER95 = 0.98

type PaperRecord = dict[str, Any]
type ScoredPair = dict[str, Any]
type StagedLookup = Callable[[list[int], dict[str, set[str]]], dict[int, PaperRecord]]
type JudgeFormatter = Callable[[PaperRecord], dict[str, Any]]


@dataclass(frozen=True)
class GateConfig:
    """Inputs and bindings for the local same-record hiding gate."""

    output_dir: Path
    build_id: int
    rule_version: str
    sample_seed: int
    manifest_sha256: str | None = None
    prior_items: tuple[Path, ...] = ()
    release_exclusions: Path | None = None
    judgments: tuple[Path, Path] | None = None
    human_answers: Path | None = None


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def wilson_low(k: int, n: int, z: float = 1.959963984540054) -> float:
    """Lower bound of the two-sided 95% Wilson score interval."""
    return wilson(k, n, z)[0]


def read_labels_from_text(
    text: str,
    expected: set[str],
    *,
    human: bool = False,
    source: str = "<memory>",
) -> dict[str, str]:
    labels: dict[str, str] = {}
    # Split at newlines alone: a JSON string may hold U+0085, U+2028 or U+2029 unescaped.
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    for i, line in enumerate(lines, 1):
        try:
            row = json.loads(line.removesuffix("\r"))
            key = row["pid" if human else "qid"]
            label = row["label"]
            if not isinstance(key, str) or not isinstance(label, str):
                raise TypeError("review ID and label must be strings")
            if key not in expected or label not in LABELS:
                raise ValueError("unknown review ID or label")
            if key in labels and not human:
                raise ValueError("duplicate judgment")
            # The human review server appends corrections. Only the latest counts.
            labels[key] = label
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{i}: invalid review ({exc})") from exc
    return labels


def read_labels(path: Path | None, expected: set[str], *, human: bool = False) -> dict[str, str]:
    if path is None:
        return {}
    return read_labels_from_text(
        path.read_text(encoding="utf-8"), expected, human=human, source=str(path)
    )


def review_paper(rec: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "corpusid",
        "title",
        "year",
        "venue",
        "journal_name",
        "journal_volume",
        "journal_pages",
        "doi",
        "arxiv",
        "pmid",
        "id_types",
        "citationcount",
    )
    authors: Sequence[str] = rec["authors"]
    return {
        **{k: rec[k] for k in fields},
        "authors8": list(authors[:8]),
        "n_authors": len(authors),
        "publicationtypes": rec["pubtypes"],
        "publicationdate": rec["pubdate"],
    }


EXCLUSION_COLUMNS: dict[str, str] = {
    "work": "work_id",
    "doi": "doi",
    "arxiv": "arxiv",
    "pmid": "pmid",
    "mag": "mag",
}


def parse_exclusion_seeds(
    config: GateConfig,
) -> tuple[dict[int, str], defaultdict[str, set[str]], set[str], str | None]:
    """Validate and parse ``prior_items`` and ``release_exclusions`` without scanning papers."""
    blocked: dict[int, str] = {}
    output = config.output_dir / "human_items.json"
    path = config.release_exclusions
    for source in (*config.prior_items, path):
        if source and output.exists() and output.samefile(source):
            raise ValueError("Review output would overwrite prior history")
    for prior in config.prior_items:
        try:
            for item in json.loads(prior.read_bytes()):
                for side in ("paper_a", "paper_b"):
                    blocked[int(item[side]["corpusid"])] = "prior_items"
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid prior items file: {prior}") from exc

    # Only explicit historical titles count. Propagating a newly encountered
    # title like "Editorial" would join unrelated publication families.
    digest: str | None = None
    keys: defaultdict[str, set[str]] = defaultdict(set)
    titles: set[str] = set()
    if path is not None:
        lines: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            kind, _, value = line.partition(":")
            value = value.strip()
            if kind == "corpusid" and value.isascii() and value.isdecimal() and int(value) > 0:
                blocked.setdefault(int(value), "identifier")
            elif (kind in EXCLUSION_COLUMNS or kind == "title") and value and value != "0":
                # Staged values are normalized, so another spelling would silently miss.
                if (
                    (kind in ("doi", "arxiv") and value != value.lower())
                    or (kind == "doi" and re.match(r"(https?://)?(dx\.)?doi\.org/", value))
                    or (kind == "arxiv" and re.search(r"v[0-9]+$", value))
                    or (
                        kind == "work"
                        and not (value.isascii() and value.isdecimal() and value == str(int(value)))
                    )
                    or (kind == "title" and value != norm_title(value))
                ):
                    raise ValueError(f"Non-canonical release exclusion key: {kind}")
                keys[EXCLUSION_COLUMNS.get(kind, kind)].add(value)
            else:
                raise ValueError("Invalid release exclusion key")
            lines.add(f"{kind}:{value}")
        if not lines:
            raise ValueError("Empty release exclusions")
        canonical = "".join(line + "\n" for line in sorted(lines))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        titles = keys.pop("title", set())
    return blocked, keys, titles, digest


def _prior_families(
    papers: Mapping[int, PaperRecord],
    pairs: Sequence[ScoredPair],
    config: GateConfig,
    lookup: StagedLookup | None = None,
) -> tuple[dict[int, str], str | None]:
    """Withhold exposed candidates from the hiding audit, never infer a merge.

    ``lookup(ids, keys)`` returns the identifiers of staged listings with those ids
    or sharing those keys (``tn`` for explicit titles), so listings without
    candidate pairs still link a family.
    """
    blocked, keys, titles, digest = parse_exclusion_seeds(config)
    path = config.release_exclusions
    if path is not None:
        for cid, paper in papers.items():
            if any(paper.get(k) and str(paper[k]) in values for k, values in keys.items()):
                blocked.setdefault(cid, "identifier")
            elif paper.get("tn") in titles:
                blocked.setdefault(cid, "title")

    # A version edge may lead to a new DOI. Scan for identifier matches only
    # when a newly blocked listing adds another lookup key.
    # Listings outside the candidates can still bridge identifiers, so ``lookup``
    # resolves the explicit keys, seeds and new keys against every staged listing.
    outside: dict[int, PaperRecord] = {}
    if lookup is not None and (keys or titles):
        for cid, rec in lookup([], {**keys, "tn": titles}).items():
            if cid not in papers:
                outside[cid] = rec
                blocked.setdefault(cid, "identifier")
    pending = set(blocked)
    fresh: defaultdict[str, set[str]] = defaultdict(set)
    while pending:
        added: set[int] = set()
        changed = False
        if path is not None:
            if lookup is not None and (missing := pending - papers.keys() - outside.keys()):
                outside.update(lookup(sorted(missing), {}))
            for cid in pending:
                if rec := papers.get(cid) or outside.get(cid):
                    for k in EXCLUSION_COLUMNS.values():
                        v = rec.get(k)
                        if v and v != "0" and str(v) not in keys[k]:
                            keys[k].add(str(v))
                            fresh[k].add(str(v))
                            changed = True
            if changed:
                for cid, paper in papers.items():
                    if cid not in blocked and any(
                        paper.get(k) and str(paper[k]) in values for k, values in keys.items()
                    ):
                        added.add(cid)
            if lookup is not None and any(fresh.values()):
                for cid, rec in lookup([], dict(fresh)).items():
                    if cid not in blocked and cid not in papers:
                        outside[cid] = rec
                        added.add(cid)
            fresh = defaultdict(set)
        for p in pairs:
            if p["hide_candidate"] or p.get("cls") in (
                "dup_high",
                "dup_medium",
                "id_translated",
                "version",
            ):
                a, b = int(p["cid_a"]), int(p["cid_b"])
                if a in pending and b not in blocked:
                    added.add(b)
                if b in pending and a not in blocked:
                    added.add(a)
        blocked.update(dict.fromkeys(added, "related"))
        pending = added
    return blocked, digest


def final_sample(
    hidden_decisions: Iterable[tuple[int, int]],
    *,
    manifest_sha256: str | None,
    rule_version: str,
    sample_seed: int,
) -> tuple[str, list[tuple[str, int, int]]]:
    """Digest every ``(hidden, kept)`` decision in corpusid order and draw the final audit.

    Returns the decision digest and up to 300 drawn pairs as ``(pid, paper_a, paper_b)`` in
    display order.
    """
    seed = f"final-v1/{manifest_sha256}/{rule_version}/{sample_seed}"
    digest = hashlib.sha256(seed.encode())

    def decisions() -> Iterable[tuple[bytes, int, int]]:
        for a, b in hidden_decisions:
            digest.update(f"{a}/{b};".encode())
            rank = hashlib.sha256(f"{seed}/{a}/{b}".encode()).digest()
            yield rank, a, b

    sample = heapq.nsmallest(300, decisions())
    drawn: list[tuple[str, int, int]] = []
    for rank, a, b in sample:
        pid = hashlib.sha256(digest.digest() + rank).hexdigest()[:24]
        drawn.append((pid, b, a) if rank[-1] & 1 else (pid, a, b))
    return digest.hexdigest(), drawn


def final_audit_streaming(
    hidden_decisions: Iterable[tuple[int, int]],
    fetch_papers: Callable[[Iterable[int]], dict[int, PaperRecord]],
    config: GateConfig,
) -> dict[str, Any]:
    """Streaming equivalent of ``final_audit`` that loads metadata only for <=300 sampled pairs."""
    decision_sha256, sample = final_sample(
        hidden_decisions,
        manifest_sha256=config.manifest_sha256,
        rule_version=config.rule_version,
        sample_seed=config.sample_seed,
    )
    needed = {cid for _, a, b in sample for cid in (a, b)}
    papers = fetch_papers(needed) if needed else {}
    items = [
        {
            "idx": idx,
            "pid": pid,
            "bucket": "final",
            "reveal": None,
            "paper_a": review_paper(papers[a]),
            "paper_b": review_paper(papers[b]),
        }
        for idx, (pid, a, b) in enumerate(sample, 1)
    ]
    (config.output_dir / "final_items.json").write_text(json.dumps(items), encoding="utf-8")
    return {
        "decision_sha256": decision_sha256,
        "sampled": len(items),
        "independent_review_required": bool(items),
    }


def final_audit(
    papers: Mapping[int, PaperRecord],
    rows: Sequence[Mapping[str, Any]],
    config: GateConfig,
) -> dict[str, Any]:
    """Sample actual hidden-to-kept decisions, never feed these votes back into the draw."""
    decisions = (
        (int(row["corpusid"]), int(row["record_keep"])) for row in rows if row["is_hidden"]
    )
    return final_audit_streaming(
        decisions,
        lambda cids: {cid: papers[cid] for cid in cids},
        config,
    )


def oversized_cluster(members: Iterable[int], papers: Mapping[int, PaperRecord]) -> bool:
    member_list = list(members)
    if len(member_list) <= 5:
        return False
    dois = {papers[c]["doi"] for c in member_list}
    return len(member_list) > 20 or len(dois) != 1 or "" in dois


def _release_components(
    ids: Sequence[str],
    sample: Mapping[str, tuple[ScoredPair, PaperRecord, PaperRecord]],
    papers: Mapping[int, PaperRecord],
) -> list[set[str]]:
    """Count overlapping sampled pairs once. Unseen bridges may still exist."""
    components: list[tuple[set[int], set[tuple[str, Any]], set[str]]] = []
    for q in ids:  # At most 300 pairs per rule.
        _, a, b = sample[q]
        members: set[int] = {int(a["corpusid"]), int(b["corpusid"])}
        keys: set[tuple[str, Any]] = {
            (k, rec[k])
            for rec in (a, b)
            for k in ("work_id", "doi", "arxiv", "pmid", "mag")
            if rec[k] and rec[k] != "0"
        }
        reviews: set[str] = {q}
        separate: list[tuple[set[int], set[tuple[str, Any]], set[str]]] = []
        for other, identifiers, group in components:
            if members & other or keys & identifiers:
                members.update(other)
                keys.update(identifiers)
                reviews.update(group)
            else:
                separate.append((other, identifiers, group))
        components = [*separate, (members, keys, reviews)]
    return [group for members, _, group in components if not oversized_cluster(members, papers)]


def apply_gate(
    papers: Mapping[int, PaperRecord],
    pairs: Sequence[ScoredPair],
    config: GateConfig,
    judge_record: JudgeFormatter,
    lookup: StagedLookup | None = None,
) -> dict[str, Any]:
    """Sample before closure. A human verdict corroborates a pair, never adds a trial."""
    blocked, exclusions_sha = _prior_families(papers, pairs, config, lookup)
    hide_pairs = [p for p in pairs if p["hide_candidate"]]
    for p in hide_pairs:
        p["tier"] = "likely"
    hide_candidates = sorted(
        (int(p["primary_pass"]), int(p["cid_a"]), int(p["cid_b"])) for p in hide_pairs
    )
    report, passed_passes, rejected = apply_gate_streaming(
        hide_candidates,
        lambda cids: {cid: papers[cid] for cid in cids},
        blocked,
        exclusions_sha,
        config,
        judge_record,
    )
    if passed_passes:
        for p in hide_pairs:
            cid_a, cid_b = int(p["cid_a"]), int(p["cid_b"])
            if (
                int(p["primary_pass"]) in passed_passes
                and cid_a not in blocked
                and cid_b not in blocked
                and cid_a not in rejected
                and cid_b not in rejected
            ):
                p["tier"] = "sure"
    return report


def apply_gate_streaming(
    hide_candidates: Iterable[tuple[int, int, int]],
    fetch_papers: Callable[[Iterable[int]], dict[int, PaperRecord]],
    blocked: Mapping[int, str],
    exclusions_sha: str | None,
    config: GateConfig,
    judge_record: JudgeFormatter,
) -> tuple[dict[str, Any], set[int], set[int]]:
    """Streaming equivalent of ``apply_gate`` over pre-sorted ``(primary_pass, cid_a, cid_b)``.

    Loads full paper metadata only for the <=300 sampled pairs per pass and returns
    ``(gate_report, passed_passes, rejected_corpusids)`` so the caller can update
    ``scored_pairs.tier`` directly in DuckDB.
    """
    excluded: dict[str, int] = {
        "prior_items": 0,
        "identifier": 0,
        "title": 0,
        "related": 0,
    }
    rng = random.Random(config.sample_seed)
    context: tuple[Any, ...] = (config.build_id, config.rule_version, config.sample_seed)
    manifest = config.manifest_sha256
    if manifest:
        context += (manifest,)
    if exclusions_sha:
        context += (exclusions_sha,)

    fingerprints: dict[int, str] = {}
    stratum_counts: dict[int, int] = {}
    # (ps, digest_copy, cid_a, cid_b, swapped) in exact draw order
    drawn_records: list[tuple[int, Any, int, int, bool]] = []

    current_ps: int | None = None
    cids_a: array[int] = array("q")
    cids_b: array[int] = array("q")
    cur_digest: Any = None

    def _flush_pass() -> None:
        nonlocal rng, cids_a, cids_b, cur_digest
        if current_ps is None or len(cids_a) == 0:
            cids_a = array("q")
            cids_b = array("q")
            cur_digest = None
            return
        n = len(cids_a)
        stratum_counts[current_ps] = n
        fp = cur_digest.hexdigest()
        fingerprints[current_ps] = fp
        if manifest:
            rng = random.Random(fp)
        for idx in rng.sample(range(n), min(n, 300)):
            swapped = bool(rng.getrandbits(1))
            drawn_records.append(
                (current_ps, cur_digest.copy(), int(cids_a[idx]), int(cids_b[idx]), swapped)
            )
        cids_a = array("q")
        cids_b = array("q")
        cur_digest = None

    for ps, cid_a, cid_b in hide_candidates:
        if cid_a in blocked or cid_b in blocked:
            reasons = (blocked.get(cid_a), blocked.get(cid_b))
            excluded[next(k for k in excluded if k in reasons)] += 1
            continue
        if ps != current_ps:
            _flush_pass()
            current_ps = ps
            cur_digest = hashlib.sha256(str((context, ps)).encode())
        cur_digest.update(f"{cid_a}-{cid_b};".encode())
        cids_a.append(cid_a)
        cids_b.append(cid_b)
    _flush_pass()

    needed_cids = {cid for _, _, a_id, b_id, _ in drawn_records for cid in (a_id, b_id)}
    papers_sub = fetch_papers(needed_cids) if needed_cids else {}

    sample: dict[str, tuple[ScoredPair, PaperRecord, PaperRecord]] = {}
    by_pass: defaultdict[int, list[str]] = defaultdict(list)
    for ps, digest_obj, cid_a, cid_b, swapped in drawn_records:
        a, b = papers_sub[cid_a], papers_sub[cid_b]
        if swapped:
            a, b = b, a
        key = digest_obj.copy()
        key.update(json.dumps([a, b], sort_keys=True).encode())
        qid = key.hexdigest()[:24]
        pair_stub: ScoredPair = {"cid_a": cid_a, "cid_b": cid_b, "primary_pass": ps}
        sample[qid] = (pair_stub, a, b)
        by_pass[ps].append(qid)

    order = list(sample)
    rng.shuffle(order)
    human_ids = order
    first, second = config.judgments or (None, None)
    if first and second and first.samefile(second):
        raise ValueError("two independent judge files are required")
    left = read_labels(first, set(sample))
    right = read_labels(second, set(sample))
    judged = {
        q: left[q] if left[q] == right[q] else "uncertain" for q in left.keys() & right.keys()
    }
    human = read_labels(config.human_answers, set(human_ids), human=True)
    strata_report: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {
        "excluded_prior_pairs": sum(excluded.values()),
        "excluded_by_reason": excluded,
        "release_exclusions_sha256": exclusions_sha,
        "sample_seed": config.sample_seed,
        "human_required": len(human_ids),
        "human_answered": len(human),
        "strata": strata_report,
    }
    rejected: set[int] = set()
    passed_passes: set[int] = set()
    for ps, ids in by_pass.items():
        answered = sum(q in judged for q in ids)
        misses = {
            q
            for q in ids
            if any(q in labels and labels[q] != "same_record" for labels in (left, right, human))
        }
        for q in misses:
            p = sample[q][0]
            rejected.update((int(p["cid_a"]), int(p["cid_b"])))
        correct = sum(q in judged and q not in misses for q in ids)
        lower = wilson(correct, answered)[0]
        reviewed = sum(q in human for q in ids)
        human_matches = sum(human.get(q) == "same_record" for q in ids)
        human_lower = wilson(human_matches, reviewed)[0]
        passed = (
            bool(manifest)
            and reviewed == answered == len(ids)
            and min(lower, human_lower) >= MIN_LOWER95
        )
        row: dict[str, Any] = {
            "pool_sha256": fingerprints[ps],
            "candidates": stratum_counts[ps],
            "sampled": len(ids),
            "sample_large_enough": wilson(len(ids), len(ids))[0] >= MIN_LOWER95,
            "judged": answered,
            "disagreements": sum(q in judged and left[q] != right[q] for q in ids),
            "human_reviewed": reviewed,
            "human_lower95": human_lower,
            "human_non_matches": reviewed - human_matches,
            "same_record": correct,
            "lower95": lower,
            "passed": passed,
        }
        strata_report[f"P{ps}"] = row
        if exclusions_sha:
            components = _release_components(ids, sample, papers_sub)
            clean = (judged.keys() & human.keys()) - misses
            n = len(components)
            bound = wilson(sum(group <= clean for group in components), n)[0]
            row.update(
                eligible_components=n,
                component_lower95=bound,
                sample_large_enough=wilson(n, n)[0] >= MIN_LOWER95,
                passed=passed and bound >= MIN_LOWER95,
            )
        if row["passed"]:
            passed_passes.add(ps)

    with (config.output_dir / "hide_sample.jsonl").open("w", encoding="utf-8") as out:
        for q in order:
            _, a, b = sample[q]
            print(
                json.dumps({"qid": q, "a": judge_record(a), "b": judge_record(b)}),
                file=out,
            )
    items: list[dict[str, Any]] = []
    for i, q in enumerate(human_ids, 1):
        p, a, b = sample[q]
        items.append(
            {
                "idx": i,
                "pid": q,
                "bucket": f"P{p['primary_pass']}:dup_high",
                "paper_a": review_paper(a),
                "paper_b": review_paper(b),
                "reveal": None,
            }
        )
    (config.output_dir / "human_items.json").write_text(json.dumps(items), encoding="utf-8")
    return report, passed_passes, rejected
