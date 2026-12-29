"""Pure transforms of a tag run's shard: its texts, calibration, decisions, table and checks.

The decisions reproduce the laptop classifier's (``ft_metrics.decide`` of the archetype
benchmark): main if p(main) reaches the tag's main threshold, else minor if p(minor) + p(main)
reaches its any threshold, else none; a non_research tag stays only if its p(main) beats every
research tag's, and then alone as main; a paper without a main gets its likeliest tag as main.

That last step follows the non_research rule too, where the benchmark's does not: non_research
becomes the main only if its p(main) beats every research tag's, and then alone, so a tie goes
to the research tag and no minor stays beside it. On the 453 validation papers of both v0.5
classifiers, neither case occurs under either decision, so the decisions there are the same.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_core.embedding_runs.errors import EncoderUnavailable
from openknowledge_core.embedding_runs.models import (
    CALIBRATION_FIELDS,
    PROVENANCE,
    TAG_SCHEMA,
    TEXT_SOURCES,
    Calibration,
    ClassifierSpec,
    ClassifierUse,
    InputKind,
    TagCheck,
    TagRunConfig,
    TextSource,
)
from openknowledge_core.embedding_runs.shards import cleaned_rows

# Largest distance of a tag's three probabilities from 1 that the check accepts.
MAX_SUM_ERROR = 1e-3
# Largest difference between a row's confidence and the one recomputed from its probabilities.
MAX_CONFIDENCE_ERROR = 1e-6


@dataclass(frozen=True)
class ShardPairs:
    """A shard's papers with a title, in corpus ID order, as cleaned title and abstract."""

    corpusids: tuple[int, ...]
    sources: tuple[TextSource, ...]
    titles: tuple[str, ...]
    abstracts: tuple[str, ...]
    empty_titles: int

    def counts(self) -> dict[TextSource, int]:
        found = dict.fromkeys(TEXT_SOURCES, 0)
        for source in self.sources:
            found[source] += 1
        return found

    def kinds(self) -> list[InputKind]:
        return [PROVENANCE[source][0] for source in self.sources]


def read_pairs(file: Path, start: int, stop: int) -> ShardPairs:
    """Read and check an exported shard, with the same cleaning and rules as embedding."""
    corpusids: list[int] = []
    sources: list[TextSource] = []
    titles: list[str] = []
    abstracts: list[str] = []
    empty = 0
    for row in cleaned_rows(file, start, stop):
        if row is None:
            empty += 1
            continue
        corpusids.append(row[0])
        sources.append(row[1])
        titles.append(row[2])
        abstracts.append(row[3])
    return ShardPairs(tuple(corpusids), tuple(sources), tuple(titles), tuple(abstracts), empty)


def calibration_sha256(meta: Mapping[str, object]) -> str:
    """sha256 of the calibration fields as canonical JSON, as the bundle's maker computed it."""
    body = {key: meta[key] for key in CALIBRATION_FIELDS}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def calibration(meta_json: bytes, spec: ClassifierSpec, config: TagRunConfig) -> Calibration:
    """The classifier's temperature and thresholds from its bundle, held to the run's config."""
    suffix = "" if spec.calibration == "main" else "_title"
    try:
        meta = cast(dict[str, Any], json.loads(meta_json))
        found = calibration_sha256(meta)
        chosen = Calibration(
            temperature=meta[f"temperature{suffix}"],
            thr_main=tuple(meta[f"thr_main{suffix}"]),
            thr_any=tuple(meta[f"thr_any{suffix}"]),
        )
        tags, base, weights = tuple(meta["tags"]), meta.get("model_id"), meta["weights"]
    except (ValueError, KeyError, TypeError) as exc:
        raise EncoderUnavailable(
            f"{spec.classifier_id}: meta.json is not a calibration: {exc}"
        ) from None
    if found != spec.calibration_sha256:
        raise EncoderUnavailable(
            f"{spec.classifier_id}: calibration {found[:12]} is not the run's "
            f"{spec.calibration_sha256[:12]}"
        )
    if tags != config.tags or base != config.model_id or weights != [spec.weights_file]:
        raise EncoderUnavailable(
            f"{spec.classifier_id}: the bundle's tags, base model or weights differ from the run's"
        )
    if len(chosen.thr_main) != len(tags) or len(chosen.thr_any) != len(tags):
        raise EncoderUnavailable(f"{spec.classifier_id}: a threshold count unlike its tag count")
    return chosen


def softmax(logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


def probabilities(
    logits: npt.NDArray[np.float32], calibration: Calibration
) -> npt.NDArray[np.float32]:
    return softmax(logits.astype(np.float32) / np.float32(calibration.temperature))


def decide(
    probs: npt.NDArray[np.float32],
    non_research: int,
    calibration: Calibration | None = None,
) -> npt.NDArray[np.int8]:
    """0 none, 1 minor, 2 main per tag: thresholds when given, else argmax; then both rules."""
    if calibration is None:
        pred = probs.argmax(axis=-1)
    else:
        main = np.asarray(calibration.thr_main, dtype=np.float64)[None, :]
        anyone = np.asarray(calibration.thr_any, dtype=np.float64)[None, :]
        p_main = probs[..., 2].astype(np.float64)
        p_any = (probs[..., 1] + probs[..., 2]).astype(np.float64)
        pred = np.where(p_main >= main, 2, np.where(p_any >= anyone, 1, 0))
    pred = pred.astype(np.int8)
    p_main = probs[..., 2]
    research = [index for index in range(probs.shape[1]) if index != non_research]
    best_research = p_main[:, research].max(axis=1)
    has = pred[:, non_research] > 0
    alone = has & (p_main[:, non_research] > best_research)
    pred[alone] = 0
    pred[alone, non_research] = 2
    pred[has & ~alone, non_research] = 0
    # A paper without a main gets one by the same rule: non_research only if it beats every
    # research tag, and then alone; otherwise the likeliest research tag, which wins a tie.
    without = ~(pred == 2).any(axis=1)
    first = p_main[:, non_research] > best_research
    lone = without & first
    pred[lone] = 0
    pred[lone, non_research] = 2
    forced = without & ~first
    likeliest = np.asarray(research)[p_main[:, research].argmax(axis=1)]
    pred[forced, likeliest[forced]] = 2
    return pred


def confidence(
    probs: npt.NDArray[np.float32], argmax: npt.NDArray[np.int8]
) -> npt.NDArray[np.float32]:
    """``min-main-prob-argmax-v1``: the lowest p(main) among the tags argmax decides main.

    Every paper has at least one main, so this is always defined; it is high only when every
    main tag is likely, as the title-only report's confidence filter defines it.
    """
    masked = np.where(argmax == 2, probs[..., 2], np.inf)
    return masked.min(axis=1).astype(np.float32)


def unsure(
    config: TagRunConfig, kinds: list[InputKind], scores: npt.NDArray[np.float32]
) -> npt.NDArray[np.bool_]:
    flagged = np.array([kind in config.unsure_input_kinds for kind in kinds], dtype=bool)
    return flagged & (scores < np.float32(config.unsure_below))


def tag_schema(tags: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("corpusid", pa.uint64(), nullable=False),
            pa.field("tag_run", pa.string(), nullable=False),
            pa.field("corpus_release", pa.string(), nullable=False),
            pa.field("text_source", pa.string(), nullable=False),
            pa.field("input_kind", pa.string(), nullable=False),
            pa.field("abstract_source", pa.string()),
            pa.field("classifier_id", pa.string(), nullable=False),
            pa.field("weights_sha256", pa.string(), nullable=False),
            pa.field("calibration_sha256", pa.string(), nullable=False),
            pa.field("n_tokens", pa.int32(), nullable=False),
            pa.field("truncated", pa.bool_(), nullable=False),
            pa.field("probs", pa.list_(pa.float32(), tags * 3), nullable=False),
            pa.field("tags_argmax", pa.list_(pa.int8(), tags), nullable=False),
            pa.field("tags_tuned", pa.list_(pa.int8(), tags), nullable=False),
            pa.field("main_tags", pa.list_(pa.string()), nullable=False),
            pa.field("minor_tags", pa.list_(pa.string()), nullable=False),
            pa.field("confidence", pa.float32(), nullable=False),
            pa.field("unsure", pa.bool_(), nullable=False),
            pa.field("created_at", pa.timestamp("ms", tz="UTC"), nullable=False),
        ]
    )


def _fixed(values: npt.NDArray[Any], arrow: pa.DataType, size: int) -> pa.Array[Any]:
    flat = pa.array(values.reshape(-1), arrow)
    fixed = pa.FixedSizeListArray.from_arrays(flat, size)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("pa.Array[Any]", fixed)


def named(config: TagRunConfig, decided: npt.NDArray[np.int8], level: int) -> list[list[str]]:
    return [[config.tags[j] for j in np.flatnonzero(row == level)] for row in decided]


def classifier_metadata(config: TagRunConfig) -> str:
    return json.dumps(
        [
            {
                "classifier_id": spec.classifier_id,
                "input_kind": spec.input_kind,
                "weights_sha256": spec.weights_sha256,
                "calibration_sha256": spec.calibration_sha256,
                "calibration": spec.calibration,
                "max_tokens": spec.max_tokens,
            }
            for spec in config.classifiers
        ],
        sort_keys=True,
        separators=(",", ":"),
    )


def file_metadata(config: TagRunConfig, input_sha: str) -> dict[str, str]:
    """What a tags file's metadata says of its run and input; only ``created_at`` comes on top."""
    return {
        "schema": TAG_SCHEMA,
        "tag_run": config.run,
        "config_sha256": config.sha256,
        "corpus_release": config.corpus_release,
        "input_run": config.input_run,
        "input_sha": input_sha,
        "classifiers": classifier_metadata(config),
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "tags": ",".join(config.tags),
        "classes": "none,minor,main",
        "confidence_rule": config.confidence_rule,
        "unsure_rule": (
            f"input_kind in {list(config.unsure_input_kinds)} and confidence < "
            f"{config.unsure_below}"
        ),
    }


def tag_table(
    config: TagRunConfig,
    pairs: ShardPairs,
    tokens: list[int],
    probs: npt.NDArray[np.float32],
    tuned: npt.NDArray[np.int8],
    argmax: npt.NDArray[np.int8],
    *,
    created_at: datetime,
    input_sha: str,
) -> pa.Table:
    """The shard's ``ok-arch-v2`` rows in corpus ID order, every row with its provenance.

    ``probs`` holds, per tag in the config's order, p(none), p(minor) and p(main);
    ``tags_argmax`` and ``tags_tuned`` the two decisions, 0 none, 1 minor, 2 main.
    ``main_tags``, ``minor_tags``, ``confidence`` and ``unsure`` follow argmax.
    """
    n, width = len(pairs.corpusids), len(config.tags)
    if probs.shape != (n, width, 3) or tuned.shape != (n, width) or argmax.shape != (n, width):
        raise EncoderUnavailable(f"expected {n} papers of {width} tags, got {probs.shape}")
    if not np.isfinite(probs).all():
        raise EncoderUnavailable("the classifier returned NaN or infinite values")
    kinds = pairs.kinds()
    specs = [config.classifier_for(kind) for kind in kinds]
    scores = confidence(probs, argmax)
    columns: list[pa.Array[Any]] = [
        pa.array(pairs.corpusids, pa.uint64()),
        pa.array([config.run] * n, pa.string()),
        pa.array([config.corpus_release] * n, pa.string()),
        pa.array(pairs.sources, pa.string()),
        pa.array(kinds, pa.string()),
        pa.array([PROVENANCE[source][1] for source in pairs.sources], pa.string()),
        pa.array([spec.classifier_id for spec in specs], pa.string()),
        pa.array([spec.weights_sha256 for spec in specs], pa.string()),
        pa.array([spec.calibration_sha256 for spec in specs], pa.string()),
        pa.array(
            [min(count, spec.max_tokens) for count, spec in zip(tokens, specs, strict=True)],
            pa.int32(),
        ),
        pa.array(
            [count > spec.max_tokens for count, spec in zip(tokens, specs, strict=True)],
            pa.bool_(),
        ),
        _fixed(probs.astype(np.float32), pa.float32(), width * 3),
        _fixed(argmax.astype(np.int8), pa.int8(), width),
        _fixed(tuned.astype(np.int8), pa.int8(), width),
        pa.array(named(config, argmax, 2), pa.list_(pa.string())),
        pa.array(named(config, argmax, 1), pa.list_(pa.string())),
        pa.array(scores, pa.float32()),
        pa.array(unsure(config, kinds, scores), pa.bool_()),
        pa.array([created_at] * n, pa.timestamp("ms", tz="UTC")),
    ]
    schema = tag_schema(width).with_metadata(  # pyright: ignore[reportUnknownMemberType]
        {**file_metadata(config, input_sha), "created_at": created_at.isoformat()}
    )
    return pa.Table.from_arrays(columns, schema=schema)


def write_tags(table: pa.Table, file: Path) -> None:
    pq.write_table(table, file, compression="zstd", row_group_size=20_000)  # pyright: ignore[reportUnknownMemberType]


def _matrix(column: pa.ChunkedArray[Any], width: int, dtype: type[np.generic]) -> npt.NDArray[Any]:
    flat = cast("pa.Array[Any]", column.combine_chunks().flatten())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    # As integers, nulls would turn into zeros, a value every decision may hold.
    if column.null_count or flat.null_count:
        raise ValueError("a list column holds nulls")
    return np.asarray(flat.to_numpy(zero_copy_only=False), dtype=dtype).reshape(-1, width)


def _column(table: pa.Table, name: str) -> list[Any]:
    return cast(list[Any], table.column(name).to_pylist())


def _empty_use(config: TagRunConfig, spec: ClassifierSpec) -> dict[str, Any]:
    return {
        "input_kind": spec.input_kind,
        "weights_sha256": spec.weights_sha256,
        "calibration_sha256": spec.calibration_sha256,
        "rows": 0,
        "unsure": 0,
        "mains_argmax": dict.fromkeys(config.tags, 0),
        "mains_tuned": dict.fromkeys(config.tags, 0),
    }


def check_origin(file: Path, config: TagRunConfig, pairs: ShardPairs, input_sha: str) -> list[str]:
    """For a tags file this attempt did not write: made by this run from exactly this input.

    ``check_tags`` holds the rows to the run's rules and the input receipt's counts; this holds
    the file to its input: the metadata the run writes, and every row's corpus ID and text
    source in order, as the input gives them.
    """
    metadata = pq.read_schema(file).metadata or {}  # pyright: ignore[reportUnknownMemberType]
    problems = [
        f"metadata {key} is {metadata.get(key.encode(), b'').decode()!r}, not {value!r}"
        for key, value in file_metadata(config, input_sha).items()
        if metadata.get(key.encode()) != value.encode()
    ]
    rows = pq.read_table(file, columns=["corpusid", "text_source"])  # pyright: ignore[reportUnknownMemberType]
    found = list(zip(_column(rows, "corpusid"), _column(rows, "text_source"), strict=True))
    if found != list(zip(pairs.corpusids, pairs.sources, strict=True)):
        problems.append("its corpus IDs and text sources are not the input's, row by row")
    return problems


def check_decisions(
    file: Path, config: TagRunConfig, calibrations: Mapping[InputKind, Calibration]
) -> list[str]:
    """For a tags file this attempt did not write: both decisions follow from its probabilities.

    ``check_tags`` holds the decisions to the rules every decision obeys, which another valid
    decision passes too; this recomputes them, ``tags_tuned`` with each paper's classifier's
    thresholds.
    """
    width, non_research = len(config.tags), config.tags.index("non_research")
    wrong = {"tags_argmax": 0, "tags_tuned": 0}
    columns = ["input_kind", "probs", *wrong]
    for batch in pq.ParquetFile(file).iter_batches(batch_size=20_000, columns=columns):  # pyright: ignore[reportUnknownMemberType]
        table = pa.Table.from_batches([batch])
        kinds = np.asarray(_column(table, "input_kind"))
        probs = _matrix(table.column("probs"), width * 3, np.float32).reshape(-1, width, 3)
        expected = {
            "tags_argmax": decide(probs, non_research),
            "tags_tuned": np.zeros((len(probs), width), dtype=np.int8),
        }
        for kind in np.unique(kinds):
            rows = kinds == kind
            chosen = calibrations[cast(InputKind, str(kind))]
            expected["tags_tuned"][rows] = decide(probs[rows], non_research, chosen)
        for name, values in expected.items():
            found = _matrix(table.column(name), width, np.int8)
            wrong[name] += int((found != values).any(axis=1).sum())
    return [
        f"{name} of {count} papers do not follow from their probabilities"
        for name, count in wrong.items()
        if count
    ]


def check_tags(
    file: Path,
    config: TagRunConfig,
    start: int,
    stop: int,
    expected: dict[TextSource, int],
    created_at: datetime,
) -> tuple[TagCheck, list[str]]:
    """Check the written file: order, provenance, probabilities, decisions and counts.

    Every row must name the classifier its input kind maps to, and its confidence and unsure
    flag must follow from its probabilities and the run's rule.
    """
    problems: list[str] = []
    width = len(config.tags)
    non_research = config.tags.index("non_research")
    counts: dict[TextSource, int] = dict.fromkeys(TEXT_SOURCES, 0)
    uses = {spec.classifier_id: _empty_use(config, spec) for spec in config.classifiers}
    previous, worst, nr_papers = -1, 0.0, 0
    parquet = pq.ParquetFile(file)
    found = parquet.schema_arrow.remove_metadata()
    if not found.equals(tag_schema(width)):
        problems.append(f"columns or types are not {TAG_SCHEMA}'s: {found}")
        return TagCheck(probability_sum_error_max=0.0, classifiers={}, non_research=0), problems
    for batch in parquet.iter_batches(batch_size=20_000):  # pyright: ignore[reportUnknownMemberType]
        table = pa.Table.from_batches([batch])
        column = partial(_column, table)
        ids, sources, kinds = column("corpusid"), column("text_source"), column("input_kind")
        origins, classifiers = column("abstract_source"), column("classifier_id")
        weights, cals = column("weights_sha256"), column("calibration_sha256")
        tokens, truncated = column("n_tokens"), column("truncated")
        constant = {
            "tag_run": config.run,
            "corpus_release": config.corpus_release,
            "created_at": created_at,
        }
        for name, value in constant.items():
            if set(column(name)) - {value}:
                problems.append(f"rows with another {name}")
        rows_of: dict[str, list[int]] = {cid: [] for cid in uses}
        for row, (corpusid, source, kind, origin) in enumerate(
            zip(ids, sources, kinds, origins, strict=True)
        ):
            if not start <= corpusid < stop or corpusid <= previous:
                problems.append(f"corpus ID {corpusid} out of order or outside the shard")
            previous = corpusid
            if PROVENANCE.get(cast(TextSource, source)) != (kind, origin):
                problems.append(f"corpus ID {corpusid}: {source} with {kind}, {origin}")
                continue
            counts[cast(TextSource, source)] += 1
            spec = config.classifier_for(cast(InputKind, kind))
            if (classifiers[row], weights[row], cals[row]) != (
                spec.classifier_id,
                spec.weights_sha256,
                spec.calibration_sha256,
            ):
                problems.append(f"corpus ID {corpusid}: not tagged by {spec.classifier_id}")
                continue
            # Every tagged paper has a title, so at least one token.
            if not 1 <= tokens[row] <= spec.max_tokens or (
                truncated[row] and tokens[row] != spec.max_tokens
            ):
                problems.append(f"corpus ID {corpusid}: n_tokens or truncated out of range")
            rows_of[spec.classifier_id].append(row)
        probs = _matrix(table.column("probs"), width * 3, np.float32).reshape(-1, width, 3)
        if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            problems.append("probabilities outside [0, 1] or not finite")
            continue
        if probs.size:
            worst = max(worst, float(np.abs(probs.sum(axis=-1) - 1).max()))
        decided = {
            name: _matrix(table.column(name), width, np.int8)
            for name in ("tags_argmax", "tags_tuned")
        }
        for name, values in decided.items():
            if ((values < 0) | (values > 2)).any():
                problems.append(f"{name} values outside 0, 1, 2")
            if len(values) and not (values == 2).any(axis=1).all():
                problems.append(f"{name}: a paper without a main tag")
            nr = values[:, non_research] > 0
            if (nr & (np.delete(values, non_research, axis=1) > 0).any(axis=1)).any():
                problems.append(f"{name}: non_research beside another tag")
        argmax = decided["tags_argmax"]
        nr_papers += int((argmax[:, non_research] == 2).sum())
        if column("main_tags") != named(config, argmax, 2) or column("minor_tags") != named(
            config, argmax, 1
        ):
            problems.append("main_tags or minor_tags disagree with tags_argmax")
        scores = np.asarray(column("confidence"), dtype=np.float32)
        if len(scores) and (
            not np.isfinite(scores).all()
            or np.abs(scores - confidence(probs, argmax)).max() > MAX_CONFIDENCE_ERROR
        ):
            problems.append("confidence is not finite or disagrees with the probabilities")
        flags = np.asarray(column("unsure"), dtype=bool)
        if (flags != unsure(config, cast(list[InputKind], kinds), scores)).any():
            problems.append("unsure disagrees with the rule")
        for cid, rows in rows_of.items():
            use = uses[cid]
            use["rows"] += len(rows)
            use["unsure"] += int(flags[rows].sum())
            for j, tag in enumerate(config.tags):
                use["mains_argmax"][tag] += int((argmax[rows, j] == 2).sum())
                use["mains_tuned"][tag] += int((decided["tags_tuned"][rows, j] == 2).sum())
    if worst > MAX_SUM_ERROR:
        problems.append(f"a tag's probabilities sum to 1 within {worst:.2e}, above {MAX_SUM_ERROR}")
    if counts != expected:
        problems.append(f"rows by text source {counts} disagree with the input receipt {expected}")
    check = TagCheck(
        probability_sum_error_max=round(worst, 8),
        classifiers={cid: ClassifierUse.model_validate(use) for cid, use in uses.items()},
        non_research=nr_papers,
    )
    return check, problems
