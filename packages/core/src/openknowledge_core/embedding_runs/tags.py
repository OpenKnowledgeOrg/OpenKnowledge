"""Pure transforms of a tag run's shard: its texts, calibration, decisions, table and checks.

The decisions reproduce the laptop classifier's (``ft_metrics.decide`` of the archetype
benchmark): main if p(main) reaches the tag's main threshold, else minor if p(minor) + p(main)
reaches its any threshold, else none; a non_research tag stays only if its p(main) beats every
research tag's, and then alone as main; a paper without a main gets its likeliest tag as main.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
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
    InputKind,
    TagCheck,
    TagRunConfig,
    TextSource,
)
from openknowledge_core.embedding_runs.shards import cleaned_rows

# Largest distance of a tag's three probabilities from 1 that the check accepts.
MAX_SUM_ERROR = 1e-3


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
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def calibrations(meta_json: bytes, config: TagRunConfig) -> dict[InputKind, Calibration]:
    """The bundle's temperature and thresholds per input kind, held to the run's config."""
    try:
        meta = cast(dict[str, Any], json.loads(meta_json))
        found = calibration_sha256(meta)
        kinds: dict[InputKind, Calibration] = {
            "title_abstract": Calibration(
                temperature=meta["temperature"],
                thr_main=tuple(meta["thr_main"]),
                thr_any=tuple(meta["thr_any"]),
            ),
            "title_only": Calibration(
                temperature=meta["temperature_title"],
                thr_main=tuple(meta["thr_main_title"]),
                thr_any=tuple(meta["thr_any_title"]),
            ),
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise EncoderUnavailable(f"the bundle's meta.json is not a calibration: {exc}") from None
    if found != config.calibration_sha256:
        raise EncoderUnavailable(
            f"the bundle's calibration {found[:12]} is not the run's "
            f"{config.calibration_sha256[:12]}"
        )
    if tuple(meta["tags"]) != config.tags or meta.get("model_id") != config.model_id:
        raise EncoderUnavailable("the bundle's tags or base model differ from the run's config")
    for calibration in kinds.values():
        if len(calibration.thr_main) != len(config.tags) or len(calibration.thr_any) != len(
            config.tags
        ):
            raise EncoderUnavailable("the bundle has a threshold count unlike its tag count")
    return kinds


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
    without = ~(pred == 2).any(axis=1)
    pred[without, p_main[without].argmax(axis=1)] = 2
    return pred


def tag_schema(tags: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("corpusid", pa.uint64(), nullable=False),
            pa.field("text_source", pa.string(), nullable=False),
            pa.field("input_kind", pa.string(), nullable=False),
            pa.field("abstract_source", pa.string()),
            pa.field("n_tokens", pa.int32(), nullable=False),
            pa.field("truncated", pa.bool_(), nullable=False),
            pa.field("probs", pa.list_(pa.float32(), tags * 3), nullable=False),
            pa.field("tags", pa.list_(pa.int8(), tags), nullable=False),
            pa.field("tags_argmax", pa.list_(pa.int8(), tags), nullable=False),
            pa.field("model", pa.string(), nullable=False),
            pa.field("calibration_sha256", pa.string(), nullable=False),
        ]
    )


def _fixed(values: npt.NDArray[Any], arrow: pa.DataType, size: int) -> pa.Array[Any]:
    flat = pa.array(values.reshape(-1), arrow)
    fixed = pa.FixedSizeListArray.from_arrays(flat, size)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("pa.Array[Any]", fixed)


def tag_table(
    config: TagRunConfig,
    pairs: ShardPairs,
    tokens: list[int],
    probs: npt.NDArray[np.float32],
    tuned: npt.NDArray[np.int8],
    argmax: npt.NDArray[np.int8],
    *,
    input_sha: str,
) -> pa.Table:
    """The shard's ``ok-arch-v2`` rows in corpus ID order, with deterministic metadata only.

    ``probs`` holds, per tag in the config's order, p(none), p(minor) and p(main); ``tags``
    the threshold decisions, ``tags_argmax`` the argmax ones, both 0 none, 1 minor, 2 main.
    """
    n, width = len(pairs.corpusids), len(config.tags)
    if probs.shape != (n, width, 3) or tuned.shape != (n, width) or argmax.shape != (n, width):
        raise EncoderUnavailable(f"expected {n} papers of {width} tags, got {probs.shape}")
    if not np.isfinite(probs).all():
        raise EncoderUnavailable("the classifier returned NaN or infinite values")
    columns: list[pa.Array[Any]] = [
        pa.array(pairs.corpusids, pa.uint64()),
        pa.array(pairs.sources, pa.string()),
        pa.array([PROVENANCE[source][0] for source in pairs.sources], pa.string()),
        pa.array([PROVENANCE[source][1] for source in pairs.sources], pa.string()),
        pa.array([min(count, config.max_tokens) for count in tokens], pa.int32()),
        pa.array([count > config.max_tokens for count in tokens], pa.bool_()),
        _fixed(probs.astype(np.float32), pa.float32(), width * 3),
        _fixed(tuned.astype(np.int8), pa.int8(), width),
        _fixed(argmax.astype(np.int8), pa.int8(), width),
        pa.array([config.model_name] * n, pa.string()),
        pa.array([config.calibration_sha256] * n, pa.string()),
    ]
    schema = tag_schema(width).with_metadata(  # pyright: ignore[reportUnknownMemberType]
        {
            "schema": TAG_SCHEMA,
            "run": config.run,
            "config_sha256": config.sha256,
            "input_run": config.input_run,
            "model_name": config.model_name,
            "model_id": config.model_id,
            "model_revision": config.model_revision,
            "calibration_sha256": config.calibration_sha256,
            "tags": ",".join(config.tags),
            "classes": "none,minor,main",
            "input_sha": input_sha,
        }
    )
    return pa.Table.from_arrays(columns, schema=schema)


def write_tags(table: pa.Table, file: Path) -> None:
    pq.write_table(table, file, compression="zstd", row_group_size=20_000)  # pyright: ignore[reportUnknownMemberType]


def _matrix(column: pa.ChunkedArray[Any], width: int, dtype: type[np.generic]) -> npt.NDArray[Any]:
    flat = cast("pa.Array[Any]", column.combine_chunks().flatten())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    return np.asarray(flat.to_numpy(zero_copy_only=False), dtype=dtype).reshape(-1, width)


def check_tags(
    file: Path, config: TagRunConfig, start: int, stop: int, expected: dict[TextSource, int]
) -> tuple[TagCheck, list[str]]:
    """Order, provenance, probabilities, the decision rules, the run's model and the counts."""
    problems: list[str] = []
    width = len(config.tags)
    non_research = config.tags.index("non_research")
    counts: dict[TextSource, int] = dict.fromkeys(TEXT_SOURCES, 0)
    mains = {kind: dict.fromkeys(config.tags, 0) for kind in TEXT_SOURCES}
    mains_argmax = {kind: dict.fromkeys(config.tags, 0) for kind in TEXT_SOURCES}
    previous, worst, nr_papers = -1, 0.0, 0
    parquet = pq.ParquetFile(file)
    for batch in parquet.iter_batches(batch_size=20_000):  # pyright: ignore[reportUnknownMemberType]
        table = pa.Table.from_batches([batch])
        ids = cast(list[int], table.column("corpusid").to_pylist())
        kinds = cast(list[str], table.column("text_source").to_pylist())
        inputs = cast(list[str], table.column("input_kind").to_pylist())
        origins = cast(list[str | None], table.column("abstract_source").to_pylist())
        for corpusid, kind, input_kind, origin in zip(ids, kinds, inputs, origins, strict=True):
            if not start <= corpusid < stop or corpusid <= previous:
                problems.append(f"corpus ID {corpusid} out of order or outside the shard")
            previous = corpusid
            source = cast(TextSource, kind)
            if PROVENANCE.get(source) != (input_kind, origin):
                problems.append(f"corpus ID {corpusid}: {kind} with {input_kind}, {origin}")
            else:
                counts[source] += 1
        if set(cast(list[str], table.column("model").unique().to_pylist())) - {config.model_name}:
            problems.append("rows of another model")
        found = set(cast(list[str], table.column("calibration_sha256").unique().to_pylist()))
        if found - {config.calibration_sha256}:
            problems.append("rows of another calibration")
        probs = _matrix(table.column("probs"), width * 3, np.float32).reshape(-1, width, 3)
        if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            problems.append("probabilities outside [0, 1] or not finite")
            continue
        if probs.size:
            worst = max(worst, float(np.abs(probs.sum(axis=-1) - 1).max()))
        for name in ("tags", "tags_argmax"):
            decided = _matrix(table.column(name), width, np.int8)
            if ((decided < 0) | (decided > 2)).any():
                problems.append(f"{name} values outside 0, 1, 2")
            if len(decided) and not (decided == 2).any(axis=1).all():
                problems.append(f"{name}: a paper without a main tag")
            nr = decided[:, non_research] == 2
            others = np.delete(decided, non_research, axis=1)
            if (nr & (others > 0).any(axis=1)).any():
                problems.append(f"{name}: non_research beside another tag")
            if name == "tags":
                nr_papers += int(nr.sum())
            target = mains if name == "tags" else mains_argmax
            for kind in TEXT_SOURCES:
                rows = np.array([value == kind for value in kinds], dtype=bool)
                if rows.any():
                    for index, tag in enumerate(config.tags):
                        target[kind][tag] += int((decided[rows, index] == 2).sum())
    if worst > MAX_SUM_ERROR:
        problems.append(f"a tag's probabilities sum to 1 within {worst:.2e}, above {MAX_SUM_ERROR}")
    if counts != expected:
        problems.append(f"rows by text source {counts} disagree with the input receipt {expected}")
    check = TagCheck(
        probability_sum_error_max=round(worst, 8),
        mains=cast(dict[TextSource, dict[str, int]], mains),
        mains_argmax=cast(dict[TextSource, dict[str, int]], mains_argmax),
        non_research=nr_papers,
    )
    return check, problems
