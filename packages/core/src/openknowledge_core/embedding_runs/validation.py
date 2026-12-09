"""Checks of one shard's vectors against its receipts and the run's rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from openknowledge_core.embedding_runs.models import (
    PROVENANCE,
    TEXT_SOURCES,
    InputReceipt,
    RunConfig,
    VectorReceipt,
)
from openknowledge_core.embedding_runs.shards import vector_batches

MIN_INT8_COSINE = 0.999


@dataclass
class ShardCheck:
    shard: int
    vectors_generation: int
    rows: int = 0
    problems: list[str] = field(default_factory=lambda: list[str]())
    norms: dict[str, list[float]] = field(default_factory=lambda: dict[str, list[float]]())
    """Per text source: the 0.1th percentile, median and 99.9th percentile of fp16 norms."""
    int8_cosine_min: float | None = None

    def as_json(self) -> dict[str, object]:
        return {
            "shard": self.shard,
            "vectors_generation": self.vectors_generation,
            "rows": self.rows,
            "problems": self.problems,
            "norms": self.norms,
            "int8_cosine_min": self.int8_cosine_min,
        }


def _matrix(column: pa.Array[Any], dim: int, dtype: type[np.generic]) -> npt.NDArray[np.float32]:
    flat = cast("pa.Array[Any]", column.flatten())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    values = flat.to_numpy(zero_copy_only=False)
    return np.asarray(values, dtype=dtype).reshape(-1, dim).astype(np.float32)


def check_shard(
    file: Path, config: RunConfig, source: InputReceipt, done: VectorReceipt
) -> ShardCheck:
    check = ShardCheck(shard=done.shard, vectors_generation=done.vectors.generation)
    problems = check.problems
    counts = dict.fromkeys(TEXT_SOURCES, 0)
    norms: dict[str, list[npt.NDArray[np.float32]]] = {kind: [] for kind in TEXT_SOURCES}
    previous = -1
    lowest = 1.0
    for batch in vector_batches(file):
        table = pa.Table.from_batches([batch])
        ids = cast(list[int], table.column("corpusid").to_pylist())
        kinds = cast(list[str], table.column("text_source").to_pylist())
        inputs = cast(list[str], table.column("input_kind").to_pylist())
        origins = cast(list[str | None], table.column("abstract_source").to_pylist())
        for corpusid, kind, input_kind, origin in zip(ids, kinds, inputs, origins, strict=True):
            if not source.id_start <= corpusid < source.id_stop or corpusid <= previous:
                problems.append(f"corpus ID {corpusid} out of order or outside the shard")
            previous = corpusid
            if kind not in PROVENANCE or PROVENANCE[kind] != (input_kind, origin):  # pyright: ignore[reportUnnecessaryContains]
                problems.append(f"corpus ID {corpusid}: {kind} with {input_kind}, {origin}")
            else:
                counts[kind] += 1
        half = _matrix(table.column("vector_fp16").combine_chunks(), config.dim, np.float16)
        quantized = _matrix(table.column("vector_int8").combine_chunks(), config.dim, np.int8)
        scale = np.asarray(table.column("scale").to_numpy(), dtype=np.float32)
        if not np.isfinite(half).all():
            problems.append("NaN or infinite fp16 values")
        length = np.linalg.norm(half, axis=1)
        if (length == 0).any():
            problems.append(f"{int((length == 0).sum())} all-zero vectors")
        restored = quantized * scale[:, None]
        cosine = (restored * half).sum(axis=1) / np.maximum(
            np.linalg.norm(restored, axis=1) * length, 1e-12
        )
        if cosine.size:
            lowest = min(lowest, float(cosine.min()))
        for kind in TEXT_SOURCES:
            mask = np.array([value == kind for value in kinds], dtype=bool)
            if mask.any():
                norms[kind].append(length[mask])
        check.rows += table.num_rows
    if check.rows != done.rows:
        problems.append(f"{check.rows} rows, the receipt says {done.rows}")
    if counts != done.rows_by_text_source or counts != source.rows_by_text_source:
        problems.append(f"rows by text source {counts} disagree with the receipts")
    if check.rows and lowest < MIN_INT8_COSINE:
        problems.append(f"int8 against fp16 cosine {lowest:.5f} is below {MIN_INT8_COSINE}")
    check.int8_cosine_min = round(lowest, 6) if check.rows else None
    for kind, parts in norms.items():
        if parts:
            values = np.concatenate(parts)
            check.norms[kind] = [
                round(float(value), 4) for value in np.percentile(values, [0.1, 50, 99.9])
            ]
    return check
