"""Pure transforms of one shard: its text, its batches, its vectors and their Parquet files."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_core.embedding_runs.errors import ShardInvalid
from openknowledge_core.embedding_runs.models import (
    PROVENANCE,
    SCHEMA,
    TEXT_SOURCES,
    Precision,
    RunConfig,
    TextSource,
)

INPUT_COLUMNS = ("corpusid", "title", "abstract", "abstract_source")
_SPACE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Whitespace runs to one space, then stripped, as the laptop benchmark cleaned text."""
    return "" if text is None else _SPACE.sub(" ", text).strip()


def render(config: RunConfig, title: str, abstract: str) -> str:
    """The model's input for cleaned text; a title alone loses trailing `` |.`` and newlines."""
    text = config.template.replace("{title}", title).replace("{abstract}", abstract)
    return text.rstrip(" |.\n").strip() if not abstract else text.strip()


def text_source(abstract: str, abstract_source: str | None) -> TextSource:
    if not abstract:
        return "title_only"
    if abstract_source == "s2":
        return "s2_abstract"
    if abstract_source == "openalex":
        return "openalex_abstract"
    raise ShardInvalid(f"an abstract with the unknown source {abstract_source!r}")


@dataclass(frozen=True)
class ShardText:
    """A shard's papers with a title, in corpus ID order, and the count without one."""

    corpusids: tuple[int, ...]
    sources: tuple[TextSource, ...]
    texts: tuple[str, ...]
    empty_titles: int

    def counts(self) -> dict[TextSource, int]:
        found = dict.fromkeys(TEXT_SOURCES, 0)
        for source in self.sources:
            found[source] += 1
        return found


# Rows read at a time: an exported shard is never held as Python objects all at once.
READ_ROWS = 10_000


def _rows(
    file: Path, config: RunConfig, start: int, stop: int
) -> Iterator[tuple[int, TextSource, str] | None]:
    """Each row of an exported shard as its ID, text source and text, or None without a title."""
    for row in cleaned_rows(file, start, stop):
        yield None if row is None else (row[0], row[1], render(config, row[2], row[3]))


def cleaned_rows(
    file: Path, start: int, stop: int
) -> Iterator[tuple[int, TextSource, str, str] | None]:
    """Each row as its ID, text source, cleaned title and abstract, or None without a title.

    The shard is checked as it is read: IDs unique, ascending and inside ``[start, stop)``.
    """
    try:
        parquet = pq.ParquetFile(file)
        pieces = parquet.iter_batches(batch_size=READ_ROWS, columns=list(INPUT_COLUMNS))  # pyright: ignore[reportUnknownMemberType]
        previous = -1
        for piece in pieces:
            for row in cast(list[dict[str, object]], piece.to_pylist()):
                corpusid = cast(int, row["corpusid"])
                if not start <= corpusid < stop or corpusid <= previous:
                    raise ShardInvalid(
                        f"corpus ID {corpusid} is out of order or outside [{start}, {stop})"
                    )
                previous = corpusid
                title = clean_text(cast(str | None, row["title"]))
                if not title:
                    yield None
                    continue
                abstract = clean_text(cast(str | None, row["abstract"]))
                source = text_source(abstract, cast(str | None, row["abstract_source"]))
                yield corpusid, source, title, abstract
    except (OSError, ValueError, KeyError) as exc:
        raise ShardInvalid(f"{file.name} is not an {INPUT_COLUMNS} Parquet file: {exc}") from None


def read_text(file: Path, config: RunConfig, start: int, stop: int) -> ShardText:
    """Read and check an exported shard, keeping every text for the encoder."""
    corpusids: list[int] = []
    sources: list[TextSource] = []
    texts: list[str] = []
    empty = 0
    for row in _rows(file, config, start, stop):
        if row is None:
            empty += 1
            continue
        corpusids.append(row[0])
        sources.append(row[1])
        texts.append(row[2])
    return ShardText(tuple(corpusids), tuple(sources), tuple(texts), empty)


@dataclass(frozen=True)
class TextCounts:
    """What an input receipt records of a shard, read without keeping its texts."""

    by_source: dict[TextSource, int]
    empty_titles: int

    def counts(self) -> dict[TextSource, int]:
        return dict(self.by_source)


def count_text(file: Path, config: RunConfig, start: int, stop: int) -> TextCounts:
    """Check an exported shard and count its rows per text source, a batch at a time.

    The export runs beside ``okp serve`` in a 1 GB container, so it keeps no texts.
    """
    found: dict[TextSource, int] = dict.fromkeys(TEXT_SOURCES, 0)
    empty = 0
    for row in _rows(file, config, start, stop):
        if row is None:
            empty += 1
        else:
            found[row[1]] += 1
    return TextCounts(found, empty)


def batches(lengths: Sequence[int], max_tokens: int, budget: int) -> list[list[int]]:
    """Indexes grouped by length so each batch pads to at most ``budget`` tokens."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    grouped: list[list[int]] = []
    current: list[int] = []
    for index in order:
        length = min(lengths[index], max_tokens)
        # Sorted ascending, so the newest text is the batch's longest.
        if current and length * (len(current) + 1) > budget:
            grouped.append(current)
            current = []
        current.append(index)
    if current:
        grouped.append(current)
    return grouped


def quantize_int8(
    vectors: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float32]]:
    """Symmetric per vector: ``scale = max|v| / 127``, so ``q * scale`` is within ``scale / 2``."""
    peak = np.abs(vectors).max(axis=1)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    quantized = np.clip(np.rint(vectors / scale[:, None]), -127, 127).astype(np.int8)
    return quantized, scale


def dequantize_int8(
    quantized: npt.NDArray[np.int8], scale: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Undo ``quantize_int8``, up to its rounding of at most ``scale / 2`` per value."""
    return quantized.astype(np.float32) * scale[:, None]


def l2_normalize(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Every row at unit length; an all-zero row stays zero."""
    # Divided by its largest value first, so squaring neither overflows nor underflows float32.
    peak = np.abs(vectors).max(axis=1, keepdims=True, initial=0.0)
    scaled = vectors / np.where(peak > 0, peak, 1.0)
    norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    return (scaled / np.where(norm > 0, norm, 1.0)).astype(np.float32)


def vector_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("corpusid", pa.uint64(), nullable=False),
            pa.field("text_source", pa.string(), nullable=False),
            pa.field("input_kind", pa.string(), nullable=False),
            pa.field("abstract_source", pa.string()),
            pa.field("n_tokens", pa.int32(), nullable=False),
            pa.field("truncated", pa.bool_(), nullable=False),
            pa.field("vector_fp16", pa.list_(pa.float16(), dim), nullable=False),
            pa.field("vector_int8", pa.list_(pa.int8(), dim), nullable=False),
            pa.field("scale", pa.float32(), nullable=False),
        ]
    )


def vector_table(
    config: RunConfig,
    text: ShardText,
    tokens: Sequence[int],
    vectors: npt.NDArray[np.float32],
    *,
    input_sha: str,
) -> pa.Table:
    """The shard's ``ok-emb-v1`` rows, in corpus ID order, with deterministic metadata only."""
    dim = config.dim
    if vectors.shape != (len(text.texts), dim):
        raise ShardInvalid(f"expected {len(text.texts)} vectors of {dim}, got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ShardInvalid("the encoder returned NaN or infinite values")
    half = vectors.astype(np.float16)
    if not np.isfinite(half).all():
        raise ShardInvalid("a vector does not fit float16")
    quantized, scale = quantize_int8(vectors)
    kinds = [PROVENANCE[source][0] for source in text.sources]
    origins = [PROVENANCE[source][1] for source in text.sources]
    # Parquet dictionary-encodes the three provenance columns on its own.
    columns: list[pa.Array[Any]] = [
        pa.array(text.corpusids, pa.uint64()),
        pa.array(text.sources, pa.string()),
        pa.array(kinds, pa.string()),
        pa.array(origins, pa.string()),
        pa.array([min(count, config.max_tokens) for count in tokens], pa.int32()),
        pa.array([count > config.max_tokens for count in tokens], pa.bool_()),
        _fixed(pa.array(half.reshape(-1), pa.float16()), dim),
        _fixed(pa.array(quantized.reshape(-1), pa.int8()), dim),
        pa.array(scale, pa.float32()),
    ]
    schema = vector_schema(dim).with_metadata(  # pyright: ignore[reportUnknownMemberType]
        {
            "schema": SCHEMA,
            "run": config.run,
            "config_sha256": config.sha256,
            "model_id": config.model_id,
            "model_revision": config.model_revision,
            "input_sha": input_sha,
        }
    )
    return pa.Table.from_arrays(columns, schema=schema)


def _fixed(values: pa.Array[Any], dim: int) -> pa.Array[Any]:
    fixed = pa.FixedSizeListArray.from_arrays(values, dim)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return cast("pa.Array[Any]", fixed)


def write_vectors(table: pa.Table, file: Path) -> None:
    pq.write_table(table, file, compression="zstd", row_group_size=20_000)  # pyright: ignore[reportUnknownMemberType]


def vector_batches(file: Path, rows: int = 20_000) -> Iterator[pa.RecordBatch]:
    parquet = pq.ParquetFile(file)
    yield from parquet.iter_batches(batch_size=rows)  # pyright: ignore[reportUnknownMemberType]


_VECTOR_COLUMNS: dict[Precision, tuple[str, ...]] = {
    "int8": ("text_source", "vector_int8", "scale"),
    "fp16": ("text_source", "vector_fp16"),
}
MAX_CORPUSID = 2**64 - 1
_DECODED_ROWS = 1_000
"""Rows decoded at a time, so memory stays near the size of the shards being read."""


def read_shard_vectors(
    source: Path | bytes,
    corpusids: Sequence[int],
    config: RunConfig,
    *,
    precision: Precision = "int8",
    normalize: bool = True,
) -> tuple[dict[int, npt.NDArray[np.float32]], dict[int, TextSource]]:
    """The vectors and text sources of these papers in one ``ok-emb-v1`` shard, if it has them.

    Runs with ``normalise=False`` store the model's raw output, about 30 long for Granite R2, so
    vectors are normalized here unless ``normalize`` is off. Only row groups that hold a wanted
    paper have their vectors decoded. A shard that is not tagged with the run and digest of
    ``config`` is refused; ``vector_table`` puts both on every shard.
    """
    name = source.name if isinstance(source, Path) else "the shard"
    wanted = np.array(
        sorted({corpusid for corpusid in corpusids if 0 <= corpusid <= MAX_CORPUSID}),
        dtype=np.uint64,
    )
    opened = source if isinstance(source, Path) else pa.BufferReader(source)
    vectors: dict[int, npt.NDArray[np.float32]] = {}
    sources: dict[int, TextSource] = {}
    try:
        with pq.ParquetFile(opened) as file:
            _require_config(file.schema_arrow, config, name)
            _require_types(file.schema_arrow, _VECTOR_COLUMNS[precision])
            for piece, ids, rows in _rows_of(file, wanted, _VECTOR_COLUMNS[precision]):
                found = _vectors_at(piece, rows, precision)
                if not np.isfinite(found).all():
                    raise ShardInvalid(f"{name} holds NaN or infinite values")
                if normalize:
                    found = l2_normalize(found)
                kinds = cast(list[str | None], piece.column("text_source").take(rows).to_pylist())
                for corpusid, vector, kind in zip(ids.tolist(), found, kinds, strict=True):
                    if kind not in TEXT_SOURCES:
                        raise ShardInvalid(f"{name} has the unknown text source {kind!r}")
                    vectors[corpusid] = vector
                    sources[corpusid] = kind
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        raise ShardInvalid(f"{name} is not a readable {SCHEMA} Parquet file: {exc}") from None
    return vectors, sources


def _require_config(held: pa.Schema, config: RunConfig, name: str) -> None:
    """Vectors of two configs never mix, and an untagged file may be of any."""
    tags = held.metadata or {}
    for tag, wanted in (("run", config.run), ("config_sha256", config.sha256)):
        value = tags.get(tag.encode())
        if value != wanted.encode():
            found = "missing" if value is None else value.decode(errors="replace")
            raise ShardInvalid(
                f"{name} is not of this run's config: its {tag} tag is {found}, not {wanted}"
            )


def _require_types(held: pa.Schema, columns: tuple[str, ...]) -> None:
    for name in ("corpusid", *columns):
        kind = held.field(name).type
        dim = kind.list_size if pa.types.is_fixed_size_list(kind) else 1  # pyright: ignore[reportUnknownMemberType]
        if kind != vector_schema(dim).field(name).type:
            raise ValueError(f"the column {name} is {kind}")


def write_lookup_rows(source: Path, file: Path, config: RunConfig, shard: int) -> int:
    """Write an ``ok-emb-v1`` shard as the rows of a lookup table, and return how many.

    The int8 values and scales stay as the run stored them, only packed into one binary value per
    paper: normalizing them would mean quantizing twice. Whoever reads them normalizes instead.
    """
    start, stop = shard * config.shard_width, (shard + 1) * config.shard_width
    schema = pa.schema(
        [
            pa.field("corpusid", pa.uint64(), nullable=False),
            pa.field("text_source", pa.string(), nullable=False),
            pa.field("vector_int8", pa.binary(config.dim), nullable=False),
            pa.field("scale", pa.float32(), nullable=False),
        ]
    )
    rows, last = 0, start - 1
    try:
        with pq.ParquetFile(source) as parquet, pq.ParquetWriter(file, schema) as sink:
            held = parquet.schema_arrow
            _require_config(held, config, f"shard {shard}")
            if held.field("vector_int8").type != pa.list_(pa.int8(), config.dim):
                raise ShardInvalid(f"shard {shard} does not hold {config.dim} int8 values per row")
            for piece in parquet.iter_batches(batch_size=20_000, columns=schema.names):  # pyright: ignore[reportUnknownMemberType]
                corpusids, kinds, vectors, scales = (
                    cast("pa.Array[Any]", piece.column(name)) for name in schema.names
                )
                if any(column.null_count for column in (corpusids, kinds, vectors, scales)):
                    raise ShardInvalid(f"shard {shard} holds null values")
                ids = cast("npt.NDArray[np.uint64]", corpusids.to_numpy())
                ascending = int(ids[0]) > last and bool((ids[1:] > ids[:-1]).all())
                if not ascending or int(ids[-1]) >= stop:
                    raise ShardInvalid(
                        f"shard {shard}'s corpus IDs do not ascend within {start} to {stop - 1}"
                    )
                scale = cast("npt.NDArray[np.float32]", scales.to_numpy())
                if not (np.isfinite(scale) & (scale > 0)).all():
                    raise ShardInvalid(f"shard {shard} has a scale that is not a positive number")
                if not set(cast(list[str], kinds.unique().to_pylist())) <= set(TEXT_SOURCES):
                    raise ShardInvalid(f"shard {shard} has an unknown text source")
                columns = [corpusids, kinds, _packed(vectors, config.dim), scales]
                sink.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))  # pyright: ignore[reportUnknownMemberType]
                rows, last = rows + piece.num_rows, int(ids[-1])
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        raise ShardInvalid(f"shard {shard} is not a readable {SCHEMA} file: {exc}") from None
    return rows


def _packed(vectors: pa.Array[Any], dim: int) -> pa.Array[Any]:
    """Lists of int8 as one binary value each, over the same memory."""
    values = cast("npt.NDArray[np.int8]", vectors.flatten().to_numpy())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    buffers = [None, pa.py_buffer(values)]
    return pa.Array.from_buffers(pa.binary(dim), len(vectors), buffers)  # pyright: ignore[reportUnknownMemberType]


def _rows_of(
    file: pq.ParquetFile, wanted: npt.NDArray[np.uint64], columns: tuple[str, ...]
) -> Iterator[tuple[pa.RecordBatch, npt.NDArray[np.uint64], npt.NDArray[np.intp]]]:
    """Each decoded piece with wanted papers, their IDs and their rows in it."""
    for group in range(file.num_row_groups):
        ids = _numbers(file.read_row_group(group, columns=["corpusid"]), "corpusid")  # pyright: ignore[reportUnknownMemberType]
        hits = np.isin(ids, wanted)
        if not hits.any():
            continue
        start = 0
        for piece in file.iter_batches(  # pyright: ignore[reportUnknownMemberType]
            batch_size=_DECODED_ROWS, row_groups=[group], columns=list(columns)
        ):
            rows = np.flatnonzero(hits[start : start + piece.num_rows])
            if rows.size:
                yield piece, ids[start + rows], rows
            start += piece.num_rows


def _vectors_at(
    piece: pa.RecordBatch, rows: npt.NDArray[np.intp], precision: Precision
) -> npt.NDArray[np.float32]:
    """These rows' vectors as the model gave them; the other rows are never turned to float32."""
    if precision == "fp16":
        return _fixed_rows(piece, "vector_fp16", rows).astype(np.float32)
    scale = _numbers(piece, "scale")[rows]
    # quantize_int8 writes no such scale: an all-zero vector gets 1.
    if (scale <= 0).any():
        raise ValueError("a scale is not a positive number")
    return dequantize_int8(_fixed_rows(piece, "vector_int8", rows), scale)


def _numbers(data: pa.Table | pa.RecordBatch, name: str) -> npt.NDArray[Any]:
    column = cast("pa.Array[Any]", data.column(name))
    if column.null_count:
        raise ValueError(f"the column {name} holds null values")
    return np.asarray(column.to_numpy())


def _fixed_rows(piece: pa.RecordBatch, name: str, rows: npt.NDArray[np.intp]) -> npt.NDArray[Any]:
    column = cast("pa.Array[Any]", piece.column(name))
    flat = cast("pa.Array[Any]", column.flatten())  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
    # flatten() drops a null list, which would shift every later vector to another paper.
    if column.null_count or flat.null_count:
        raise ValueError(f"the column {name} holds null values")
    return flat.to_numpy(zero_copy_only=False).reshape(piece.num_rows, -1)[rows]
