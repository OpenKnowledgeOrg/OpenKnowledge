"""Parquet and JSONL I/O for citation intent scoring (nested and flat layouts)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_core.citation_intent.models import CitationIntentScore, CitationMentionInput

TEXT_FIELDS: tuple[str, ...] = ("text", "sentence_text")
PARQUET_SUFFIXES: frozenset[str] = frozenset({".parquet", ".pq"})
JSONL_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".ndjson"})


def file_kind(path: Path) -> Literal["parquet", "jsonl"]:
    suffix = path.suffix.lower()
    if suffix in PARQUET_SUFFIXES:
        return "parquet"
    if suffix in JSONL_SUFFIXES:
        return "jsonl"
    raise ValueError(f"{path}: expected .jsonl, .ndjson, .parquet or .pq")


def _first_not_none(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def _coerce_id(value: object) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"ID field cannot be a boolean: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return str(value)
    if isinstance(value, str):
        return value
    return str(value)


def _coerce_offset(value: object) -> int | None:
    """Integer offset, None if missing/NaN, -1 if non-integer or out of int64 range."""
    if value is None:
        return None
    if isinstance(value, bool):
        return -1
    if isinstance(value, int):
        return value if INT64_MIN <= value <= INT64_MAX else -1
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value) or not value.is_integer():
            return -1
        ival = int(value)
        return ival if INT64_MIN <= ival <= INT64_MAX else -1
    return -1


def records_to_mentions(records: Sequence[Mapping[str, Any]]) -> list[CitationMentionInput]:
    """Convert nested or flat records into flat ``CitationMentionInput`` items.

    Records omitting text or offset fields are kept with ``None`` values so the scoring service
    returns ``context_unavailable`` rows with ``edge_weight_hint=1.0`` rather than aborting.
    """
    edges: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for rec_idx, record in enumerate(records):
        if "citations" in record:
            raw_cites: object = record.get("citations")
            if raw_cites is None:
                continue
            if not isinstance(raw_cites, Sequence) or isinstance(raw_cites, (str, bytes)):
                raise ValueError(f"Record {rec_idx} 'citations' must be a list of objects")
            for cite in cast(Sequence[object], raw_cites):
                if not isinstance(cite, Mapping):
                    raise ValueError(f"Record {rec_idx} contains a non-object citation entry")
                edges.append((rec_idx, record, cast(Mapping[str, Any], cite)))
        else:
            edges.append((rec_idx, record, record))

    mentions: list[CitationMentionInput] = []
    for rec_idx, record, cite in edges:
        raw_text = _first_not_none(*(record.get(k) for k in TEXT_FIELDS))
        text = raw_text if isinstance(raw_text, str) else None
        citing = _coerce_id(
            _first_not_none(cite.get("citing_id"), record.get("citing_id"), record.get("citing"))
        )
        mentions.append(
            CitationMentionInput(
                sentence_id=_coerce_id(
                    _first_not_none(record.get("sentence_id"), record.get("key"))
                ),
                edge_id=_coerce_id(cite.get("edge_id")),
                citing_id=citing,
                cited_id=_coerce_id(cite.get("cited_id")),
                text=text,
                char_start=_coerce_offset(cite.get("char_start")),
                char_end=_coerce_offset(cite.get("char_end")),
                group_key=f"record:{rec_idx}" if "citations" in record else None,
            )
        )
    return mentions


def read_mentions_file(path: Path) -> list[CitationMentionInput]:
    """Read nested or flat Parquet/JSONL input records into ``CitationMentionInput`` items."""
    kind = file_kind(path)
    if kind == "parquet":
        records: list[dict[str, Any]] = pq.read_table(  # pyright: ignore[reportUnknownMemberType]
            path
        ).to_pylist()
    else:
        records = []
        with path.open(encoding="utf-8") as source:
            for line_no, line in enumerate(source, 1):
                if line.strip():
                    try:
                        parsed: object = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}, line {line_no}: {exc}") from None
                    if not isinstance(parsed, dict):
                        raise ValueError(f"{path}, line {line_no}: expected a JSON object")
                    records.append(cast(dict[str, Any], parsed))
    return records_to_mentions(records)


def _id_array(values: Sequence[str | int | None]) -> pa.Array[Any]:
    """Arrow ID column: int64 when all non-null values fit int64, else string (including mixed)."""
    non_null = [v for v in values if v is not None]
    if not non_null:
        return pa.array([None] * len(values), type=pa.string())
    if all(isinstance(v, int) and INT64_MIN <= v <= INT64_MAX for v in non_null):
        return pa.array(cast(Sequence[int | None], values), type=pa.int64())
    return pa.array([None if v is None else str(v) for v in values], type=pa.string())


def _partial(path: Path) -> Path:
    return path.with_name(path.name + ".partial")


def check_output_writable(path: Path) -> None:
    """Raise ``OSError`` now rather than after a long run if ``path`` cannot be written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial(path)
    partial.open("wb").close()
    partial.unlink()


def write_scores_file(
    path: Path, scores: Sequence[CitationIntentScore], roles: Sequence[str]
) -> None:
    """Atomically write scored mentions to Parquet or JSONL."""
    kind = file_kind(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial(path)

    if kind == "jsonl":
        with partial.open("w", encoding="utf-8") as dest:
            for row in scores:
                payload = row.model_dump(mode="json")
                dest.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        columns: dict[str, pa.Array[Any]] = {
            "sentence_id": _id_array([r.sentence_id for r in scores]),
            "edge_id": _id_array([r.edge_id for r in scores]),
            "citing_id": _id_array([r.citing_id for r in scores]),
            "cited_id": _id_array([r.cited_id for r in scores]),
            "char_start": pa.array([r.char_start for r in scores], type=pa.int64()),
            "char_end": pa.array([r.char_end for r in scores], type=pa.int64()),
            "status": pa.array([r.status for r in scores], type=pa.string()),
            "probabilities": pa.array(
                [r.probabilities for r in scores],
                type=pa.struct([(role, pa.float64()) for role in roles]),
            ),
            "predicted_roles": pa.array(
                [list(r.predicted_roles) for r in scores], type=pa.list_(pa.string())
            ),
            "primary_role": pa.array([r.primary_role for r in scores], type=pa.string()),
            "confidence": pa.array([r.confidence for r in scores], type=pa.float64()),
            "edge_weight_hint": pa.array([r.edge_weight_hint for r in scores], type=pa.float64()),
            "model_version": pa.array([r.model_version for r in scores], type=pa.string()),
            "manifest_sha256": pa.array([r.manifest_sha256 for r in scores], type=pa.string()),
            "weights_sha256": pa.array([r.weights_sha256 for r in scores], type=pa.string()),
            "calibrator_sha256": pa.array([r.calibrator_sha256 for r in scores], type=pa.string()),
            "approved": pa.array([r.approved for r in scores], type=pa.bool_()),
            "deterministic": pa.array([r.deterministic for r in scores], type=pa.bool_()),
        }
        table = pa.table(columns)  # pyright: ignore[reportUnknownMemberType]
        pq.write_table(table, partial)  # pyright: ignore[reportUnknownMemberType]

    partial.replace(path)
