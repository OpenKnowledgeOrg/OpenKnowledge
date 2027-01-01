"""Versioned vector contracts separating semantic compatibility from physical storage config.

- **Semantic compatibility identity** (``semantic_fingerprint``): version, embedding run, vector
  dimension, distance metric, transform mode, corpus-mean digest, ``has_abstract`` provenance,
  and payload schema. Query clients depend on this space.
- **Physical index config** (``physical_fingerprint``): shard count, vector datatype, quantization
  mode/bits, HNSW parameters, and Qdrant version capability flags (1.15-1.17 binary/scalar with
  ``on_disk``/``always_ram``, 1.18 turbo with ``always_ram``, or 1.20+ turbo with memory tiers,
  ``turbo4``/``turbo8`` originals, and ``id_tracker`` placement).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any, Literal

from openknowledge_contracts.datasets import ReleaseId

type DistanceMetric = Literal["cosine", "dot"]
type TransformMode = Literal["raw", "corpus_centered"]
type HasAbstractSource = Literal["embedding_text_source", "live_paper_abstract_best"]
type PayloadFieldType = Literal["integer", "keyword", "bool", "float"]
type QuantizationMode = Literal["binary", "scalar", "turbo"]
type QuantizationBits = Literal["1bit", "1.5bit", "2bit", "int8"]
type VectorDatatype = Literal["float16", "float32", "turbo8", "turbo4"]
type MemoryTier = Literal["cold", "cached", "pinned"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_BINARY_BITS = frozenset({"1bit", "1.5bit", "2bit"})


@dataclass(frozen=True)
class PayloadField:
    """One filterable payload field indexed alongside each vector."""

    name: str
    type: PayloadFieldType

    def __post_init__(self) -> None:
        if not _SLUG_RE.fullmatch(self.name):
            raise ValueError(f"{self.name!r}: invalid payload field name")


@dataclass(frozen=True)
class CollectionSpec:
    """Physical storage, quantization, and HNSW configuration for one collection generation.

    Qdrant version compatibility:
    - 1.15-1.17: ``quantization_mode`` in ``("binary", "scalar")``, ``use_memory_tiers=False``
    - 1.18: ``quantization_mode="turbo"``, ``use_memory_tiers=False`` (``always_ram`` / ``on_disk``)
    - 1.19+/1.20+: ``quantization_mode="turbo"``, ``use_memory_tiers=True`` (enables ``memory``
      tiers, ``turbo4``/``turbo8`` vector datatypes, and ``id_tracker_memory``)
    """

    shards: int = 4
    vector_datatype: VectorDatatype = "float16"
    vectors_on_disk: bool = True
    quantization_mode: QuantizationMode = "binary"
    quantization_bits: QuantizationBits = "1.5bit"
    quantization_always_ram: bool = True
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    hnsw_on_disk: bool = True
    payload_on_disk: bool = True
    indexing_threshold_bulk: int = 0
    indexing_threshold_settled: int = 20_000
    use_memory_tiers: bool = False
    """Require Qdrant 1.20+ memory tiers (``memory``, ``turbo4``/``turbo8``, ``id_tracker``)."""
    codes_memory: MemoryTier | None = None
    id_tracker_memory: MemoryTier | None = None
    hnsw_memory: MemoryTier | None = None
    payload_index_memory: MemoryTier | None = None
    vectors_memory: Literal["cold", "cached"] | None = None

    def __post_init__(self) -> None:
        if self.shards < 1:
            raise ValueError("shards must be at least 1")
        if self.hnsw_m < 4:
            raise ValueError("hnsw_m must be at least 4")
        if self.hnsw_ef_construct < 16:
            raise ValueError("hnsw_ef_construct must be at least 16")
        if self.indexing_threshold_bulk < 0:
            raise ValueError("indexing_threshold_bulk must be non-negative")
        if self.indexing_threshold_settled < 1:
            raise ValueError("indexing_threshold_settled must be positive")
        if self.quantization_mode == "scalar" and self.quantization_bits != "int8":
            raise ValueError("scalar quantization requires quantization_bits='int8'")
        if (
            self.quantization_mode in ("binary", "turbo")
            and self.quantization_bits not in _BINARY_BITS
        ):
            raise ValueError(
                f"{self.quantization_mode} quantization requires one of {sorted(_BINARY_BITS)}"
            )
        tier_fields = (
            self.codes_memory,
            self.id_tracker_memory,
            self.hnsw_memory,
            self.payload_index_memory,
            self.vectors_memory,
        )
        if any(f is not None for f in tier_fields) and not self.use_memory_tiers:
            raise ValueError("memory tier overrides require use_memory_tiers=True (Qdrant 1.20+)")
        if self.use_memory_tiers and self.quantization_mode != "turbo":
            raise ValueError("use_memory_tiers=True requires quantization_mode='turbo'")
        if self.vector_datatype in ("turbo8", "turbo4") and (
            self.quantization_mode != "turbo" or not self.use_memory_tiers
        ):
            raise ValueError(
                "turbo8/turbo4 vector_datatype requires quantization_mode='turbo' and "
                "use_memory_tiers=True (Qdrant 1.19+/1.20+)"
            )

    def canonical_dict(self) -> dict[str, Any]:
        """Deterministic representation for physical fingerprinting."""
        data = asdict(self)
        data.pop("indexing_threshold_bulk", None)
        return data

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollectionSpec:
        return cls(**data)


@dataclass(frozen=True)
class VectorContract:
    """Versioned contract defining a paper vector collection's semantic space and physical spec."""

    name: str
    version: int
    alias: str
    embedding_run: str
    dim: int
    distance: DistanceMetric = "dot"
    transform_mode: TransformMode = "raw"
    corpus_mean_sha256: str | None = None
    has_abstract_source: HasAbstractSource = "embedding_text_source"
    payload_schema_version: int = 1
    payload_fields: tuple[PayloadField, ...] = ()
    collection_spec: CollectionSpec = CollectionSpec()

    def __post_init__(self) -> None:
        if not _SLUG_RE.fullmatch(self.name):
            raise ValueError(f"{self.name!r}: invalid contract name")
        if self.version < 1:
            raise ValueError(f"{self.name}: contract version must count from 1")
        if not _SLUG_RE.fullmatch(self.alias):
            raise ValueError(f"{self.name}: invalid alias {self.alias!r}")
        if not _SLUG_RE.fullmatch(self.embedding_run):
            raise ValueError(f"{self.name}: invalid embedding_run {self.embedding_run!r}")
        if self.dim < 1:
            raise ValueError(f"{self.name}: dim must be positive")
        if self.payload_schema_version < 1:
            raise ValueError(f"{self.name}: payload_schema_version must count from 1")
        if self.transform_mode == "corpus_centered":
            if self.corpus_mean_sha256 is None or not _SHA256_RE.fullmatch(self.corpus_mean_sha256):
                raise ValueError(
                    f"{self.name}: corpus_centered mode requires a 64-hex corpus_mean_sha256"
                )
        elif self.corpus_mean_sha256 is not None:
            raise ValueError(f"{self.name}: raw mode must not set corpus_mean_sha256")
        names = [field.name for field in self.payload_fields]
        if len(set(names)) < len(names):
            raise ValueError(f"{self.name}: payload field names repeat")

    @property
    def payload_field_names(self) -> frozenset[str]:
        return frozenset(field.name for field in self.payload_fields)

    def semantic_payload(self) -> dict[str, Any]:
        """Semantic compatibility contract shared by indexing and query clients."""
        return {
            "name": self.name,
            "version": self.version,
            "embedding_run": self.embedding_run,
            "dim": self.dim,
            "distance": self.distance,
            "transform_mode": self.transform_mode,
            "corpus_mean_sha256": self.corpus_mean_sha256,
            "has_abstract_source": self.has_abstract_source,
            "payload_schema_version": self.payload_schema_version,
            "payload_fields": [
                {"name": field.name, "type": field.type} for field in self.payload_fields
            ],
        }

    def physical_payload(self) -> dict[str, Any]:
        """Physical storage and indexing layout of one collection generation."""
        return self.collection_spec.canonical_dict()

    def to_dict(self) -> dict[str, Any]:
        """Full lossless JSON-serializable contract dictionary for Batch worker propagation."""
        return {
            "name": self.name,
            "version": self.version,
            "alias": self.alias,
            "embedding_run": self.embedding_run,
            "dim": self.dim,
            "distance": self.distance,
            "transform_mode": self.transform_mode,
            "corpus_mean_sha256": self.corpus_mean_sha256,
            "has_abstract_source": self.has_abstract_source,
            "payload_schema_version": self.payload_schema_version,
            "payload_fields": [
                {"name": field.name, "type": field.type} for field in self.payload_fields
            ],
            "collection_spec": self.collection_spec.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VectorContract:
        return cls(
            name=data["name"],
            version=data["version"],
            alias=data["alias"],
            embedding_run=data["embedding_run"],
            dim=data["dim"],
            distance=data["distance"],
            transform_mode=data["transform_mode"],
            corpus_mean_sha256=data.get("corpus_mean_sha256"),
            has_abstract_source=data["has_abstract_source"],
            payload_schema_version=data["payload_schema_version"],
            payload_fields=tuple(
                PayloadField(name=f["name"], type=f["type"]) for f in data["payload_fields"]
            ),
            collection_spec=CollectionSpec.from_dict(data["collection_spec"]),
        )


def _short_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()[:12]


def semantic_fingerprint(contract: VectorContract) -> str:
    """Short deterministic SHA-256 of the contract's semantic space and payload schema."""
    return _short_hash(contract.semantic_payload())


def physical_fingerprint(contract: VectorContract) -> str:
    """Short deterministic SHA-256 of the contract's physical collection configuration."""
    return _short_hash(contract.physical_payload())


def contract_fingerprint(contract: VectorContract, *, extra: dict[str, Any] | None = None) -> str:
    """Combined deterministic SHA-256 prefix covering semantic, physical, and source identity."""
    payload: dict[str, Any] = {
        "semantic": contract.semantic_payload(),
        "physical": contract.physical_payload(),
    }
    if extra:
        payload["extra"] = extra
    return _short_hash(payload)


def collection_name(
    contract: VectorContract,
    *,
    generation_id: str,
    release: ReleaseId | None = None,
) -> str:
    """Deterministic immutable physical collection name behind ``contract.alias``."""
    transform_tag = "centered" if contract.transform_mode == "corpus_centered" else "raw"
    middle = f"{release}-" if release else ""
    return (
        f"papers-vec-v{contract.version}-{contract.embedding_run}-"
        f"{transform_tag}-{semantic_fingerprint(contract)}-{middle}{generation_id}"
    ).lower()
