"""Versioned vector contracts and deterministic generation collection naming."""

from openknowledge_contracts.vectors.contract import (
    CollectionSpec,
    DistanceMetric,
    HasAbstractSource,
    MemoryTier,
    PayloadField,
    PayloadFieldType,
    QuantizationBits,
    QuantizationMode,
    TransformMode,
    VectorContract,
    VectorDatatype,
    collection_name,
    contract_fingerprint,
    physical_fingerprint,
    semantic_fingerprint,
)
from openknowledge_contracts.vectors.papers import PAPERS_VECTORS, PHASE1_PAYLOAD_FIELDS

__all__ = [
    "PAPERS_VECTORS",
    "PHASE1_PAYLOAD_FIELDS",
    "CollectionSpec",
    "DistanceMetric",
    "HasAbstractSource",
    "MemoryTier",
    "PayloadField",
    "PayloadFieldType",
    "QuantizationBits",
    "QuantizationMode",
    "TransformMode",
    "VectorContract",
    "VectorDatatype",
    "collection_name",
    "contract_fingerprint",
    "physical_fingerprint",
    "semantic_fingerprint",
]
