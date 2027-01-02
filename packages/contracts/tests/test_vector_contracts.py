"""Tests for versioned vector contracts and deterministic collection naming."""

from dataclasses import replace

import pytest

from openknowledge_contracts.vectors import (
    PAPERS_VECTORS,
    PHASE1_PAYLOAD_FIELDS,
    PayloadField,
    VectorContract,
    collection_name,
    contract_fingerprint,
    physical_fingerprint,
    semantic_fingerprint,
)

VALID_SHA = "a" * 64


def test_papers_vectors_phase1_defaults() -> None:
    assert PAPERS_VECTORS.alias == "papers_vectors"
    assert PAPERS_VECTORS.embedding_run == "granite-r2-v1"
    assert PAPERS_VECTORS.dim == 768
    assert PAPERS_VECTORS.payload_fields == PHASE1_PAYLOAD_FIELDS
    assert PAPERS_VECTORS.payload_field_names == {
        "year",
        "has_abstract",
        "citation_count",
        "is_open_access",
    }
    assert PAPERS_VECTORS.has_abstract_source == "embedding_text_source"


def test_semantic_and_physical_fingerprints_are_separated() -> None:
    sem_base = semantic_fingerprint(PAPERS_VECTORS)
    phys_base = physical_fingerprint(PAPERS_VECTORS)

    # Physical change (shards or quantization) changes physical_fingerprint only.
    more_shards = replace(
        PAPERS_VECTORS,
        collection_spec=replace(PAPERS_VECTORS.collection_spec, shards=8),
    )
    assert semantic_fingerprint(more_shards) == sem_base
    assert physical_fingerprint(more_shards) != phys_base
    assert contract_fingerprint(more_shards) != contract_fingerprint(PAPERS_VECTORS)

    # Transient bulk threshold does not change physical or combined fingerprints.
    other_bulk = replace(
        PAPERS_VECTORS,
        collection_spec=replace(PAPERS_VECTORS.collection_spec, indexing_threshold_bulk=100),
    )
    assert physical_fingerprint(other_bulk) == phys_base
    assert contract_fingerprint(other_bulk) == contract_fingerprint(PAPERS_VECTORS)

    # Phase 2 payload bump changes semantic_fingerprint, not physical_fingerprint.
    phase2 = replace(
        PAPERS_VECTORS,
        payload_schema_version=2,
        payload_fields=(
            *PHASE1_PAYLOAD_FIELDS,
            PayloadField("fields", "keyword"),
            PayloadField("archetypes", "keyword"),
        ),
    )
    assert semantic_fingerprint(phase2) != sem_base
    assert physical_fingerprint(phase2) == phys_base

    # Switching raw -> corpus_centered changes semantic_fingerprint and collection name tag.
    centered = replace(
        PAPERS_VECTORS,
        transform_mode="corpus_centered",
        corpus_mean_sha256=VALID_SHA,
    )
    assert semantic_fingerprint(centered) != sem_base
    assert "-centered-" in collection_name(centered, generation_id="abc123def456")
    assert "-raw-" in collection_name(PAPERS_VECTORS, generation_id="abc123def456")


def test_contract_and_spec_validation() -> None:
    with pytest.raises(ValueError, match="corpus_mean_sha256"):
        replace(PAPERS_VECTORS, transform_mode="corpus_centered", corpus_mean_sha256=None)

    with pytest.raises(ValueError, match="raw mode must not set"):
        replace(PAPERS_VECTORS, transform_mode="raw", corpus_mean_sha256=VALID_SHA)

    with pytest.raises(ValueError, match="scalar quantization requires"):
        replace(
            PAPERS_VECTORS.collection_spec, quantization_mode="scalar", quantization_bits="1.5bit"
        )

    with pytest.raises(ValueError, match="turbo8/turbo4"):
        replace(
            PAPERS_VECTORS.collection_spec, quantization_mode="binary", vector_datatype="turbo8"
        )

    with pytest.raises(ValueError, match="use_memory_tiers=True"):
        replace(
            PAPERS_VECTORS.collection_spec,
            quantization_mode="turbo",
            vector_datatype="turbo8",
            use_memory_tiers=False,
        )

    with pytest.raises(ValueError, match="use_memory_tiers=True"):
        replace(
            PAPERS_VECTORS.collection_spec,
            quantization_mode="turbo",
            codes_memory="pinned",
            use_memory_tiers=False,
        )

    # Full JSON round-trip preserves every contract field for Batch worker propagation.
    centered = replace(
        PAPERS_VECTORS,
        transform_mode="corpus_centered",
        corpus_mean_sha256=VALID_SHA,
    )
    roundtripped = VectorContract.from_dict(centered.to_dict())
    assert roundtripped == centered

    with pytest.raises(ValueError, match="repeat"):
        VectorContract(
            name="dup",
            version=1,
            alias="dup",
            embedding_run="granite-r2-v1",
            dim=768,
            collection_spec=PAPERS_VECTORS.collection_spec,
            payload_fields=(PayloadField("year", "integer"), PayloadField("year", "integer")),
        )
