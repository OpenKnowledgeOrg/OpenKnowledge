"""``papers_vectors``: the versioned paper vector collection contract.

Phase 1 indexes the four payload fields already available today (``year``, ``has_abstract``,
``citation_count``, ``is_open_access``), with ``has_abstract`` derived directly from
``paper_vectors.text_source`` (``s2_abstract`` / ``openalex_abstract``). Adding ``fields``
(OK-29) and ``archetypes`` (Hub #198/#199) in Phase 2 bumps ``payload_schema_version`` cleanly.
"""

from openknowledge_contracts.vectors.contract import CollectionSpec, PayloadField, VectorContract

PHASE1_PAYLOAD_FIELDS: tuple[PayloadField, ...] = (
    PayloadField("year", "integer"),
    PayloadField("has_abstract", "bool"),
    PayloadField("citation_count", "integer"),
    PayloadField("is_open_access", "bool"),
)

PAPERS_VECTORS = VectorContract(
    name="papers_vectors",
    version=1,
    alias="papers_vectors",
    embedding_run="granite-r2-v1",
    dim=768,
    distance="dot",
    transform_mode="raw",
    corpus_mean_sha256=None,
    has_abstract_source="embedding_text_source",
    payload_schema_version=1,
    payload_fields=PHASE1_PAYLOAD_FIELDS,
    collection_spec=CollectionSpec(
        shards=4,
        vector_datatype="float16",
        vectors_on_disk=True,
        quantization_mode="binary",
        quantization_bits="1.5bit",
        quantization_always_ram=True,
        use_memory_tiers=False,
        hnsw_m=16,
        hnsw_ef_construct=100,
        hnsw_on_disk=True,
        payload_on_disk=True,
        indexing_threshold_bulk=0,
        indexing_threshold_settled=20_000,
    ),
)
