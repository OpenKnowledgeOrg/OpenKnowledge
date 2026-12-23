-- +goose NO TRANSACTION
-- +goose Up
-- Citing sentences recovered from S2ORC v2 for citations S2 has no context for, one row per
-- mention. ``is_best`` marks one mention of each pair. A load replaces the whole table, so it
-- holds one S2ORC release joined to one S2 graph release. An unknown grade or tier fails the load.
-- The sentences are not cleared for external users; ``license_tier`` is what to filter on.
CREATE TABLE IF NOT EXISTS s2orc_citation_contexts
(
    citing_corpusid UInt64 CODEC(Delta, ZSTD(1)),
    cited_corpusid UInt64,
    occurrence_index UInt32,
    marked_sentence String CODEC(ZSTD(1)),
    marker_grade Enum8('single' = 1, 'separable_multiple' = 2),
    is_best Bool,
    license_tier Enum8(
        'cc_by' = 1, 'permissive_other' = 2, 'cc_by_nc' = 3, 'cc_by_nd' = 4,
        'none_or_publisher_oa' = 5
    ),
    license_raw LowCardinality(String),
    source_release Date,
    graph_release Date,
    source_object LowCardinality(String)
)
ENGINE = MergeTree
ORDER BY (citing_corpusid, cited_corpusid, occurrence_index)
SETTINGS index_granularity = 1024;

-- +goose Down
DROP TABLE IF EXISTS s2orc_citation_contexts;
