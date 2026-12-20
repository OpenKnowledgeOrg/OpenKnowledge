-- +goose NO TRANSACTION
-- +goose Up
-- Audited, immutable duplicate-detection outputs published by atomic table exchange.
-- paper_groups is queried by corpusid (LOOKUP) and by work_group (EXPAND via PROJECTION by_work).
CREATE TABLE IF NOT EXISTS paper_groups
(
    corpusid UInt64,
    work_group UInt64,
    record_keep UInt64,
    work_rep UInt64,
    is_hidden Bool,
    version_kind LowCardinality(String),
    subtype LowCardinality(String),
    tier LowCardinality(String),
    evidence UInt32,
    n_listings UInt16,
    n_versions UInt16,
    group_retracted Bool,
    rule_version LowCardinality(String),
    build_id UInt32,
    PROJECTION by_work (SELECT * ORDER BY (work_group, corpusid))
)
ENGINE = MergeTree
ORDER BY corpusid;

CREATE TABLE IF NOT EXISTS paper_links
(
    corpusid UInt64,
    other_corpusid UInt64,
    relation LowCardinality(String),
    subtype LowCardinality(String),
    is_source Bool,
    tier LowCardinality(String),
    evidence UInt32,
    rule_version LowCardinality(String),
    build_id UInt32
)
ENGINE = MergeTree
ORDER BY (corpusid, relation, other_corpusid);

CREATE TABLE IF NOT EXISTS paper_flags
(
    corpusid UInt64,
    content_kind LowCardinality(String),
    series_id Nullable(UInt64),
    series_type LowCardinality(Nullable(String)),
    series_ordinal Nullable(Int32),
    series_size Nullable(UInt32),
    rule_version LowCardinality(String),
    build_id UInt32
)
ENGINE = MergeTree
ORDER BY corpusid;

-- +goose Down
DROP TABLE IF EXISTS paper_flags;
DROP TABLE IF EXISTS paper_links;
DROP TABLE IF EXISTS paper_groups;
