-- +goose NO TRANSACTION
-- +goose Up
-- Durable receipts for managed vector generation builds, kept strictly separate from search's
-- ``indexed`` table (which search planning parses row-by-row). ``manifest`` stores the full
-- shard-generation map on ``started`` and ``complete`` receipts and stays empty on ``part`` rows.
CREATE TABLE IF NOT EXISTS vector_indexed
(
    plan String,
    kind LowCardinality(String),
    part UInt32,
    manifest String DEFAULT '',
    recorded_at DateTime64(6, 'UTC')
)
ENGINE = MergeTree
ORDER BY recorded_at;

-- +goose Down
DROP TABLE IF EXISTS vector_indexed;
