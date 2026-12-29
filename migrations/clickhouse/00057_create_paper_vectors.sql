-- +goose NO TRANSACTION
-- +goose Up
-- One embedding per paper and run, read by corpus ID. vector_int8 holds the run's 768 signed
-- bytes unchanged; vector_int8 * scale is the model's raw output, not a unit vector.
-- source_generation is the GCS generation of the shard object a row came from.
--
-- A lookup reads whole granules, so they are small: 16 rows, about 12 KiB. The vectors do not
-- compress.
--
-- Runs are partitions, so a second run leaves the first alone and either can be dropped at once.
-- FINAL merges across partitions, so without run in the sorting key it would hide the rows of an
-- earlier run behind those of a later one.
--
-- A merge writes at most 1 GiB, and ClickHouse removes the parts it replaced after 30 seconds, not
-- 8 minutes, looking for them every 5. That bounds the disk space that merges take;
-- docs/embeddings.md has the sums. The 8 minutes are there because ClickHouse does not fsync by
-- default and a power loss may damage a merged part. Here inserts and merges fsync a part before
-- it replaces anything, so the old ones are not needed.
--
-- ClickHouse refuses a FixedString over 256 bytes unless allow_suspicious_fixed_string_types is
-- set here; reads and inserts do not need it.
CREATE TABLE IF NOT EXISTS paper_vectors
(
    corpusid UInt64,
    run LowCardinality(String),
    text_source LowCardinality(String),
    vector_int8 FixedString(768) CODEC(NONE),
    scale Float32,
    source_generation UInt64,
    loaded_at DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(loaded_at)
PARTITION BY run
PRIMARY KEY corpusid
ORDER BY (corpusid, run)
SETTINGS
    index_granularity = 16,
    min_compress_block_size = 4096,
    max_compress_block_size = 16384,
    max_bytes_to_merge_at_max_space_in_pool = 1073741824,
    old_parts_lifetime = 30,
    cleanup_delay_period = 5,
    cleanup_delay_period_random_add = 0,
    max_cleanup_delay_period = 5,
    fsync_after_insert = 1,
    fsync_part_directory = 1,
    min_compressed_bytes_to_fsync_after_merge = 1,
    allow_suspicious_fixed_string_types = 1;

-- +goose Down
DROP TABLE IF EXISTS paper_vectors;
