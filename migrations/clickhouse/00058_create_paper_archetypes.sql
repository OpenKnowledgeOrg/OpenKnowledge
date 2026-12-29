-- +goose NO TRANSACTION
-- +goose Up
-- Archetype tags of tag runs (okp embeddings tag, docs/embeddings.md "Tag runs"), one row per
-- paper and tag run, as the ok-arch-v2 shards hold them. A new table beside the corpus: no
-- existing table is altered, and rows are only ever inserted. A rerun is a new tag_run, so
-- the rows of older runs stay as they were; readers choose a tag_run.
-- Every row names the corpus it was computed from and the classifier, weights and calibration
-- that produced it; tags are indexes into the run's tag order (survey, dataset_benchmark,
-- artifact, opinion, theoretical, methodological, empirical, non_research, interpretive),
-- 0 none, 1 minor, 2 main; probs holds p(none), p(minor), p(main) per tag in that order.
-- Duplicates are refused at insert, not merged away later: the deduplication window below skips a
-- block whose insert_deduplication_token was already used. Rows are never replaced or collapsed,
-- so no read needs FINAL. The window covers 100,000 inserted blocks, about 30 tag runs of 2,974
-- shards at one block each.
--
-- That holds only if the loader, which is not written yet, keeps to these rules:
-- 1. Stable blocks. One INSERT per shard, always one block, as okp embeddings load-vectors does:
--    max_insert_threads = 1, min_insert_block_size_rows = 1000000000 and
--    min_insert_block_size_bytes = 0. With a token ClickHouse ignores the data's own hash, so a
--    retry that split the shard differently would lose or repeat rows without an error.
-- 2. One fixed file version per shard: the GCS generation in the shard's tag receipt, read at
--    that generation and never as the latest object. The token is
--    '<tag_run>/<source_object>@<source_generation>', so a second generation of a shard would
--    be inserted beside the first; the loader refuses a shard that has rows of another one.
-- 3. A row count after each INSERT: count() for that tag_run, source_object and
--    source_generation must equal the receipt's rows. It is read from the table, since a skipped
--    INSERT also succeeds. On a mismatch the load stops and never retries under another token.
CREATE TABLE IF NOT EXISTS paper_archetypes
(
    tag_run LowCardinality(String),
    corpusid UInt64,
    corpus_release LowCardinality(String),
    text_source LowCardinality(String),
    input_kind LowCardinality(String),
    abstract_source LowCardinality(Nullable(String)),
    classifier_id LowCardinality(String),
    weights_sha256 LowCardinality(String),
    calibration_sha256 LowCardinality(String),
    n_tokens UInt16,
    truncated Bool,
    probs Array(Float32),
    tags_argmax Array(Int8),
    tags_tuned Array(Int8),
    main_tags Array(LowCardinality(String)),
    minor_tags Array(LowCardinality(String)),
    confidence Float32,
    unsure Bool,
    created_at DateTime64(3, 'UTC'),
    source_object LowCardinality(String),
    source_generation UInt64
)
ENGINE = MergeTree
ORDER BY (tag_run, corpusid)
SETTINGS non_replicated_deduplication_window = 100000;

-- +goose Down
DROP TABLE IF EXISTS paper_archetypes;
