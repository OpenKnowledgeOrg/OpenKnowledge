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
ORDER BY (tag_run, corpusid);

-- +goose Down
DROP TABLE IF EXISTS paper_archetypes;
