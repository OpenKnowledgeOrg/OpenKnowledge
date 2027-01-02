# Frozen corpus

Since 2026-12-18 the corpus is frozen: no Semantic Scholar or OpenAlex release is synced into
ClickHouse or the search index until we decide to resume. Cite this version as
**`ok-corpus-2026-12-08`: Semantic Scholar 2026-12-08, OpenAlex 2026-10-14**, with this file's
commit.

## Contents

Read on 2026-12-18 between 21:25 and 21:33 UTC from ClickHouse (`applied`, `indexed`, the live
tables) and the raw bucket.

| Item | Value |
| --- | --- |
| `papers`, `paper_ids`, `abstracts`, `tldrs`, `authors`, `citations` | 2026-12-08, the diff from 2026-12-01 loaded on 2026-12-12 between 00:51 and 01:40 UTC |
| `publication_venues` | 2026-12-08 snapshot |
| `papers_slim`, `citation_edges_out`, `citation_edges_in`, `paper_xwalk`, `paper_abstract_best` | 2026-12-08, built in place on 2026-12-12, the last at 03:55:48 UTC |
| Newest `source_release` in `papers` | 2026-12-08 |
| `openalex_*` tables | 2026-10-14, loaded 2026-11-19 to 11-22 |
| `paper_xwalk@openalex_works`, `paper_abstract_best@openalex_works` | 2026-10-14 |
| Live papers (`papers_slim`) | 242,155,326 |
| `paper_abstract_best` by `source` | `s2` 52,391,992; `openalex` 79,196,940 |
| Search index behind `papers` | `papers-v3-2026-11-24-70ec3fceda34`, contract v3. Last pass: the diff from 2026-12-01 to 2026-12-08, with OpenAlex 2026-10-14, complete 2026-12-12 07:10:47 UTC |
| Loader image for 2026-12-08 | `sha256:65cbfe98df6b49a309bf0549584ec09ec9b2c8b12b1a48d33eac56d6df7d10f8` (okp 0.1.0) |
| Raw `semantic-scholar/` | releases 2026-10-06 to 2026-12-08, diffs up to `diffs/2026-12-01/2026-12-08/` (9,447,845,612 bytes) |
| Raw `openalex/` | `2026-10-14/` |

Semantic Scholar's release 2026-12-15 is not in the corpus.

## How it is held

- **The schedule:** `s2-sync/control-vm` has been paused in Prefect since 2026-12-16 21:05 UTC. Infra's control compose file sets `OKP_SYNC_SCHEDULE_ENABLED` to `"false"` and the watchdog's stale threshold to 365 days. The OpenAlex check stays off.
- **Manual runs:** do not run `s2-sync`, `s2-load`, `s2-load-diff`, `s2-build-read-tables`, the `openalex-*` deployments or the `s2-batch-download*` deployments.
- **Pin PRs:** check a pin PR's range for `migrations/clickhouse/` before merging it, since its rollout runs `goose up`.

## Resuming

1. Unpause `s2-sync/control-vm` in Prefect.
2. Run it once as a deployment run and watch it.
3. Turn the schedule on again in Infra.

The first sync applies every missed weekly diff in order, so S2 must still serve the diffs from 2026-12-08 ([diffs](semantic-scholar.md#coordinated-sync)). For one missed week it took 3.4 hours on 2026-12-12. With two or more missed weeks, the read tables are likely to rebuild in full, and the search index then builds a new base index. That took about 36 hours on 2026-11-29.
