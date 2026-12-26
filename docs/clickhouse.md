# Loading into ClickHouse

```sh
uv run okp s2 load --release <release_id> --dataset publication-venues --bucket openknowledge-508216-raw
```

It loads every object in the dataset's `manifest.json` into the dataset's table.
ClickHouse reads each object itself through its `raw` named collection and checks every record against the dataset's contract.
It needs `OKP_CLICKHOUSE_URL`, `CLICKHOUSE_PASSWORD` and `OKP_CLICKHOUSE_RAW_BUCKET`, the bucket that collection reads, but no S2 key.

`okp s2 load --measurement-report` optionally writes a new JSON report for that single
load. It distinguishes acknowledged inserts from skipped checkpoints and unknown partial
writes; memory values are snapshot gauges, not peaks. Use
`--measurement-kind synthetic-validation` for disposable development loads. Measurement errors are reported
separately and preserve the load outcome.

Each loaded object leaves a row in `loads`.
A rerun skips an object whose row matches its generation, its checksum, the table and the load SQL, so a table created again or emptied loads everything again.

## Migrations

Apply migrations 00011 to 00014 before starting loads with the new image. Inserts reject NULL into non-nullable columns. The shared insert safety setting changes upsert and delete SQL hashes for all seven supported datasets. Eligible base files for all seven and diff update/delete files for the six datasets with diffs replay when next loaded, including files already loaded with the previous image. Allow an idle window for the 00012 journal rewrite and these replays.
Migration 00014 orders citation versions by release, then deletion, then whether `contexts` is present, so a record with contexts beats the same record without.
A citations load refuses until 00014 is applied, and 00014 refuses while `citations` holds rows or checkpoints from the old order, whose merges may have dropped contexts.
To get past it, stop citation loads, run `RENAME TABLE citations TO citations_legacy`, run the Up statement of 00007 to create an empty table with a new UUID, apply the migrations and load the base release again from all its raw objects.
The old checkpoints no longer count and stay in place. Drop `citations_legacy` once that load passes its checks.

## Read tables

Migration 00015 adds `citation_edges_out` and `citation_edges_in`, slim tables ordered for
outgoing and incoming neighbourhood lookups. Migration 00017 adds papers_slim, narrow paper
metadata ordered by corpusid. The sync brings them current when papers or citations changes;
do it manually with `okp s2 build-read-tables` or the unscheduled Prefect
deployment `s2-build-read-tables/control-vm`. All three take the shared `clickhouse` limit.
When a source moved only by diffs since the release its read tables hold, they are updated in place:
the keys the diffs touched are deleted from them and inserted again from the source. Anything else
(a first build, a new base release, rows from before `citationid`) rebuilds all three, and so does
`--full`. A diff touching more than `OKP_READ_TABLES_MAX_DELTA_SHARE` of a read table's rows (0.1, the
most a full rebuild may drop) or more than `OKP_READ_TABLES_MAX_DELTA_KEYS` keys (100000000, which an
update holds in memory) rebuilds in full.
Read-table builds and inserts may use half of RAM, at most 0.6 of the server memory limit, which leaves
room for queries running beside the build. `OKP_READ_TABLES_MEMORY_SHARE` (0.1 to 0.95)
replaces that with a share of the limit; a budget under 1 GB is refused.
Before collecting delta keys, an in-place update requires 5 GiB plus 16 bytes per configured
maximum key (including the over-cap sentinel), about 6.5 GiB at the default cap. After collection,
it checks free disk again for the measured update rows plus 5 GiB. If it fails after its deletes,
the tables stay half-updated until a rerun finishes; their applied markers move only at the end.
The edge tables retain duplicate citing/cited pairs, so readers use `DISTINCT`, and they are plain
MergeTree, so a query with `FINAL` on them fails. `intents` is a mask of background (1),
methodology (2) and result (4); a null and an empty list both give 0, and other values are dropped.
Migrations 00018 and 00020 add `citationid` to `citation_edges_out` and `citation_edges_in` so readers can fetch citation contexts by primary key; existing rows read 0 until rebuilt after the migration.
When `citation_edges_out` has IDs but `citation_edges_in` does not, only `citation_edges_in` is rebuilt,
from `citation_edges_out`: after migration 00020, one plain build fills `citation_edges_in.citationid`.
A rebuild requires completed papers and citations releases and records each table’s source
release and live UUID in applied. A full rebuild needs about 28 bytes of free disk per citations row plus
a provisional 100 bytes per papers row. All three counts are validated before any swap; each
must retain at least 90% of its live table (an empty live table passes). A refusal leaves the
live tables unchanged; each sync repeats the rebuild until an operator resolves the refusal. A cancelled rebuild's
insert keeps running in ClickHouse; the next rebuild stops it and removes stale staging tables
before checking disk capacity. Apply migrations 00017 to 00020 before the first rebuild. After deploying,
run s2-build-read-tables once, verify all three applied markers at their source releases, and
delete the old s2-build-citation-edges deployment from Prefect.

## OpenAlex

Migration 00024 adds `paper_xwalk`, the OpenAlex works matching each live paper by DOI, arXiv ID,
PubMed ID, or MAG ID with the same normalised title and a year at most one apart, ranked so the
chosen work comes first. It is its own `openalex` group: it takes the papers diffs like
`papers_slim`, and a second applied marker, `paper_xwalk@openalex_works`, names the OpenAlex
release it was built from. A new OpenAlex release rebuilds only this group at the next sync or
`okp s2 build-read-tables`; while an OpenAlex load is unfinished the group keeps its last build.
Migration 00025 adds `paper_abstract_best` to the group: one abstract per live paper, the live S2
abstract when there is one (even an empty one), otherwise the non-empty abstract of the chosen
OpenAlex work, with `source` saying which. It takes the papers and abstracts diffs and holds the
earlier of their two releases; until abstracts holds a release, the group is skipped.
Migration 00026 makes `openalex_works.is_retracted` nullable: OpenAlex leaves it empty for some works,
and the load keeps that as NULL instead of refusing the file.
Migration 00053 adds the `title` match key (and `paper_abstract_best_invalidations` so weekly
search diffs rewrite papers whose title match is displaced by a new ID match). A full build of the
group then matches papers with no ID candidate to a work no paper chose, by equal normalised title
(20+ characters) and a year at most one apart, or a 40+ character title for a paper without a year.
The work must be the only eligible one in the paper's window and the paper the only live paper in
the work's; generic and serial titles, data deposits, datasets, paratext, peer reviews, errata and
retractions never match. An update matches by ID only: a paper it touches loses its title match
until the next full build. Roll back 00053 only after a build without title matches.
The `openalex-load` deployment builds the read tables right after its load, and the search index
follows each of its runs; a failed build leaves the load applied for the next sync to build from.
`openalex-release-check` (Mondays 04:00 Europe/Zurich) archives and loads OpenAlex's release until
both OpenAlex tables hold it, resuming a failed archive or load, and queueing behind a running
S2 sync. Its schedule stays off until
`OKP_OPENALEX_CHECK_SCHEDULE_ENABLED=true`: each new release downloads about 800 GB and
reindexes every paper.
Each OpenAlex table loads a release into `<table>_staging`, checks its row count there, and swaps
it in with `EXCHANGE TABLES`, so the live table always holds one whole release. Disk peaks at the
live tables plus one staging copy, dropped right after its swap; the database must be Atomic.
A copy left by a failed load is resumed by the next load of the same release, otherwise replaced.

## Duplicate detection inputs

The unscheduled deployment `duplicates-export/control-vm` writes what duplicate detection reads
to `gs://$OKP_DUPLICATES_BUCKET/duplicates/input/<export id>/`, so detection runs elsewhere and
not on the server: live `papers` (title, authors, year, date, venue, journal, external IDs,
types, counts), the chosen `paper_xwalk` rows, the papers with a non-empty
`paper_abstract_best` and its source, and the live OpenAlex works' type, language, retraction
and paratext flags. Each dataset is split into key ranges, one Parquet file (zstd) each, named
`<dataset>/part-NNNNN.parquet`. `manifest.json` comes last, with each file's rows, size, CRC32C
and key range, the `applied` release each live table holds, and which of `paper_xwalk` and
`paper_abstract_best` were built from an older `papers` release (a warning, not a refusal);
files without a manifest are an unfinished export and are not read. The run takes the export
id (`YYYYMMDD`): an id with a manifest is refused, and a rerun under an unfinished one rewrites
every file, while a partial export left under another id stays until it is deleted.

The server keeps serving DevTool meanwhile, so each part is one query with one thread, disk
reads capped at `OKP_DUPLICATES_READ_BYTES_PER_SECOND` (60 MB/s), 4 GB of memory, readonly, and
at most `OKP_DUPLICATES_PART_SECONDS` (3600); a query whose client goes away is cancelled, and
the client gives up 600 s after that limit; the small queries around the parts stop after 60 s.
A transient failure of a part's query or upload, or of the manifest, is retried twice; a
ClickHouse error such as a time or memory limit is not. It also sets `priority = 10`, which does not pause it
yet: the server makes a query wait only for running queries of a lower nonzero priority, and
the `devtool` and `reader` profiles leave theirs at 0.
`OKP_DUPLICATES_DIRECT_IO=true` reads past the page cache, untested on the server. The run
holds the `clickhouse` limit, refuses while a load or read-table build holds it, and is
cancelled if it fails to renew the limit's lease, which releases its admission slot. The limit
alone does not prove that no load ran, since a cancelled load's statement keeps running on the
server, so the export also refuses when a write runs in `system.processes` or an unfinished
mutation exists in `system.mutations` at its start or end, when `papers` holds rows or deletion
tombstones past its `applied` release, when a kept read-table delta (`read_delta_openalex`)
exists from a failed in-place update, or when a table's UUID, highest block number or `applied`
release changed between them. ClickHouse 26.8 requires `GRANT SELECT ON system.processes` and
`GRANT SELECT ON system.mutations` on the export user. Start it
once `s2-sync` and the search index after it have finished. Each part stays on the control
VM's disk until uploaded, about 0.5 GB for `papers`.

It needs `OKP_CLICKHOUSE_URL`, `CLICKHOUSE_PASSWORD` and `OKP_DUPLICATES_BUCKET`, and the
control VM's service account must create, read and overwrite objects under `duplicates/` in
that bucket. Infra grants none of this yet.

## Duplicate detection outputs and publication

If Batch stops after writing `attempt.json` but before `counts.json`, inspect the incomplete
build and rerun manually with a fresh `--output-tag`. Files under `partial/` cannot resume a run.

Migration `00054_create_duplicate_tables.sql` adds the three immutable duplicate-detection tables
consumed by the reader and API:
- `paper_groups` (`ORDER BY corpusid`, with `PROJECTION by_work (SELECT * ORDER BY (work_group, corpusid))` for fast work-group expansion without a full scan)
- `paper_links` (`ORDER BY (corpusid, relation, other_corpusid)`)
- `paper_flags` (`ORDER BY corpusid`)

Publishing a verified detection build is strictly audit-gated and defaults to dry-run:

```sh
# 1. Dry-run (default): validates gate_report.json, counts.json, Stage 2 final-audit answers,
#    release_ready, and Parquet SHA-256 digests without touching ClickHouse.
uv run okp duplicates publish --source-dir /path/to/build --export-id 20261207

# 2. Live publish: acquires the shared Prefect `clickhouse` load limit and admission slot,
#    streams Parquet files into __stage_<export_id>_<attempt> tables, verifies row counts and
#    invariants, synchronously materializes PROJECTION by_work, and swaps each table via
#    EXCHANGE TABLES.
uv run okp duplicates publish --source-dir /path/to/build --export-id 20261207 --apply
```

Before touching ClickHouse, `DuplicatePublishService` refuses unless `counts.json` sets
`release_ready: true`, every Parquet file (and `final_items.json` when rows are hidden) matches its
lowercase SHA-256 in `counts.output_sha256`, both `stage1_passed` and `stage2_passed` are true,
approved hiding passes match `counts.json`, and (whenever `hidden_records > 0`)
`release_exclusions_sha256` and `decision_sha256` match, and the gate redraws the final audit
from the hidden rows of `paper_groups.parquet` itself: their count must equal `hidden_records`,
their digest `decision_sha256`, and `final_items.json` must hold exactly the
`min(300, hidden_records)` pairs drawn from them, so every audited pair names a hidden record of
this build and a census covers all of them. The independent
Stage 2 answers JSONL (`--final-audit-answers`, defaulting to `<source-dir>/final_answers.jsonl`)
matches `final_audit_answers_sha256`, is 100% complete, and achieves a 95% Wilson lower bound of at
least `0.98` on `same_record` (at least 189/189 at zero misses, or 299/300 at one miss). A build
hiding fewer than 189 records cannot reach that bound, so a full census passes instead: every
hidden record sampled and every answer `same_record`. The gate hashes each Parquet file and
redraws the audit from one open file, refusing if it was rewritten meanwhile. The publisher hashes
the Parquet bytes it streams into staging and refuses before any swap if they differ from the
validated digest.

`--apply` runs under the shared `clickhouse` concurrency limit (same as S2 and OpenAlex loads) so
no concurrent load or second publish can race on staging tables. Each table swap uses per-table
atomic `EXCHANGE TABLES`, so a reader can see a mix of builds across the three tables mid-swap.
The only reader, `ClickHouseMemberships`, reads `paper_groups` alone and checks its pinned UUID and
row count before and after each lookup, so it refuses a swap of that table during a read; nothing
yet guards a reader that combines `paper_groups` with `paper_links` or `paper_flags`. Such a
reader must check the UUIDs of all three tables before and after its read and refuse when they
differ from the UUIDs one publish reported, as `ClickHouseMemberships` does for `paper_groups`;
comparing a read's own before and after UUIDs, or matching `build_id`s, does not rule out a mixed
read. Before it reads the live tables, `ClickHouseDuplicatePublisher` renames every leftover
`__stage_*` table, fenced or not, to a fresh fenced name, so an `EXCHANGE` an earlier attempt
left in flight fails even when it targets an empty table. It then refuses if a leftover holds rows
or could not be fenced, naming each with its UUID, or if live tables hold mixed `build_id`s; empty
leftovers are dropped under their new names, which no earlier statement knows. Each attempt stages
into `<table>__stage_<export_id>_<attempt>` with a fresh 16-hex attempt id, so an `EXCHANGE` of an
earlier attempt can never land on a retry's tables. It then snapshots all live and staging UUIDs
from `system.tables`, and verifies post-swap UUIDs and exact row counts inside the same
rollback-protected block. Each `EXCHANGE` carries its own `query_id`. ClickHouse does not cancel an
HTTP query when the client disconnects, so an `EXCHANGE` whose answer was lost may still land later.
Before reading any state, recovery therefore logs and then renames every staging table to a fresh
`__stage_<export_id>_<attempt>__fenced_<id>` name, which makes any late `EXCHANGE` fail for want of
its table; if a rename does not take, it reports the names that exist instead. It then reads the
UUIDs, swaps back by UUID each live table that holds the new build, and repeats the fence and the
read after each rollback `EXCHANGE`, so what it reports is always read last. Once every live table
holds its pre-publish UUID, it drops only fenced tables holding the failed build, so the same export
can be retried. If recovery cannot establish that state, it raises `PublishUnrecovered`, which says
the live tables may hold mixed builds and names each table's pre-publish UUID, the failed build's
UUID, where its counterpart sits and every `EXCHANGE` `query_id`; nothing is dropped then.
After a successful swap the superseded tables sit under the staging names and are dropped by
UUID. A drop that fails, or a cleanup skipped because `system.tables` stayed unreadable, is
logged as an error and leaves the `__stage_*` tables behind. If one holds rows, the next publish
refuses until someone compares its UUID with the log and drops it by hand.
The publish user needs `GRANT SELECT ON system.mutations` in addition to
`ALL ON openknowledge.*`.

Recovery runs to completion through ordinary task cancellation, such as one Ctrl-C or a Prefect
cancellation. A second Ctrl-C under `asyncio.run`, `SIGTERM`, `SIGKILL` or a lost VM ends it
part-way. While ClickHouse is unreachable, each `system.tables` read retries for about 3 minutes,
or up to about 8.5 minutes when the server accepts connections but never answers, so recovery can
take several minutes; wait for it rather than pressing Ctrl-C again. After `PublishUnrecovered` or
such a hard stop, compare UUIDs with the log, not `build_id`s: a republished export gives both
generations the same `build_id`. The publisher logs both UUIDs and the staging name of every table
before its first `EXCHANGE`.

```sql
-- Fence first: give every __stage_<export_id>_<attempt> table of the run, fenced or not, a new
-- name that was never used before (count <n> up each round), so no EXCHANGE still in flight
-- can swap a table you are about to touch.
RENAME TABLE <staging_or_fenced_name> TO paper_groups__stage_<export_id>__fenced_manual_<n>;
SELECT name, engine, uuid, total_rows
FROM system.tables
WHERE database = currentDatabase()
  AND (name IN ('paper_groups', 'paper_links', 'paper_flags') OR name LIKE '%\_\_stage\_%')
ORDER BY name;

-- If a live table holds the failed build's UUID, swap it with the table that holds its
-- pre-publish UUID, then re-run the UUID query:
EXCHANGE TABLES paper_groups AND paper_groups__stage_<export_id>__fenced_manual_<n>;
-- Once every live table holds its pre-publish UUID, drop only tables whose UUID is the failed
-- build's, by name:
DROP TABLE paper_groups__stage_<export_id>__fenced_manual_<n> SYNC;
```

If a manual `EXCHANGE` or `RENAME` times out or returns no answer, do not retry it: it may
still run. Fence again under `<n + 1>`, re-run the UUID query and decide from that state.

## Sentences recovered from S2ORC

```sh
uv run okp s2 load-s2orc-contexts --bucket openknowledge-508216-curated --prefix <folder of a finished join> --expect-mentions <n>
```

Migration 00055 adds `s2orc_citation_contexts`: the sentences S2ORC v2 has for citations whose S2
context is missing, one row per mention, by citing and then cited paper. The join's other two cohorts,
pairs that have an S2 context and pairs not in the S2 graph, are never loaded. `marked_sentence` wraps
the citation in `<TARGET_CITE>`, `is_best` is true for one mention of each pair, and `marker_grade` is
`single` when the sentence holds no other citation, else `separable_multiple`. Showing the sentences to
external users is undecided, so no API may serve them; `license_tier` is the column to filter on once
it is.

The control VM streams each `occurrences.parquet` that `success.json` names into a staging copy, checks
its SHA-256 and the pairs per file, then swaps the copy in with `EXCHANGE TABLES`. Each attempt has its
own copy, `s2orc_citation_contexts__stage_<id>`, and drops those of all others. An attempt that lost its
copy cannot go live, and each one checks again after that for a newer live release. It loads only if
the join was judged against the S2 release `citations` holds and the disk has the files' total size
free. The join does not count the mentions it brings, so `--expect-mentions` is required: without it, a
join of only some buckets could replace the whole table. For the 2026-12-15 join it is 198186150.

A load replaces the whole table: one that fails before the swap leaves the live table as it was, a
rerun starts over, and an S2ORC release older than the one the table holds is refused. If the swap or
the drop of the old copy after it reports an error, the new sentences may already be live; a rerun is
safe either way. The control VM's service account needs to read the join's folder.

## Serving, diffs and lineage

`tests/test_load_e2e.py` runs it against ClickHouse and a fake GCS in Docker.
On the control VM, `okp serve` serves the same flow as the deployment `s2-load/control-vm`, so a run can start from the Prefect UI.

`okp s2 load-diff --from-release <release_id> --release <release_id> --dataset <name> --bucket <bucket>` loads one archived diff, its update files as upserts and then its delete files as tombstones, and `okp serve` serves it as `s2-load-diff/control-vm`.
Both load deployments take the Prefect global concurrency limit `clickhouse`, which `okp serve` creates with a limit of 1, so no two served loads overlap, and each load deployment runs one run at a time, so a second run of the same load waits on the server and holds no slot.
The `applied` table records each base load and diff that passed its checks, and a diff loads only into a table that holds the release it starts from or the one it brings, which is a rerun.
When lineage is recorded, a base loads only into an empty table or one holding the same release, and `publication-venues` also into one holding an older release.
A load of `publication-venues`, which has no diffs, flags the venues its release no longer lists in `removed`.

## Watchdog

`okp serve` also serves `watchdog/control-vm`, which runs every 6 hours.
Each run writes `watchdog heartbeat`, then checks every table that follows diffs.
It writes one `watchdog stale` line per table whose last load was applied more than `OKP_WATCHDOG_MAX_AGE_DAYS` days ago, 14 by default.
A table never loaded does not count.
Stale data never fails a run, but a ClickHouse error does.
Both texts are fixed so that a log alert can match them.

Load recovery still needs persisted ownership of a begun load and shared coordination per table.
Until those are implemented, do not load a base over a populated table with missing lineage or overlap base and diff loads for the same dataset.
