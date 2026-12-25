# Duplicates step 2: export, detection on Batch, counts, re-judge sample

Step 2 of the duplicates work: find duplicates on the whole corpus with the v1 fixes, without
loading the production ClickHouse VM beyond one throttled scan. It builds on the v1 sample study
(vault `_Claude/scripts/ok-dup-v1/report.md`) and the handling plan
(`OpenKnowledge_Duplicates_Handling_Plan.md`, §3, §9, §10). Nothing is hidden or deleted here: the
output is candidate pairs, counts and a sample to judge.

Decisions already made: flag, never delete; region europe-west4; Batch on Spot; the export holds
the Prefect `clickhouse` limit and runs after `s2-sync`; later it follows the regular S2 update,
not a monthly job; budget about $5–20 for step 2.

## A. Export (this branch, `feat/dup-export`)

`duplicates-export/control-vm`, an unscheduled Prefect deployment, writes four datasets to
`gs://<curated>/duplicates/input/<export id>/` as Parquet, with `manifest.json` written last.
The export id (`YYYYMMDD`) is a required run parameter, so a rerun of an unfinished export
uses the same id and rewrites its files; one left under another id stays until deleted.

| Dataset | Source | Rows | Parts |
|---|---|---|---|
| `papers` | `papers FINAL`, `is_deleted = 0`: title, authors, year, date, venue, venue id, journal, external IDs, types, citation/reference/influential counts, source release | ~241M | 64 |
| `xwalk` | `paper_xwalk WHERE chosen`: corpusid, work_id, match key, rank, shared_work | ~200M | 8 |
| `abstracts` | `paper_abstract_best` with a non-empty abstract: corpusid, source (`s2` = own) | ? | 8 |
| `openalex_works` | `openalex_works FINAL`, live and `NOT removed`: type, language, is_retracted, is_paratext | ~465M | 16 |

**Write path: client-side streaming through the pipelines worker.** Each part is one
`SELECT … FORMAT Parquet` over a key range, streamed over HTTP to a temp file on the control VM,
checked (Parquet footer must parse; its row count goes into the manifest), uploaded with the
existing GCS store, then deleted. Why not ClickHouse's `s3()` table function with HMAC keys:

- No new secret and no write credential on the database VM. The existing HMAC key stays read-only
  on the raw bucket; writing would need a write grant for the ClickHouse service account, a new
  named collection, `GRANT WRITE ON S3`, and a ClickHouse restart for the `users.d` change.
- The control VM already reaches ClickHouse (firewall) and GCS (its service account), and the
  repo already has a streaming HTTP client and a GCS uploader.
- Cost of this choice: Parquet is still encoded on the server (one thread), and 30 GB pass through
  the control VM (fine for an e2-medium; parts are ~0.5 GB on its 30 GB disk).

**Prod-load safeguards** (per part query): `max_threads = 1`, `max_final_threads = 1`,
`priority = 10` (inert for now, see below), `max_local_read_bandwidth` 60 MB/s,
`max_memory_usage` 4 GB, `readonly = 2`, `max_execution_time` 3600 s, cancel on client close,
streamed answer (`wait_end_of_query = 0`, nothing buffered on the server). Key-range parts read
only their granules, so the whole export is one scan per table. Optional
`OKP_DUPLICATES_DIRECT_IO` bypasses the page cache (untested on prod). The client gives up
600 s after the server's part limit; the small queries (bounds, tables, newest `papers` release,
processes, mutations, `applied`) have a 60 s client timeout, and all except `applied` also set a
60 s server-side `max_execution_time`. Losing the `clickhouse` lease
cancels the run (and so the part's query) and releases its admission slot, but the cancel can
come after a loader took the slot, and a cancelled load's statement keeps running on the
server. So the run also refuses at its start and end while `system.processes` shows a write in
the database or `system.mutations` shows an unfinished mutation on an exported table, before
exporting if `papers` holds rows or deletion tombstones past its `applied` release, while a
kept read-table delta (`read_delta_openalex`) exists from a failed in-place update, and before
the manifest when a table's UUID, highest block number (changed by an insert, mutation, or
truncate/drop, not by a merge) or `applied` release changed. A transient failure of a
part's query or upload, or of the manifest, is retried twice with backoff.

`priority` does not make the export yield yet. ClickHouse makes a query wait only while a query
of a lower *nonzero* priority runs, and priority 0 means none; the `devtool` and `reader`
profiles in `OpenKnowledgeInfra/deploy/clickhouse/users.d/users.xml` set no `priority`, so
DevTool runs at 0 and never pauses the export. Until that changes, the bandwidth cap, one thread
and (optionally) direct I/O are the safeguards. The fix is an infra change for Felix: add
`<priority>1</priority>` to both profiles, with a `<priority><readonly/></priority>` constraint
so a client cannot reset it. Queries of equal priority never pause each other, so DevTool is
unaffected; the export (10) then pauses between blocks while any DevTool query runs. Applying a
`users.d` change needs the documented `docker compose stop`, copy, `up -d` on the database VM.

**Needs from infra (Felix approves):**

1. IAM: control VM service account gets `roles/storage.objectUser` on
   `openknowledge-508216-curated`, conditioned on objects under `duplicates/` (create, read and
   overwrite; a rerun overwrites parts, which `objectCreator` cannot).
2. `OKP_DUPLICATES_BUCKET: openknowledge-508216-curated` in `deploy/control/compose.yaml`, and the
   new image digest.
3. Optional: a lifecycle rule deleting `duplicates/input/` after ~60 days (curated has no soft
   delete; ~30 GB per export at Standard is about $0.60/month).

**First run** (by hand, a weekend night after `s2-sync` and its index pass): watch DevTool p95
latency and `system.processes` during the first `papers` parts; stop the run if latency moves.
The abstract flag stays: `notEmpty(abstract)` reads only the column's size stream, measured on
prod at about 4 MB per 1.15M rows, so about 0.6 GB for the whole table, not the abstracts.

## B. Detection on Batch with DuckDB

One Batch job, one task, Spot, `n2-highmem-16` (128 GB) or similar; reads `input/<id>/` by the
manifest, writes `duplicates/output/<id>/` (pairs, clusters, counts) as Parquet. Same image as the
pipelines, with DuckDB added as a new adapter extra (`duckdb`) and the job submitted through the
existing Batch adapter (stable job id per export id). The SQL lives in that adapter, tested with
small Parquet fixtures.

**Spot handling.** A retry starts detection again. Use a fresh output tag for every submission.
Under that tag, `partial/<attempt>/progress.json` records worker completions, phase times, sampled
scratch use, cgroup memory where available and checksums for diagnostic Parquet files. The five
passes contain raw hits before filtering. The candidate and scored files follow filtering and
precede review. Only `counts.json` marks a complete build. If upload stops after `attempt.json`,
inspect that attempt and choose a new tag before rerunning.

**Local review replay.** For a full, pinned `okp duplicates detect` run, freeze exclusions and
prior items first. Add `--checkpoint-dir` pointing to a new private directory outside the input
and output trees. It contains paper metadata. Keep the returned `checkpoint_sha256` separately.
To rerun review and grouping, use the same command with a fresh output directory, the review
answers and `--checkpoint-sha256` set to that trusted value. Input verification still runs.
Batch diagnostic files alone cannot restore this checkpoint.

Passes and the five v1 fixes (report §7):

1. **Shared chosen work (P1)** is the backbone, gated by a DOI-conflict and container-DOI check,
   not by title distance (translations). Clusters above 5 members are quarantined (§3.5).
2. **Same DOI / arXiv** only as evidence on P1 pairs; arXiv equality is a version signal.
3. **Exact title (P4)** only with: DOI-conflict veto, surname overlap (fix 5), series/part check
   (numerals, "Part"/"Teil"/chapter tokens, issue front matter). Preprint side → `related_version`.
4. **Near title (P5)** narrowed to distance < 0.10 with the veto and series check; blocks by
   first surname + year ± 1 + title MinHash band, so no block cap drops a third of the corpus.
5. **Surname extraction fix**: PubMed "Surname Initials" (first token when the last has ≤ 3
   letters, or match on any token) before any author gate.

Plus version sub-types for abstract reprints and conference-abstract ↔ paper, and the notice
(companion) pass from P5's prefix class.

## C. Counts

From the detection output, no prod access:

- Pairs and papers per pass and tier, de-overlapped union, cluster-size histogram.
- **Exact "only via OpenAlex pairing" count**: same-record pairs whose only positive evidence is
  the shared chosen work (no shared DOI, arXiv, PMID or MAG, no exact title), split by match key
  (doi/pmid/mag/title). This replaces the v1 estimate with a full-corpus number.
- **Series counts**: series ids, members per series, by series type (parts, front matter, station
  datasets), and how many P4/P5 candidates the series check removed.
- Size gates as in §3.6: kept-record flips, clusters over limits.

## D. Re-judge sample export

Stratified sample per tier that would be persisted (§10 phase 3: 300 per hide candidate, 200
versions, 200 notices, 100 `likely`, 100 series), seeded, written as JSONL with the judge fields of
v1 (metadata only, opaque ids) to `duplicates/output/<id>/judge/`. Judging itself runs locally on
subscriptions, as in v1; it is not part of this step's code.

**Follow-up:** run the export as a read-only ClickHouse user instead of the loaders'
`openknowledge` user, so a bug cannot write. It needs a `users.d` change (including explicit
`GRANT SELECT ON system.processes` and `GRANT SELECT ON system.mutations`, which ClickHouse 26.8
requires on the `openknowledge` user as well).

## Open decisions for Felix

1. Approve the IAM grant and env var above (no new secret).
2. Night for the first export run, and whether to try direct I/O on it.
3. Add `priority = 1` to the `devtool` and `reader` profiles, so the export yields to DevTool.
4. Machine for detection (128 GB highmem Spot is the default guess; price before the first run).
5. Retention of `duplicates/input/` exports.
