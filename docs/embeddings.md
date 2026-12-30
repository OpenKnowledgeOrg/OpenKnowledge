# SPECTER2 vector lookup

Converts the archived `embeddings-specter_v2` base or diff into flat Float32 files in the curated bucket, with a ClickHouse index from corpus ID to file and row. Vectors stay in GCS.

```
okp embeddings convert --release <release_id> --raw-bucket <raw> --curated-bucket openknowledge-508216-curated
okp embeddings load-index --release <release_id> --raw-bucket <raw> --curated-bucket openknowledge-508216-curated
okp embeddings lookup --curated-bucket openknowledge-508216-curated --id <corpusid>   # or --ids-file FILE
```

Diffs go one hop at a time, in release order, on top of the loaded base; anything else is refused.
A diff needs two `convert` runs (`--from-release <id> --part updates`, then `--part deletes`) and one
`load-index --from-release <id>`, which loads both parts.

`convert` dispatches one Cloud Batch job (label `embeddings-convert`), one task per archive shard;
each task runs `okp embeddings convert-shard` and needs no S2 key. Tasks run `OKP_BATCH_PARALLELISM`
at a time (8 on the control VM); set it high enough for the run. `convert` blocks until its job ends
(up to `OKP_BATCH_WAIT_TIMEOUT_SECONDS`, 24 h) and holds the S2 slot meanwhile, so a scheduled
s2-sync is refused as busy and alerts. A job orphaned by a killed `convert` blocks Semantic Scholar
archive downloads until it ends; OpenAlex jobs are not affected.

- Objects: `embeddings/specter_v2/<release>/<part>/<shard stem>.f32` and `.index.parquet`; `<part>`
  is `base`, `updates` or `deletes`. A diff's sit under `<release>/from-<from_release>/<part>`. A deletes shard has only an index.
- Format: little-endian Float32, 768 values per row, no header. Row `r` is bytes
  `[r*3072, (r+1)*3072)`, readable with one range request. A corpus ID repeated inside a shard keeps
  its last row.
- Index: table `paper_embedding_locations` (migration `00052`), `ReplacingMergeTree(version, is_deleted)`
  on `corpusid`. A paper both updated and deleted in one diff ends up deleted.
  `load-index` then writes one `applied` row; before that, lookup refuses with "no
  embedding index loaded".
- `load-index` prints `repeated`: corpus IDs repeated across shards of one release, plus papers both
  updated and deleted in one diff.
- Lookup: at most 20,000 IDs per call, each vector returned as its 3,072 raw bytes (about 60 MB at
  20,000), 64 concurrent range reads, no retry; a GCS error aborts the
  call, rerun it. Its ClickHouse queries time out after `OKP_CLICKHOUSE_READ_TIMEOUT_SECONDS` (60 s),
  not the load timeout, and it needs no raw bucket. Missing and deleted IDs are both reported missing.
- If `load-index` fails partway, rerun it; reloading is safe. A different base needs a new table
  (drop it and create it from migration `00052`): a truncated table keeps its `applied` record, so
  a base into it is refused. While a diff loads, and after one fails until the rerun, a lookup of a
  paper with rows of that diff is refused, and so is any other load. A diff rerun must start from
  the release the recorded load started from.
- One curated bucket holds a base and all its diffs: lookup reads every row from the bucket it is
  given. One raw archive per release: outputs are named by release, part and shard, not `--prefix`.
- Do not delete older release prefixes under `embeddings/specter_v2/` or put them under a lifecycle
  rule: after a diff, rows still point into the base and every earlier diff.
- ClickHouse grants: `load-index` needs `SELECT, INSERT` on `paper_embedding_locations` and
  `applied`; lookup needs `SELECT` on both. Neither needs a grant on `system.tables`. A caller such
  as DevTool must validate corpus IDs itself (non-negative, fits UInt64) before calling lookup.

Prerequisites outside the code: on `openknowledge-508216-curated`, the Batch service account needs
object create, get and delete (a rerun overwrites), and the control VM service account needs list
and get. Infra grants none of this yet. Reading it from DevTool needs a further read grant.

Throughput and cost are unmeasured.

# Embedding runs

`okp embeddings plan | export | embed | report | validate | cleanup-inputs` compute one vector per
paper with our own model, on Cloud Batch GPUs. The first run is `granite-r2-v1`: Granite
Embedding R2 (`ibm-granite/granite-embedding-english-r2` at `47ea694b`), CLS pooling, fp16, 512
tokens, 768 dims. A run's config lives in the code (`openknowledge_core.embedding_runs.models`).
Its sha256 is in every document the run writes, and a changed config needs a new run.

## Shards and the pilot

- **Shards:** shard `s` holds corpus IDs `[s·100,000, (s+1)·100,000)`. `plan` fixes them once
  for the whole corpus in `embeddings/<run>/plan.json`, with live papers per shard.
- **Pilot:** every 240th shard from 15, so 13 shards spread over all IDs.
- **Selection:** every command takes `--shards` as `pilot`, `rest` (all but the pilot), `all`,
  or shards and ranges such as `15,100-199`.
- **Skipping:** a step skips each shard whose receipt is valid, so `--shards all` after the
  pilot redoes nothing.
- **Shard states:** each shard is in one of four states.
  - `done`: its vectors are of its current input.
  - `empty`: its input has no text to embed, so it gets no GPU task.
  - `ready`: its input is there but it has no vectors yet.
  - `missing`: it needs an export.

  `done` and `empty` stay so once the inputs are cleaned up. A later `export` never re-exports
  them, so it never makes their vectors look stale.
- **Receipt reads:** they run 32 at a time.

## Steps

- `export` (control VM) reads each shard's text from ClickHouse into
  `embeddings/<run>/inputs/shard-NNNNNN.parquet` and writes its receipt last.
  - It uses the same limits and checks as the duplicates export: one thread, 60 MB/s, the
    `clickhouse` limit, and a refusal while a load writes.
  - The text follows the search index: titles of live papers, and abstracts from
    `paper_abstract_best` without the OpenAlex abstract of a work several papers share.
- `embed` (control VM) submits one Batch job: one task per shard with inputs and no vectors.
  - **Image:** the run's first job takes `--image-digest` of `pipelines-gpu` and records it in
    `run.json`. Later jobs use that digest and refuse another one.
  - **Caps:** it refuses more tasks than `--max-tasks`, a worst case above `--max-vm-hours`,
    and a second active job of the run.
  - **Tasks:** Spot `g2-standard-4` (one L4), one task per VM (`taskCountPerNode` 1 and a
    `computeResource` of 3 vCPU and 10 GiB, so two never share the GPU), `maxRunDuration`
    2,700 s, two retries after a preemption only (exit code 50001), no external IP. The job and its VMs are labelled
    `okp-run` and `okp-phase`.
  - **Output:** each task checks a shard's own vectors before it writes anything:
    - corpus IDs are in order inside the shard;
    - every row's provenance is consistent;
    - there are no NaN, infinite or all-zero vectors;
    - int8 against fp16 reaches a cosine of at least 0.999;
    - the counts match the input receipt.

    It then writes `vectors/shard-NNNNNN.parquet` and its receipt. A failed check writes neither.
  - **Receipt:** it holds the check (lowest int8 cosine, norm percentiles per text source), rows
    per text source, the timings with the model load, papers and tokens per second, GPU
    utilisation and the retry attempt.
  - **Model and retries:** a task loads the model only for a shard that needs it, and retries
    GCS calls after transient errors (10, 30 and 90 s).
  - **Lock:** the run's image is locked in `run.json` only when a job is submitted, so a refused
    or empty first `embed` locks nothing.
- `report` sums the receipts into `reports/<name>.json` and `.md`. It projects the whole plan's
  task hours from the measured speed; `--job` adds a job's state and run time.
- `validate` checks the selected shards from their receipts alone, without downloading
  vectors. Every shard must be `done` or `empty`, the two receipts' counts must agree, and the
  vector object must be the one its receipt names. It writes `reports/validation-<name>.json`.
- `cleanup-inputs` deletes the exported text once a full validation (default `--validation all`, or
  `--validation <name>`) has passed for every shard and recorded each shard's input generation. It
  keeps the receipts; reports and validation read only those. It refuses while a tag run in the
  code reads this run's text and its own `tag-validate --shards all` of the same name has not
  passed, or any of its shards is no longer as that validation found it (`done` with the same tags
  object and rows, or `empty`). It repeats that validation's receipt checks on every shard before
  it deletes anything: `export` skips finished shards, so deleted text would not come back.
  - **While it runs:** it checks each shard's tags once more right before it deletes that shard's
    text. If they changed, it keeps the text, stops and names the shard. Only a change in the
    moment between that check and the delete goes unseen, so change nothing under a tag run
    during a cleanup.
  - **Tag runs this image does not know:** each tag run is named in
    `embeddings/<input run>/readers/NN.json`, written once by its first `tag`, or by `tag-validate`
    for a run tagged before these entries existed. The cleanup refuses if an entry names a run that
    is not in this image's code, as in an older image or after the run was removed. Run it from an
    image that knows the run or, if nothing needs that run any more, delete the entry with the
    command it prints. Images from before these entries do not look for them.

## Output: `ok-emb-v1`

| Column | Type |
|---|---|
| `corpusid` | uint64, ascending |
| `text_source` | `s2_abstract`, `openalex_abstract` or `title_only` |
| `input_kind` | `title_abstract` or `title_only` |
| `abstract_source` | `s2`, `openalex` or null |
| `n_tokens` | int32, at most 512 |
| `truncated` | bool, the text had more than 512 tokens |
| `vector_fp16` | fixed-size list of 768 float16, the model's output |
| `vector_int8` | fixed-size list of 768 int8, `vector_int8 * scale` restores it |
| `scale` | float32, `max(abs(vector)) / 127` |

**Which text produced a vector.** `text_source` says it in one column. `input_kind` and
`abstract_source` say the same in two:

| `text_source` | `input_kind` | `abstract_source` | Text embedded |
|---|---|---|---|
| `s2_abstract` | `title_abstract` | `s2` | the title, a newline, the S2 abstract |
| `openalex_abstract` | `title_abstract` | `openalex` | the title, a newline, the abstract of the chosen OpenAlex work |
| `title_only` | `title_only` | null | the title alone, trailing ` .|` and newlines removed |

- **Cleaning:** whitespace runs become one space and the text is stripped, as the laptop
  benchmark did.
- **No vector:** a paper whose title is empty after cleaning gets no vector; receipts count it
  as `empty_titles`.
- **Filtering:** filter on `text_source` to leave out OpenAlex-derived vectors.

## Reading vectors by corpus ID

`GraniteParquetProvider` returns the vectors of a list of papers, always at unit length. The shards
hold the model's raw output (about 30 long, since the run has `normalise=False`), so code that
reads them directly must normalize them itself. Without embeddings, `NullEmbeddingProvider` takes
its place; another model's vectors fit `InMemoryEmbeddingProvider`.

```python
async with gcs.connect(config) as store:
    provider = GraniteParquetProvider(
        RunPaths(bucket="openknowledge-508216-curated", run="granite-r2-v1"),
        GCSShardByteSource(store),
        cache=LocalDirShardCache(directory, max_bytes=50_000_000_000),
    )
    batch = await provider.fetch(corpusids)
```

- **Whole shards:** the first read of a shard downloads all of it, both precisions included, and
  up to `max_concurrency` (4) shards are in memory at once, over all fetches of one provider. A
  full shard is about 170 MB and takes about 1.2 times its size while it is read, so 4 take about
  0.8 GB and 16 would take 3.3 GB. Papers spread over many shards are slow the first time. Reading
  only the row groups that hold the papers would need far less; that is left for later.
- **Checks:** the bytes from GCS must match the object's CRC32C, and the shard's `run` and
  `config_sha256` tags must be those of the provider's config. The writer has always set both.
- **Missing:** a paper without a vector or a shard is in `batch.missing`. A failed GCS call fails
  the fetch; a rerun takes the shards already read from the cache.
- **Cache:** the key holds the object's generation, so a shard embedded again is read anew; a hit
  costs one metadata request. The copy of the old generation stays until `max_bytes` evicts it.
  Without `max_bytes` nothing is ever evicted, so set it or delete the directory after a rerun.
- **Offline:** `LocalFileShardByteSource(directory)` reads downloaded shards without credentials.

## Vector stores (OK-103)

Code that needs vectors takes a `VectorStore` and does not know the backend. The port has two halves:

- **Workload A, `VectorLookup`:** `get_vectors(corpusids)` returns the unit-length vectors of
  known papers. Pairwise work on them stays in memory: `pairwise_cosine_matrix`, `mmr_select`.
- **Workload B, `VectorSearch`:** `search_similar` and `recommend` find the nearest papers of the
  whole corpus, optionally with a `VectorFilter`.

| Backend | A | B |
|---|---|---|
| `GraniteParquetProvider`, `InMemoryEmbeddingProvider`, `NullEmbeddingProvider` | yes | no |
| `ClickHouseVectorLookup` (table `paper_vectors`) | yes | no |
| `InMemoryVectorStore` (exact, for tests and small sets) | yes | yes |

`CompositeVectorStore(lookup, search)` joins an A and a B backend; both must hold the same model's
vectors.

- **Granite cosines are high:** two random papers have a median cosine of 0.69 (1st to 99th
  percentile 0.63 to 0.77). Rank by cosine, but never compare it with a fixed threshold.
  `mmr_select` is not affected, as similarity that all papers share cancels out.
- **Stored vectors keep the corpus mean:** subtracting it changed 17% of the exact top 10 in a
  test. Whether that helps is undecided, so it is left to the reader of the vectors.
- **Examples without a vector:** `recommend` in memory ignores them. Check them with
  `get_vectors` first.
- **Unknown metadata:** a paper whose value is unknown fails any filter on it.

## Lookup table `paper_vectors`

Migration `00057` creates it and `okp embeddings load-vectors` fills it. `ClickHouseVectorLookup`
reads papers from anywhere in the corpus without downloading their shards.

- **Values:** `vector_int8` holds the shard's 768 int8 values unchanged. Times `scale` they are the
  model's raw output, about 30 long. `ClickHouseVectorLookup` returns unit vectors; SQL that reads
  the table must normalize them itself.
- **Reads:** take the latest row per paper with `ORDER BY corpusid, loaded_at DESC,
  source_generation DESC LIMIT 1 BY corpusid`. That reads less than `FINAL`, which is also correct.
- **Migration order:** goose refuses a migration numbered below the latest applied one, so `00055`
  has to be applied before `00057`. `00056` is not used.

```sh
okp embeddings load-vectors --run granite-r2-v1 --bucket openknowledge-508216-curated --shards all --validation full --dry-run
okp embeddings load-vectors --run granite-r2-v1 --bucket openknowledge-508216-curated --shards all --validation full
```

- **Resuming:** rerun the same command. Every row carries the GCS generation of its shard, so
  shards that are whole are skipped, and shards that are partial or were embedded again are loaded.
- **Validation first:** the load is refused unless a full validation has passed, also for a load of
  a few shards, so an incomplete run cannot be loaded. `--validation` defaults to `all`
  (`validation-all.json`); `granite-r2-v1`'s full validation was saved as `validation-full.json`, so
  pass `--validation full` for it. A selected shard that was embedded again since then, or whose
  receipt now claims other rows, needs a new validation.
- **Checks:** each download must match its CRC32C and the run's config. Each shard's papers are
  counted after its insert and once more at the end.
- **Shards with fewer papers than before:** the load stops until the old rows are deleted, since
  lookups would still return them. See [Removing a shard](#removing-a-shard).
- **One loader at a time:** the Prefect limit `clickhouse` ensures it. Two loaders would insert the
  same shards twice. That never gives wrong vectors, but copies in parts that are together above
  1 GiB are not merged and keep taking disk.
- **After a refused or interrupted load** its admission slot stays held, as for
  [every load](deployment.md#deployment-admission). A dry run takes none and reports the same
  refusals, so do one first.
- **Schedule:** a full load holds the only ClickHouse loader slot for hours. Run it apart from #190,
  #199, the import nights and the ClickHouse upgrade in Infra #100.
- **Go-ahead:** the migration, the grants and the load each wait for their own go from the owner of
  the ClickHouse server.
- **Grants:** `SELECT, INSERT` on `paper_vectors` and `SELECT` on `system.disks`.

### Disk use of a load

The load refuses to start if the disk could pass 80%. Before each shard it checks again, with the
same reserve for merges, and waits up to 30 minutes for merges to finish and their old parts to go.
If that does not help, it stops, and a rerun continues.

ClickHouse keeps the parts that a merge replaced for 8 minutes by default, and they count as used.
This table keeps them for 30 seconds. The disk has 1,477 GiB, and 80% of it is 1,181 GiB. The
919 GiB were read before #190, so before the load take a new reading (#190 is loaded by now),
and a dry run, whose `disk_share_at_most` is the figure to compare:

| | GiB | Basis |
|---|---|---|
| Used before #190 | 919 | measured on the server |
| Added by #190 | about 13 | estimated |
| 242.2 million rows at 790 bytes | 178 | calculated; 774 to 778 bytes measured on generated vectors |
| Merges running at once: 32, ClickHouse's default limit, of 1 GiB each | 32 | calculated |
| Parts already replaced: 560 MiB/s for 40 s | 22 | calculated |
| Highest use | about 1,164 (78.8%) | calculated; about 17 GiB below the limit |

- **560 MiB/s** is the most a 1,500 GB `pd-balanced` disk writes, by Google's formula. Merges cannot
  replace parts faster than they write new ones. The 40 s are the 30 s the parts are kept, up to 5 s
  until ClickHouse looks for them, and 5 s to delete them. A query that still reads an old part
  holds it longer.
- **Measured, not on the server:** 160 shards of generated vectors, 11.6 GiB, one every 3 seconds
  into ClickHouse 26.8 on a Mac, with old parts counted. The table peaked at 13.7 GiB, 1.18 times
  its final size, and was back to 11.6 GiB within 35 seconds. With the default 8 minutes and merges
  of 2 GiB it peaked at 30.6 GiB, 2.64 times. Without the 3 seconds, at 0.2 seconds per shard, this
  table took 11.9 GiB beside its active parts, still far below the 54 GiB reserved.
- **More parts:** the 1 GiB limit leaves about 500 parts for a full run, calculated from the 360 to
  430 MiB they had in that test. 2,000 IDs took 75 ms with 245 parts and 113 ms with 490, on
  4.9 million generated rows that were already cached.
- **Power loss:** ClickHouse keeps old parts because it does not `fsync` new ones by default, so a
  power loss could damage a merged part after its sources are gone. This table syncs each inserted
  and merged part before it counts, so 30 seconds are enough. If a part is damaged anyway, as tried
  by cutting its file short, ClickHouse sets it aside at the next start and its papers are missing
  from lookups. Nothing reports that by itself, but a rerun of the load counts every shard and loads
  the incomplete ones again. A changed byte inside a vector is not noticed until a query reads it,
  which then fails on the checksum. By default ClickHouse refuses to load a table with more than
  1 GiB of damaged parts.
- **Other tables** keep ClickHouse's defaults, so their merges can still take more. Never run
  `OPTIMIZE … FINAL` on `paper_vectors`: it ignores the 1 GiB limit.
- **A second full run** would reach about 90%, so it needs a larger disk or the first run's
  partition dropped.

### Removing a shard

Shard `s` holds the corpus IDs from `s * 100000` up to `(s + 1) * 100000`. For shard 15:

```sql
ALTER TABLE paper_vectors DELETE IN PARTITION '<run>'
WHERE corpusid >= 1500000 AND corpusid < 1600000 SETTINGS mutations_sync = 1
```

Then rerun the load, which inserts the shard again if it still has papers.

- **Grants:** `ALTER DELETE` on `paper_vectors`.
- **Disk:** ClickHouse rewrites every part that holds rows of the shard, usually one of up to 1 GiB.

### Removing a run

Each run is a partition. ClickHouse refuses to drop a partition or table above 50 GB, and a full run
has about 180 GiB, so an administrator has to lift the limit for that one statement:

```sql
ALTER TABLE paper_vectors DROP PARTITION '<run>' SETTINGS max_partition_size_to_drop = 0
```

- **Grants:** `ALTER DELETE` on `paper_vectors`. The server's own limit stays as it is, and no
  `force_drop_table` file is needed.
- **It cannot be undone** except by loading the run again. The space is free within seconds.
- **Rolling back migration `00057`** drops the table, which is refused for the same reason. Drop the
  partitions first; the empty table then goes with the grant `DROP TABLE`.

## Running it

The commands run on the control VM in `pipelines`
(`sudo docker compose -f /opt/openknowledge/control/compose.yaml exec pipelines okp …`).
`OKP_EMBED_BUCKET` and the `OKP_EMBED_BATCH_*` settings come from its Compose file. Each step that
costs money waits for its own go.

```sh
okp embeddings plan --run granite-r2-v1
okp embeddings export --run granite-r2-v1 --shards pilot
okp embeddings embed --run granite-r2-v1 --shards 15 --image-digest sha256:<pipelines-gpu> --max-tasks 1 --max-vm-hours 3
okp embeddings embed --run granite-r2-v1 --shards pilot --max-tasks 12 --max-vm-hours 31
okp embeddings report --run granite-r2-v1 --shards pilot --name pilot --job <job name>
okp embeddings validate --run granite-r2-v1 --shards pilot --name pilot
```

Then the rest, which skips the pilot by its receipts:

```sh
okp embeddings export --run granite-r2-v1 --shards all
okp embeddings embed --run granite-r2-v1 --shards all --parallelism <N> --max-tasks <shards left> --max-vm-hours <from the pilot>
okp embeddings report --run granite-r2-v1 --shards all --name full
okp embeddings validate --run granite-r2-v1 --shards all --name all
okp embeddings cleanup-inputs --run granite-r2-v1  # pass --validation <name> if validated under another name; reports predating input-generation checks need a fresh validate first
```

- **Single-shard job:** it checks the GPU path first. A task without a GPU stops at once with
  "no CUDA device" and is not retried.
- **If the container cannot see the GPU,** pass the option on the command; the Compose
  setting would need a `config` dispatch:
  `sudo docker compose -f /opt/openknowledge/control/compose.yaml exec -e OKP_EMBED_BATCH_CONTAINER_OPTIONS="--gpus all" pipelines okp embeddings embed …`.
- **Image:** `images.yml` builds `pipelines-gpu` on a PR only when one of `GPU_INPUTS`
  changed, and publishes it from main then or on a manual dispatch.
  - Layers, heaviest first: third-party dependencies, then weights, then the workspace code, so
    a code change pushes a few MB.
  - A run keeps the digest it was locked to.
- **Billed cost:** Cloud Billing reports filtered on the label `okp-run`; reports count task
  time only.

Prerequisites outside the code (Infra `docs/operations.md`, "Embeddings"):

- **The job account `openknowledge-embed`:** it has `objectViewer` on `curated/embeddings/` and
  `objectUser` only on `embeddings/<run>/vectors/` for the runs listed in Infra's
  `environments/dev/services/embed.tf` (`local.embedding_runs`). **A new run needs its entry
  there first,** or its tasks spend their GPU time and then fail with a 403 on upload.
- **The control VM:** it has `objectUser` on `curated/embeddings/`.
- **By hand:** the manual grants and the europe-west4 L4 quota.

# Tag runs

`okp embeddings tag | tag-shard | tag-report | tag-validate` give every paper archetype tags
with our fine-tuned classifiers, on the same Cloud Batch GPUs, from the text an embedding run
already exported. The first is `archetype-v05-r1`, over `granite-r2-v1`'s inputs of the frozen
corpus `ok-corpus-2026-12-08`, with the v0.5 classifiers (Ettin-68M, 9 tags of a0.4), one per
input kind:

| Input kind | Classifier | Trained on | Calibration | Tokens |
|---|---|---|---|---|
| `title_abstract` (S2 or OpenAlex abstract) | `v05_production_seed20261120` | title + abstract | its own, on 453 validation papers | 512 |
| `title_only` | `v05_title_production_seed20261119` | titles only | its own, on the same papers' titles | 64 |

Each is one seed of a two-seed refit, the one with the higher validation macro-F1. The config
lives in the code (`openknowledge_core.embedding_runs.models`); its sha256 is in every
document the run writes.

**Nothing is ever overwritten.**
- A tag run writes only under `embeddings/<tag run>/`. It never writes under the input run.
- A shard's tags object and its receipt are each created once and never replaced. A shard
  whose receipt no longer matches its input or tags object is `stale`: `tag` and `tag-shard`
  refuse it, and `tag-validate` fails it.
- **Two attempts on one shard** (overlapping, or one preempted between its upload and its
  receipt): the second finds the first's tags object, checks it as it checks its own, and
  writes the receipt for it, or finds the receipt already naming it. It also checks that the
  object comes from this run and exactly this input: all of its metadata, and every row's corpus
  ID and text source in the input's order. And it recomputes `tags_argmax` and `tags_tuned` from
  the object's probabilities and the classifiers' thresholds. Either way the shard is `done` with
  one tags object.
- **A leftover tags object that fails that check** (written by hand, say) is kept, and the
  task stops with its path and generation. Delete that generation
  (`gcloud storage rm gs://…/tags/shard-NNNNNN.parquet#<generation>`) and run the shard again;
  no receipt names it, so nothing else changes.
- **One `tag` command at a time:** it holds `embeddings/<tag run>/submission.json`, created only
  if there is none, while it checks and submits, so two commands cannot submit the same shards.
  - It deletes the claim when it ends, refused or not.
  - The claim stays if the command was killed while it submitted, or if Batch gave no answer or a
    server error, as the job may then exist. The next `tag` refuses and prints the command that
    deletes the claim, also for a damaged one: first check that Batch lists no job of the run that
    it may have created.
- **The run lock must stay:** once a selected shard has tags, every command refuses if `run.json`
  is missing, as nothing else says which image and model objects the run is held to.
- A changed classifier, calibration or rule is a new tag run with a new id, such as
  `archetype-v05-r2`, beside the old one.

**Steps and checks.**
- **Inputs:** `embeddings/<input run>/plan.json` and `inputs/`, held to the input run's
  config. The shards, the pilot and `--shards` are the input run's.
  - Every input receipt must name only the frozen corpus's releases (`input_releases` in the
    config), or the shard is refused before any GPU time.
  - The input run's `cleanup-inputs --validation <name>` (default `all`) refuses until
    `tag-validate --shards all --name <name>` has passed here under the same name: a shard whose
    text is gone cannot be tagged, and `export` would not bring it back.
- **Bundles:** one per classifier (`ok-archetype-model-v1`), under
  `embeddings/<run>/model/<classifier id>/`, uploaded once by hand. Each holds:
  - `meta.json`, the temperatures and thresholds;
  - one state dict;
  - the base encoder's config and tokenizer files under `base/`.

  The config pins each file's sha256 and size and each calibration's sha256. The first `tag`
  job reads every file, checks its size and sha256, and only then records each file's
  generation in `run.json`, so a wrong upload is refused before anything is locked to it. Every
  later `tag` first checks that each file is still at its locked generation. A
  task reads exactly those generations and checks their sha256 again, and loads one classifier at a time, only for a shard that has
  papers of its kind.
- **Text:** the input's cleaned title and abstract as a tokenizer pair, the abstract
  truncated (both, for the rare title too long alone), as the model was trained. A title-only
  paper is its title alone.
- **Caps and machines** are as for embedding: `--max-tasks`, `--max-vm-hours`, one active job
  per run, the image lock, retries after preemption only, and the `OKP_EMBED_*` settings.
- **Checks before any write:** each task checks its written file before uploading it.
  - **Columns:** exactly the `ok-arch-v2` columns and types.
  - **Order:** corpus IDs in order and inside the shard.
  - **Provenance:** on every row, with the classifier, weights and calibration that its input
    kind maps to.
  - **Probabilities:** in [0, 1] and summing to 1 per tag.
  - **Decisions:** both rules give 0 to 2, at least one main and `non_research` alone (as
    main; never as minor).
  - **Tokens:** `n_tokens` from 1 to the classifier's limit, and `truncated` only at it.
  - **Derived columns:** `main_tags`, `minor_tags`, `confidence` and `unsure` as derived from
    the probabilities.
  - **Counts:** those of the input receipt.

  A failed check writes neither the tags nor the receipt. The tags are then uploaded only if
  no tags object is there yet (see two attempts above).
- **Receipt:**
  - the corpus release and the input receipt's releases, and the bundle generations;
  - `created_at`;
  - per classifier: rows, unsure rows, and main tags by both rules;
  - timings with the bundle downloads and model loads, papers per second per text source, GPU
    use and the retry attempt;
  - the task process's peak host memory (`host_memory_max_mib`). `tag-report` gives the highest of
    the selected shards, with the highest GPU memory and the slowest task.

## Output: `ok-arch-v2`

`embeddings/<run>/tags/shard-NNNNNN.parquet`, one row per paper with a title, in corpus ID
order:

| Column | Type | Content |
|---|---|---|
| `corpusid` | uint64 | |
| `tag_run` | string | `archetype-v05-r1` |
| `corpus_release` | string | `ok-corpus-2026-12-08` |
| `text_source` | string | `s2_abstract`, `openalex_abstract` or `title_only` |
| `input_kind` | string | `title_abstract` or `title_only` |
| `abstract_source` | string, null | `s2`, `openalex` or null |
| `classifier_id` | string | the classifier that tagged this row |
| `weights_sha256` | string | sha256 of its weights file |
| `calibration_sha256` | string | sha256 of its calibration fields |
| `n_tokens`, `truncated` | int32, bool | at most the classifier's token limit |
| `probs` | 27 × float32 | p(none), p(minor), p(main) per tag, in the metadata's `tags` order, calibrated |
| `tags_argmax` | 9 × int8 | 0 none, 1 minor, 2 main by argmax, `non_research` alone, at least one main |
| `tags_tuned` | 9 × int8 | the same by the per-tag thresholds |
| `main_tags`, `minor_tags` | list of string | tag names from `tags_argmax` |
| `confidence` | float32 | the lowest p(main) among the `tags_argmax` main tags |
| `unsure` | bool | `input_kind = title_only` and `confidence < 0.9` |
| `created_at` | timestamp (ms, UTC) | when the shard was tagged; the same for the whole shard |

- **Unsure cut-off:** 0.9 for now. `confidence` and all 27 probabilities are on every row, so
  another cut-off is a filter on `confidence` and needs no classifier rerun.
- **Decision rule:** the v0.5 reports recommend `tags_argmax`. `tags_tuned` is kept beside
  it, so either rule works without a rerun.
- **Metadata:** the Parquet key-value metadata repeats the run, config sha256, corpus release,
  input run and created time. It also gives the classifiers as JSON (id, input kind, weights
  and calibration sha256), the base model and revision, the tags and classes, and both rules.
- **Loading into ClickHouse:** this is a separate, proposed step. It goes to a new
  append-only table `paper_archetypes`, ordered by `(tag_run, corpusid)`, and no existing table
  changes.

## Running a tag run

Prerequisites outside the code:

- **Write grant:** `openknowledge-embed` needs `objectUser` on `embeddings/<run>/tags/`.
  - Infra's `embed.tf` grants only `embeddings/<run>/vectors/` of embedding runs today, so a
    tag run needs an entry there first. Without it, tasks spend their GPU time and fail with a
    403 on upload.
  - Reads of the inputs and the bundles are covered by the existing `objectViewer` on
    `embeddings/`.
- **Bundles:** uploaded to `embeddings/<run>/model/<classifier id>/` with the file names the
  config pins.
- **Images:** `tag` runs on the control VM, so its `pipelines` pin must include these
  commands. Tasks run the `pipelines-gpu` digest given once with `--image-digest`.
- **Task time limit:** the caps below assume a limit of 1,200 s per task, the Granite
  ledger's, so pass `-e OKP_EMBED_BATCH_MAX_RUN_SECONDS=1200` to `docker compose exec` with
  each `tag`. The worst case of a task is 3 attempts × (limit + 0.1 h): 1.3 VM-hours at
  1,200 s. With the default of 2,700 s it is 2.55 VM-hours, so `tag` refuses all three commands
  (2.55 above 1.3, 30.6 above 16, about 842 above 430); nothing is submitted.

```sh
# Each as: sudo docker compose -f /opt/openknowledge/control/compose.yaml exec -T \
#   -e OKP_EMBED_BATCH_MAX_RUN_SECONDS=1200 pipelines okp embeddings …
# 1. One task: the GPU path, the bundles and the write grant.
okp embeddings tag --run archetype-v05-r1 --shards 15 --image-digest sha256:<pipelines-gpu> --max-tasks 1 --max-vm-hours 1.3
okp embeddings tag-report --run archetype-v05-r1 --shards 15 --name l4-test --job <job name>
okp embeddings tag-validate --run archetype-v05-r1 --shards 15 --name l4-test
# 2. The pilot, with the full run's settings: the other 12 pilot shards, 8 tasks at once.
okp embeddings tag --run archetype-v05-r1 --shards pilot --parallelism 8 --max-tasks 12 --max-vm-hours 16
okp embeddings tag-report --run archetype-v05-r1 --shards pilot --name pilot --job <job name>
okp embeddings tag-validate --run archetype-v05-r1 --shards pilot --name pilot
# 3. The rest, one range after another. Check the first one's placement before the next.
okp embeddings tag --run archetype-v05-r1 --shards <range> --parallelism 8 --max-tasks 330 --max-vm-hours 430
okp embeddings tag-validate --run archetype-v05-r1 --shards all --name all
```

**After the pilot,** before the first range:

- **Same settings:** the pilot must run with the full run's `--parallelism`, machine type and
  `OKP_EMBED_BATCH_*` settings. One task alone shows no effect of tasks running side by side.
- **Host memory:** each task may use 10 GiB (`memoryMib` 10240), and what a tag task needs has not
  been measured yet. Compare `host_memory_max_mib` in the pilot's report with that limit. It is
  the task process's resident peak, so the container's own total may be higher. A task killed for
  memory (exit code 137) writes no receipt and is not retried, so also check the report's job
  table for failed tasks.
- **Time limit:** at least 1.5 times the slowest task (`wall_seconds_max`), so with 1,200 s no
  task may take more than 800 s.
- **GPU memory:** `gpu_memory_max_mib`, against the L4's 24 GB.

**Placement,** in the pilot and again in the first range, read-only and while tasks are running:

```sh
gcloud batch jobs describe <job name>  # taskCountPerNode 1, computeResource 3000 / 10240, parallelism 8
gcloud batch tasks list --job <job name> --filter="status.state=RUNNING"
gcloud compute instances list --filter="labels.okp-run=archetype-v05-r1 AND status=RUNNING"
```

- `parallelism` counts tasks, not VMs. At one task per VM there must be at least as many running
  VMs as running tasks, so up to 8 of each. Fewer VMs than tasks means that tasks share a VM.
- If anything differs from the plan, submit no further range until it is explained.
