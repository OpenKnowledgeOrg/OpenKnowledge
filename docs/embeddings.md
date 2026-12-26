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
  - **Tasks:** Spot `g2-standard-4` (one L4), `maxRunDuration` 2,700 s, two retries after a
    preemption only (exit code 50001), no external IP. The job and its VMs are labelled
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
- `cleanup-inputs` deletes the exported text once a validation named `all` has passed for
  every shard. It keeps the receipts; reports and validation read only those.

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
okp embeddings cleanup-inputs --run granite-r2-v1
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
