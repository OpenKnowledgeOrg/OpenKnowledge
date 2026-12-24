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

# Tag runs

`okp embeddings tag | tag-shard | tag-report | tag-validate` give every paper archetype tags
with our fine-tuned classifier, on the same Cloud Batch GPUs, from the text an embedding run
already exported. The first is `archetype-v05-s20261120`: the v0.5 Ettin-68M classifier, 9 tags
(a0.4), the single seed 20261120 with its own calibration, reading `granite-r2-v1`'s inputs.
Its config lives in the code (`openknowledge_core.embedding_runs.models`); its sha256 is in
every document the run writes, and a changed config needs a new run.

- **Inputs:** `embeddings/<input run>/plan.json` and `inputs/`, held to the input run's config.
  The shards, the pilot and `--shards` are the input run's. A shard whose exported text is gone
  cannot be tagged: run the input run's `cleanup-inputs` only after `tag-validate --shards all
  --name all` has passed here.
- **Model:** a bundle (`ok-archetype-model-v1`) under `embeddings/<run>/model/`: `meta.json`
  (temperatures and thresholds), one state dict, and the base encoder's `config.json` and
  tokenizer files under `base/`. The config pins each file's sha256 and size and the
  calibration's sha256; the first `tag` job records each file's generation in `run.json`, and
  tasks read exactly those generations and check the sha256 before loading. The bundle is
  uploaded once by hand; the image carries no weights for it.
- **Text:** the input's cleaned title and abstract as a tokenizer pair, the abstract truncated
  to 512 tokens (both, for the rare title too long alone), as the classifier was trained. A
  title-only paper is its title alone, with the title-only temperature and thresholds.
- **Steps:** as embedding, with the same caps (`--max-tasks`, `--max-vm-hours`, one active job
  per run), machines, retries after preemption only, image lock and `OKP_EMBED_*` settings.
  Each task checks its tags before it writes anything: corpus IDs in order and in the shard,
  consistent provenance, probabilities in [0, 1] that sum to 1 per tag, decisions 0 to 2 with
  at least one main and `non_research` alone, the run's model and calibration on every row,
  and the counts of the input receipt. A failed check writes neither file.
- **Receipt:** the check (main tags per text source by both rules, `non_research` papers,
  the largest probability-sum error), the bundle generations, the timings with the bundle
  download and model load, papers per second per text source, GPU use and the retry attempt.

## Output: `ok-arch-v2`

`embeddings/<run>/tags/shard-NNNNNN.parquet`, one row per paper with a title:

| Column | Type |
|---|---|
| `corpusid` | uint64, ascending |
| `text_source`, `input_kind`, `abstract_source` | as in `ok-emb-v1` |
| `n_tokens` | int32, at most 512 |
| `truncated` | bool |
| `probs` | fixed-size list of 27 float32: per tag in the metadata's `tags` order, p(none), p(minor), p(main), calibrated |
| `tags` | fixed-size list of 9 int8, 0 none, 1 minor, 2 main: the per-tag thresholds |
| `tags_argmax` | the same by argmax, with the same `non_research` and one-main rules |
| `model` | the bundle's name, `v05_production_seed20261120` |
| `calibration_sha256` | the sha256 of the bundle's calibration fields |

The metadata names the schema, run, config sha256, input run, base model and revision, tags
and classes. The benchmark recommends `tags_argmax` for v0.5; both are kept, so either rule
can be used without a rerun.

## Running a tag run

Prerequisites outside the code:

- **Write grant:** `openknowledge-embed` needs `objectUser` on `embeddings/<run>/tags/`. Infra's
  `embed.tf` grants only `embeddings/<run>/vectors/` of embedding runs today, so a tag run needs
  an entry there first, or its tasks spend their GPU time and fail with a 403 on upload. Reads
  of the inputs and the bundle are covered by the existing `objectViewer` on `embeddings/`.
- **Bundle:** uploaded to `embeddings/<run>/model/` with the file names the config pins.
- **Images:** `tag` runs on the control VM, so its `pipelines` pin must include these commands;
  tasks run the `pipelines-gpu` digest given once with `--image-digest`.

```sh
okp embeddings tag --run archetype-v05-s20261120 --shards 15 --image-digest sha256:<pipelines-gpu> --max-tasks 1 --max-vm-hours 1.3
okp embeddings tag-report --run archetype-v05-s20261120 --shards 15 --name l4-test --job <job name>
okp embeddings tag-validate --run archetype-v05-s20261120 --shards 15 --name l4-test
okp embeddings tag --run archetype-v05-s20261120 --shards <range> --parallelism 8 --max-tasks 330 --max-vm-hours 430
okp embeddings tag-validate --run archetype-v05-s20261120 --shards all --name all
```
