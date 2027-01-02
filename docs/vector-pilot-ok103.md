# Semantic search and vector retrieval (OK-103)

Keep BM25 live. Treat the choice of serving engine separately from the evidence
needed to change ranking. The January 2027 experiments used frozen paper data.
No production vector generation was published.

Topic reranking (#251, #257) can only reorder the first 100 keyword hits.
A global index could also find papers that describe the same method in different
words. For topic searches, we propose combining BM25 and raw, unit-normalized
Granite neighbours with reciprocal rank fusion. Keep known-paper searches lexical.
The loader does not change search or establish that global retrieval improves relevance.

## 1. Workstream A: Bounded Granite Stage-2 Rescoring

### Benchmark design
The offline evaluation harness lives in `tests/search_quality/semantic.py` (invoked via
`python -m tests.search_quality semantic-synthetic` or `semantic-eval <pools.jsonl>`).
For centered ranking and calibration, append the same independently sampled `.npy` mean and
the SHA-256 of its little-endian float32 values to `semantic-eval`. Without them replay is raw only.

- **Model parity:** `GRANITE_R2_V1` (`ibm-granite/granite-embedding-english-r2`, revision
  `47ea694b257b703fee9253d75c2b1f2985180498`, CLS pooling, `collapse-whitespace-strip` cleaning,
  verified `weights_sha256`).
- **Candidate sets:**
  - Lexical baseline: live `ok-search` BM25 top-500 (`services.search.query.build_query`).
  - Citation expansion: BM25 top-500 plus up to 200 bounded 1-hop citation neighbours from
    ClickHouse (`citation_edges_out` + `citation_edges_in` filtered through `papers_slim`).
- **Vector fetch & centering:** `ClickHousePaperVectors` (`paper_vectors`, 242,155,097 rows,
  `index_granularity = 16`) returns `int8` + `scale`, dequantized and L2-normalized.
  Corpus centering subtracts the corpus mean `mu` (estimated from a 50k uniform sample of
  `paper_vectors`) from both query and candidate unit vectors and re-normalizes.
- **Variants compared:** `bm25`, `cosine_raw`, `cosine_centered`, `rrf_raw`, `rrf_centered`,
  `rrf_raw_cit`, `rrf_centered_cit`.
- **Reported metrics:** `nDCG@10`, `P@10`, `grade@10`, `hit@1`, `hit@10`, `mrr@10`, candidate
  recall, `title_only` share in top-10, non-English (German) query slice, and p50/p95 latency
  broken down by query encoding, BM25, citation expansion, ClickHouse vector fetch, and rescoring.
- **Concrete ranking & calibration deliverables:**
  1. Settle **raw vs. corpus-centered** Granite R2 vectors on real topic queries (`BM25 + Granite RRF`
     vs. `BM25` alone, and `BM25 top-500 + citation neighbours` rescoring vs. global ANN).
  2. Measure empirical Granite R2 **`CosineReference(floor, ceiling)`** for **both** `query_paper`
     and `paper_paper` pairs (in raw and corpus-centered modes) so
     `services/graph/scoring/signals.py` (`RelevanceSignalProvider` in `OK-Score`) can activate
     semantic relevance instead of abstaining.

### Stop-gate before touching `services/search/`
Stage-2 rescoring is only proposed for `ok-search` if a variant passes all checks on captured real
data (including human-verified topic judgments):
1. English topic `nDCG@10` improves by at least `+0.03` over the BM25 baseline.
2. Known-item `hit@1` drops by at most `0.02`, and non-English (German) `nDCG@10` drops by at most `0.05`.
3. Stage-2 p95 latency overhead (`encode + citation + vector_fetch + rescore`) stays `<= 300 ms`
   and total p95 stays `<= 1200 ms`.
4. Rankings are deterministic across repeated runs.

### 2027-01-02 Addendum — corrected ranking results

The initial English comparison was biased. Across 20 topics we counted ungraded
results as irrelevant, affecting 152 of 200 raw fusion results with citations
and 113 of 200 BM25 results. Discard that comparison.

Two blind model judges filled the 91 missing grades for **eight English topics**.
They agreed exactly on 105 of 115 pairs including 24 cross-checks. On those
eight topics, nDCG@10 rose from .735 for BM25 to .954 for raw Granite fusion
with citations, improving seven topics. Without citations it reached .950.
Centered fusion reached .965. The small model-judged sample cannot settle
the transform or establish a gain for other languages.

Keep known-item searches lexical. First hits fell from 15/30 to 13/30 with raw
fusion and 11/30 with centering. Partial titles fell from 3/6 to 1/6 and 0/6.
The original 60-query replay estimated p95 at 2.93 s for BM25 and 4.48 s for
raw fusion with citations, summing components per query before service transport.
Topic-only reranking and its encoder are separate work. This loader leaves
search unchanged.

Global nearest-neighbour retrieval also supports similarity and clustering.
Only 43 of 300 exact raw topic hits from the 10M sample occurred in the
corresponding full-corpus BM25 top 500. Citation expansion added none of the
other hits. The populations differ, so this measures overlap only.

Raw and centered retrieval shared 271/300 topic hits. In-sample unrelated p90
and related p95 were .861/.927 raw and .566/.767 centered for query–paper
pairs, .729/.931 and .145/.782 for paper–paper pairs. Validate on new pairs
before enabling semantic scoring.

### Building a frozen generation

Merge #199 first. Obtain corpus migration approval and apply ClickHouse 00058
(paper archetypes) before 00059 (vector receipts). Goose rejects missing lower
versions. Enable the manual Prefect flows only after 00059 is applied.
Keep paper ingestion paused during a build.
A changed release or block requires a new generation and fresh metadata exports.

The loader can request the pilot's pinned 1.5-bit storage profile using
Qdrant memory tiers (1.20+, tested directly on 1.21.0). Set all six values
on control for submit, finalize, inspect and snapshot. Batch workers
read the pinned contract from `plan.json`. Standalone metadata export only
needs the source settings.

```dotenv
OKP_VECTOR_DATATYPE=turbo8
OKP_VECTOR_QUANTIZATION_MODE=turbo
OKP_VECTOR_QUANTIZATION_BITS=1.5bit
OKP_VECTOR_QUANTIZATION_ALWAYS_RAM=true
OKP_VECTOR_USE_MEMORY_TIERS=true
OKP_VECTOR_ID_TRACKER_MEMORY=cached
```

The ID tracker override is optional and changes the generation fingerprint.
Omitting it leaves placement to Qdrant. The loader uses default segment
tuning and indexes `is_open_access` as well. The retriever
defaults to 4× oversampling and does not specify `hnsw_ef`. The pilot used
the Qdrant API directly with a cached ID tracker. To reproduce its search
settings, set `OKP_QDRANT_HNSW_EF=320` and `OKP_QDRANT_RESCORE_OVERSAMPLING=16`
in the query process. Open `bootstrap.open_vector_retriever(QdrantVectorSettings(),
contract=VectorContract.from_dict(plan.contract), target=plan.collection)` as an
async context with the verified raw generation plan. Reuse it across queries.
These options affect similarity search and recommendations without rebuilding
the index. This does not enable semantic search in `ok-search`.

Set `OKP_VECTOR_MIN_EXPECTED_PAPERS` to the minimum acceptable count. Submission checks source
vectors and publication checks loaded points after skips. Set
`OKP_VECTOR_VALIDATION_REPORT_KEY` to the passed run report in `OKP_VECTOR_CURATED_BUCKET`.
For submit and finalize, set `OKP_VECTOR_BATCH_ZONE` to the builder's exact zone
within `OKP_BATCH_REGION`. All vector tasks, including retries, are restricted to
that zone. Verify it against the builder before submitting.
Before each submission, set `OKP_VECTOR_TARGET_FREE_BYTES` from the Qdrant data volume and
`OKP_VECTOR_REQUIRED_FREE_BYTES` for the remaining build and merges. Allow for any retained
collection. The control VM cannot measure remote free space.

- Run `okp vector submit --only-shard N` with an input shard ID from the validation report.
  It pins the full plan, checks all receipts and exports missing metadata only for N.
  On a fresh build, check the receipt and compare its `upserted` with the exact count
  from `okp vector inspect --collection <name>`. Repeating the command with a receipt
  returns `shard_complete` while other shards remain. A missing receipt requeues N.
  Only an explicit submission without the flag queues the remaining shards.
- `okp vector submit` exports missing metadata shards, prepares Qdrant and queues fp16 loads
  from GCS. Rerun after interrupted jobs finish. Workers need read access to the plan, metadata, vectors,
  any mean and shard receipts, plus create-only access for new receipts. Verify that a missing
  receipt returns 404. Set `OKP_QDRANT_URL` to the private HTTPS loader endpoint on port 8443.
  Set `OKP_QDRANT_CA_CERT` on control to the PEM root and
  `OKP_VECTOR_BATCH_QDRANT_CA_CERT_SECRET` to its pinned Secret Manager version for workers.
  For centered builds, set `OKP_VECTOR_TRANSFORM_MODE=corpus_centered` and
  `OKP_VECTOR_CORPUS_MEAN_PATH` on control. Provide the
  same artifact at `OKP_VECTOR_CORPUS_MEAN_KEY` in GCS, pinned by `OKP_VECTOR_CORPUS_MEAN_SHA256`.
- After Batch finishes, `okp vector finalize --collection <name>` checks coverage, enables
  indexing, probes retrieval and publishes the alias. Use `--take-snapshot` only with space
  for a full node-local copy. Restore a lost collection before reusing its receipts.
  Finalizing on a separate builder publishes the alias only there. Restoring to
  the serving node, verifying the generation and switching its alias are separate
  steps outside this loader. That transfer has not been tested at full scale.

## 2. Serving choice and measurements

### Why keep a separate service?

[Qdrant](https://qdrant.tech/documentation/manage-data/collections/) gives search
workers a common cache and one published collection behind an atomic alias.
The service can scale independently of the API, but indexing on the same node
competes with searches. It adds a network dependency and a VM to patch, monitor
and recover. One node has no failover.
Publication still needs space for a new generation or a separate builder.

[LanceDB Embedded](https://docs.lancedb.com/oss/v0-42-0/basics/lancedb-embedded)
runs in the caller and can read the same versioned files from GCS across processes.
Each process budgets its own cache and compute. A shared LanceDB reader service
could also isolate resources and share a cache. We would own its admission,
health checks and version management. We tested one reader process.
Compare the cost of serving queries as well as storage.

### What changed between tests

The 10M pilots scaled 32 and 64 GiB by 10M / 242,155,097, giving serving caps
of 1.32 and 2.64 GiB. The three original searches used all papers, publication
year ≥2021 and papers with abstracts. Recall means overlap with the exact ten
nearest vectors. It does not measure relevance to a reader.

- On 10M papers with local NVMe, 2-bit LanceDB at the smaller cap and 4-bit
  LanceDB at the larger cap reached 95% recall@10 and stayed below 300 ms p95
  for all three scenarios. Pinned 1.5-bit Qdrant at the larger cap averaged
  92.8% recall at 31 ms pooled warm p95 with ef 320 and 16× rescoring. It met
  the recall target with ef 1280 and 128× rescoring in our sweep. Its first
  recent-paper pass took 339 ms p95. Pinned 1-bit ran out of memory counting
  points at the smaller cap, including a retry with 256 MiB extra.
- With 46,249 RAM-resident papers, four clients and 316 queries, Qdrant 4-bit
  with pinned codes, float32 originals and 2× rescoring achieved 98.8% recall
  and 5.3 ms p95. LanceDB 7-bit without refinement achieved 96.5% and 3.9 ms.
  A separate local object-store trace
  averaged 276 requests per query for 2-bit with 32× refinement and 1.25 for
  7-bit without refinement. The trace used 40 unfiltered queries and a warm
  index. It motivated the cloud test.

### Real storage, 2 January 2027

**Prefer Qdrant for the shared service.** The existing loader, publication checks
and recovery path reduce integration work. Neither deployment should be sized
from the small in-memory test. The pilot used Qdrant directly. The loader
requires explicit storage settings and supports TurboQuant up to 2 bits.
Adopting the tested 4-bit profile requires changes to the contract, settings
and adapter, tests and a fresh generation. Do not apply the 4-bit disk estimates to float16 originals.

On x86 in europe-west4 we reused the Arm NVMe pilot’s 10M raw Granite vectors
from 123 frozen shards (seed 103). We added 30 held-out paper vectors to the
60 existing text queries and a fourth filter for recent papers without abstracts
(3.76% of rows). Each pass shuffled 360 requests. First pass after restart,
one repeat and four concurrent clients used the same queries. Each reader
had eight logical CPUs. Qdrant ran over localhost HTTP with its client outside
the memory limit. LanceDB ran in process, on separate cores from the graph build.

- Qdrant 1.21.0 used a dedicated 500 GiB zonal pd-ssd, four shards, cold HNSW
  (M 16, ef_construct 100), cached 4-bit codes, turbo8 originals, ef 128 and
  4× rescoring. Year, abstract presence and citation count were indexed before
  graph construction. Open access, field and archetype were unavailable.
- LanceDB 0.42.1 read from regional GCS Standard with 7-bit IVF_RQ, 4,096
  partitions, no refinement and 160 probes unless specified. The 64 and
  128 GiB equivalents used memory limits of 2.64 and 5.29 GiB and LanceDB
  index caches of 1,664 and 4,096 MiB respectively.

Each cell lists four scenarios in order — all papers, year ≥2021, with abstract,
then year ≥2021 without an abstract. The target was ≥95% recall and <300 ms p95
in every scenario. Latencies exclude query encoding and API transport.

| Engine and RAM equivalent | Recall@10 (%) | Repeat p95 (ms) |
|---|---|---|
| Qdrant 64 GiB | 96.4 / 96.7 / 91.6 / 90.9 | 837 / 440 / 693 / 227 |
| Qdrant 128 GiB | 96.4 / 96.7 / 91.6 / 90.9 | 4 / 11 / 4 / 17 |
| LanceDB 64 GiB | 96.0 / 95.8 / 95.0 / 93.6 | 782 / 817 / 780 / 808 |
| LanceDB 128 GiB | 96.0 / 95.8 / 95.0 / 93.6 | 606 / 648 / 584 / 638 |
| LanceDB 64 GiB, 48 probes | 92.9 / 91.4 / 89.6 / 87.1 | 252 / 312 / 255 / 302 |

No profile passed every scenario. At the 128 GiB equivalent Qdrant had 77 ms
pooled p95 on the first pass and 27 ms with four clients repeating the queries.
The repeats recorded no SSD reads. At 64 GiB those figures were 926 and 974 ms.
A separate four-client first pass at 128 GiB with ef 320 and 16× rescoring
raised recall to 98.1 / 98.3 / 94.9 / 94.9%, but pooled p95 reached 926 ms.
Giving credit for ties at rank ten raised standard Qdrant recall from 93.9%
to 94.8% overall. Filtered recall still fell short.

### Pinned 1.5-bit follow-up on persistent SSD

We repeated the 10M test with the 64 GiB-equivalent serving cap and the same
360 exact top tens. Each client count started after a restart and cache reset.
Each pass interleaved all four scenarios. Recent means publication year ≥2021.

| p95 (ms) | All | Recent | With abstract | Recent without abstract |
|---|---:|---:|---:|---:|
| 1 client, first | 233 | 205 | 236 | 201 |
| 1 client, repeat | 234 | 180 | 235 | 182 |
| 4 clients, first | 495 | 567 | 509 | 863 |
| 4 clients, repeat | 441 | 573 | 409 | 663 |

**The pilot failed its predeclared test.** Every combination required p95
below 300 ms and strict recall@10 of at least 90% (95% for a strong pass).
Six of 16 met both. In column order, recall was 94.67%, 92.33%, 94.33% and
89.67% in every pass. For recent papers without abstracts the index returned
807 of 900 exact hits (90.22% crediting ties). All eight four-client p95s
exceeded 300 ms, so the fallback reserved for a recall-only failure did not run.

**After the pilot, the product target for index retrieval changed to p95
under one second.** This leaves the original verdict and recall floor intact.
All 16 p95s met the new target. For the first appearance of each query after
restart with four clients, pooled p95 reached 907 ms. The highest per-filter
p99 was 1.16 s. Timings exclude query encoding, API transport and reranking.
The 64 GiB profile remains a candidate.

### Capacity and recovery

- **1.5-bit Qdrant** indexed 10M papers in 25 min 08 s including 7 min 21 s
  of upload. The 16-vCPU builder had all 64 GiB available. The serving cap
  applied only after restart, so full-scale build memory remains unknown.
  The largest observed collection size was 23.29 GB. It settled at 14.68 GB.
  Linear extrapolation gives roughly 525 GiB peak and 331 GiB settled at
  242M. Reserve the 500 GiB volume for serving. Build separately and stage
  snapshots off the serving disk. Two projected generations would not fit
  there together. Plan for a second node, more storage or downtime on rebuild.
- **4-bit Qdrant** occupied 16.8 GB settled and at least 26.6 GB during optimization.
  Linear projection gives about 379 and 599 GiB at 242M. A 500 GiB disk could
  serve the settled index but would lack room for the observed build peak or
  a full local snapshot. Use a separate builder and verify restore capacity.
  The earlier 10M NVMe snapshot restored the exact count and five ordered top
  tens. The SSD experiment tested process restarts. Allow roughly one settled
  index per staged snapshot, plus temporary restore space. The 10M optimizer
  took 31 min 32 s on 8–16 vCPUs. The four-hour finalize timeout is unverified
  at full scale. Set `OKP_VECTOR_WAIT_TIMEOUT_SECONDS` for the actual builder
  and monitor progress before retrying.
- LanceDB’s float32 table and indexes occupied 37.84 GB. That projects to
  about 853 GiB at 242M papers. Including startup, Cloud Monitoring counted
  183 and 65 successful object reads per search at the smaller and larger
  cache sizes. Partition reads may change with corpus size.

## 3. Before a full build

1. Confirm the proposed raw transform and assess the recall trade-off on recent
   papers without abstracts. Validate cosine references separately before
   enabling semantic scoring.
2. Obtain separate build and operating budget approval. Verify private TLS and
   Batch permissions on one shard, check builder capacity and rehearse restore.
   The disk check compares operator-supplied byte counts. It cannot detect a
   stale measurement or a threshold below the actual build peak.
3. Measure through the retriever with the pilot settings above. Validate end-to-end
   latency, filtered recall and relevance at full scale before serving users.
4. Start with year, abstract presence, citation count and open access. Adding
   field and archetype later is acceptable. Plan a single rebuild with their
   payload indexes created before HNSW construction, then verify and publish
   the new generation.
