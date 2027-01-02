# Semantic search and vector retrieval (OK-103)

Keep BM25 live. Treat the choice of serving engine separately from the evidence
needed to change ranking. The January 2027 experiments used frozen paper data.
No production vector generation was published.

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

### Query-embedding service architecture and ownership
`ok-search` currently runs on Cloud Run with `cpu = 1`, `memory = 512Mi`, `min_instance_count = 0`,
and a minimal image (`services/alpha.Dockerfile --target search`, no `torch` or model weights).

Embedding Granite R2 (149M parameters, ~298 MB fp16 / ~596 MB fp32 weights, ~0.8–1.2 GiB runtime
RSS in PyTorch CPU) directly inside `ok-search` would:
- Exceed its `512Mi` memory limit (requiring 2 GiB + 2 vCPU),
- Inflate the `ok-search` image by ~1+ GB and slow scale-to-zero cold starts for all lexical and
  identifier searches.

**Recommended ownership and placement:**
- Keep `ok-search` lightweight and lexical-first with graceful fallback to BM25 on timeout or error.
- Put query encoding behind a dedicated internal service (`ok-embed`) that enforces pinned revision
  `47ea694b`, `weights_sha256`, CLS pooling, and `clean_text`/`render` parity:
  - **Stage-2 only (no Qdrant VM):** small internal Cloud Run service (`2 vCPU`, `1.5–2 GiB`,
    scale-to-zero outside study windows) or ONNX Runtime export verified against `TransformerEncoder`
    (max cosine drift `< 1e-5`; never use community ONNX builds that apply mean pooling).
  - **With Qdrant VM:** co-locate `ok-embed` as a local container on the Qdrant VM ($0 extra VM,
    zero cold start, single VPC hop).

### Stop-gate before touching `services/search/`
Stage-2 rescoring is only proposed for `ok-search` if a variant passes all checks on captured real
data (including human-verified topic judgments):
1. English topic `nDCG@10` improves by at least `+0.03` over the BM25 baseline.
2. Known-item `hit@1` drops by at most `0.02`, and non-English (German) `nDCG@10` drops by at most `0.05`.
3. Stage-2 p95 latency overhead (`encode + citation + vector_fetch + rescore`) stays `<= 300 ms`
   and total p95 stays `<= 1200 ms`.
4. Rankings are deterministic across repeated runs.

### Ranking results on 2 January 2027

Reranking failed the launch criteria. Of 60 queries, 30 sought known items and 30 were topics. Only 20 English and
two German topics had grades. Adding citation neighbours improved judged English
candidate recall from 43.9% to 59.5%. English nDCG@10 fell from .358 for BM25 to
.277 for raw fusion with citations and .280 for centered fusion with citations.
Known first hits fell from 15/30 to 13/30 and 11/30. Estimated total p95 rose from
2.93 s to 4.48 and 4.51 s. These sum measured components per query and exclude
service transport. CPU encoding alone took 40 ms p95.

Ungraded English results increased from 113 to 152 of 200. Exact raw and centered
retrieval shared 271/300 topic slots on the 10M sample. Judge the pooled candidates
before choosing a transform. The in-sample unrelated p90 and related p95 were
.861/.927 raw and .566/.767 centered for query–paper pairs, .729/.931 and
.145/.782 for paper–paper pairs. Validate on new pairs before enabling semantic scoring.

### Building a frozen generation

Apply ClickHouse migration 00059 before enabling the manual Prefect flows. Include
00058 (paper archetypes, #199) in that rollout or an earlier one. If 00059 goes first,
renumber the unapplied archetype migration above the applied maximum before rollout.
Goose rejects missing lower versions. Keep paper ingestion paused during a build.
A changed release or block requires a new generation and fresh metadata exports.

Set `OKP_VECTOR_MIN_EXPECTED_PAPERS` to the minimum acceptable count. Submission checks source
vectors and publication checks loaded points after skips. Set
`OKP_VECTOR_VALIDATION_REPORT_KEY` to the passed run report in `OKP_VECTOR_CURATED_BUCKET`.
Before each submission, set `OKP_VECTOR_TARGET_FREE_BYTES` from the Qdrant data volume and
`OKP_VECTOR_REQUIRED_FREE_BYTES` for the remaining build and merges. Allow for any retained
collection. The control VM cannot measure remote free space.

- `okp vector submit` exports missing metadata shards, prepares Qdrant and queues fp16 loads
  from GCS. Rerun after interrupted jobs finish. Workers need read access to the plan, metadata, vectors,
  any mean and shard receipts, plus create-only access for new receipts. Verify that a missing
  receipt returns 404. Set `OKP_QDRANT_URL` to the private HTTPS loader endpoint on port 8443.
  Set `OKP_QDRANT_CA_CERT` on control to the PEM root and
  `OKP_VECTOR_BATCH_QDRANT_CA_CERT_SECRET` to its pinned Secret Manager version for workers.
  Centered builds need `OKP_VECTOR_CORPUS_MEAN_PATH` on control and the
  same artifact at `OKP_VECTOR_CORPUS_MEAN_KEY` in GCS, pinned by `OKP_VECTOR_CORPUS_MEAN_SHA256`.
- After Batch finishes, `okp vector finalize --collection <name>` checks coverage, enables
  indexing, probes retrieval and publishes the alias. Use `--take-snapshot` only with space
  for a full node-local copy. Restore a lost collection before reusing its receipts.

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
from the small in-memory test. The pilot used Qdrant directly. The current loader
defaults to float16 originals and pinned 1.5-bit binary codes without memory
tiers. It supports TurboQuant up to 2 bits. Adopting the tested 4-bit profile
requires changing the contract, settings and adapter, testing them and building
a fresh generation. Do not apply the 4-bit disk estimates to float16 originals.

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

### Cost and recovery

- Qdrant occupied 16.8 GB settled and at least 26.6 GB during optimization.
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
  about 853 GiB, or $17/month at $0.02/GiB before compute and requests.
  Cloud Monitoring counted 183 and 65 successful object reads per search at
  the two cache sizes, including startup. At [Standard Class B rates](https://cloud.google.com/storage/pricing)
  that adds about $73 or $26 per million searches at the observed rates.
  The number and size of partitions read will change with corpus size.
- Using the [64 GiB](https://vmprices.com/gcp/e2-highmem-8/) and
  [128 GiB](https://vmprices.com/gcp/e2-highmem-16/) E2 list prices and
  $0.187/GiB-month for pd-ssd gives roughly $393 or $683/month for Qdrant
  with one external snapshot. Equivalent always-on reader compute and GCS
  storage would cost around $309 or $599/month before requests. These are
  estimates. The pilot ran on N2 hardware.

## 3. Before a full build

1. Settle raw versus centered ranking on comparable judgments. Validate cosine
   references separately before enabling semantic scoring.
2. Select a serving profile with enough memory, disk, recovery space and measured
   headroom for traffic. Scaling the memory cap alone cannot predict the cost
   of a larger graph or how many partitions a 242M search must probe.
3. Start with year, abstract presence, citation count and open access. Adding
   field and archetype later is acceptable. Plan a single rebuild with their
   payload indexes created before HNSW construction, then verify and publish
   the new generation.
