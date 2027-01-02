# Semantic Search & Vector Retrieval Plan (OK-103)

This document defines the execution plan, stop-gates, sizing math, and pilot harness for:
1. **Workstream A:** Stage-2 Granite R2 rescoring over ClickHouse `paper_vectors` ($0 new VM).
2. **Workstream B:** Cheaper/slower 32 GiB Qdrant vs. 64 GiB Qdrant vs. LanceDB `IVF_RQ` 5–10M pilot.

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

## 2. Workstream B: Cheaper/Slower Qdrant vs. 64 GiB Qdrant vs. LanceDB `IVF_RQ`

### 242.16M x 768d sizing and `europe-west4` monthly cost
Computed in `tests/vector_pilot/sizing.py` (730 h/mo on-demand GCP credits):

Run `python -m tests.vector_pilot.runner` for the estimates. Compare pinned and
evictable codes, including the persistent 500 GiB SSD on both E2 memory sizes.
The sizing model excludes build time and query traffic. Measure recall, cache
pressure and filtered latency before choosing a storage profile.

### 5–10M pilot protocol and host disk constraint
- **Container memory caps (10M papers = 4.13% of 242.16M):**
  - 32 GiB equivalent: `1.32 GiB` proportional (`~1.57 GiB` with 0.25 GiB fixed process overhead).
  - 64 GiB equivalent: `2.64 GiB` proportional (`~2.89 GiB` with 0.25 GiB fixed process overhead).
  - (For 5M papers: `0.66 GiB` / `~0.91 GiB` and `1.32 GiB` / `~1.57 GiB`.)
- Use a temporary 8-vCPU Arm VM with local NVMe for the 10M pilot.
- Measure each profile against the same sample.
  1. `Recall@10` vs. exact brute-force search across 6 filter scenarios (`unfiltered`,
     `has_abstract=true`, `year >= 2021`, `field`, `archetype`, combined ~2–5% selectivity).
  2. Cold p50/p95 (after cache drop / restart) and warm p50/p95.
  3. Peak cgroup RSS, disk footprint (index + merge peak), and read IOPS/bytes.
  4. Container restart survival and shard snapshot backup/restore drill without OOM.

## 3. Pre-242M Ingestion Gate and Two-Phase Payload Plan

1. **Sole hard gate before Phase 1 242M build (Gate A — Ranking mode settled):** Workstream A
   settles **raw vs. corpus-centered** Granite R2 vectors on real topic queries (and calibrates
   `CosineReference` for `OK-Score`). Once settled, Phase 1 ingestion can proceed immediately.
2. **Phase 1 payload schema (ready today):** Index the four payload fields already available across
   the corpus: `year`, `has_abstract`, `citation_count`, `is_open_access`.
3. **Phase 2 planned rebuild (non-blocking, ~$15–$50 one-shot):** When `fields` (OK-29) and
   `archetypes` (Hub #198/#199) are finalized, run a clean one-shot rebuild + GCS snapshot
   (e.g., on a temporary `c4a-highmem-64-lssd` build VM at ~$4.87/h for ~3–10 h) and swap onto the
   serving VM.
