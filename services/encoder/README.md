# Private query encoder

Build from the repository root with `docker build -f services/encoder/Dockerfile .`.
The image includes the pinned Granite R2 weights. Start with **2 vCPU, 2 GiB**,
`OMP_NUM_THREADS=2`, scale to zero and a TCP startup probe on port 8080 with at least
60 seconds of startup budget. Use concurrency 1. Configure the shared caller checks
with `OK_SEARCH_AUTH=cloud_run`, `OK_SEARCH_AUDIENCE` set to the encoder origin and
`OK_SEARCH_CALLER_IDS` containing the search service identity.

Enable with `OK_TOPIC_RERANK=true` on search only after setting `OK_ENCODER_URL`,
`OK_VECTORS_URL`, `OK_VECTORS_USER`, `OK_VECTORS_PASSWORD` and, for a private CA,
`OK_VECTORS_CA_PEM`. The reader needs SELECT on `openknowledge.paper_vectors`.
For local bearer auth, match search's `OK_ENCODER_TOKEN` to the encoder's `OK_SEARCH_TOKEN`.
The private `X-OK-Search-Order` header and request log distinguish `granite_rrf` from
keyword order, including warm-up and timeout fallbacks.

A two-CPU trial of ONNX Runtime cut container-to-vector time from 13.9 to 7.5 s
(maximum unit-vector component difference 4.5e-7). Both exceed the 500 ms budget,
so the service uses the existing locked Torch encoder.
