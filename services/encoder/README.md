# Private query encoder

Build from the repository root with `docker build -f services/encoder/Dockerfile .`.
The image includes the pinned Granite R2 weights. Start with **2 vCPU, 2 GiB**,
`OMP_NUM_THREADS=2`, scale to zero and a TCP startup probe on port 8080 with at least
60 seconds of startup budget. Use concurrency 1. Configure the shared caller checks
with `OK_SEARCH_AUTH=cloud_run`, `OK_SEARCH_AUDIENCE` set to the encoder origin and
`OK_SEARCH_CALLER_IDS` containing the search service identity.

Enable with `OK_TOPIC_RERANK=true` on search only after setting `OK_ENCODER_URL`,
`OK_VECTORS_URL`, `OK_VECTORS_USER`, `OK_VECTORS_PASSWORD` and, for a private CA,
`OK_VECTORS_CA_PEM`. Grant SELECT on `openknowledge.paper_vectors` and pin `readonly=1` and
`cancel_http_readonly_queries_on_client_close=1` in the reader profile. Limit
execution time, memory and concurrent reads there too.
For local bearer auth, match search's `OK_ENCODER_TOKEN` to the encoder's `OK_SEARCH_TOKEN`.
The private `X-OK-Search-Order` header and request log distinguish `granite_rrf` from
keyword order, including warm-up and timeout fallbacks. `keyword_title` means the
first keyword hit's title contains every query term, so the keyword order stays unchanged.

Search starts one background warm-up at startup and after an encoder failure.
Request-based CPU can pause that work between calls. While warming, searches
keep keyword order. The next topic retries a failed or stalled warm-up after at
most 60 seconds. One search process remembers up to 256 page orders. Keyword
fallbacks during warm-up or failures expire after 60 seconds even if the query
stays popular. Other orders expire 15 minutes after the last page. Expiry,
restarts, eviction or multiple instances can change the order between pages.
