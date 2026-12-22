# Web API and private paper search

Build from the repository root with `docker build -f services/alpha.Dockerfile --target search .`
or use `--target app` for the web API.
Only grant read access to the papers alias. Use `POST /v1/papers` with a JSON search request
and `GET /v1/papers/{id}` for details. Requests require service authentication. Keep
credentials separate from user sessions and never enable URL or request-body logging.

## Private search

```sh
uv run --locked --only-group services uvicorn services.search.main:create_app --factory --host 127.0.0.1 --port 8101 --no-proxy-headers --no-access-log
```

- App only gets `OK_SEARCH_URL` (locally `http://127.0.0.1:8101`, HTTPS for WorkOS).
- Search alone gets `OPENSEARCH_URL`, `OPENSEARCH_USERNAME` and `OPENSEARCH_PASSWORD` with
  read-only access to the `papers` alias. For a private issuer, inject the versioned
  CA certificate bundle as `OPENSEARCH_CA_PEM`. Only the store client uses these roots.
  Hostname and certificate validation remain mandatory.
- Portable mode defaults to `OK_SEARCH_AUTH=bearer`. Both services need the same random
  `OK_SEARCH_TOKEN` of at least 32 printable ASCII characters without spaces.
- For [private Cloud Run](https://docs.cloud.google.com/run/docs/authenticating/service-to-service)
  set `OK_SEARCH_AUTH=cloud_run` and `OK_SEARCH_AUDIENCE` to the canonical HTTPS search
  service origin matching `OK_SEARCH_URL` on the app. Omit the shared token. Grant the app
  service account IAM invocation and set `OK_SEARCH_CALLER_IDS` on search to a JSON array
  of allowed numeric service-account IDs as strings. The app uses the runtime metadata server.
  Cloud Run rejects bearer mode. Search requires a nonempty caller list and an HTTPS store
  endpoint with a trusted certificate. A private subnet alone grants no access.

For internal Cloud Run ingress, IAM alone does not establish the network path. With
private-ranges-only Direct VPC egress, enable Private Google Access and resolve the
search hostname privately to the [Google private VIP](https://docs.cloud.google.com/run/docs/securing/private-networking).
Keep its HTTPS name for TLS and the audience. Test from the deployed caller and check
that both external requests and unrelated same-VPC identities fail before a store read.
Check inherited invoker and service account impersonation grants too. Route only the app
through the public HTTPS load balancer.

The physical index comes from each search hit. Only an explicit `source_release` supplies the release.

## Browser access

`OK_APP_MODE` defaults to `disabled`. Login and protected reads are denied, except for
[public search](#public-search) if that is switched on.
To serve the [web client](https://github.com/OpenKnowledgeOrg/OpenKnowledgeWeb) on the same origin,
use `web/` at the repository root locally. The `app` image target builds it in its own Node
stage from the commit pinned in `services/alpha.Dockerfile` (`ADD ...OpenKnowledgeWeb.git#<sha>`,
`npm ci --ignore-scripts`, `npm run build`) and copies only `dist` to `/app/web`. To ship a new
web version, review it and change that SHA. `search` and `graph` have no web files. Files under
`/assets/` are cached for a year, everything else is `no-store`. Never use the Pages preview
build for authenticated requests. For local development, open `http://127.0.0.1:8110/` directly and choose **Dev login**.

```sh
OK_APP_MODE=dev uv run --locked --only-group services uvicorn services.app.main:create_app --factory --host 127.0.0.1 --port 8110 --no-proxy-headers --no-access-log
```

Dev requires direct loopback HTTP with a matching numeric host and port. Do not proxy or
tunnel it. Leave app origin, WorkOS settings and allowlist unset. Search is optional and
must use a loopback IP in this mode. Keep proxy header handling disabled for dev.

For `OK_APP_MODE=workos`, set `OK_APP_ORIGIN` to the external HTTPS origin and
`OK_EDGE_SECRET` as described under [public edge](#public-edge). Terminate TLS
directly or set `FORWARDED_ALLOW_IPS` to the trusted ingress proxy addresses. The image
defaults to trusting no proxy. Preserve the Host header. Exclude raw request URLs from
load balancer and service request logs before enabling traffic, including OAuth callbacks.
Set `WORKOS_CLIENT_ID`, `WORKOS_API_KEY` and the exact `WORKOS_ISSUER` from the environment's
[AuthKit session configuration](https://workos.com/docs/authkit/sessions). Use the standard
RS256 access token with `client_id` and no custom audience. Register the app origin plus
`/api/v1/auth/callback` as the redirect URI and the origin plus `/` as the sign-out URI.
`OK_ALLOWED_USERS` is a JSON array of invited WorkOS user IDs for that issuer. Empty denies
everyone. Restart to apply changes. Email never links accounts.

Run **one app instance with one worker**. Opaque cookies refer to in-memory sessions
(maximum 1,024, eight hours). Restarts lose sessions and pending logins. On each protected
request the app rechecks account access and the active WorkOS session within the first
100 sessions. Provider outages deny reads. Logout clears local access first and sends the
browser to hosted logout even if server revocation fails. Shared transactional storage for
sessions, refresh rotation and pending logins is required before scaling out. Account
persistence, libraries and history require separate storage.

## Public search

Search is `POST /api/v1/papers` with a JSON search request, so the search text never appears in
a URL. A query string there is refused. Paper pages are `GET /api/v1/papers/{id}`.
`OK_PUBLIC_SEARCH=true` opens both without login, and `public_search` in `GET /api/v1/session`
tells the web client so. These two routes then never read a session or call WorkOS, and results
end at `PUBLIC_WINDOW` in `services/app/papers.py`. The switch is off by default, needs an
HTTPS `OK_APP_ORIGIN`, works with login `disabled` or `workos`, and is refused in `dev`.
Abstracts and TLDRs stay null there, with `text_hidden` true, until `OK_PUBLIC_ABSTRACTS=true`.
The TLS, `FORWARDED_ALLOW_IPS` and Host rules for WorkOS apply here too.

### Public edge

Every deployment, public or not, runs behind the Cloudflare proxy. A Cloudflare rule adds the
header `X-OK-Edge-Secret` to each request, overwriting what a browser sent. The app needs the
same value in `OK_EDGE_SECRET`, at least 32 printable ASCII characters without spaces, and does
not start with login or public search on without it. Every API route answers `403` if the header
is missing, repeated or wrong. Static files stay open, and `dev` refuses the setting. Changing
the secret means refused requests until the rule and the app agree again.

Cloudflare also sets `CF-Connecting-IP` to the address of the connecting client and overwrites
any value the browser sent. Search, paper pages, login start and callback answer `403` if the
header is missing, repeated or not one IP address, so the public edge comes before hosted
login. IPv6 clients are grouped by /64. Addresses stay in memory and never reach the logs.

### Limits

The limits are defined in `services/app/limits.py`: a request rate per client, slots for
running requests, and a short queue that serves waiting clients in turn. When the queue is
full, a client with at least two fewer waiting requests than the client with the most takes
the place of its newest one, which gets the `429`. Many addresses together can still fill the
queue, which only limits at the public edge can prevent.

Receiving a search body has its own slots, so slow senders never take search slots. Cloudflare
documents only the `Full` mode of [Request Body Buffering](https://developers.cloudflare.com/rules/configuration-rules/settings/#request-body-buffering)
as holding a request back until its body is complete, and that is not the default. Searches and
paper pages together run or wait with at most 25 requests per client, 48 for two clients and 64
in total. With a Cloud Run concurrency of 40, two clients can therefore fill the instance. Session
checks run before these limits and are not counted.

The limits also apply to signed-in and dev use. Every `429` carries `Retry-After` in
seconds. A request keeps its slot until the search service has answered or timed out, even if
the browser is gone. That service stops first, after `READ_SECONDS`, and closing its connection
cancels the work in OpenSearch. The limits count within one process, so they need the single
instance and worker described above.

Still open before switching this on: the public edge with its own limits and the cost of
common-word searches under load. `OK_PUBLIC_ABSTRACTS` also waits for a legal check.
Pending logins still share one table, which many addresses together can fill.

## Private graph worker

Build with `--target graph`. Only an authenticated dispatcher may post a UUID4
`job_id` as JSON to `/v1/tasks/graph`. Set `OK_GRAPH_AUDIENCE` to the HTTPS Cloud Run
origin and `OK_GRAPH_CALLER_IDS` to a JSON array containing the dispatcher's numeric
service account ID as a string. Missing credentials deny all requests.

The worker checks a pinned raw graph and computes forward SPC for at most 4,096 papers
and 20,000 citations in a child process with an empty environment. On cancellation
or a 10-second timeout, it kills and reaps the child before accepting another job.
Keep the queue paused. The default factory has no durable repository and returns
503 after authentication. Before enabling dispatch, connect a verified input
manifest and transactional lease/result store, then confirm the signed token reaches
the container intact. Never accept an unsigned forwarded identity.

For a local rehearsal, apply `services/graph/jobs.sql` once in a fresh `graph` schema
and inject `PostgresRepository` with an async SQLAlchemy engine. Each bounded task
gets a 30-second lease and at most three claims. Run the database tests with
`OK_GRAPH_TEST_SOCKET` pointing to a disposable PostgreSQL socket directory.
For the role rehearsal, use separate NOLOGIN roles `graph_owner`, `graph_app`,
`graph_worker` and `graph_dispatch`. As `graph_owner`, create the schema and apply
`jobs.sql` then `grants.sql` in one transaction. Grant each runtime login only
its matching role. The app still enforces ownership. Workers can read job inputs
and are trusted to compute correct results for live claims. Verify actual IAM
memberships and shared database permissions before rollout.
The first reservation binds a job to the configured queue project, number and
region. Sweeps with other settings never send or probe it. It completes through
its bound queue or expires.
Set statement and lock timeouts below the worker deadline. The dispatcher and
periodic runner still need wiring. Reserve a dispatch, send its stable task name
and body, then acknowledge creation or `ALREADY_EXISTS`. On uncertain delivery
retry the same name. An acknowledgement can return false after a claim or a
new reservation. Leave the newer state intact. Any generation can wake a job,
but only the current lease holder can publish.
Run `sweep_once` even when the queue stops retrying. With a separate read-only
lookup, each sweep checks one overdue acknowledgement after pending sends.
Only confirmed loss with a live lookup reservation queues a replacement for
the next sweep. Lost deliveries and expired leases share a limit of three
distinct task names per job. A further loss fails the job, even if no worker
claimed it. Without lookup, acknowledged tasks can wait until expiry.
`services/graph/tasks.py` holds the unwired Cloud Tasks REST client. Supply an
OAuth access token. A lookup reports a task missing only after its queue reads back,
which needs `cloudtasks.tasks.get` and `cloudtasks.queues.get` on `ok-graph`.
