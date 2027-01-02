# Web API and private paper search

Build from the repository root with `docker build -f services/alpha.Dockerfile --target search .`
or use `--target app` for the web API.
Only grant read access to the papers alias. Use `POST /v1/papers` with a JSON search request,
`GET /v1/papers/{id}` for details, `POST /v1/papers/batch` with `{"ids": [...]}` for up to 10
papers with what a reference needs, and `POST /v1/papers/resolve` to match references. A reference
keeps the first `OK_CITED_AUTHORS` authors, 50 by default and at most 100. Requests require service
authentication. Keep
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
[public search](#public-search) and the [public graph](#graph-exploration) if those are switched on.
To serve the [web client](https://github.com/OpenKnowledgeOrg/OpenKnowledgeWeb) on the same origin,
use `web/` at the repository root locally. The `app` image target builds it in its own Node
stage from the commit pinned in `services/alpha.Dockerfile` (`ADD ...OpenKnowledgeWeb.git#<sha>`,
`npm ci --ignore-scripts`, `npm run build`) and copies only `dist` to `/app/web`. To ship a new
web version, review it and change that SHA. `search` and `graph` have no web files. Files under
`/assets/` are cached for a year, everything else is `no-store`. Never use the Pages preview
build for authenticated requests. For local development, open `http://127.0.0.1:8110/` directly and choose **Dev login**.

```sh
OK_APP_MODE=dev uv run --locked --only-group services --only-group app uvicorn services.app.main:create_app --factory --host 127.0.0.1 --port 8110 --no-proxy-headers --no-access-log
```

Dev requires direct loopback HTTP with a matching numeric host and port. Do not proxy or
tunnel it. Leave app origin, WorkOS, cookie and database settings unset. **Dev login** always uses
the same built-in account without a database, and a restart signs you out. Without a database, the
library under `/api/v1/library` answers `503 library_unavailable`. Search is optional and
must use a loopback IP in this mode. Keep proxy header handling disabled for dev.

For `OK_APP_MODE=workos`, set `OK_APP_ORIGIN` to the external HTTPS origin and
`OK_EDGE_SECRET` as described under [public edge](#public-edge). Terminate TLS
directly or set `FORWARDED_ALLOW_IPS` to the trusted ingress proxy addresses. The image
defaults to trusting no proxy. Preserve the Host header. Exclude raw request URLs from
load balancer and service request logs before enabling traffic, including OAuth callbacks.
Set `WORKOS_CLIENT_ID`, `WORKOS_API_KEY` and the exact `WORKOS_ISSUER` from the environment's
[AuthKit session configuration](https://workos.com/docs/authkit/sessions). Use the standard
RS256 access token with `client_id` and no custom audience. Register the app origin plus
`/api/v1/auth/callback` as the redirect URI, plus `/api/v1/auth/login` as the initiate login URI
and plus `/` as the sign-out URI. Set the maximum session length there to 14 days, the inactivity
limit to 335 hours, because it must be shorter, and the access token to 5 minutes, because the app
refuses one that is valid for longer. Allow Google, GitHub, Apple, passkeys and the email code as
sign-in methods, keep passwords off and [switch sign-up off](#who-has-an-account). The other required
settings are under [accounts](#accounts).

WorkOS holds the session and ends it after 14 days at the latest. The browser keeps its tokens in an
encrypted cookie, which ends when the browser closes. If our own page opened the login address with
`remember=true`, it lasts for those 14 days instead; the parameter is ignored in links from elsewhere.
A sign-in ends on the home page, or in the library if the login address had `library=true`.
The app stores only which sessions were signed out, so a restart signs nobody out. The app checks
the access token itself and renews it at WorkOS once it has run out. Every account route also reads
the account from Postgres, so a session that was signed out here is refused on its next request,
even with a copied cookie. A session that was ended only at WorkOS stays usable until its access
token runs out.

| Answer | Meaning |
| --- | --- |
| `401 signed_out` | No session, or a clear refusal by WorkOS. The cookie is removed |
| `503 accounts_unavailable` | WorkOS or Postgres cannot answer, WorkOS sent an unusable token, or there are too many [account requests](#limits). The cookie stays |

`GET /api/v1/session` always answers and calls it `unavailable` in the last case. The log names the
kind of error, and for a sign-in or a full library the account ID, but never an address, token or
WorkOS ID. Find the route template by the response’s `X-Request-ID` (`request_id`). For database
failures the log includes `sqlstate` and the constraint name (`constraint`) when available, never
the database message, statement, parameters or key values. Server errors leave `account` empty.
If WorkOS renews a session but its new access token is unusable, the cookie keeps the new refresh
token and the next request renews again.

Logout ignores its body. It first records the session in `app.ended_sessions`, then ends it at WorkOS.
Each step has 3 seconds, and [limits](#limits) apply only to the second. If a step fails or is
skipped, logout still removes the cookie and sends the browser to the hosted logout, which ends the
session at WorkOS too. Only if WorkOS does not know the session, for example because its user was
deleted, does the browser go to `/` instead, as the hosted logout would stay blank. The log shows
the outcome `signed_out` only if the record was stored. Without it, a copied cookie works until
WorkOS refuses its next renewal. A record is kept for 15 days, so the maximum session length at
WorkOS must not be longer than the 14 days above. Later logouts delete old records. Last, logout ends
a temporary Zotero key at Zotero, within 5 seconds. If that fails, the log shows `zotero_revoke_failed`.

If neither the call nor the hosted logout reached WorkOS, it continues the same session at the next
sign-in. The callback then changes no account and sets no session cookie. It logs `signed_out` and
sends the browser to the hosted logout, after which a new sign-in works.

Login needs no single instance, but the [limits](#limits) count within one process. Run **one app
instance with one worker** until they are shared.

### Accounts

| Setting | Value |
| --- | --- |
| `OK_ZOTERO_CLIENT_KEY` | Optional OAuth client identifier. Set all three Zotero settings in WorkOS mode to enable sending, after migration `00006` |
| `OK_ZOTERO_CLIENT_SECRET` | Zotero OAuth client secret |
| `OK_ZOTERO_KEY_SECRET` | Separate key from `Fernet.generate_key()`. During rotation use comma-separated keys, newest first |
| `OK_COOKIE_KEY` | From `Fernet.generate_key()`. A new key signs everybody out |
| `OK_DATABASE_INSTANCE` | Cloud SQL instance as `project:region:name`, reached over its private address |
| `OK_DATABASE_USER` | IAM database user of the app's service account, without `.gserviceaccount.com` |
| `OK_DATABASE_NAME` | `openknowledge` unless set |

The service account needs the roles Cloud SQL Client and Cloud SQL Instance User. The app
connects on the first use and starts without a database. An account check ends after 6 seconds.
If the connection breaks at that moment, giving it up can take 4.5 seconds more.

The first sign-in creates the account. It holds the ID of the WorkOS user and a few dates. Names and
addresses stay in WorkOS. The account's library, with its saved papers, notes, folders and saved
searches, is deleted with it. A sign-in whose address WorkOS has not verified is refused.

The schema is in `migrations/postgres`, for [goose](https://github.com/pressly/goose). Before the
first migration, run this once as `postgres` in the database:

```sql
CREATE ROLE app_owner NOLOGIN;
CREATE ROLE app_runtime NOLOGIN;
CREATE ROLE app_operator NOLOGIN;
GRANT app_owner, app_operator TO CURRENT_USER;
CREATE SCHEMA app AUTHORIZATION app_owner;
REVOKE CONNECT ON DATABASE openknowledge FROM PUBLIC;
GRANT CONNECT ON DATABASE openknowledge TO app_owner, app_runtime;
```

The `REVOKE` cuts off every role that only had `CONNECT` through `PUBLIC`. Prefect and MLflow use
other databases and are not affected.

Then make the app's database user a member of `app_runtime` only. The app can end a session with
`app.end_session`, but not undo that, and it cannot delete accounts. `app_operator` can do only
that, for [cutting somebody off](#who-has-an-account). Whoever does it must be a member of it, as the
statements above make `postgres`. A database from before this role needs its `CREATE ROLE` and `GRANT`
once before the next migration.

Whoever migrates must be a member of `app_owner`. Migrate before the deployment that needs it, with
`GOOSE_DBSTRING` holding the connection and `options='-c role=app_owner'`:

```sh
GOOSE_DRIVER=postgres goose -dir migrations/postgres -table app.goose_db_version up
```

### Who has an account

WorkOS alone decides that, and everybody it lets in can use the app. **Sign-up must stay off there.
Otherwise anyone can get an account.** Do not add organizations with SSO or verified domains
there, or turn just-in-time provisioning off for them, because it can create users without an
invitation. The team manages people in the WorkOS dashboard, in the environment that the app uses:

- **Invite:** send an invitation to the person's address. Whoever uses its link first gets the
  account, also if the email was forwarded.
- **Resend:** do this on the invitation, as long as nobody has used it.
- **Withdraw:** withdraw the invitation, then delete the user with that address if WorkOS has one.
  They may be able to sign in without the invitation. Do the same after an invitation expired.
- **Remove:** run the command below. The privacy page promises this within 30 days.

```sh
uv run python -m services.app.user.remove_account person@example.org
```

It deletes the WorkOS user, the account row with everything in it and the feedback with this address,
and withdraws open invitations. It first shows what it found and asks for the address again. It waits
30 seconds before it deletes the row, because a sign-in that is still running could create it again.
The app signs the person out within 5 minutes, at the latest when the row is gone. At the end it checks
that nothing is left. Otherwise, or if something fails, it says so and the exit code is not 0.

It needs:

- `WORKOS_CLIENT_ID` and `WORKOS_API_KEY`, which must be the ones the live app uses. The key decides
  the environment, and one for Staging is refused. Check the client and the database it shows: the
  account row is `none` if they do not belong together, or if the person never signed in.
- The tunnel to the database and a login in `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`,
  `PGSSLMODE` and `PGSSLROOTCERT`. The login must be a member of `app_operator` and `feedback_reader`.
  For `postgres`, run `GRANT app_operator, feedback_reader TO CURRENT_USER;` once.

It can be repeated. Once WorkOS has deleted the user, it no longer knows the address, so add the
`--user-id user_...` that the first run showed. Do the same for somebody who was deleted in the
dashboard. It then asks for the user ID again instead of the address, so make sure that the ID is
this person's. Without a user in WorkOS or an ID, it cannot look for the account row, says so, and the
exit code is not 0.

If it stops with "Not exactly one matching WorkOS user", somebody may have used an invitation in
between, which creates a new user with this address. Check that in the dashboard. Then run it without
`--user-id` to delete the new user, and once more with the first ID.

Without the command, withdraw open invitations and delete the user in WorkOS, wait 30 seconds, then
run `SET ROLE app_operator; DELETE FROM app.accounts WHERE subject = 'user_...';`. Feedback that is not
linked to the account stays.

It does not reach feedback that is not linked to the account and was sent without an address or with
another one, copies the team made, such as exports and study notes, or the key at Zotero, which the
person removes on zotero.org. Database backups expire after about 8 days and logs after up to 31 days.

The row holds the WorkOS ID and a few dates, but no name or address. It also holds the person's
library: saved papers, notes, folders and saved searches. Deleting the row deletes the library with
it, and the feedback the person allowed us to answer through the account. Somebody who was
removed and is invited again gets a new, empty account.

### Feedback

`OK_FEEDBACK=true` mounts the `feedback-kit` package at `POST /api/v1/feedback` for everybody,
signed in or not. It shares the database of `OK_APP_MODE=workos` and needs migration `00005`, so it
is off by default and an image without the table starts. `feedback` in `GET /api/v1/session` tells
the web client whether it is on. The edge, origin and client address checks of search apply. An
entry holds the topic, the message, the page path, what the form showed with it, such as the page
title or a paper ID, and an email address only if one was given. Signed in, the form offers a tick
instead of the address, "You may contact me about this". Only then does the browser send its
cookie and `X-CSRF-Token`. A missing token or one from a different session gives 403 and stores
nothing. The usual account check runs with its place and 6 seconds, and the entry holds the
account's ID. A session that is over stores nothing and answers 401 `signed_out`.
Deleting an account deletes the feedback linked to it. Entries are deleted after 365 days: at
every start of the app, then once a day while it runs, and a few with each new entry. This also
happens while `OK_FEEDBACK` is off. If it fails, the log shows `feedback purge failed`, and the next
start or day tries again. The app can add and delete entries but not read them, and the request log
never includes the entry.

Before migration `00005`, run this once as `postgres` in the database:

```sql
CREATE ROLE feedback_writer NOLOGIN;
CREATE ROLE feedback_reader NOLOGIN;
CREATE SCHEMA feedback AUTHORIZATION app_owner;
GRANT feedback_writer TO app_runtime;
```

Whoever reads feedback needs `feedback_reader`, which lists entries, marks them and deletes them,
and reads `id` and `subject` of an account, the WorkOS user with the address. A login of its own
also needs `CONNECT` on the database. One address can send 5 at once and then one every 6 minutes,
and everybody together 1,000 a day. Both counts are in the app's memory, so a restart sets them back
to zero.

## Public search

Search is `POST /api/v1/papers` with a JSON search request, so the search text never appears in
a URL. A query string there is refused. Paper pages are `GET /api/v1/papers/{id}` and author pages are
`GET /api/v1/authors/{id}`. Author pages allow up to 6 seconds for papers, then up to 2.5 seconds
for statistics on the first page. If the statistics time out, the page still returns the papers.
`OK_PUBLIC_SEARCH=true` opens these routes without login, and `public_search` in `GET /api/v1/session`
tells the web client so. These routes then never read a session or call WorkOS or Postgres,
and results end at `PUBLIC_WINDOW` in `services/app/papers.py`. The switch is off by default, needs
an HTTPS `OK_APP_ORIGIN`, works with login `disabled` or `workos`, and is refused in `dev`.
Abstracts and TLDRs stay null there, with `text_hidden` true, until `OK_PUBLIC_ABSTRACTS=true`.
The TLS, `FORWARDED_ALLOW_IPS` and Host rules for WorkOS apply here too.

To suppress author links, set `OK_HIDDEN_AUTHOR_IDS` on the app to a JSON array of 1–12 digit
strings, e.g. `["123","456"]`. The default is `[]`. Hidden pages return 404. The app keeps names
but replaces those IDs with null, including in library responses and new saves.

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
as holding a request back until its body is complete, and that is not the default. Searches, paper
pages and matching references together run or wait with at most 25 requests per client, 42 for two
clients and 50 in total. With at most 4 graph exploration requests, 30 account requests, 6 library
bodies, 3 exports, 3 for Zotero and 4 for feedback that makes 100, the Cloud Run concurrency. Not
counted are two parts of a sign-out, which write to Postgres and end a temporary Zotero key, a
request in the moment between two of its places, such as a library change whose body has arrived
and that now asks for the place of its check, and a download cut off while its client stops
reading. Requests beyond the places are answered at once.

Connecting to Zotero, disconnecting, reading collections and sending each hold a Zotero place while
they call it: one per person, three in all, and none waits. A refusal is `429 rate_limited` and
changes nothing, so the same request can be repeated.

Account requests have places of their own, separate for each thing they wait for, so a WorkOS that
hangs or a flood of callbacks does not take the places of people whose access token is still valid.
A new instance is the exception: it needs the signing keys from WorkOS before its first check. A
request uses one kind of place at a time, and together they never take more than 30 places of the
instance, apart from the two parts of a logout named above. A library request reads and writes
Postgres in the place of its check. Saving a paper looks it up first in the place of a paper page,
and a body is received in places of its own, so a slow sender holds no check: 4 for changes, 2 of
them running, and 2 running for filters and the question which results are saved, which never wait.
The instance shares them, and one person takes at most one running and one waiting. One account
saves one paper at a time, counted per account and not per address. Every change is committed
before its answer, and the web client sends each person's changes one after the other, repeating
them after a `429` or a lost answer.

| Kind | Run | Wait | Counted per |
| --- | --- | --- | --- |
| Checks of a valid token, which need only Postgres | 4 | 8 | person, at most 3 running |
| Renewals and logouts, which wait for WorkOS | 4 | 6 | person |
| Sign-in callbacks | 4 | 4 | client address |

One session can cause 20 renewals at once and then 10 a minute, and apart from these 5 calls that end
it at WorkOS. Beyond these limits a check answers `503 accounts_unavailable` instead of `429`, except in a
library request, which gets `429` so that the web client sends it again later. A
logout skips WorkOS but still ends the session here, and a callback ends in
`/?sign_in=unavailable`. Many addresses together can still keep others from signing in, which only
limits at the public edge can prevent.

Each library holds at most `OK_LIBRARY_PAPERS` papers (5000, up to 10000), `OK_LIBRARY_FOLDERS`
folders and `OK_LIBRARY_SEARCHES` saved searches (100 each, up to 200). Beyond that a change answers
`409 limit_reached`, and the log shows a warning with the kind that is full and the account ID. A
filter of saved papers can hold words of a note, so it is sent in a request body: page addresses can
still reach Cloudflare's security records and Google's small trace sample.

Send `PUT /api/v1/library/papers/{id}/note` with `{"note":"new","previous":"old"}`. Both texts
allow 20,000 characters each. Omitted `previous` means an empty note. If the stored text matches
neither value, `409 note_changed` includes the current `note`. Otherwise the saved paper is returned.
`DELETE /api/v1/library/papers/{id}` returns `409 has_note` for a nonempty note unless confirmed
with `?discard_note=true`. Success and an already absent paper both give 204.

An export is built in memory, 20 saved papers at a time with a short query each, and sent whole with
its length, so that a download cut off shows as failed. Three exports may be in memory at once, one
per person, and a fourth answers `429` at once. They are built one after the other. A file over
24 MiB answers `422 export_too_large` and a warning with the account ID: Cloud Run sends at most
32 MiB in an answer of known length. One folder at a time or no notes make it smaller. Building may
take 20 seconds, then `503 export_timeout`, and sending 40, after which the download is cut off and
its place is free: Cloud Run ends the request after 60.

The limits also apply to signed-in and dev use. Every `429` carries `Retry-After` in
seconds. A request keeps its slot until the search service has answered or timed out. That service
stops first, after `READ_SECONDS`, and closing its connection cancels the work in OpenSearch. If
the browser leaves earlier, the request gives up its slot or its place in the queue, and the app,
the search service and OpenSearch stop in turn. The limits count within one process, so they need
the single instance and worker described above.

`POST /api/v1/papers/resolve` matches up to 25 references (DOI, arXiv ID, title, first author, year)
with one small search each, two at a time, each looking at ten hits with no rescoring and stopping
after 3 seconds. It follows the rules of search: who may call it, which text is shown, its body
slots and its search places. Only one resolve request of all clients at a time takes or waits for a
search place. One request of another client may wait up to 15 seconds and goes before the next part
of the list that held the place; any more get `429` with `Retry-After` at once. So lists leave the
other places to searches and OpenSearch runs at most one search more than the search service has
slots. A reference whose search fails or runs out of time is answered as `not_checked`, never as not
found, and the request fails only if none could be checked. Its own rate, `RESOLVE`, takes a list of
300 references, sent as 12 requests one after another, within its burst; a longer list waits for
`Retry-After`. A title alone never matches: the year and first author must agree, no other paper may
have that title and year, and no DOI or arXiv ID of the reference may differ from the paper's. The
same holds for a DOI or arXiv ID: it matches only one paper whose other identifier does not differ,
and arXiv's own DOIs (`10.48550/arXiv.…`) count as the arXiv ID. Anything less is uncertain, with up
to three papers it may be. The search, unlike this comparison, does not ignore accents.

A search has `READ_SECONDS` in total. If it finds nothing or notices a likely misspelling, it looks
once more in the time left, on the same slot. If that second search fails or has too little time, the
answer is what the first one found. If that was nothing, it is an error such as
`504 upstream_timeout`, never an empty result.

Still open before switching this on: the public edge with its own limits and the cost of
common-word searches under load. `OK_PUBLIC_ABSTRACTS` also waits for a legal check.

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

### Graph exploration

`services/graph/explore.py` turns the v1 request in `openknowledge_contracts/graph.py` into a
clustered, scored graph. Exploration always starts from seed papers; for a topic, run the normal
paper search first and use its top results as seeds.

- **Private worker (`ok-graph`):** `POST /v1/explore` accepts `GraphExploreRequest` (up to 16 KiB)
  with its own credentials (`OK_EXPLORE_AUTH`, `OK_EXPLORE_TOKEN` locally, or
  `OK_EXPLORE_AUTH=cloud_run`, `OK_EXPLORE_AUDIENCE` and `OK_EXPLORE_CALLER_IDS`), kept separate
  from `/v1/tasks/graph`. When `CLICKHOUSE_URL`, `CLICKHOUSE_USER` and `CLICKHOUSE_PASSWORD` (plus
  optional `CLICKHOUSE_CA_PEM` over HTTPS) are configured, it loads subgraphs from `papers_slim`,
  `citation_edges_out` and `citation_edges_in` (never reading abstracts or TLDRs) and scores them
  with `OKScorer`. CPU-bound clustering, scoring, c-TF-IDF naming, validation and serialization run
  off the event loop inside a 25-second deadline.
- **Bounded exploration:** each worker prepares one graph at a time. With Cloud Run concurrency
  above one, a second request can run while the first waits for names. If both need preparation
  at once, the app passes through a 429 with `Retry-After`. The worker admits up to eight graphs
  through serialization. At most six generate names at once. The rest use cached or deterministic
  names. Naming leaves two seconds for the response.
- **ClickHouse user:** set `CLICKHOUSE_DATABASE=openknowledge`, the default is `default`. Give
  `ok-graph` its own user with `SELECT` on those three tables and `applied`. Its profile can be
  `readonly=1` if it pins `cancel_http_readonly_queries_on_client_close=1`, otherwise ClickHouse
  rejects that parameter with exception 164. Pin `output_format_json_quote_64bit_integers=0` as
  well, in case its default changes. Never put `wait_end_of_query` in a profile. It is an HTTP
  parameter, not a setting, and ClickHouse does not start with it. The profile must also limit
  execution time, memory and concurrent queries.
- **Similarity to the seeds:** off by default. `OK_GRAPH_VECTOR_RUN=granite-r2-v1` makes relevance
  in the OK-Score the scaled cosine to the most similar seed. The ClickHouse user then also needs
  `SELECT` on `paper_vectors`. If the vectors fail, take over two seconds or cover none of the
  seeds, the score does without them. Otherwise a paper without a vector keeps its cosine from the
  search. Without that it gets 0 for relevance, as if it were unrelated, so embed new papers before
  they reach `papers_slim`.
- **Browser proxy (`ok-app`):** `POST /api/v1/graph/explore` applies the same edge and origin
  checks as paper search. It needs an account even with `OK_PUBLIC_SEARCH=true`, because one graph
  costs far more than a search. `OK_PUBLIC_GRAPH=true` opens it to everybody. That switch is off by
  default and needs `OK_PUBLIC_SEARCH`. The route enforces `GRAPH` slots (2 concurrent, 1 per
  client, 2 waiting) and a 12 MiB response cap (`fetch(..., max_bytes=12 MiB)`), and
  returns `503` when `OK_GRAPH_URL` is unset. `ok-graph` validates the response against the
  contract. Off the event loop, the app checks only that it is strict JSON with `schema_version` 1,
  the required top-level fields and at most a million commas and opening square brackets outside
  strings, which bounds how many values the parser holds. The answer needs exactly one
  `Content-Type`, `application/json`, with no parameter but `charset=utf-8`. The app relays the
  bytes unchanged. So every field that `ok-graph` sends reaches the browser, also one that this
  version of the app does not know.
- **Generated labels:** off by default (`OK_GRAPH_LLM_LABELS=false`, `OK_NAMING_PROVIDER=none`).
  When enabled on the app, the browser still cannot force model calls: the app spends a per-visitor
  `GRAPH_NAMING` budget (4/min, burst 2) and sends `X-OK-Generate-Labels: 1` to `ok-graph`,
  switching to `X-OK-Generate-Labels: cache` once that budget is spent (serving cached LLM labels
  without spending new model calls and falling back to c-TF-IDF on cache misses). `0` disables both
  generation and cache reads. `CachedClusterNamer` caps model calls at 20 per graph and shares one
  provider concurrency limit across the worker. One call supplies both short and long names.
  The worker waits a minute before retrying a failed name. Optional provider settings are
  `OK_NAMING_PROVIDER` (`none`, `vertex_gemini`, `openai_compat`), `OK_NAMING_VERTEX_PROJECT`,
  `OK_NAMING_VERTEX_REGION` (`eu` default; EU-only pairs
  validated at startup), `OK_NAMING_MODEL`, `OK_NAMING_BASE_URL` (HTTPS or loopback `Origin`), and
  `OK_NAMING_API_KEY`.
- **Naming privacy:** the graph worker uses titles, title-derived phrases, counts, year and citation
  ranges and available paper roles. It does not check publication rights for individual titles.
  Verify that the source permits this use before enabling a provider. The public path excludes
  Semantic Scholar abstracts and TLDRs, including with a self-hosted model.
- **Duplicate groups:** with duplicate groups, a seed's node is the paper that represents its group,
  and the provenance maps one to the other. Similarity search does not know the groups, so `attach`
  must leave out similar papers that do not represent theirs (or map them to their representatives).
