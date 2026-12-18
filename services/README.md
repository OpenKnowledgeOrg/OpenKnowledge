# Private paper search

Build from the repository root with `docker build -f services/alpha.Dockerfile --target search .`.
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
