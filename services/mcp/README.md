# OpenKnowledge MCP

Use `search_papers` to find papers, `get_paper` to look up a result and
`resolve_references` to check structured citations. Include the title with the DOI
so a mismatch can be flagged. All tools return metadata only. A null
retraction status means unknown.

## Local use

Run from this directory with Python 3.12. The separate lock keeps FastAPI's native
MCP support independent of the workspace's Prefect version.

```sh
uv sync --locked
uv run --locked pytest -q
```

Start [private search](../README.md#private-search) with a populated index. Supply its `OK_SEARCH_TOKEN`
and a separate `OK_MCP_DEV_TOKEN` through the environment, each at least 32
printable ASCII characters without spaces. Use numeric loopback without a proxy.

```sh
OK_MCP_MODE=dev OK_SEARCH_URL=http://127.0.0.1:8101 \
  uv run --locked uvicorn ok_mcp.main:create_app --factory --host 127.0.0.1 \
  --port 8090 --no-proxy-headers --no-access-log
```

From another shell with the same dev token, run this example with `uv run python`.

```python
import asyncio
import os
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport


async def main():
    url = "http://127.0.0.1:8090/mcp"
    async with Client(StreamableHttpTransport(url, auth=os.environ["OK_MCP_DEV_TOKEN"])) as client:
        result = await client.call_tool(
            "search_papers", {"query": "deep learning", "preview": True}
        )
        print(result.structured_content)


asyncio.run(main())
```

## Citation graphs

Set `OK_GRAPH_URL` to the [private graph worker](../README.md#graph-exploration)
origin to enable both graph tools. In dev, use numeric loopback and set
`OK_GRAPH_TOKEN` to the worker's `OK_EXPLORE_TOKEN`. Without a URL, the three
search and reference tools still work.

1. Pass up to ten Corpus IDs from search to `explore_graph`, for example
   `{"seeds":["123","456"],"k":2,"layers":2}`. The worker follows citations and
   names topics from titles without requesting generated labels.
2. Pick a layer and cluster. If `compact` is true, the overview omits details
   and may show only the largest clusters. IDs run from zero to
   `total_clusters - 1` within each depth.
3. Call `get_cluster` with `graph_handle`, `depth` and `cluster_id`. Pass
   `next_offset` as `offset` until null. Use `child_ids` at the next depth to
   drill deeper or look up a cited ID with `get_paper`.

Handles belong to one user, session and client with the same scopes. They expire
after ten minutes or earlier on eviction or restart. Run the exploration again
if a handle expires. Each process caches up to 64 graphs or 32 MiB of metadata.

## Hosted settings

Build from the repository root with `docker build -f services/mcp/Dockerfile -t ok-mcp .`.
The default mode denies access. Outside dev, always set `OK_HIDDEN_AUTHOR_IDS` to
the same JSON list as the web app, explicitly `[]` if empty.

- Set `OK_MCP_MODE=workos`, `FASTAPI_PUBLIC_URL=https://mcp.openknowledgehub.app`
  and `WORKOS_ISSUER` to the exact HTTPS AuthKit origin without a trailing slash.
  Register `https://mcp.openknowledgehub.app/mcp` as the WorkOS resource indicator.
  Streamable HTTP clients discover sign-in at `/.well-known/oauth-protected-resource/mcp`.
  Use five-minute human access tokens and restrict enrollment in WorkOS.
- Deploy search first. MCP pagination requires its private `ranking` field.
  Set `OK_SEARCH_AUTH=cloud_run` and `OK_SEARCH_URL` to the private service's
  HTTPS run.app origin. Grant invocation and allow the caller in search.
- For graphs, use the worker's HTTPS run.app origin, omit `OK_GRAPH_TOKEN` and
  grant invocation to the MCP service identity. Add its numeric ID to the worker's
  `OK_EXPLORE_CALLER_IDS`. Each service gets a token for its own audience.
- Run one worker and instance for process-local handles and limits. One exploration,
  one cached cluster read and one search can run concurrently. Each user gets
  45 units per minute with a burst of 25. Preview, lookup and cluster pages cost
  one, search two, resolution four and exploration ten. The default 32 KiB tool result
  limit includes text and structured data. Follow the cursor or split large batches.
