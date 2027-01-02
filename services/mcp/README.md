# OpenKnowledge MCP

Use `search_papers` to find papers, `get_paper` to look up a result and
`resolve_references` to check structured citations. Include the title with the DOI
so a mismatch can be flagged. All three tools return metadata only. A null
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
- Start with one worker and instance. Each process allows one search request at
  a time. Each user gets 45 units per minute with a burst of 25. Preview and
  lookup cost one, search two and resolution four. The default 32 KiB tool result
  limit includes text and structured data. Follow the cursor or split large batches.
