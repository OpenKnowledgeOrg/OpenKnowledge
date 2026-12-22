from pathlib import Path

import httpx

from services.app.main import create_app


async def test_only_hashed_assets_are_cached(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "assets" / "index-abc.js").write_text("1")
    transport = httpx.ASGITransport(app=create_app(dist=tmp_path))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        asset = "/assets/index-abc.js"
        fresh = await client.get(asset)
        known = await client.get(asset, headers={"If-None-Match": fresh.headers["etag"]})
        assert (fresh.status_code, known.status_code) == (200, 304)
        assert all("immutable" in r.headers["cache-control"] for r in (fresh, known))
        # An encoded parent path must not cache the page itself.
        for path in ("/", "/?q=x", "/assets/gone.js", "/assets/%2e%2e/index.html", "/api/v1/gone"):
            assert (await client.get(path)).headers["cache-control"] == "no-store"
        assert (await client.get("/api/v1/gone")).json()["code"] == "not_found"
