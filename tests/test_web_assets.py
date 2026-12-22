from pathlib import Path

import httpx

from services.app.main import create_app


async def test_only_hashed_assets_are_cached(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "assets" / "index-abc.js").write_text("1")
    transport = httpx.ASGITransport(app=create_app(dist=tmp_path))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        hashed = await client.get("/assets/index-abc.js")
        assert "immutable" in hashed.headers["cache-control"]
        for path in ("/", "/?q=x", "/assets/gone.js", "/api/v1/gone"):
            assert (await client.get(path)).headers["cache-control"] == "no-store"
        assert (await client.get("/api/v1/gone")).json()["code"] == "not_found"
