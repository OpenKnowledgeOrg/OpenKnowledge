import asyncio
import secrets
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import numpy.typing as npt
import pytest

from services.encoder import main
from services.search.rerank import Encoding


async def test_private_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_SEARCH_TOKEN", token)
    started, release = asyncio.Event(), asyncio.Event()

    async def encode(texts: list[str]) -> npt.NDArray[np.float32]:
        assert texts == ["urban heat"]
        started.set()
        await release.wait()
        return np.full((1, 768), 2.0, dtype=np.float32)

    model = AsyncMock()
    model.encode.side_effect = encode
    context = AsyncMock()
    context.__aenter__.return_value = model
    monkeypatch.setattr(main, "connect", Mock(return_value=context))
    app = main.create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client,
    ):
        path = "/v1/encode"
        assert (await client.post(path)).status_code == 403
        client.headers["Authorization"] = f"Bearer {token}"
        assert (await client.post(path, json={"q": " . | "})).status_code == 400
        query = {"q": " urban   heat. "}
        task = asyncio.create_task(client.post(path, json=query))
        await asyncio.wait_for(started.wait(), 2)
        assert (await client.post(path, json=query)).status_code == 429
        release.set()
        encoding = Encoding.model_validate_json((await task).content)
        assert sum(x * x for x in encoding.vector) == pytest.approx(1.0)
