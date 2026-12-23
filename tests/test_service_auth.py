"""Exercise private invocation without contacting Google or using account credentials."""

import json
import secrets
import ssl
import time
from collections.abc import AsyncIterator

import certifi
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Request
from jwt.algorithms import RSAAlgorithm
from pydantic import HttpUrl, SecretStr, ValidationError

from services import service_auth, signing
from services.http import Problem
from services.search import papers
from services.search.main import create_app
from services.service_auth import CallerSettings, authorization, require_caller


def request(header: str) -> Request:
    return Request({"type": "http", "headers": [(b"authorization", header.encode())]})


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in papers.Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


async def test_service_credentials_cannot_mix(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        CallerSettings(ok_search_token=SecretStr("short"))
    token = SecretStr(secrets.token_urlsafe())
    config = CallerSettings(ok_search_token=token)
    credential = await authorization(config, HttpUrl("http://127.0.0.1:8101"))
    await require_caller(config, request(credential))
    with pytest.raises(Problem):
        await require_caller(CallerSettings(), request(credential))
    with pytest.raises(ValidationError):
        CallerSettings(
            ok_search_auth="cloud_run",
            ok_search_token=token,
            ok_search_audience=HttpUrl("https://search.run.app"),
        )

    monkeypatch.setenv("K_SERVICE", "ok-search")
    monkeypatch.setenv("OK_SEARCH_TOKEN", token.get_secret_value())
    with pytest.raises(ValidationError, match="cloud_run"):
        create_app()
    monkeypatch.setenv("OK_SEARCH_AUTH", "bearer")
    with pytest.raises(ValidationError, match="cloud_run"):
        create_app()


async def test_search_authenticates_before_reading_and_bounds_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_SEARCH_TOKEN", token)
    chunks = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal chunks
        for size in (4096, 4097, 1):
            chunks += 1
            yield b" " * size

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app()), base_url="http://test"
    ) as client:
        headers = {"Content-Type": "application/json"}
        denied = await client.post("/v1/papers", headers=headers, content=body())
        assert denied.status_code == 403 and chunks == 0
        headers["Authorization"] = f"Bearer {token}"
        large = await client.post("/v1/papers", headers=headers, content=body())
        assert large.status_code == 413 and chunks == 2
        invalid = await client.post("/v1/papers", headers=headers, content=b"{}")
        assert invalid.status_code == 400


async def test_private_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    now = int(time.time())
    audience = "https://search.run.app"
    account = "123456789012345678901"
    origin = HttpUrl(audience)
    monkeypatch.setenv("K_SERVICE", "ok-search")
    monkeypatch.setenv("OK_SEARCH_AUTH", "cloud_run")
    monkeypatch.setenv("OK_SEARCH_AUDIENCE", audience)
    with pytest.raises(ValidationError, match="OK_SEARCH_CALLER_IDS"):
        create_app()
    monkeypatch.setenv("OK_SEARCH_CALLER_IDS", json.dumps([account]))
    monkeypatch.setenv("OPENSEARCH_URL", "http://127.0.0.1:9200")
    with pytest.raises(ValidationError, match="HTTPS"):
        create_app()
    monkeypatch.setenv("OPENSEARCH_URL", "https://store.invalid")
    monkeypatch.setenv("OPENSEARCH_USERNAME", "test")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
    monkeypatch.setenv("OPENSEARCH_CA_PEM", "invalid")
    with pytest.raises(ValueError, match="Invalid OPENSEARCH_CA_PEM"):
        create_app()
    bundle = ssl.create_default_context(cafile=certifi.where())
    root = bundle.get_ca_certs(binary_form=True)[0]
    monkeypatch.setenv("OPENSEARCH_CA_PEM", ssl.DER_cert_to_PEM_cert(root))
    config = CallerSettings()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    claims = dict(
        iss="https://accounts.google.com",
        sub=account,
        azp=account,
        aud=audience,
        iat=now - 1,
        exp=now + 3600,
    )

    def sign(kid: str, *, typ: str = "JWT", **changes: object) -> str:
        return jwt.encode(
            {**claims, **changes}, key, algorithm="RS256", headers={"kid": kid, "typ": typ}
        )

    async def metadata(req: httpx.Request, *, seconds: int) -> bytes:
        assert req.url.host == "metadata.google.internal"
        assert req.url.params["audience"] == audience and req.headers["Metadata-Flavor"] == "Google"
        return sign("first").encode()

    keys = 0

    async def jwks(req: httpx.Request, *, seconds: int) -> bytes:
        nonlocal keys
        assert str(req.url) == "https://www.googleapis.com/oauth2/v3/certs"
        keys += 1
        if keys > 2:
            raise Problem(504, "upstream_timeout")
        public = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
        return json.dumps({"keys": [{**public, "kid": "first" if keys == 1 else "next"}]}).encode()

    monkeypatch.setattr(service_auth, "fetch", metadata)
    monkeypatch.setattr(signing, "fetch", jwks)
    monkeypatch.setattr(signing, "monotonic", lambda: 0)
    with pytest.raises(Problem):
        await authorization(config, HttpUrl("https://other.run.app"))
    valid = await authorization(config, origin)
    reads = 0

    async def store(
        req: httpx.Request, *, seconds: int, auth: httpx.Auth, tls: ssl.SSLContext
    ) -> bytes:
        nonlocal reads
        assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
        assert tls.get_ca_certs(binary_form=True) == [root]
        reads += 1
        return (
            b'{"timed_out":false,"_shards":{"total":1,"successful":1,"failed":0},'
            b'"hits":{"total":{"relation":"eq","value":0},"hits":[]}}'
        )

    monkeypatch.setattr(papers, "fetch", store)
    path = "/v1/papers"
    forwarded = {
        "X-Serverless-Authorization": valid.rsplit(".", 1)[0] + ".",
        "X-Goog-Authenticated-User-ID": f"accounts.google.com:{account}",
        "X-Forwarded-For": "127.0.0.1",
    }
    transport = httpx.ASGITransport(create_app(), client=("10.0.0.42", 42000))
    async with httpx.AsyncClient(transport=transport, base_url=audience, headers=forwarded) as c:
        assert (await c.post(path, json={"q": "test"})).status_code == 403
        assert (
            await c.post(path, json={"q": "test"}, headers=[("Authorization", valid)] * 2)
        ).status_code == 403
        for token in (
            secrets.token_urlsafe(),
            sign("first", aud="wrong"),
            sign("first", aud=[audience, "other"]),
            sign("first", iss="wrong"),
            sign("first", exp=now - 1),
            sign("first", sub="2", azp="2"),
            sign("first", azp="2"),
            sign("first", typ="at+jwt"),
            sign("next"),
            valid.split()[1][:-6] + "AAAAAA",
        ):
            denied = await c.post(
                path, json={"q": "test"}, headers={"Authorization": f"Bearer {token}"}
            )
            assert denied.status_code == 403
        assert reads == 0 and keys == 1
        assert (
            await c.post(path, json={"q": "test"}, headers={"Authorization": valid})
        ).status_code == 200
        monkeypatch.setattr(signing, "monotonic", lambda: 31)
        rotated = {"Authorization": f"Bearer {sign('next')}"}
        assert (await c.post(path, json={"q": "test"}, headers=rotated)).status_code == 200
        monkeypatch.setattr(signing, "monotonic", lambda: 400)
        assert (await c.post(path, json={"q": "test"}, headers=rotated)).status_code == 503
        # Each of the two allowed searches found nothing and looked once more.
        assert reads == 4
