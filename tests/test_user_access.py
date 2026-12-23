"""Offline checks of the actual browser-facing session and access boundaries."""

import json
import secrets
from base64 import urlsafe_b64encode
from collections.abc import AsyncIterator
from hashlib import sha256
from time import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError

from services.app.ingress import CLIENT_IP_HEADER, EDGE_SECRET_HEADER
from services.app.main import create_app
from services.app.settings import Settings
from services.app.user.identity import Identity, Status
from services.observability import logger
from tests.test_alpha_search import serving

LOGIN = "/api/v1/auth/login"
CALLBACK = "/api/v1/auth/callback"
LOGOUT = "/api/v1/auth/logout"
SESSION = "/api/v1/session"
PAPERS = "/api/v1/papers"
QUERY = {"q": "private-query"}
EDGE_SECRET = secrets.token_urlsafe(32)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


def test_cloud_run_rejects_wrong_search_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_SEARCH_AUTH", "cloud_run")
    monkeypatch.setenv("OK_SEARCH_AUDIENCE", "https://search.run.app")
    monkeypatch.setenv("OK_SEARCH_URL", "https://other.run.app")
    with pytest.raises(ValidationError, match="must match its audience"):
        create_app()


async def test_https_ingress_preserves_browser_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    origin = "https://app.example.org"
    monkeypatch.setenv("OK_APP_MODE", "workos")
    monkeypatch.setenv("OK_APP_ORIGIN", origin)
    monkeypatch.setenv("OK_EDGE_SECRET", EDGE_SECRET)
    monkeypatch.setenv("WORKOS_CLIENT_ID", "client_Test")
    monkeypatch.setenv("WORKOS_ISSUER", "https://api.workos.com")
    monkeypatch.setenv("WORKOS_API_KEY", secrets.token_urlsafe())
    async with (
        serving(create_app(), proxy=True) as url,
        httpx.AsyncClient(
            base_url=url,
            headers={"Host": "app.example.org", EDGE_SECRET_HEADER: EDGE_SECRET},
            trust_env=False,
        ) as c,
    ):
        # The visitor check comes before validation: a bad request without an address is still 403.
        for path in (LOGIN + "?return_to=a&return_to=b", CALLBACK + "?code="):
            unknown = await c.get(path, headers={"X-Forwarded-Proto": "https"})
            assert unknown.status_code == 403, path
        c.headers[CLIENT_IP_HEADER] = "192.0.2.1"
        assert (await c.get(LOGIN)).status_code == 403
        c.headers["X-Forwarded-Proto"] = "https"
        assert (await c.get(LOGIN, headers={"Host": "other.test"})).status_code == 403
        response = await c.get(LOGIN)
        assert response.status_code == 303
        params = parse_qs(urlsplit(response.headers["location"]).query)
        assert params["redirect_uri"] == [origin + CALLBACK]
        malformed = await c.get(CALLBACK + "/", params={"code": "private-code"})
        assert malformed.status_code == 404 and "location" not in malformed.headers


async def test_explicit_dev_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_SESSION", secrets.token_urlsafe())
    async with serving(create_app()) as url, httpx.AsyncClient(base_url=url, trust_env=False) as c:
        session = (await c.get(SESSION)).json()
        assert session["mode"] == "disabled" and session["public_search"] is False
        assert (await c.get(LOGIN)).status_code == 403
    monkeypatch.setenv("OK_APP_MODE", "dev")
    browser = {"Sec-Fetch-Site": "same-origin"}
    async with serving(create_app()) as url, httpx.AsyncClient(base_url=url, trust_env=False) as c:
        for headers in (
            {"Host": "wrong.test"},
            {"X-Forwarded-For": "127.0.0.1"},
            {"Origin": "https://invalid.test"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            assert (await c.get(LOGIN, headers={**browser, **headers})).status_code == 403
        assert (await c.get(LOGIN, headers=browser)).status_code == 303
        session = (await c.get(SESSION)).json()
        assert session["authenticated"] and session["mode"] == "dev"
        # Authorized, but no search is configured.
        assert (await c.post(PAPERS, json=QUERY)).status_code == 503
        assert (await c.post(LOGOUT, json={}, headers={"Origin": url})).status_code == 403
        csrf = {"X-CSRF-Token": session["csrf_token"]}
        assert (
            await c.post(LOGOUT, json={}, headers={**csrf, "Origin": "https://invalid.test"})
        ).status_code == 403
        assert (await c.post(LOGOUT, json={}, headers={**csrf, "Origin": url})).status_code == 200
        assert not (await c.get(SESSION)).json()["authenticated"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(), client=("192.0.2.7", 9000)),
        base_url="http://127.0.0.1:8110",
    ) as c:
        assert (await c.get(LOGIN, headers=browser)).status_code == 403
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.example")
    with pytest.raises(ValidationError):
        create_app()


async def test_logout_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_MODE", "dev")
    origin = "http://127.0.0.1:8110"
    headers = {"Origin": origin, "Content-Type": "application/json"}
    chunks = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal chunks
        for chunk in (b"{", b" " * 65536, b"}"):
            chunks += 1
            yield chunk

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url=origin
    ) as c:
        anonymous = await c.post(LOGOUT, headers=headers, content=body())
        assert anonymous.status_code == 403 and chunks == 0
        await c.get(LOGIN, headers={"Sec-Fetch-Site": "same-origin"})
        token = (await c.get(SESSION)).json()["csrf_token"]
        denied = await c.post(LOGOUT, headers=headers, content=body())
        assert denied.status_code == 403 and chunks == 0
        headers["X-CSRF-Token"] = token
        large = await c.post(LOGOUT, headers=headers, content=body())
        assert large.status_code == 413 and chunks == 2

        async def overlapping() -> AsyncIterator[bytes]:
            yield b"{"
            assert (await c.post(LOGOUT, headers=headers, json={})).status_code == 200
            yield b"}"

        late = await c.post(LOGOUT, headers=headers, content=overlapping())
        assert late.status_code == 403
        assert not (await c.get(SESSION)).json()["authenticated"]


async def test_session_capacity_and_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_APP_MODE", "dev")
    monkeypatch.setattr("services.app.user.sessions._MAX_SESSIONS", 1)
    now = 0.0
    monkeypatch.setattr("services.app.user.sessions.monotonic", lambda: now)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8110"
    ) as c:
        headers = {"Sec-Fetch-Site": "same-origin"}
        assert (await c.get(LOGIN, headers=headers)).status_code == 303
        assert (await c.get(LOGIN, headers=headers)).status_code == 429
        assert (await c.get(SESSION)).json()["authenticated"]
        now = 8 * 3600
        assert (await c.post(PAPERS, json=QUERY)).status_code == 403
        assert (await c.get(LOGIN, headers=headers)).status_code == 303


async def test_authkit_boundary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    origin = "https://app.example"
    issuer = "https://api.workos.com/user_management/client_Test"
    secret = secrets.token_urlsafe()
    for name, value in dict(
        OK_APP_MODE="workos",
        OK_APP_ORIGIN=origin,
        OK_EDGE_SECRET=EDGE_SECRET,
        WORKOS_API_KEY=secret,
        WORKOS_ISSUER=issuer,
        WORKOS_CLIENT_ID="client_Test",
    ).items():
        monkeypatch.setenv(name, value)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    account: dict[Identity, Status] = {}
    ident = Identity(issuer=issuer, subject="user_Test")
    challenge = ""
    active = True
    outage = False
    revoked = False
    refreshes = 0
    sessions_unavailable = False
    client_id = "client_Test"
    actor = False
    impersonated = False

    async def workos(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        nonlocal revoked, refreshes
        assert request.url.host == "api.workos.com"
        path = request.url.path
        payload: object
        if path == "/sso/jwks/client_Test":
            payload = {"keys": [{**public, "kid": "test"}]}
        elif path == "/user_management/authenticate":
            body = json.loads(request.content)
            assert body["client_secret"] == secret and body["client_id"] == "client_Test"
            if body["grant_type"] == "authorization_code":
                digest = sha256(body["code_verifier"].encode()).digest()
                assert urlsafe_b64encode(digest).decode().rstrip("=") == challenge
                assert body["code"] == "private-code"
            else:
                assert body["grant_type"] == "refresh_token" and body["refresh_token"] == secret
                refreshes += 1
            now = int(time())
            claims: dict[str, object] = dict(
                iss=issuer,
                sub=ident.subject,
                sid="session_Test",
                client_id=client_id,
                exp=now + (600 if refreshes > 1 else 300 if refreshes else 6),
                iat=now,
            )
            if actor:
                claims["act"] = {"sub": "user_Other"}
            token = jwt.encode(
                claims,
                key,
                algorithm="RS256",
                headers={"kid": "test"},
            )
            payload = {"access_token": token, "refresh_token": secret}
        else:
            assert request.headers["authorization"] == "Bearer " + secret
            if path == "/user_management/sessions/revoke":
                assert json.loads(request.content) == {"session_id": "session_Test"}
                if revoke_failure:
                    raise httpx.ReadTimeout(secret)
                revoked = True
                return httpx.Response(204, stream=httpx.ByteStream(b""))
            assert path == "/user_management/users/user_Test/sessions"
            if sessions_unavailable:
                return httpx.Response(503, stream=httpx.ByteStream(b""))
            payload = {
                "data": [
                    dict(
                        id="session_Test",
                        user_id=ident.subject,
                        status="active",
                        impersonator={"id": "user_Admin"} if impersonated else None,
                    )
                ]
                if active
                else []
            }
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(payload).encode()))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", workos)

    async def lookup(user: Identity) -> Status | None:
        if outage:
            raise TimeoutError(secret)
        return account.get(user)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(account_lookup=lookup)),
        base_url=origin,
        headers={CLIENT_IP_HEADER: "192.0.2.1", EDGE_SECRET_HEADER: EDGE_SECRET},
    ) as c:
        monkeypatch.setattr(logger, "handlers", [caplog.handler])

        async def login() -> dict[str, str]:
            nonlocal challenge
            response = await c.get(LOGIN)
            url = urlsplit(response.headers["location"])
            args = parse_qs(url.query)
            assert url.netloc == "api.workos.com" and args["redirect_uri"] == [origin + CALLBACK]
            challenge = args["code_challenge"][0]
            return {"code": "private-code", "state": args["state"][0]}

        # A full queue of abandoned sign-ins must still accept a new browser.
        monkeypatch.setattr("services.app.user.sessions._MAX_PENDING", 1)
        await login()
        c.cookies.clear()
        params = await login()
        assert (
            await c.get(CALLBACK, params={**params, "state": secrets.token_urlsafe()})
        ).status_code == 403
        account[Identity(issuer="other", subject=ident.subject)] = "active"
        assert (await c.get(CALLBACK, params=await login())).status_code == 403
        assert refreshes == 1
        account[ident] = "active"
        client_id = "client_Other"
        assert (await c.get(CALLBACK, params=await login())).status_code == 403
        client_id = "client_Test"
        actor = True
        assert (await c.get(CALLBACK, params=await login())).status_code == 403
        actor = False
        impersonated = True
        assert (await c.get(CALLBACK, params=await login())).status_code == 403
        impersonated = False
        params = await login()
        response = await c.get(CALLBACK, params=params)
        assert response.status_code == 303
        cookie = response.headers.get_list("set-cookie")[0]
        assert all(
            flag in cookie for flag in ("Secure", "HttpOnly", "SameSite=lax", "__Host-ok_session=")
        )
        assert (await c.get(CALLBACK, params=params)).status_code == 403
        assert (await c.get(SESSION)).json()["authenticated"]
        # Force a refresh, then lose the provider session lookup after rotation.
        monkeypatch.setattr("services.app.user.workos.time", lambda: time() + 295)
        sessions_unavailable = True
        assert (await c.get(SESSION)).status_code == 503
        sessions_unavailable = False
        assert (await c.get(SESSION)).json()["authenticated"]
        assert refreshes == 2
        outage = True
        denied = await c.post(PAPERS, json=QUERY)
        assert denied.status_code == 503 and secret not in denied.text
        assert denied.json()["request_id"] == denied.headers["x-request-id"]
        outage = False
        account[ident] = "revoked"
        assert (await c.post(PAPERS, json=QUERY)).status_code == 403
        account[ident] = "active"
        assert not (await c.get(SESSION)).json()["authenticated"]
        assert (await c.get(CALLBACK, params=await login())).status_code == 303
        active = False
        assert not (await c.get(SESSION)).json()["authenticated"]
        active = True
        for revoke_failure in (False, True):
            revoked = False
            assert (await c.get(CALLBACK, params=await login())).status_code == 303
            csrf = (await c.get(SESSION)).json()["csrf_token"]
            session = c.cookies["__Host-ok_session"]
            response = await c.post(
                LOGOUT, json={}, headers={"Origin": origin, "X-CSRF-Token": csrf}
            )
            assert revoked != revoke_failure
            assert response.json()["redirect_url"].startswith(
                "https://api.workos.com/user_management/sessions/logout?"
            )
            assert "__Host-ok_session" not in c.cookies
            # Replay the original request as if the browser never received the response.
            c.cookies.set("__Host-ok_session", session, domain="app.example")
            assert (await c.post(PAPERS, json=QUERY)).status_code == 403
            headers = {"Origin": origin, "X-CSRF-Token": csrf}
            bad = await c.post(LOGOUT, json={}, headers={**headers, "X-CSRF-Token": "wrong"})
            assert bad.status_code == 403
            retry = await c.post(LOGOUT, json={}, headers=headers)
            if revoke_failure:
                assert retry.status_code == 200 and retry.json() == response.json()
                assert "__Host-ok_session" not in c.cookies
                c.cookies.set("__Host-ok_session", session, domain="app.example")
                assert not (await c.get(SESSION)).json()["authenticated"]
                monkeypatch.setattr("services.app.user.sessions.monotonic", lambda: float("inf"))
                assert (await c.post(LOGOUT, json={}, headers=headers)).status_code == 403
            else:
                assert retry.status_code == 403
            c.cookies.clear()
        logs = caplog.text
        assert denied.headers["x-request-id"] in logs and "provider_revoke_unavailable" in logs
        assert not any(
            v in logs
            for v in (
                secret,
                EDGE_SECRET,
                session,
                csrf,
                "private-query",
                "private-code",
                ident.subject,
            )
        )
