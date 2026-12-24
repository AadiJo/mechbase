"""API-key auth for REST and OAuth for MCP. Neither needs an index or model calls."""

import json
from typing import ClassVar

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from mcp.server.auth.provider import AccessToken
from qdrant_client import QdrantClient

from app.api import auth, main
from app.api.auth import ApiKeyContext
from app.api.main import app
from app.mcp.auth import ClerkTokenVerifier, clerk_token_verifier
from app.rag.config import Settings, get_settings
from app.rag.models import SearchResponse
from app.rag.retrieval import Retriever

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1.0"},
    },
}


def test_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_search_requires_api_key() -> None:
    client = TestClient(app)
    response = client.post("/search", json={"query": "shooter"})
    assert response.status_code == 401


def test_validate_api_key_accepts_valid_key(monkeypatch) -> None:
    def fake_validate_mechbase_api_key(value, settings=None):
        return ApiKeyContext(
            api_key_id="api_key_test",
            organization_id="workspace_test",
            permissions=("search:read",),
        )

    monkeypatch.setattr(auth, "validate_mechbase_api_key", fake_validate_mechbase_api_key)
    client = TestClient(app)
    response = client.get("/auth/validate", headers={"Authorization": "Bearer sk_test"})

    assert response.status_code == 200
    assert response.json() == {
        "valid": True,
        "apiKeyId": "api_key_test",
        "workspaceId": "workspace_test",
        "permissions": ["search:read"],
    }


def test_rate_limit_defaults_to_20_requests() -> None:
    settings = Settings()
    assert settings.qdrant_timeout_seconds == 10
    assert settings.rate_limit_enabled is True
    assert settings.rate_limit_max_requests == 20
    assert settings.rate_limit_window_seconds == 60


def test_validate_api_key_sends_rate_limit_config(monkeypatch) -> None:
    posted = {}

    class FakeResponse:
        status_code = 200
        headers: ClassVar[dict[str, str]] = {}

        def json(self):
            return {
                "valid": True,
                "apiKeyId": "api_key_test",
                "workspaceId": "workspace_test",
                "permissions": ["search:read"],
            }

    def fake_post(url, **kwargs):
        posted["url"] = url
        posted.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(auth.httpx, "post", fake_post)
    settings = Settings(
        CONVEX_HTTP_URL="https://example.convex.site",
        CONVEX_RECORDING_SECRET="secret",
        RATE_LIMIT_MAX_REQUESTS=7,
        RATE_LIMIT_WINDOW_SECONDS=30,
    )

    context = auth.validate_mechbase_api_key("sk_test", settings=settings)

    assert context.api_key_id == "api_key_test"
    assert posted["json"]["rateLimit"] == {
        "enabled": True,
        "maxRequests": 7,
        "windowSeconds": 30,
    }


def test_validate_api_key_maps_rate_limit_response(monkeypatch) -> None:
    class FakeResponse:
        status_code = 429
        headers: ClassVar[dict[str, str]] = {
            "retry-after": "12",
            "x-ratelimit-limit": "20",
            "x-ratelimit-remaining": "0",
            "x-ratelimit-reset": "1710000000000",
        }

        def json(self):
            return {"error": "API key rate limit exceeded."}

    def fake_post(url, **kwargs):
        return FakeResponse()

    monkeypatch.setattr(auth.httpx, "post", fake_post)
    settings = Settings(
        CONVEX_HTTP_URL="https://example.convex.site",
        CONVEX_RECORDING_SECRET="secret",
    )

    client = TestClient(app)

    def fake_get_settings():
        return settings

    monkeypatch.setattr(auth, "get_settings", fake_get_settings)
    response = client.get("/auth/validate", headers={"Authorization": "Bearer sk_test"})

    assert response.status_code == 429
    assert response.json() == {"detail": "API key rate limit exceeded."}
    assert response.headers["retry-after"] == "12"
    assert response.headers["x-ratelimit-limit"] == "20"
    assert response.headers["x-ratelimit-remaining"] == "0"
    assert response.headers["x-ratelimit-reset"] == "1710000000000"


def test_search_rejects_key_without_required_permission(monkeypatch) -> None:
    def fake_validate_mechbase_api_key(value, settings=None):
        return ApiKeyContext(
            api_key_id="api_key_test",
            organization_id="workspace_test",
            permissions=("other:read",),
        )

    monkeypatch.setattr(auth, "validate_mechbase_api_key", fake_validate_mechbase_api_key)
    client = TestClient(app)
    response = client.post(
        "/search",
        headers={"Authorization": "Bearer sk_test"},
        json={"query": "shooter"},
    )
    assert response.status_code == 403


def test_search_accepts_valid_key_and_records_usage(monkeypatch) -> None:
    recorded = {}

    def fake_validate_mechbase_api_key(value, settings=None):
        return ApiKeyContext(
            api_key_id="api_key_test",
            organization_id="workspace_test",
            permissions=("search:read",),
        )

    def fake_search(request):
        return SearchResponse(query=request.query, results=[])

    def fake_record_usage(**kwargs):
        recorded.update(kwargs)

    monkeypatch.setattr(auth, "validate_mechbase_api_key", fake_validate_mechbase_api_key)
    monkeypatch.setattr(app.state.retriever, "search", fake_search)
    monkeypatch.setattr(main, "record_usage", fake_record_usage)

    client = TestClient(app)
    response = client.post(
        "/search",
        headers={"Authorization": "Bearer sk_test"},
        json={"query": "shooter"},
    )

    assert response.status_code == 200
    assert response.json()["query"] == "shooter"
    assert response.json()["results"] == []
    assert recorded["context"].api_key_id == "api_key_test"
    assert recorded["status_code"] == 200


def test_similar_rejects_unbounded_result_windows(monkeypatch) -> None:
    def fake_validate_mechbase_api_key(value, settings=None):
        return ApiKeyContext(
            api_key_id="api_key_test",
            organization_id="workspace_test",
            permissions=("search:read",),
        )

    monkeypatch.setattr(auth, "validate_mechbase_api_key", fake_validate_mechbase_api_key)
    response = TestClient(app).get(
        "/similar",
        params={"result_id": "result", "top_k": 1_000_000},
        headers={"Authorization": "Bearer sk_test"},
    )

    assert response.status_code == 422


def test_clerk_token_verifier_accepts_active_tokens() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "clerk_idp_oauth_access_token",
                "id": "oat_test",
                "client_id": "client_test",
                "subject": "user_test",
                "scopes": ["openid"],
                "revoked": False,
                "revocation_reason": None,
                "expired": False,
                "expiration": 2_000_000_000,
                "created_at": 1_900_000_000,
                "updated_at": 1_900_000_000,
            },
        )

    async def verify() -> AccessToken | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = ClerkTokenVerifier(
                secret_key="sk_test",
                issuer_url="https://clerk.example.com",
                resource_url="https://api.example.com/mcp",
                http_client=client,
            )
            return await verifier.verify_token("oauth_test")

    access_token = anyio.run(verify)

    assert access_token is not None
    assert access_token.client_id == "client_test"
    assert access_token.subject == "user_test"
    assert access_token.scopes == ["openid"]
    assert access_token.expires_at == 2_000_000_000
    assert requests[0].headers["authorization"] == "Bearer sk_test"
    assert json.loads(requests[0].content) == {"access_token": "oauth_test"}


def test_clerk_token_verifier_rejects_inactive_tokens() -> None:
    async def verify() -> AccessToken | None:
        transport = httpx.MockTransport(
            lambda _request: httpx.Response(200, json={"active": False})
        )
        async with httpx.AsyncClient(transport=transport) as client:
            verifier = ClerkTokenVerifier(
                secret_key="sk_test",
                issuer_url="https://clerk.example.com",
                resource_url="https://api.example.com/mcp",
                http_client=client,
            )
            return await verifier.verify_token("oauth_test")

    assert anyio.run(verify) is None


@pytest.mark.parametrize(
    ("audience", "required", "status"),
    [
        (["https://other.example.com/api"], False, 401),
        (["https://other.example.com/api"], True, 401),
        (["https://api.example.com/mcp"], True, 200),
        (["https://api.example.com/mcp/"], True, 200),
        (["https://other.example.com/api", "https://api.example.com/mcp"], False, 200),
        # Clerk omits `aud` when its "Include Audience" setting is off.
        (None, False, 200),
        (None, True, 401),
    ],
)
def test_mcp_refuses_tokens_issued_for_another_resource(
    audience: list[str] | None, required: bool, status: int
) -> None:
    """Drives POST /mcp with Clerk's documented verify response behind it."""
    settings = Settings(
        MCP_PUBLIC_BASE_URL="https://api.example.com",
        CLERK_OAUTH_ISSUER_URL="https://clerk.example.com",
        MCP_REQUIRE_TOKEN_AUDIENCE=required,
    )
    payload = {
        "object": "clerk_idp_oauth_access_token",
        "id": "oat_test",
        "client_id": "client_test",
        "subject": "user_test",
        "scopes": ["openid"],
        "revoked": False,
        "revocation_reason": None,
        "expired": False,
        "expiration": None,
        "created_at": 1_900_000_000,
        "updated_at": 1_900_000_000,
    }
    if audience is not None:
        payload["aud"] = audience
    clerk = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
    )
    verifier = clerk_token_verifier(
        settings.model_copy(update={"clerk_secret_key": "sk_test"}), http_client=clerk
    )
    retriever = Retriever(settings, client=QdrantClient(location=":memory:"))
    app = main.create_app(settings, retriever=retriever, token_verifier=verifier)
    with TestClient(app) as client:
        response = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer oauth_test",
                "Accept": "application/json, text/event-stream",
            },
            json=INITIALIZE,
        )
    assert response.status_code == status, response.text


def test_mcp_discovery_is_public_and_api_keys_are_rejected() -> None:
    client = TestClient(app)
    settings = get_settings()

    metadata = client.get("/.well-known/oauth-protected-resource/mcp")
    assert metadata.status_code == 200
    assert metadata.json()["resource"] == settings.mcp_endpoint_url
    assert metadata.json()["authorization_servers"] == [
        str(settings.clerk_oauth_issuer_url).rstrip("/")
    ]

    response = client.post(
        "/mcp",
        headers={
            "Authorization": "Bearer mb_frontend_api_key",
            "Content-Type": "application/json",
        },
        json=INITIALIZE,
    )
    assert response.status_code == 401
    assert "resource_metadata=" in response.headers["www-authenticate"]
