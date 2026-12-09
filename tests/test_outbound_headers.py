"""The core names itself and the tool call on requests to the deAPI API, and only there."""

import deapi_sdk as sdk
import httpx
import pytest
from pydantic import SecretStr

import deapi_mcp
from deapi_mcp import attribution_middleware, deapi_client
from deapi_mcp.attribution import Attribution, sign_outbound
from deapi_mcp.attribution_store import InMemoryAttributionStore, reset_attribution_store
from deapi_mcp.auth import current_deapi_token
from deapi_mcp.config import settings
from deapi_mcp.deapi_client import OUTBOUND_HOOKS, DeapiClient
from deapi_mcp.observability import current_call_id
from deapi_mcp.outbound import USER_AGENT, identify_outbound

CALL_ID = "11111111-1111-4111-8111-111111111111"
EXPECTED_UA = f"deapi-mcp/{deapi_mcp.__version__} deapi-sdk/{sdk.__version__}"


@pytest.fixture(autouse=True)
def _api(monkeypatch):
    monkeypatch.setattr(settings, "deapi_api_base_url", "https://api.example.com")
    monkeypatch.setattr(settings, "deapi_api_version", "v2")


@pytest.fixture
def call_id():
    token = current_call_id.set(CALL_ID)
    yield CALL_ID
    current_call_id.reset(token)


def _client(handler, **kwargs) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": list(OUTBOUND_HOOKS)},
        **kwargs,
    )


async def _send(url: str) -> httpx.Request:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    async with _client(record) as client:
        await client.get(url)
    return seen[0]


async def test_api_request_gets_the_call_id_and_the_user_agent(call_id):
    request = await _send("https://api.example.com/api/v2/jobs/x")
    assert request.headers["X-Request-Id"] == CALL_ID
    assert request.headers["User-Agent"] == EXPECTED_UA
    assert USER_AGENT == EXPECTED_UA


async def test_without_a_call_id_only_the_user_agent_is_set():
    request = await _send("https://api.example.com/api/v2/jobs/x")
    assert "X-Request-Id" not in request.headers
    assert request.headers["User-Agent"] == EXPECTED_UA


@pytest.mark.parametrize(
    "url",
    [
        "https://media.example.com/f.png",
        "https://api.example.com:8443/x",
        "https://hooks.example.com/webhooks/deapi",
    ],
)
async def test_headers_only_for_api_host_and_port(call_id, url):
    request = await _send(url)
    assert "X-Request-Id" not in request.headers
    assert request.headers["User-Agent"].startswith("python-httpx/")


async def test_redirect_to_another_host_gets_no_headers(call_id):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.example.com":
            return httpx.Response(302, headers={"Location": "https://other.example.com/x"})
        return httpx.Response(204)

    async with _client(handler, follow_redirects=True) as client:
        await client.get("https://api.example.com/api/v2/jobs/x")

    assert [r.url.host for r in seen] == ["api.example.com", "other.example.com"]
    assert seen[0].headers["X-Request-Id"] == CALL_ID
    assert "X-Request-Id" not in seen[1].headers
    assert seen[1].headers["User-Agent"] != USER_AGENT


async def test_rate_limit_retry_keeps_the_same_id(call_id, monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, json={"message": "slow"}, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"data": {"status": "done", "request_id": "x"}})

    previous = deapi_client._shared_http
    deapi_client._shared_http = _client(handler)
    reset = current_deapi_token.set("tok")
    try:
        async with DeapiClient("tok") as client:
            try:
                await client.get_job_status("0b9a5a52-0000-4000-8000-000000000000")
            except Exception:  # the answer's shape is not under test, the requests are
                pass
    finally:
        current_deapi_token.reset(reset)
        await deapi_client._shared_http.aclose()
        deapi_client._shared_http = previous

    assert len(seen) == 2
    assert [r.headers["X-Request-Id"] for r in seen] == [CALL_ID, CALL_ID]


async def test_the_shared_pool_uses_the_shared_hook_list(monkeypatch):
    monkeypatch.setattr(deapi_client, "_shared_http", None)
    try:
        pool = deapi_client._shared_http_client()
        assert pool.event_hooks["request"] == OUTBOUND_HOOKS
        assert pool.event_hooks["request"] is not OUTBOUND_HOOKS
        assert OUTBOUND_HOOKS == [sign_outbound, identify_outbound]
    finally:
        await pool.aclose()


async def test_connection_report_carries_no_call_id(call_id, monkeypatch):
    monkeypatch.setattr(
        settings, "attribution_key", SecretStr("test-attribution-key-0123456789abcdef")
    )
    reset_attribution_store(InMemoryAttributionStore())
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    previous = deapi_client._shared_http
    deapi_client._shared_http = _client(handler)
    try:
        await attribution_middleware.report_connection(
            "tok", Attribution("raycast", "Raycast", "1"), "2026-01-01T00"
        )
    finally:
        await deapi_client._shared_http.aclose()
        deapi_client._shared_http = previous
        reset_attribution_store()

    assert len(seen) == 1
    assert seen[0].url.path.endswith("/mcp/connections")
    assert seen[0].headers["User-Agent"] == USER_AGENT
    assert "X-Request-Id" not in seen[0].headers
    assert current_call_id.get() == CALL_ID
