"""Tests for the attribution middleware and the hourly connection report."""

import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import mcp.types as mt
import pytest
from mcp.shared.exceptions import MCPError
from pydantic import SecretStr
from redis.exceptions import RedisError
from starlette.requests import Request

from deapi_mcp import attribution, attribution_middleware, deapi_client
from deapi_mcp.attribution import (
    HEADER,
    Attribution,
    current_attribution,
    sign,
    sign_outbound,
    token_fingerprint,
)
from deapi_mcp.attribution_middleware import AttributionMiddleware, _pending
from deapi_mcp.attribution_store import (
    InMemoryAttributionStore,
    RedisAttributionStore,
    client_key,
    reset_attribution_store,
)
from deapi_mcp.auth import current_deapi_token
from deapi_mcp.config import settings

KEY = "test-attribution-key-0123456789abcdef"
TOKEN = "test-deapi-token"
UA = "Raycast/1.2.3"
REPORT_PATH = "/api/v2/mcp/connections"


class FakeApi:
    def __init__(self) -> None:
        self.status = 204
        self.error: Exception | None = None
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status)

    @property
    def reports(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == REPORT_PATH]


class Next:
    """call_next: records the attribution it ran under and answers like a tool."""

    def __init__(self) -> None:
        self.seen: list[Attribution | None] = []

    async def __call__(self, context):
        self.seen.append(current_attribution.get())
        return "tool-result"


def _decode(header: str) -> dict:
    payload = header.split(".")[2]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))


def _http_request(query: bytes = b"source=raycast", user_agent: str = UA) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "query_string": query,
            "headers": [(b"user-agent", user_agent.encode())],
        }
    )


def _initialize(name: str = "Raycast", version: str = "1.2.3") -> MagicMock:
    message = mt.InitializeRequest(
        params=mt.InitializeRequestParams(
            protocol_version="2025-06-18",
            capabilities=mt.ClientCapabilities(),
            client_info=mt.Implementation(name=name, version=version),
        )
    )
    return MagicMock(method="initialize", message=message, fastmcp_context=None)


def _tool_call(session_info: tuple[str, str] | None = None, fastmcp_context=...) -> MagicMock:
    if fastmcp_context is ...:
        params = None
        if session_info is not None:
            params = SimpleNamespace(
                client_info=mt.Implementation(name=session_info[0], version=session_info[1])
            )
        fastmcp_context = SimpleNamespace(session=SimpleNamespace(client_params=params))
    return MagicMock(method="tools/call", message=MagicMock(), fastmcp_context=fastmcp_context)


async def _drain() -> None:
    while _pending:
        await asyncio.gather(*list(_pending))
        await asyncio.sleep(0)


def _warnings(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith("deapi_mcp")
    ]


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    monkeypatch.setattr(settings, "deapi_api_base_url", "https://api.example.com")
    monkeypatch.setattr(settings, "deapi_api_version", "v2")
    monkeypatch.setattr(attribution, "_last_warning", None)
    monkeypatch.setattr(attribution_middleware, "_last_source_warning", None)
    attribution_middleware._reported.clear()
    attribution_middleware._local_info.clear()
    yield
    attribution_middleware._reported.clear()
    attribution_middleware._local_info.clear()
    reset_attribution_store()


@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setattr(settings, "attribution_key", SecretStr(KEY))


@pytest.fixture
def store():
    memory = InMemoryAttributionStore()
    reset_attribution_store(memory)
    return memory


@pytest.fixture
def api():
    fake = FakeApi()
    previous = deapi_client._shared_http
    deapi_client._shared_http = httpx.AsyncClient(
        transport=httpx.MockTransport(fake.handler),
        event_hooks={"request": [sign_outbound]},
    )
    try:
        yield fake
    finally:
        deapi_client._shared_http = previous


@pytest.fixture
def token():
    reset = current_deapi_token.set(TOKEN)
    try:
        yield TOKEN
    finally:
        current_deapi_token.reset(reset)


@pytest.fixture
def http(monkeypatch):
    holder = {"request": _http_request()}
    monkeypatch.setattr(attribution_middleware, "get_http_request", lambda: holder["request"])
    return holder


@pytest.fixture(autouse=True)
def hour(monkeypatch):
    now = ["2026120212"]
    monkeypatch.setattr(attribution_middleware, "_utc_hour", lambda: now[0])
    return now


async def test_initialize_sets_attribution_and_stashes_client_info(keyed, store, api, token, http):
    nxt = Next()
    result = await AttributionMiddleware().on_request(_initialize(), nxt)
    await _drain()

    assert result == "tool-result"
    assert nxt.seen == [Attribution("raycast", "Raycast", "1.2.3")]
    assert current_attribution.get() is None
    key = client_key(token_fingerprint(KEY, TOKEN), "raycast", UA)
    assert await store.get_client_info(key) == ("Raycast", "1.2.3")
    assert not _pending


async def test_tool_call_uses_session_client_info_first(keyed, store, api, token, http):
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize(), Next())
    await _drain()

    nxt = Next()
    await middleware.on_request(_tool_call(session_info=("Cursor", "2")), nxt)

    assert nxt.seen == [Attribution("raycast", "Cursor", "2")]


async def test_tool_call_falls_back_to_the_stash_then_to_none(keyed, store, api, token, http):
    key = client_key(token_fingerprint(KEY, TOKEN), "raycast", UA)
    await store.add_client_info(key, "Raycast", "1.2.3")
    middleware = AttributionMiddleware()

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "Raycast", "1.2.3")]

    # The value read from the store is kept in front of it: an empty store changes nothing
    reset_attribution_store(InMemoryAttributionStore())

    class NoSession:
        @property
        def session(self):
            raise RuntimeError("session is not available")

    nxt = Next()
    await middleware.on_request(_tool_call(fastmcp_context=NoSession()), nxt)
    await middleware.on_request(_tool_call(fastmcp_context=None), nxt)
    assert nxt.seen == [Attribution("raycast", "Raycast", "1.2.3")] * 2

    # Another client (a different User-Agent) with nothing stashed anywhere
    http["request"] = _http_request(user_agent="Other/1")
    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", None, None)]
    await _drain()


async def test_first_initialize_keeps_the_client_for_later_tool_calls(
    keyed, store, api, token, http
):
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize("ClientA", "1"), Next())
    second = Next()
    await middleware.on_request(_initialize("ClientB", "2"), second)
    await _drain()

    # The second initialize is still its own client, and reported as such
    assert second.seen == [Attribution("raycast", "ClientB", "2")]
    assert [_decode(r.headers[HEADER])["n"] for r in api.reports] == ["ClientA", "ClientB"]

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "ClientA", "1")]
    key = client_key(token_fingerprint(KEY, TOKEN), "raycast", UA)
    assert await store.get_client_info(key) == ("ClientA", "1")


async def test_first_initialize_wins_across_pods(keyed, store, api, token, http):
    key = client_key(token_fingerprint(KEY, TOKEN), "raycast", UA)
    await store.add_client_info(key, "ClientA", "1")

    # This pod has never seen the key; another pod stored ClientA first
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize("ClientB", "2"), Next())
    await _drain()

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "ClientA", "1")]


async def test_expired_client_goes_to_the_next_initialize(keyed, store, api, token, http):
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize("ClientA", "1"), Next())
    await _drain()

    # The shared key expired; this pod still remembers ClientA
    reset_attribution_store(InMemoryAttributionStore())
    await middleware.on_request(_initialize("ClientC", "3"), Next())
    await _drain()

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "ClientC", "3")]


async def test_rejected_initialize_is_neither_stashed_nor_reported(keyed, store, api, token, http):
    async def rejected(context):
        raise MCPError(code=mt.INVALID_PARAMS, message="Invalid request parameters")

    context = _initialize()
    context.message = None
    with pytest.raises(MCPError):
        await AttributionMiddleware().on_request(context, rejected)
    await _drain()

    assert api.reports == []
    key = client_key(token_fingerprint(KEY, TOKEN), "raycast", UA)
    assert await store.get_client_info(key) is None
    assert current_attribution.get() is None


async def test_rejected_initialize_leaves_the_remembered_client(keyed, store, api, token, http):
    async def rejected(context):
        raise MCPError(code=mt.INVALID_PARAMS, message="Invalid request parameters")

    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize("ClientA", "1"), Next())
    await _drain()
    context = _initialize()
    context.message = None
    with pytest.raises(MCPError):
        await middleware.on_request(context, rejected)
    await _drain()

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "ClientA", "1")]


async def test_initialize_without_a_usable_name_does_not_hold_the_client(
    keyed, store, api, token, http
):
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize(" ", "1"), Next())
    await middleware.on_request(_initialize("ClientB", "2"), Next())
    await _drain()

    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    assert nxt.seen == [Attribution("raycast", "ClientB", "2")]
    # Still a connection, reported without a name
    assert [_decode(r.headers[HEADER]) for r in api.reports][0] == {
        "s": "raycast",
        "n": None,
        "v": "1",
    }


async def test_recording_an_accepted_initialize_never_fails_it(
    keyed, store, api, token, http, caplog, monkeypatch
):
    caplog.set_level(logging.WARNING)

    def broken(*args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(attribution_middleware, "_accept_initialize", broken)
    assert await AttributionMiddleware().on_request(_initialize(), Next()) == "tool-result"
    await _drain()
    assert current_attribution.get() is None
    assert len(_warnings(caplog)) == 1


async def test_source_is_folded_to_lower_case(keyed, store, api, token, http, caplog):
    caplog.set_level(logging.WARNING)
    http["request"] = _http_request(query=b"source=Raycast")
    nxt = Next()
    await AttributionMiddleware().on_request(_initialize(), nxt)
    await _drain()

    assert nxt.seen == [Attribution("raycast", "Raycast", "1.2.3")]
    assert _warnings(caplog) == []


async def test_ignored_source_is_a_warning_of_its_own(keyed, store, api, token, http, caplog):
    caplog.set_level(logging.WARNING)
    middleware = AttributionMiddleware()

    # Absent or empty: nothing to warn about
    for query in (b"", b"source="):
        http["request"] = _http_request(query=query)
        await middleware.on_request(_tool_call(), Next())
    await _drain()
    assert _warnings(caplog) == []

    http["request"] = _http_request(query=b"source=ray.cast%0Aforged")
    nxt = Next()
    await middleware.on_request(_tool_call(), nxt)
    await middleware.on_request(_tool_call(), nxt)
    await _drain()
    assert nxt.seen == [Attribution(None, None, None)] * 2
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "'ray.cast\\nforged'" in warnings[0].getMessage()

    # Its throttle is its own: a failing report still gets its warning this minute
    api.status = 500
    http["request"] = _http_request(query=b"source=other")
    await middleware.on_request(_initialize(), Next())
    await _drain()
    assert len(_warnings(caplog)) == 2


async def test_initialize_without_source_still_reports_with_source_none(
    keyed, store, api, token, http
):
    http["request"] = _http_request(query=b"")
    nxt = Next()
    await AttributionMiddleware().on_request(_initialize(), nxt)
    await _drain()

    assert nxt.seen == [Attribution(None, "Raycast", "1.2.3")]
    assert len(api.reports) == 1
    assert _decode(api.reports[0].headers[HEADER]) == {"s": None, "n": "Raycast", "v": "1.2.3"}


async def test_report_posts_once_per_hour_with_a_signed_header(
    keyed, store, api, token, http, hour
):
    middleware = AttributionMiddleware()
    await middleware.on_request(_initialize(), Next())
    await middleware.on_request(_tool_call(), Next())
    await middleware.on_request(_tool_call(), Next())
    await _drain()

    assert len(api.reports) == 1
    report = api.reports[0]
    assert report.method == "POST"
    assert str(report.url) == "https://api.example.com/api/v2/mcp/connections"
    assert report.headers["Authorization"] == f"Bearer {TOKEN}"
    assert report.headers["Accept"] == "application/json"
    assert report.content == b""
    header = report.headers[HEADER]
    ts = int(header.split(".")[1])
    assert header == sign(KEY, TOKEN, Attribution("raycast", "Raycast", "1.2.3"), ts)

    hour[0] = "2026120213"
    await middleware.on_request(_tool_call(), Next())
    await _drain()
    assert len(api.reports) == 2


async def test_second_pod_is_deduplicated_through_the_store(keyed, store, api, token, http):
    await AttributionMiddleware().on_request(_initialize(), Next())
    await _drain()
    assert len(api.reports) == 1

    # A fresh pod: nothing reported in its memory, the same shared store
    attribution_middleware._reported.clear()
    attribution_middleware._local_info.clear()
    await AttributionMiddleware().on_request(_tool_call(), Next())
    await _drain()
    assert len(api.reports) == 1


class _RedisDown:
    def __init__(self) -> None:
        self.calls = 0

    async def get(self, *args, **kwargs):
        self.calls += 1
        raise RedisError("down")

    set = get


async def test_redis_down_reports_once_per_hour_and_tool_still_answers(
    keyed, api, token, http, caplog
):
    caplog.set_level(logging.WARNING)
    client = _RedisDown()
    reset_attribution_store(RedisAttributionStore(client))
    middleware = AttributionMiddleware()

    results = []
    for _ in range(3):
        started = time.monotonic()
        results.append(await middleware.on_request(_tool_call(), Next()))
        assert time.monotonic() - started < 0.1
    await _drain()

    assert results == ["tool-result"] * 3
    assert len(api.reports) == 1
    assert client.calls == 1
    assert len(_warnings(caplog)) <= 1


async def test_api_failure_is_a_throttled_warning(keyed, store, api, token, http, caplog):
    caplog.set_level(logging.WARNING)
    api.status = 500
    middleware = AttributionMiddleware()

    assert await middleware.on_request(_initialize(), Next()) == "tool-result"
    await _drain()
    assert len(api.reports) == 1
    assert len(_warnings(caplog)) == 1

    # Another tuple whose report cannot even connect: still one warning this minute
    api.error = httpx.ConnectError("refused")
    http["request"] = _http_request(query=b"source=other")
    assert await middleware.on_request(_initialize(), Next()) == "tool-result"
    await _drain()
    assert len(api.reports) == 2
    assert len(_warnings(caplog)) == 1
    assert TOKEN not in caplog.text


async def test_unexpected_report_error_still_serves_the_request(
    keyed, store, api, token, http, caplog, monkeypatch
):
    caplog.set_level(logging.WARNING)

    def broken(*args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(attribution_middleware, "_report_once", broken)
    middleware = AttributionMiddleware()

    nxt = Next()
    assert await middleware.on_request(_tool_call(), nxt) == "tool-result"
    assert nxt.seen == [None]
    assert current_attribution.get() is None

    # A tool's own error is raised as it is, not chained to the attribution error
    async def failing_tool(context):
        raise ValueError("tool failed")

    with pytest.raises(ValueError) as raised:
        await middleware.on_request(_tool_call(), failing_tool)
    assert raised.value.__context__ is None
    assert current_attribution.get() is None
    await _drain()
    assert len(_warnings(caplog)) == 1


async def test_lone_surrogate_client_name_is_served(keyed, store, api, token, http, caplog):
    caplog.set_level(logging.WARNING)
    nxt = Next()
    result = await AttributionMiddleware().on_request(
        _tool_call(session_info=("Ray\ud83dcast", "1\udc00")), nxt
    )
    await _drain()

    assert result == "tool-result"
    assert nxt.seen == [Attribution("raycast", "Raycast", "1")]
    assert len(api.reports) == 1
    assert _decode(api.reports[0].headers[HEADER]) == {"s": "raycast", "n": "Raycast", "v": "1"}
    assert _warnings(caplog) == []


async def test_no_key_or_no_token_is_a_pass_through(monkeypatch, api, http):
    spy = MagicMock()
    spy.get_client_info = AsyncMock(return_value=None)
    spy.add_client_info = AsyncMock(return_value=True)
    spy.claim = AsyncMock(return_value=True)
    reset_attribution_store(spy)
    middleware = AttributionMiddleware()
    nxt = Next()

    # A token but no key
    monkeypatch.setattr(settings, "attribution_key", None)
    reset = current_deapi_token.set(TOKEN)
    try:
        assert await middleware.on_request(_initialize(), nxt) == "tool-result"
        await middleware.on_request(_tool_call(), nxt)
    finally:
        current_deapi_token.reset(reset)

    # A key but no token, or a blank one
    monkeypatch.setattr(settings, "attribution_key", SecretStr(KEY))
    await middleware.on_request(_initialize(), nxt)
    reset = current_deapi_token.set("")
    try:
        await middleware.on_request(_tool_call(), nxt)
    finally:
        current_deapi_token.reset(reset)
    await _drain()

    assert nxt.seen == [None] * 4
    spy.get_client_info.assert_not_called()
    spy.add_client_info.assert_not_called()
    spy.claim.assert_not_called()
    assert api.requests == []


def test_initialize_over_http_records_client_info(app_client, auth_headers, monkeypatch, api):
    from deapi_mcp.server_remote import mcp

    monkeypatch.setattr(settings, "attribution_key", SecretStr(KEY))
    reset_attribution_store(InMemoryAttributionStore())
    # Installed once, outermost: API calls made by other middleware are attributed too
    assert sum(isinstance(m, AttributionMiddleware) for m in mcp.middleware) == 1
    assert isinstance(mcp.middleware[0], AttributionMiddleware)
    attributed: list[Attribution] = []
    real_report_once = attribution_middleware._report_once

    def report_once(token, fingerprint, value):
        attributed.append(value)
        real_report_once(token, fingerprint, value)

    monkeypatch.setattr(attribution_middleware, "_report_once", report_once)

    r = app_client.post(
        "/mcp?source=raycast",
        headers=auth_headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "Raycast", "version": "1.2.3"},
            },
        },
    )
    assert r.status_code == 200

    # The report runs in the background on the app's own event loop
    deadline = time.monotonic() + 5
    while not api.reports and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(api.reports) == 1
    header = api.reports[0].headers[HEADER]
    assert _decode(header) == {"s": "raycast", "n": "Raycast", "v": "1.2.3"}
    bearer = "test-deapi-token-123"
    assert api.reports[0].headers["Authorization"] == f"Bearer {bearer}"
    ts = int(header.split(".")[1])
    assert header == sign(KEY, bearer, Attribution("raycast", "Raycast", "1.2.3"), ts)

    # A later request from the same client finds the stash: same tuple, no second report
    r = app_client.post(
        "/mcp?source=raycast",
        headers={**auth_headers, "MCP-Protocol-Version": "2025-06-18"},
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    assert r.status_code == 200
    assert attributed == [Attribution("raycast", "Raycast", "1.2.3")] * 2
    time.sleep(0.2)
    assert len(api.reports) == 1


def test_rejected_initialize_over_http_is_neither_reported_nor_stashed(
    app_client, auth_headers, monkeypatch, api
):
    monkeypatch.setattr(settings, "attribution_key", SecretStr(KEY))
    memory = InMemoryAttributionStore()
    reset_attribution_store(memory)
    stashed = client_key(token_fingerprint(KEY, "test-deapi-token-123"), "raycast", "testclient")

    def initialize(client_info: object) -> httpx.Response:
        return app_client.post(
            "/mcp?source=raycast",
            headers={**auth_headers, "User-Agent": "testclient"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": client_info,
                },
            },
        )

    r = initialize({"name": 12345, "version": 6})
    assert "-32602" in r.text
    time.sleep(0.2)
    assert api.reports == []
    assert asyncio.run(memory.get_client_info(stashed)) is None

    # A rejected initialize after a good one leaves the stashed client as it was
    assert initialize({"name": "Raycast", "version": "1.2.3"}).status_code == 200
    initialize({"name": 12345, "version": 6})
    time.sleep(0.2)
    assert asyncio.run(memory.get_client_info(stashed)) == ("Raycast", "1.2.3")
    assert [_decode(r.headers[HEADER]) for r in api.reports] == [
        {"s": "raycast", "n": "Raycast", "v": "1.2.3"}
    ]


def test_tool_call_over_http_signs_the_outbound_api_request(
    app_client, auth_headers, monkeypatch, api
):
    monkeypatch.setattr(settings, "attribution_key", SecretStr(KEY))
    reset_attribution_store(InMemoryAttributionStore())
    plain = api.handler

    def handler(request: httpx.Request) -> httpx.Response:
        plain(request)
        if request.url.path == REPORT_PATH:
            return httpx.Response(204)
        return httpx.Response(200, json={"data": {"balance": 1.5}})

    deapi_client._shared_http = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [sign_outbound]},
    )
    base = {**auth_headers, "MCP-Protocol-Version": "2025-06-18"}

    r = app_client.post(
        "/mcp?source=raycast",
        headers=auth_headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "Raycast", "version": "1.2.3"},
            },
        },
    )
    assert r.status_code == 200
    r = app_client.post(
        "/mcp?source=raycast",
        headers=base,
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "get_balance", "arguments": {}},
        },
    )
    assert r.status_code == 200

    calls = [
        req for req in api.requests if req.url.path.endswith("balance") and req.method == "GET"
    ]
    assert len(calls) == 1
    assert calls[0].headers["Authorization"] == "Bearer test-deapi-token-123"
    assert _decode(calls[0].headers[HEADER]) == {"s": "raycast", "n": "Raycast", "v": "1.2.3"}
