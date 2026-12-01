"""The MCP endpoint refuses a request body larger than DEAPI_MAX_REQUEST_MB with 413."""

import pytest

from deapi_mcp.config import settings
from deapi_mcp.request_limit import max_request_bytes

MB = 1024 * 1024


def test_default_follows_the_upload_limit_in_base64(monkeypatch):
    monkeypatch.setattr(settings, "max_request_mb", None)
    monkeypatch.setattr(settings, "max_upload_mb", 75)
    assert max_request_bytes() == 110 * MB  # 75 MB as base64 is 100 MB, plus 10 MB


def test_an_explicit_limit_wins(monkeypatch):
    monkeypatch.setattr(settings, "max_request_mb", 3)
    assert max_request_bytes() == 3 * MB


@pytest.fixture
def one_mb(monkeypatch):
    monkeypatch.setattr(settings, "max_request_mb", 1)


def test_a_declared_length_over_the_limit_is_refused(app_client, auth_headers, one_mb):
    response = app_client.post("/mcp", headers=auth_headers, content=b"x" * (MB + 1))
    assert response.status_code == 413
    assert response.json()["error"] == "request_too_large"


def test_a_streamed_body_over_the_limit_is_refused(app_client, auth_headers, one_mb):
    def chunks():
        for _ in range(3):
            yield b"x" * (MB // 2)

    headers = {k: v for k, v in auth_headers.items() if k.lower() != "content-length"}
    response = app_client.post("/mcp", headers=headers, content=chunks())
    assert response.status_code == 413


def test_a_body_within_the_limit_reaches_the_server(app_client, auth_headers, one_mb):
    response = app_client.post(
        "/mcp",
        headers={**auth_headers, "MCP-Protocol-Version": "2025-06-18"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert response.status_code == 200
    assert "text_to_image" in response.text


def test_other_routes_are_not_limited_here(app_client, one_mb):
    response = app_client.post("/token", content=b"x" * (MB + 1))
    assert response.status_code != 413


async def test_an_unauthenticated_request_is_refused_without_reading_its_body(app_client, one_mb):
    """Authentication answers first: the body (declared within the cap) is never pulled."""
    pulled = []

    async def receive():
        pulled.append(1)
        return {"type": "http.request", "body": b"x" * 1024, "more_body": True}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"mcp.test"),
            (b"content-type", b"application/json"),
            (b"content-length", str(MB // 2).encode()),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("mcp.test", 80),
    }
    await app_client.app(scope, receive, send)

    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 401
    assert pulled == []
