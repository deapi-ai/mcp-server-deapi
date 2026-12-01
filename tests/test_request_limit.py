"""The MCP endpoint refuses a request body larger than DEAPI_MAX_REQUEST_MB with 413."""

import pytest

from deapi_mcp.config import settings
from deapi_mcp.request_limit import max_request_bytes

MB = 1024 * 1024


def test_default_is_the_mcp_librarys_own_limit():
    """One setting governs the body: 4 MiB, never above what the MCP library itself takes."""
    from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE

    assert settings.max_request_mb == 4
    assert max_request_bytes() == 4 * MB
    assert max_request_bytes() <= DEFAULT_MAX_REQUEST_BODY_SIZE


def test_the_setting_cannot_go_above_the_librarys_limit():
    from pydantic import ValidationError

    from deapi_mcp.config import Settings

    with pytest.raises(ValidationError):
        Settings(max_request_mb=5, _env_file=None)
    assert Settings(max_request_mb=2, _env_file=None).max_request_mb == 2


def test_a_lower_limit_is_applied(monkeypatch):
    monkeypatch.setattr(settings, "max_request_mb", 3)
    assert max_request_bytes() == 3 * MB


def _tools_call(size: int) -> bytes:
    """A tools/call of check_job_status whose job_id makes the body about ``size`` bytes.

    The tool refuses such an id before any request, so nothing leaves the test.
    """
    import json

    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "check_job_status", "arguments": {"job_id": "x"}},
    }
    pad = size - len(json.dumps(body))
    body["params"]["arguments"]["job_id"] = "x" * pad
    return json.dumps(body).encode()


def test_a_5_mib_tools_call_is_refused(app_client, auth_headers):
    response = app_client.post(
        "/mcp",
        headers={**auth_headers, "MCP-Protocol-Version": "2025-06-18"},
        content=_tools_call(5 * MB),
    )
    assert response.status_code == 413


def test_a_3_mib_tools_call_passes_the_body_limit(app_client, auth_headers):
    response = app_client.post(
        "/mcp",
        headers={**auth_headers, "MCP-Protocol-Version": "2025-06-18"},
        content=_tools_call(3 * MB),
    )
    assert response.status_code == 200
    assert "Invalid job_id" in response.text  # the tool answered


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


# --- the MCP library's log of a body cut at the cap ------------------------------------------


def _record(error):
    import logging
    import sys

    try:
        raise error
    except BaseException:
        exc_info = sys.exc_info()
    return logging.LogRecord(
        "mcp.server.streamable_http",
        logging.ERROR,
        __file__,
        1,
        "Error handling POST request",
        (),
        exc_info,
    )


def test_the_filter_drops_only_a_disconnect_after_a_cut():
    from contextvars import copy_context

    from starlette.requests import ClientDisconnect

    from deapi_mcp import request_limit

    log_filter = request_limit.CutBodyLogFilter()
    # not cut: every record passes, a disconnect included
    assert log_filter.filter(_record(ClientDisconnect()))
    assert log_filter.filter(_record(RuntimeError("boom")))

    def after_cut():
        request_limit._body_cut.set(True)
        return (
            log_filter.filter(_record(ClientDisconnect())),
            log_filter.filter(_record(RuntimeError("boom"))),
        )

    dropped_disconnect, kept_other = copy_context().run(after_cut)
    assert dropped_disconnect is False
    assert kept_other is True


def test_the_filter_is_installed_once():
    import logging

    from deapi_mcp.request_limit import (
        MCP_TRANSPORT_LOGGER,
        CutBodyLogFilter,
        install_cut_body_log_filter,
    )
    from deapi_mcp.server_remote import quiet_http_client_logs

    quiet_http_client_logs()
    install_cut_body_log_filter()
    quiet_http_client_logs()
    filters = logging.getLogger(MCP_TRANSPORT_LOGGER).filters
    assert sum(isinstance(f, CutBodyLogFilter) for f in filters) == 1


def test_a_body_cut_at_the_cap_logs_no_error_traceback(app_client, auth_headers, one_mb, caplog):
    import logging

    def chunks():
        for _ in range(3):
            yield b"x" * (MB // 2)

    caplog.set_level(logging.DEBUG)
    headers = {k: v for k, v in auth_headers.items() if k.lower() != "content-length"}
    response = app_client.post("/mcp", headers=headers, content=chunks())
    assert response.status_code == 413
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not [r for r in errors if "Error handling POST request" in r.getMessage()]
