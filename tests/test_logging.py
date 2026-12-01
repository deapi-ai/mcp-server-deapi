"""The server's log keeps request URLs out: the HTTP client's loggers report warnings only."""

import logging

import pytest

from deapi_mcp.server_remote import QUIET_LOGGERS, configure_logging, quiet_http_client_logs


@pytest.fixture
def restore_levels():
    names = (*QUIET_LOGGERS, "deapi_mcp")
    saved = {name: logging.getLogger(name).level for name in names}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


def test_http_client_request_lines_are_not_logged(restore_levels, caplog):
    configure_logging()
    caplog.set_level(logging.INFO)

    logging.getLogger("httpx").info("HTTP Request: GET https://cdn.example.com/r.png?token=abc")
    logging.getLogger("httpcore").info("send_request_headers.started url=https://example.com/x")
    logging.getLogger("deapi_mcp.polling_manager").info("own line")

    assert "token=abc" not in caplog.text
    assert "example.com/x" not in caplog.text
    assert "own line" in caplog.text


def test_http_client_warnings_still_reach_the_log(restore_levels, caplog):
    configure_logging()
    caplog.set_level(logging.INFO)

    logging.getLogger("httpx").warning("connection pool full")

    assert "connection pool full" in caplog.text


def test_building_the_app_quiets_the_http_client_without_touching_the_root(
    restore_levels, monkeypatch
):
    """A deployment that calls create_app()/build_app() with its own logging gets it too."""
    from deapi_mcp import server_remote

    root_level = logging.getLogger().level
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)

    def stop(host):
        raise RuntimeError("stop after the logging step")

    # create_app() quiets the loggers first; stop it at its next step (no app is built)
    monkeypatch.setattr(server_remote, "require_jwt_secret_key", stop)
    with pytest.raises(RuntimeError, match="stop after"):
        server_remote.create_app()

    for name in QUIET_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING
    assert logging.getLogger().level == root_level


def test_quieting_is_idempotent_and_keeps_a_stricter_level(restore_levels):
    logging.getLogger("httpx").setLevel(logging.ERROR)
    logging.getLogger("httpcore").setLevel(logging.DEBUG)
    quiet_http_client_logs()
    quiet_http_client_logs()
    assert logging.getLogger("httpx").level == logging.ERROR
    assert logging.getLogger("httpcore").level == logging.WARNING


def test_a_tool_result_never_reaches_a_debug_log(
    restore_levels, monkeypatch, caplog, app_client, auth_headers
):
    """Under root DEBUG, a created key's secret in a tool result is not logged by any library."""
    from deapi_mcp.config import settings
    from tests.golden_harness import FakeDeapi, fake_deapi

    secret = "example-secret-of-a-new-key-0123456789"
    monkeypatch.setattr(settings, "key_management_tools", True)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.NOTSET)
    quiet_http_client_logs()
    caplog.set_level(logging.DEBUG)

    api = FakeDeapi("test-deapi-token-123")
    api.errors["POST keys"] = [(200, {"data": {"id": 9, "name": "ci", "key": secret}}, {})]
    with fake_deapi(api.token, fake=api):
        response = app_client.post(
            "/mcp",
            headers={**auth_headers, "MCP-Protocol-Version": "2025-06-18"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "create_api_key", "arguments": {"name": "ci"}},
            },
        )
    assert secret in response.text  # the caller gets it, once
    assert secret not in caplog.text
