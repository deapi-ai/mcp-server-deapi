"""The server's log keeps request URLs out: the HTTP client's loggers report warnings only."""

import logging

import pytest

from deapi_mcp.server_remote import QUIET_LOGGERS, configure_logging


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
