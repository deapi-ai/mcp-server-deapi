"""Tests for install-source attribution: cleaning, signing and the outbound hook."""

import base64
import json
import logging
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from deapi_mcp import attribution
from deapi_mcp.attribution import (
    HEADER,
    Attribution,
    clean_source,
    clean_text,
    current_attribution,
    sign,
    sign_outbound,
    warn_throttled,
)
from deapi_mcp.config import Settings, settings

KEY = "test-attribution-key-0123456789abcdef"
BEARER = "test-bearer-token"
TS = 1764633600


def test_sign_matches_the_contract_vector():
    full = Attribution("raycast", "Raycast", "1.2.3")
    assert sign(KEY, BEARER, full, TS) == (
        "v1.1764633600.eyJzIjoicmF5Y2FzdCIsIm4iOiJSYXljYXN0IiwidiI6IjEuMi4zIn0."
        "jo0ao71-uI7T13J9R55zZ7piFJO6dYES_IQNz6qf7PU"
    )
    assert sign(KEY, BEARER, Attribution(), TS) == (
        "v1.1764633600.eyJzIjpudWxsLCJuIjpudWxsLCJ2IjpudWxsfQ."
        "SO4NQWoWCV2L1EEhlQmtL3mAyhFHA4m7EbHobNrZcxA"
    )


@pytest.mark.parametrize(
    ("value", "limit", "expected"),
    [
        ("  Claude\u0000 Desktop\n ", 64, "Claude Desktop"),
        ("ż" * 70, 64, "ż" * 64),
        ("\t\n", 64, None),
        (123, 64, None),
        ("1.2.3-beta+build.7", 32, "1.2.3-beta+build.7"),
    ],
)
def test_clean_text_cases(value, limit, expected):
    assert clean_text(value, limit) == expected


def test_clean_text_drops_lone_surrogates():
    assert clean_text("Ray\ud83dcast", 64) == "Raycast"
    assert clean_text("\udc00", 64) is None
    assert clean_text("Ray\U0001f600", 64) == "Ray\U0001f600"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("raycast", "raycast"),
        ("Raycast", "raycast"),
        ("RAY_CAST-2", "ray_cast-2"),
        # Only ASCII is folded: the Kelvin sign would otherwise become a plain "k"
        ("\u212aaycast", None),
        ("ray cast", None),
        ("ray.cast", None),
        ("a" * 33, None),
        ("", None),
        ("smithery_ai-2", "smithery_ai-2"),
        (None, None),
    ],
)
def test_clean_source_cases(value, expected):
    assert clean_source(value) == expected


def test_short_attribution_key_is_refused(monkeypatch):
    monkeypatch.setenv("DEAPI_ATTRIBUTION_KEY", "x" * 31)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("DEAPI_ATTRIBUTION_KEY", "  ")
    assert Settings(_env_file=None).attribution_key is None
    monkeypatch.setenv("DEAPI_ATTRIBUTION_KEY", "x" * 32)
    assert Settings(_env_file=None).attribution_key.get_secret_value() == "x" * 32


async def _send(url: str, headers: dict[str, str] | None = None) -> httpx.Request:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(record), event_hooks={"request": [sign_outbound]}
    ) as client:
        await client.get(url, headers=headers)
    return seen[0]


@pytest.fixture
def keyed(monkeypatch):
    monkeypatch.setattr(settings, "deapi_api_base_url", "https://api.example.com")
    monkeypatch.setattr(settings, "attribution_key", KEY)


AUTH = {"Authorization": f"Bearer {BEARER}"}


async def test_hook_signs_only_the_api_host(keyed):
    assert HEADER in (await _send("https://api.example.com/api/v2/x", AUTH)).headers
    for url in (
        "https://api.example.com.evil.example/",
        "https://evil.example/?u=api.example.com",
        "https://api.example.com:8443/",
        "https://files.example.com/a.png",
    ):
        assert HEADER not in (await _send(url, AUTH)).headers


async def test_hook_needs_a_key_and_a_bearer(keyed, monkeypatch):
    assert HEADER not in (await _send("https://api.example.com/x")).headers
    monkeypatch.setattr(settings, "attribution_key", None)
    assert HEADER not in (await _send("https://api.example.com/x", AUTH)).headers


async def test_hook_signs_all_none_when_no_attribution_is_set(keyed):
    request = await _send("https://api.example.com/x", AUTH)
    payload = request.headers[HEADER].split(".")[2]
    decoded = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert decoded == {"s": None, "n": None, "v": None}


async def test_hook_binds_the_signature_to_the_requests_own_bearer(keyed):
    token = current_attribution.set(Attribution("raycast", "Raycast", "1.2.3"))
    try:
        request = await _send("https://api.example.com/x", {"Authorization": "Bearer other-token"})
    finally:
        current_attribution.reset(token)
    ts = int(request.headers[HEADER].split(".")[1])
    expected = sign(KEY, "other-token", Attribution("raycast", "Raycast", "1.2.3"), ts)
    assert request.headers[HEADER] == expected
    assert request.headers[HEADER] != sign(
        KEY, BEARER, Attribution("raycast", "Raycast", "1.2.3"), ts
    )


def test_warn_throttled_logs_once_per_minute(caplog, monkeypatch):
    monkeypatch.setattr(attribution, "_last_warning", None)
    caplog.set_level(logging.WARNING, logger=attribution.logger.name)
    with patch("deapi_mcp.attribution.time.monotonic", side_effect=[1000.0, 1030.0, 1061.0]):
        warn_throttled("one %s", "a")
        warn_throttled("two")
        warn_throttled("three")
    assert [r.getMessage() for r in caplog.records] == ["one a", "three"]
