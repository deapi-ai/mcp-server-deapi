"""Media fetched from a URL: this server's memory guards and malformed URLs.

Each media type has its own cap on one fetched file (``DEAPI_MAX_*_FETCH_MB``, never above
``DEAPI_MAX_UPLOAD_MB``), and only so many fetches run at once in the process. A malformed
URL is the same input error as any other refused fetch, never a raw exception.
"""

import asyncio

import pytest

import deapi_mcp.utils as u
from deapi_mcp.config import settings
from deapi_mcp.utils import (
    InputError,
    fetch_audio_from_url,
    fetch_image_from_url,
    fetch_video_from_url,
    media_fetch_cap,
    safe_fetch,
)

MB = 1024 * 1024


# --- per-type caps --------------------------------------------------------------------------


def test_default_caps_per_type():
    assert media_fetch_cap("image") == 10 * MB
    assert media_fetch_cap("audio") == 20 * MB
    assert media_fetch_cap("video") == 50 * MB


def test_a_cap_is_never_above_the_per_call_total(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 15)
    assert media_fetch_cap("image") == 10 * MB
    assert media_fetch_cap("audio") == 15 * MB
    assert media_fetch_cap("video") == 15 * MB


def test_caps_are_configurable(monkeypatch):
    monkeypatch.setattr(settings, "max_image_fetch_mb", 2)
    monkeypatch.setattr(settings, "max_video_fetch_mb", 60)
    assert media_fetch_cap("image") == 2 * MB
    assert media_fetch_cap("video") == 60 * MB


@pytest.mark.parametrize(
    "fetch, kind",
    [
        (fetch_image_from_url, "image"),
        (fetch_audio_from_url, "audio"),
        (fetch_video_from_url, "video"),
    ],
)
async def test_each_fetcher_passes_its_types_cap(monkeypatch, fetch, kind):
    seen = {}

    async def fake_safe_fetch(url, *, max_bytes, timeout, **kwargs):
        seen["max_bytes"] = max_bytes
        return b"x", "application/octet-stream"

    monkeypatch.setattr(u, "safe_fetch", fake_safe_fetch)
    await fetch("https://media.example.com/file")
    assert seen["max_bytes"] == media_fetch_cap(kind)


# --- concurrent fetches ---------------------------------------------------------------------


async def test_concurrent_media_fetches_are_bounded(monkeypatch):
    monkeypatch.setattr(settings, "max_concurrent_media_fetches", 2)
    u._fetch_slots.clear()
    running = 0
    peak = 0

    async def slow_safe_fetch(url, *, max_bytes, timeout, **kwargs):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        running -= 1
        return b"x", "image/png"

    monkeypatch.setattr(u, "safe_fetch", slow_safe_fetch)
    try:
        await asyncio.gather(
            *(fetch_image_from_url(f"https://media.example.com/{i}") for i in range(6))
        )
    finally:
        u._fetch_slots.clear()
    assert peak == 2


# --- malformed URLs and internationalised hosts ---------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://media.example.com:99999/a.png",  # port out of range
        "https://" + "a" * 64 + ".example.com/a.png",  # a label too long for IDNA
        "https://xn--/a.png",  # an IDNA label that decodes to nothing
        "https://[::1/a.png",  # an unclosed IPv6 literal
        "https:///a.png",  # no host
    ],
)
async def test_a_malformed_url_is_the_generic_input_error(url):
    with pytest.raises(InputError):
        await safe_fetch(url, max_bytes=1024, timeout=1)


def test_an_idn_host_goes_on_the_wire_in_ascii():
    parts, host, port = u._target("https://bücher.example/a.png", ("https", "http"))
    assert host == "xn--bcher-kva.example"
    assert port == 443


async def test_an_idn_host_is_resolved_and_sent_in_ascii(monkeypatch):
    seen = {}

    async def resolve(host, port):
        seen["resolved"] = host
        raise InputError("stop here")

    monkeypatch.setattr(u, "_resolve_public_ip", resolve)
    with pytest.raises(InputError):
        await safe_fetch("https://bücher.example/a.png", max_bytes=1024, timeout=1)
    assert seen["resolved"] == "xn--bcher-kva.example"
