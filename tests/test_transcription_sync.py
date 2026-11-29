"""Synchronous transcription: audio_transcription_sync and its price tool.

These go through the real client and SDK transport with HTTP mocked, so the
request the API receives (URL, multipart fields, headers) and the way its
answers and refusals reach the caller are both checked.
"""

import base64
import re
from unittest.mock import patch
from urllib.parse import parse_qsl

import httpx
import pytest

import deapi_mcp.deapi_client as dc
from deapi_mcp.deapi_client import DeapiClient
from deapi_mcp.tools.audio import (
    DEFAULT_SYNC_TRANSCRIPTION_MODEL,
    audio_transcription_sync,
    audio_transcription_sync_price,
)

AUDIO = "data:audio/mp3;base64," + base64.b64encode(b"fake-mp3-audio-data").decode()

SEGMENT_ONLY = {
    "data": {
        "request_id": "2fb1dd5e-ea5a-4175-aae9-24e16faaac3f",
        "transcription": "Good morning. This is a short test.",
        "duration": 9.528,
        "language": "en",
        "price": 0.003812,
    }
}

WITH_WORDS = {
    "data": {
        **SEGMENT_ONLY["data"],
        "ts_level": "word",
        "segments": [
            {
                "start": 0,
                "end": 9.02,
                "text": "Good morning. This is a short test.",
                "words": [
                    {"word": "Good", "start": 0, "end": 0.46},
                    {"word": "morning.", "start": 0.46, "end": 1.1},
                ],
            }
        ],
    }
}


class Recorder:
    """A MockTransport handler that answers with one canned response and keeps the request."""

    def __init__(self, status: int, body: dict):
        self.status = status
        self.body = body
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return httpx.Response(self.status, json=self.body)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def form(self) -> dict:
        """Plain (non-file) form fields of the last request, multipart or urlencoded."""
        if self.last.headers["content-type"].startswith("application/x-www-form-urlencoded"):
            return dict(parse_qsl(self.last.content.decode()))
        content = self.last.content.decode("latin-1")
        fields = re.findall(
            r'Content-Disposition: form-data; name="([^"]+)"\r\n\r\n(.*?)\r\n--', content, re.S
        )
        return dict(fields)


@pytest.fixture
def api(monkeypatch):
    """Route the shared transport to a recorder and give the tools a real client."""

    def install(status: int, body: dict) -> Recorder:
        recorder = Recorder(status, body)
        transport = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        monkeypatch.setattr(dc, "_shared_http_client", lambda: transport)
        return recorder

    with patch("deapi_mcp.tools.audio.get_client", side_effect=lambda: DeapiClient("tok")):
        yield install


# --- success -------------------------------------------------------------------------------------


async def test_transcript_comes_back_in_the_response(api):
    recorder = api(200, SEGMENT_ONLY)

    result = await audio_transcription_sync(audio=AUDIO)

    assert result == {
        "success": True,
        "result": "Good morning. This is a short test.",
        "request_id": "2fb1dd5e-ea5a-4175-aae9-24e16faaac3f",
        "language": "en",
        "duration": 9.528,
        "price": 0.003812,
    }
    request = recorder.last
    assert request.method == "POST"
    assert request.url.path == "/api/v2/audio/transcriptions/sync"
    assert request.headers["authorization"] == "Bearer tok"
    # Without it a validation error comes back as an HTML redirect.
    assert request.headers["accept"] == "application/json"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="source_file"; filename="audio.mp3"' in request.content
    assert recorder.form() == {"model": DEFAULT_SYNC_TRANSCRIPTION_MODEL, "include_ts": "0"}
    # Nothing is polled: one request is the whole call.
    assert len(recorder.requests) == 1


async def test_word_timestamps_are_returned(api):
    recorder = api(200, WITH_WORDS)

    result = await audio_transcription_sync(audio=AUDIO, ts_level="word")

    assert recorder.form() == {
        "model": DEFAULT_SYNC_TRANSCRIPTION_MODEL,
        "include_ts": "1",
        "ts_level": "word",
    }
    assert result["success"] is True
    assert result["ts_level"] == "word"
    assert result["segments"][0]["words"][1] == {"word": "morning.", "start": 0.46, "end": 1.1}
    assert result["result"] == "Good morning. This is a short test."


async def test_include_ts_alone_leaves_the_level_to_the_api(api):
    recorder = api(200, SEGMENT_ONLY)

    await audio_transcription_sync(audio=AUDIO, include_ts=True)

    assert recorder.form() == {"model": DEFAULT_SYNC_TRANSCRIPTION_MODEL, "include_ts": "1"}


async def test_an_answer_without_a_transcript_is_a_failure(api):
    api(200, {"data": {"request_id": "r"}})

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False


# --- price ---------------------------------------------------------------------------------------


async def test_price_quotes_by_duration(api):
    recorder = api(200, {"data": {"price": 0.024}})

    result = await audio_transcription_sync_price(duration_seconds=60)

    assert result == {"success": True, "price": {"price": 0.024}}
    assert recorder.last.url.path == "/api/v2/audio/transcriptions/sync/price"
    assert recorder.form() == {
        "model": DEFAULT_SYNC_TRANSCRIPTION_MODEL,
        "duration_seconds": "60",
    }


# --- refusals ------------------------------------------------------------------------------------


async def test_too_long_points_to_the_async_tool(api):
    api(
        422,
        {
            "message": "The audio is 66.0 s long; synchronous transcription takes up to 60 s.",
            "errors": {
                "source_file": [
                    "The audio is 66.0 s long; synchronous transcription takes up to 60 s. "
                    "Use the asynchronous endpoint for longer audio."
                ]
            },
        },
    )

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert "too long" in result["error"]
    assert "up to 60 s and 16 MiB" in result["error"]
    assert "use audio_transcription" in result["error"]
    assert "66.0 s long" in result["error"]


async def test_too_large_for_the_api_points_to_the_async_tool(api):
    api(
        422,
        {
            "message": "The source file field must not be greater than 16384 kilobytes.",
            "errors": {
                "source_file": ["The source file field must not be greater than 16384 kilobytes."]
            },
        },
    )

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert "too large" in result["error"]
    assert "use audio_transcription" in result["error"]


async def test_a_file_over_16_mib_is_refused_before_the_request(api, monkeypatch):
    import deapi_mcp.tools.audio as audio_mod

    recorder = api(200, SEGMENT_ONLY)
    monkeypatch.setattr(audio_mod, "SYNC_TRANSCRIPTION_MAX_BYTES", 10)

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert "up to 60 s and 16 MiB" in result["error"]
    assert "use audio_transcription" in result["error"]
    assert recorder.requests == []


async def test_a_file_at_the_size_limit_is_sent(api, monkeypatch):
    import deapi_mcp.tools.audio as audio_mod

    recorder = api(200, SEGMENT_ONLY)
    monkeypatch.setattr(audio_mod, "SYNC_TRANSCRIPTION_MAX_BYTES", len(b"fake-mp3-audio-data"))

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is True
    assert len(recorder.requests) == 1


def test_the_size_limit_is_16_mib():
    from deapi_mcp.tools.audio import SYNC_TRANSCRIPTION_MAX_BYTES

    assert SYNC_TRANSCRIPTION_MAX_BYTES == 16 * 1024 * 1024


async def test_price_over_60_s_is_refused_before_the_request(api):
    recorder = api(200, {"data": {"price": 0.03}})

    result = await audio_transcription_sync_price(duration_seconds=61)

    assert result["success"] is False
    assert "61 s long" in result["error"]
    assert "audio_transcription_price" in result["error"]
    assert recorder.requests == []


async def test_other_file_errors_are_passed_through(api):
    api(
        422,
        {
            "message": "The source file field must be a file of type: audio/mpeg.",
            "errors": {
                "source_file": ["The source file field must be a file of type: audio/mpeg."]
            },
        },
    )

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert result["error"].startswith("API error: ")
    assert "audio_transcription" not in result["error"]


@pytest.mark.parametrize(
    "status, body",
    [
        (404, {"message": "Not Found"}),
        (
            422,
            {
                "message": "This model is not available on your plan.",
                "errors": {"model": ["This model is not available on your plan."]},
            },
        ),
    ],
    ids=["404", "422-model"],
)
async def test_no_access_says_not_available_for_this_account(api, status, body):
    api(status, body)

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert "not available for this account" in result["error"]
    assert "limited availability" in result["error"]
    assert "Use audio_transcription" in result["error"]


@pytest.mark.parametrize(
    "status, body",
    [
        (404, {"message": "Not Found"}),
        (422, {"message": "x", "errors": {"model": ["This model is not available on your plan."]}}),
    ],
    ids=["404", "422-model"],
)
async def test_price_no_access_says_not_available_for_this_account(api, status, body):
    api(status, body)

    result = await audio_transcription_sync_price(duration_seconds=10)

    assert result["success"] is False
    assert "not available for this account" in result["error"]


async def test_balance_error_is_passed_through(api):
    api(422, {"message": "Not enough balance.", "errors": {"balance": ["Not enough balance."]}})

    result = await audio_transcription_sync(audio=AUDIO)

    assert result == {"success": False, "error": "API error: Not enough balance."}


async def test_bad_audio_input_is_reported_before_any_request(api):
    recorder = api(200, SEGMENT_ONLY)

    result = await audio_transcription_sync(audio="not audio at all")

    assert result["success"] is False
    assert result["error"].startswith("Invalid audio format")
    assert recorder.requests == []


# --- registration --------------------------------------------------------------------------------


async def test_tools_are_registered_and_describe_when_to_pick_sync():
    from deapi_mcp.server_remote import mcp

    tools = {t.name: t for t in await mcp.list_tools(run_middleware=False)}
    sync = tools["audio_transcription_sync"]
    assert "audio_transcription_sync_price" in tools
    # The limit is the first thing an agent reads, where it picks the tool.
    assert sync.description.startswith(
        "Fast transcription for short audio only: up to 60 s and 16 MiB per file."
    )
    assert tools["audio_transcription_sync_price"].description.startswith(
        "Price of fast transcription for short audio only: up to 60 s per file."
    )
    assert "16 MiB" in sync.parameters["properties"]["audio"]["description"]
    assert "audio_transcription" in sync.description
    assert "limited availability" in sync.description
    assert sync.parameters["required"] == ["audio"]
    assert sync.parameters["properties"]["ts_level"]["anyOf"][0]["enum"] == ["segment", "word"]
