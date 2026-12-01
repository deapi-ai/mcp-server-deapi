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


TOO_LONG_MESSAGE = (
    "The audio is 66.0 s long; synchronous transcription takes up to 60 s. "
    "Use /api/v2/audio/transcriptions for longer audio."
)
TOO_LARGE_MESSAGE = "The source file field must not be greater than 16384 kilobytes."
BAD_TYPE_MESSAGE = "The source file field must be a file of type: audio/mpeg."


@pytest.mark.parametrize(
    "message",
    [TOO_LONG_MESSAGE, TOO_LARGE_MESSAGE, BAD_TYPE_MESSAGE],
    ids=["long", "large", "type"],
)
async def test_a_refused_file_passes_the_api_message_and_points_to_the_async_tool(api, message):
    api(422, {"message": message, "errors": {"source_file": [message]}})

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    # The API states the current limit; the tool adds only the pointer, no number of its own.
    assert result["error"].startswith(f"API error: {message} ")
    hint = result["error"].removeprefix(f"API error: {message} ")
    assert "use audio_transcription (regular transcription)" in hint
    assert not re.search(r"\d", hint)


async def test_the_field_is_matched_not_the_wording(api):
    message = "Some new wording the API may use one day."
    api(422, {"message": message, "errors": {"source_file": [message]}})

    result = await audio_transcription_sync(audio=AUDIO)

    assert "use audio_transcription" in result["error"]


async def test_a_quote_over_the_limit_is_left_to_the_api(api):
    """Limits are the API's and may change: any length is sent and the API decides."""
    message = "The duration seconds field must not be greater than 60."
    recorder = api(422, {"message": message, "errors": {"duration_seconds": [message]}})

    result = await audio_transcription_sync_price(duration_seconds=3600)

    assert len(recorder.requests) == 1
    assert recorder.form()["duration_seconds"] == "3600"
    assert result["error"].startswith(f"API error: {message} ")
    assert "use audio_transcription_price" in result["error"]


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
async def test_no_access_says_not_available_for_this_request(api, status, body):
    api(status, body)

    result = await audio_transcription_sync(audio=AUDIO)

    assert result["success"] is False
    assert "not available for this request" in result["error"]
    assert "limited availability" not in result["error"]
    assert "Use audio_transcription" in result["error"]


@pytest.mark.parametrize(
    "status, body",
    [
        (404, {"message": "Not Found"}),
        (422, {"message": "x", "errors": {"model": ["This model is not available on your plan."]}}),
    ],
    ids=["404", "422-model"],
)
async def test_price_no_access_says_not_available_for_this_request(api, status, body):
    api(status, body)

    result = await audio_transcription_sync_price(duration_seconds=10)

    assert result["success"] is False
    assert "not available for this request" in result["error"]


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
    # What it is for is the first thing an agent reads, where it picks the tool.
    assert sync.description.startswith(
        "Fast transcription for short audio clips; for longer audio use audio_transcription."
    )
    assert tools["audio_transcription_sync_price"].description.startswith(
        "Price of fast transcription for short audio clips"
    )
    assert "use audio_transcription" in sync.parameters["properties"]["audio"]["description"]
    # The limits are the API's and may change, so the descriptions quote none.
    for name in ("audio_transcription_sync", "audio_transcription_sync_price"):
        tool = tools[name]
        texts = [tool.description] + [
            p.get("description", "") for p in tool.parameters["properties"].values()
        ]
        assert not any(re.search(r"\d+\s*(s|sec|seconds|MiB|MB)", t) for t in texts), name
    assert "audio_transcription" in sync.description
    assert "not available for this request" in sync.description
    assert "limited availability" not in sync.description
    assert sync.parameters["required"] == ["audio"]
    assert sync.parameters["properties"]["ts_level"]["anyOf"][0]["enum"] == ["segment", "word"]


async def test_the_sync_model_is_listed_on_the_sync_tools_only():
    """The catalogue types the sync model audio_sync2text; the async tools must not offer it."""
    from unittest.mock import AsyncMock

    from deapi_mcp.middleware import _cache, _fetch_and_index_models
    from deapi_mcp.schemas import ModelInfo, ModelsResponse

    catalogue = ModelsResponse(
        data=[
            ModelInfo(name="Fluid", slug="FluidSpeechPro", inference_types=["audio_sync2text"]),
            ModelInfo(
                name="Whisper", slug="WhisperLargeV3Ct2", inference_types=["audio_file2text"]
            ),
        ]
    )
    client = AsyncMock()
    client.get_models = AsyncMock(return_value=catalogue)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)

    try:
        with patch("deapi_mcp.deapi_client.get_client", return_value=client):
            await _fetch_and_index_models()
        for tool in ("audio_transcription_sync", "audio_transcription_sync_price"):
            assert [m.slug for m in _cache.tool_models[tool]] == ["FluidSpeechPro"]
            assert "`FluidSpeechPro`" in _cache.enrichments[tool]
        assert [m.slug for m in _cache.tool_models["audio_transcription"]] == ["WhisperLargeV3Ct2"]
    finally:
        _cache.tool_models.clear()
        _cache.models_by_slug.clear()
        _cache.enrichments.clear()
        _cache.last_fetched = None
