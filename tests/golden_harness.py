"""A fake deAPI on the HTTP layer, and the scenarios the golden tool test replays.

Every registered tool is called at least once with a representative set of arguments
against :class:`FakeDeapi`, an ``httpx.MockTransport`` installed as the server's shared
connection pool. What leaves the server (method, path, query, body fields, file parts)
and what the tool returns are recorded in ``tests/fixtures/golden/tools.json``. The test
in ``tests/test_golden_tools.py`` replays them, so a change in the client layer (a new
transport, a new SDK method behind a tool) shows up as a difference in a request or a
result, field by field.

Regenerate the fixture after an intended change with ``GOLDEN_UPDATE=1 pytest
tests/test_golden_tools.py`` and explain every difference in the change's description.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import email.parser
import email.policy
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import parse_qsl, urlsplit

import httpx

FIXTURES = Path(__file__).parent / "fixtures" / "golden"
CATALOGUE_FILE = FIXTURES / "catalogue.json"
GOLDEN_FILE = FIXTURES / "tools.json"

API_PREFIX = "/api/v2/"

# Inputs that never leave the machine: data URIs, so no tool fetches a URL.
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()
IMAGE = f"data:image/png;base64,{PNG}"
IMAGE_JPG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff" + b"\0" * 20).decode()
AUDIO = "data:audio/mpeg;base64," + base64.b64encode(b"ID3" + b"\0" * 29).decode()
VIDEO = "data:video/mp4;base64," + base64.b64encode(b"\0\0\0\x18ftypmp42" + b"\0" * 20).decode()
TRANSCRIPT_JSON = json.dumps(
    {
        "text": "hello world",
        "language": "en",
        "ts_level": "segment",
        "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}],
    }
)

# Endpoints whose finished job carries its result inline rather than as a file.
_INLINE = {
    "audio/transcriptions": TRANSCRIPT_JSON,
    "images/ocr": "extracted text",
    "videos/descriptions": "A short clip of a cat.",
    "embeddings": "[[0.1, 0.2, 0.3]]",
}


def load_catalogue() -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = json.loads(CATALOGUE_FILE.read_text(encoding="utf-8"))["data"]
    return data


def _decode(value: bytes) -> str:
    return value.decode("utf-8", errors="replace")


def _body(request: httpx.Request) -> Dict[str, Any]:
    """The request body as fields: JSON as parsed, a form or multipart body as strings."""
    content = request.read()
    if not content:
        return {}
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("application/json"):
        return {"json": json.loads(content)}
    if ctype.startswith("application/x-www-form-urlencoded"):
        return {"form": _fields(parse_qsl(_decode(content), keep_blank_values=True))}
    if ctype.startswith("multipart/form-data"):
        message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + content
        )
        fields: List[tuple[str, str]] = []
        files: List[Dict[str, Any]] = []
        for part in message.iter_parts():
            disposition = part.get("Content-Disposition", "")
            params = dict(part.get_params(header="content-disposition") or [])
            name = params.get("name", "")
            payload = part.get_payload(decode=True) or b""
            if "filename" in params or "filename=" in disposition:
                files.append(
                    {
                        "field": name,
                        "filename": params.get("filename"),
                        "content_type": part.get_content_type(),
                        "size": len(payload),
                    }
                )
            else:
                fields.append((name, _decode(payload)))
        body: Dict[str, Any] = {"multipart": _fields(fields)}
        if files:
            body["files"] = files
        return body
    return {"raw": _decode(content)}


def _fields(pairs: List[tuple[str, str]]) -> Dict[str, Any]:
    """Field name to value; a repeated name keeps every value, in order."""
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            existing = out[key]
            out[key] = (existing if isinstance(existing, list) else [existing]) + [value]
        else:
            out[key] = value
    return out


class FakeDeapi:
    """Answers like deAPI v2 for the endpoints the tools call, and records each request.

    ``errors`` maps ``"METHOD path"`` (path relative to ``/api/v2/``) to a list of
    ``(status, body, headers)`` answers, used in order before the normal answer.
    """

    def __init__(
        self,
        token: str,
        catalogue: Optional[List[Dict[str, Any]]] = None,
        errors: Optional[Dict[str, List[tuple[int, Any, Dict[str, str]]]]] = None,
    ) -> None:
        self.token = token
        self.catalogue = catalogue if catalogue is not None else load_catalogue()
        self.errors = {key: list(value) for key, value in (errors or {}).items()}
        self.requests: List[Dict[str, Any]] = []
        self.foreign_auth: List[str] = []
        self._jobs: Dict[str, str] = {}
        self._ids = itertools.count(1)

    # -- recording -------------------------------------------------------------------------

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = urlsplit(str(request.url))
        path = url.path[len(API_PREFIX) :] if url.path.startswith(API_PREFIX) else url.path
        if request.headers.get("authorization") != f"Bearer {self.token}":
            self.foreign_auth.append(path)
        record: Dict[str, Any] = {"method": request.method, "path": path}
        query = _fields(parse_qsl(url.query, keep_blank_values=True))
        if query:
            record["query"] = query
        record.update(_body(request))
        self.requests.append(record)

        queued = self.errors.get(f"{request.method} {path}")
        if queued:
            status, body, headers = queued.pop(0)
            return httpx.Response(status, json=body, headers=headers)
        return self._answer(request.method, path, query)

    # -- reading what was sent (for tests) --------------------------------------------------

    def calls(self, path: str) -> List[Dict[str, Any]]:
        """Every recorded request to ``path`` (relative to ``/api/v2/``)."""
        return [r for r in self.requests if r["path"] == path]

    def last(self, path: str) -> Dict[str, Any]:
        found = self.calls(path)
        assert found, f"nothing was sent to {path}; sent: {[r['path'] for r in self.requests]}"
        return found[-1]

    def fields(self, path: str) -> Dict[str, Any]:
        """The body fields of the last request to ``path``, whatever its encoding."""
        record = self.last(path)
        for kind in ("json", "form", "multipart"):
            if kind in record:
                body: Dict[str, Any] = record[kind]
                return body
        return {}

    def files(self, path: str) -> List[Dict[str, Any]]:
        """The file parts of the last request to ``path``."""
        files: List[Dict[str, Any]] = self.last(path).get("files", [])
        return files

    # -- answers ---------------------------------------------------------------------------

    def _answer(self, method: str, path: str, query: Dict[str, Any]) -> httpx.Response:
        if method == "GET" and path == "models":
            return httpx.Response(200, json=self._models(query))
        if method == "GET" and path.startswith("jobs/"):
            return httpx.Response(200, json=self._job(path[len("jobs/") :]))
        if method == "POST" and path.endswith("/price"):
            if path.startswith(("prompts/", "web/")):
                return httpx.Response(200, json={"price": 0.0042})
            return httpx.Response(200, json={"data": {"price": 0.0123, "is_estimated": False}})
        if method == "POST" and path == "audio/transcriptions/sync":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "request_id": "sync-1",
                        "transcription": "hello world",
                        "language": "en",
                        "duration": 1.5,
                        "price": 0.0001,
                    }
                },
            )
        if method == "POST" and path in ("web/search", "web/contents"):
            return httpx.Response(200, json=self._web())
        if method == "POST" and path == "prompts/enhancements":
            return httpx.Response(
                200, json={"prompt": "a detailed prompt", "negative_prompt": "blurry"}
            )
        account = self._account(method, path)
        if account is not None:
            return account
        if method == "POST":
            job_id = f"job-{next(self._ids)}"
            self._jobs[job_id] = path
            return httpx.Response(200, json={"data": {"request_id": job_id}})
        return httpx.Response(404, json={"message": f"No fake route for {method} {path}"})

    def _models(self, query: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "data": self.catalogue,
            "meta": {
                "current_page": int(query.get("page", 1)),
                "last_page": 1,
                "per_page": int(query.get("limit", 25)),
                "total": len(self.catalogue),
            },
        }

    def _job(self, job_id: str) -> Dict[str, Any]:
        endpoint = self._jobs.get(job_id, "")
        inline = _INLINE.get(endpoint)
        data: Dict[str, Any] = {
            "status": "done",
            "progress": 100,
            "result": inline,
            "result_url": None if inline else f"https://cdn.example.com/results/{job_id}.bin",
            "price": {"amount": 0.0123, "is_estimated": False},
            "preview": None,
        }
        return {"data": data}

    @staticmethod
    def _web() -> Dict[str, Any]:
        return {
            "request_id": "web-1",
            "cost": 0.005,
            "results": [
                {
                    "url": "https://example.com/a",
                    "status": "ok",
                    "title": "A",
                    "text": "Page A",
                },
                {"url": "https://example.com/b", "status": "failed", "reason": "fetch_failed"},
            ],
        }

    @staticmethod
    def _account(method: str, path: str) -> Optional[httpx.Response]:
        key = {
            "id": 7,
            "name": "ci",
            "preview": "abcd",
            "role": "api",
            "active": True,
            "limit": None,
        }
        usage = {"cost": 1.25, "requests": 10, "errors": 0, "groups": []}
        page_meta = {"current_page": 1, "last_page": 1, "per_page": 15, "total": 1}
        routes: Dict[str, Any] = {
            "GET account/balance": {"data": {"balance": 12.5}},
            "GET account": {"data": {"balance": 12.5, "currency": "USD", "auto_topup": False}},
            "GET account/usage": {"data": usage},
            "GET account/payments": {
                "data": [{"id": 1, "amount": 10.0, "created_at": "2026-11-01T00:00:00Z"}],
                "meta": page_meta,
            },
            "GET keys": {"data": [key], "meta": page_meta},
            "GET key": {"data": key},
            "GET keys/7": {"data": key},
            "GET key/usage": {"data": usage},
            "GET keys/7/usage": {"data": usage},
            "POST keys": {"data": {**key, "id": 8, "name": "new", "key": "example-secret"}},
            "PATCH keys/7": {"data": {**key, "active": False}},
        }
        if f"{method} {path}" == "DELETE keys/7":
            return httpx.Response(204)
        body = routes.get(f"{method} {path}")
        return None if body is None else httpx.Response(200, json=body)


@contextlib.contextmanager
def fake_deapi(
    token: str,
    errors: Optional[Dict[str, List[tuple[int, Any, Dict[str, str]]]]] = None,
    catalogue: Optional[List[Dict[str, Any]]] = None,
    fake: Optional[FakeDeapi] = None,
) -> Iterator[FakeDeapi]:
    """Install a FakeDeapi as the shared pool, with ``token`` as the caller's key.

    ``fake``: install this FakeDeapi instead of a new one. Retry sleeps are skipped, so a
    rate-limit scenario records its retries at once.
    """
    from deapi_mcp import deapi_client
    from deapi_mcp.attribution import sign_outbound
    from deapi_mcp.auth import current_deapi_token

    if fake is None:
        fake = FakeDeapi(token, catalogue=catalogue, errors=errors)
    previous = deapi_client._shared_http
    deapi_client._shared_http = httpx.AsyncClient(
        transport=httpx.MockTransport(fake.handler),
        event_hooks={"request": [sign_outbound]},
    )
    reset = current_deapi_token.set(token)
    real_sleep = asyncio.sleep

    async def no_sleep(delay: float, *args: Any, **kwargs: Any) -> Any:
        return await real_sleep(0)

    asyncio.sleep = no_sleep  # type: ignore[assignment]
    try:
        yield fake
    finally:
        asyncio.sleep = real_sleep  # type: ignore[assignment]
        current_deapi_token.reset(reset)
        deapi_client._shared_http = previous


def normalise_result(value: Any) -> Any:
    """The tool's result with its timing (the only value that varies by run) blanked."""
    if isinstance(value, dict):
        return {
            key: ("<elapsed>" if key == "elapsed_time" else normalise_result(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalise_result(item) for item in value]
    return value


# -- scenarios -----------------------------------------------------------------------------

Scenario = Dict[str, Any]


def _s(
    scenario: str,
    tool: str,
    /,
    errors: Optional[Dict[str, List[tuple[int, Any, Dict[str, str]]]]] = None,
    settings: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Scenario:
    return {
        "name": scenario,
        "tool": tool,
        "kwargs": kwargs,
        "errors": errors or {},
        "settings": settings or {},
    }


_KEYS_ON = {"key_management_tools": True}
_WEB_CONTENT = {"text_max_length": 500, "summary": True, "freshness_hours": 24}

SCENARIOS: List[Scenario] = [
    # -- audio: transcription -------------------------------------------------------------
    _s("audio_transcription", "audio_transcription", include_ts=False, audio=AUDIO, lang="en"),
    _s(
        "audio_transcription_word_diarize",
        "audio_transcription",
        include_ts=False,
        audio=AUDIO,
        ts_level="word",
        diarize=True,
        return_result_in_response=False,
    ),
    _s(
        "audio_transcription_price",
        "audio_transcription_price",
        include_ts=False,
        duration_seconds=90,
        lang="en",
    ),
    _s(
        "audio_url_transcription",
        "audio_url_transcription",
        include_ts=False,
        audio_url="https://example.com/a.mp3",
    ),
    _s(
        "audio_url_transcription_price",
        "audio_url_transcription_price",
        include_ts=False,
        audio_url="https://example.com/a.mp3",
        include_metadata=True,
    ),
    _s("video_file_transcription", "video_file_transcription", video=VIDEO, include_ts=True),
    _s(
        "video_file_transcription_price",
        "video_file_transcription_price",
        include_ts=False,
        duration_seconds=30,
    ),
    _s(
        "video_url_transcription",
        "video_url_transcription",
        include_ts=False,
        video_url="https://example.com/v.mp4",
        include_metadata=True,
    ),
    _s(
        "video_url_transcription_price",
        "video_url_transcription_price",
        include_ts=False,
        duration_seconds=60,
        platform="youtube",
    ),
    _s("audio_transcription_sync", "audio_transcription_sync", audio=AUDIO),
    _s("audio_transcription_sync_price", "audio_transcription_sync_price", duration_seconds=12),
    # -- audio: speech and music ----------------------------------------------------------
    _s("text_to_audio", "text_to_audio", text="Hello there", model="Kokoro"),
    _s(
        "text_to_audio_lang",
        "text_to_audio",
        text="Bonjour",
        model="Kokoro",
        lang="fr-fr",
        speed=1.2,
    ),
    _s(
        "text_to_audio_clone",
        "text_to_audio",
        text="Hello there",
        model="Qwen3_TTS_12Hz_1_7B_Base",
        ref_audio=AUDIO,
        ref_text="reference words",
    ),
    _s("text_to_audio_price", "text_to_audio_price", text="Hello there", model="Kokoro"),
    _s(
        "text_to_music",
        "text_to_music",
        caption="calm piano",
        model="AceStep_1_5_XL_Turbo_INT8",
        lyrics="[Instrumental]",
        duration=30,
    ),
    _s(
        "text_to_music_price",
        "text_to_music_price",
        model="AceStep_1_5_XL_Turbo_INT8",
        duration=30,
    ),
    # -- image ----------------------------------------------------------------------------
    _s("text_to_image", "text_to_image", prompt="a red fox", model="Flux1schnell"),
    _s(
        "text_to_image_full",
        "text_to_image",
        prompt="a red fox",
        model="Flux1schnell",
        negative_prompt="blur",
        width=512,
        height=640,
        steps=6,
        seed=42,
        loras=[{"name": "style", "weight": 0.5}],
        enhance_prompt=True,
        webhook_url="https://hooks.example.com/deapi",
    ),
    _s("text_to_image_price", "text_to_image_price", prompt="a red fox", model="Flux1schnell"),
    _s(
        "image_to_image",
        "image_to_image",
        prompt="make it blue",
        model="QwenImageEdit_Plus_NF4",
        image=IMAGE,
        enhance_prompt=False,
    ),
    _s(
        "image_to_image_multi",
        "image_to_image",
        prompt="combine",
        model="Flux_2_Klein_4B_BF16",
        images=[IMAGE, IMAGE_JPG],
        loras=[{"name": "style", "weight": 0.75}],
    ),
    _s(
        "image_to_image_price",
        "image_to_image_price",
        prompt="make it blue",
        model="QwenImageEdit_Plus_NF4",
        image=IMAGE,
    ),
    _s("image_to_text", "image_to_text", image=IMAGE, model="LightOnOcr_3_4B_Q8", language="en"),
    _s(
        "image_to_text_price",
        "image_to_text_price",
        model="LightOnOcr_3_4B_Q8",
        width=800,
        height=600,
    ),
    _s("image_remove_background", "image_remove_background", image=IMAGE, model="Ben2"),
    _s(
        "image_remove_background_price",
        "image_remove_background_price",
        model="Ben2",
        image=IMAGE,
    ),
    _s("image_upscale", "image_upscale", image=IMAGE, model="RealESRGAN_x4"),
    _s(
        "image_upscale_price",
        "image_upscale_price",
        model="RealESRGAN_x4",
        width=512,
        height=512,
    ),
    # -- video ----------------------------------------------------------------------------
    _s("text_to_video", "text_to_video", prompt="waves", model="Ltx2_3_22B_Dist_INT8"),
    _s("text_to_video_price", "text_to_video_price", model="Ltx2_3_22B_Dist_INT8"),
    _s(
        "image_to_video",
        "image_to_video",
        prompt="the fox runs",
        model="Ltx2_3_22B_Dist_INT8",
        first_frame_image=IMAGE,
        last_frame_image=IMAGE,
    ),
    _s(
        "image_to_video_price",
        "image_to_video_price",
        model="Ltx2_3_22B_Dist_INT8",
        frames=97,
    ),
    _s(
        "audio_to_video",
        "audio_to_video",
        prompt="a singer",
        model="Ltx2_3_22B_Dist_INT8",
        audio=AUDIO,
        first_frame_image=IMAGE,
    ),
    _s("audio_to_video_price", "audio_to_video_price", model="Ltx2_3_22B_Dist_INT8"),
    _s(
        "video_description",
        "video_description",
        model="Marlin_2B",
        video_url="https://example.com/v.mp4",
        preset="fast",
    ),
    _s(
        "video_description_file",
        "video_description",
        model="Marlin_2B",
        video_file=VIDEO,
    ),
    _s(
        "video_description_price",
        "video_description_price",
        model="Marlin_2B",
        duration_seconds=42,
    ),
    _s("video_upscale", "video_upscale", video=VIDEO, model="FlashVSR_Tiny"),
    _s("video_upscale_fixed", "video_upscale", video=VIDEO, model="RealESRGAN_Vid_x2"),
    _s(
        "video_upscale_price",
        "video_upscale_price",
        model="FlashVSR_Tiny",
        width=640,
        height=360,
        duration=5,
    ),
    # -- web, embeddings, prompts ---------------------------------------------------------
    _s("web_search", "web_search", query="deapi", limit=3, excerpts=True),
    _s("web_search_price", "web_search_price", query="deapi", mode="quick", **_WEB_CONTENT),
    _s("web_contents", "web_contents", urls=["https://example.com/a", "https://example.com/b"]),
    _s(
        "web_contents_price",
        "web_contents_price",
        urls=["https://example.com/a"],
        excerpts_query="pricing",
    ),
    _s("text_to_embedding", "text_to_embedding", input=["one", "two"]),
    _s("text_to_embedding_price", "text_to_embedding_price", input="one"),
    _s(
        "prompt_booster",
        "prompt_booster",
        prompt="a fox",
        type="txt2img",
        model_slug="Flux1schnell",
        negative_prompt="blur",
    ),
    _s(
        "prompt_booster_image",
        "prompt_booster",
        prompt="make it blue",
        type="img2img",
        model_slug="QwenImageEdit_Plus_NF4",
        image=IMAGE,
    ),
    _s(
        "prompt_booster_price",
        "prompt_booster_price",
        prompt="a fox",
        type="txt2img",
        model_slug="Flux1schnell",
    ),
    # -- utility --------------------------------------------------------------------------
    _s("get_balance", "get_balance"),
    _s("get_available_models", "get_available_models"),
    _s("check_job_status", "check_job_status", job_id="job-42"),
    _s("check_job_status_wait", "check_job_status", job_id="job-42", wait_seconds=5),
    # -- account and keys -----------------------------------------------------------------
    _s("get_account", "get_account"),
    _s("get_account_usage", "get_account_usage", from_date="2026-11-01", group_by="model"),
    _s("list_payments", "list_payments", page=1, limit=5),
    _s("list_api_keys", "list_api_keys"),
    _s("get_api_key", "get_api_key"),
    _s("get_api_key_other", "get_api_key", key_id=7),
    _s("get_api_key_usage", "get_api_key_usage", key_id=7, to_date="2026-11-30"),
    _s("get_api_key_usage_self", "get_api_key_usage"),
    _s("create_api_key", "create_api_key", settings=_KEYS_ON, name="new", spend_limit=5.0),
    _s("create_api_key_off", "create_api_key", name="new"),
    _s("update_api_key", "update_api_key", settings=_KEYS_ON, key_id=7, active=False),
    _s("delete_api_key", "delete_api_key", settings=_KEYS_ON, key_id=7),
    # -- refusals: how each kind of error reaches the agent -------------------------------
    _s(
        "error_401",
        "get_balance",
        errors={"GET account/balance": [(401, {"message": "Unauthenticated."}, {})]},
    ),
    _s(
        "error_403_role",
        "get_account",
        errors={
            "GET account": [
                (403, {"message": "Forbidden.", "code": "insufficient_permissions"}, {})
            ]
        },
    ),
    _s(
        "error_403_ip",
        "text_to_embedding",
        input="one",
        errors={
            "POST embeddings": [(403, {"message": "Forbidden.", "code": "ip_not_allowed"}, {})]
        },
    ),
    _s(
        "error_403_suspended",
        "get_balance",
        errors={"GET account/balance": [(403, {"message": "Account suspended."}, {})]},
    ),
    _s(
        "error_410_retired",
        "text_to_image",
        prompt="a fox",
        model="Flux1schnell",
        errors={
            "POST images/generations": [
                (
                    410,
                    {
                        "message": "This model has been retired.",
                        "code": "model_retired",
                        "retired_at": "2026-10-01",
                        "replacement": "ZImageTurbo_INT8",
                    },
                    {},
                )
            ]
        },
    ),
    _s(
        "error_422_fields",
        "text_to_image",
        prompt="a fox",
        model="Flux1schnell",
        width=99999,
        errors={
            "POST images/generations": [
                (
                    422,
                    {
                        "message": "The width field must not be greater than 2048. (and 1 more error)",
                        "errors": {
                            "width": ["The width field must not be greater than 2048."],
                            "steps": ["The steps field must not be greater than 10."],
                        },
                    },
                    {},
                )
            ]
        },
    ),
    _s(
        "error_422_balance",
        "text_to_embedding",
        input="one",
        errors={
            "POST embeddings": [
                (
                    422,
                    {
                        "message": "Insufficient balance.",
                        "errors": {"balance": ["Insufficient balance."]},
                    },
                    {},
                )
            ]
        },
    ),
    _s(
        "error_429_write_long",
        "text_to_embedding",
        input="one",
        errors={
            "POST embeddings": [
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "30"}),
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "30"}),
            ]
        },
    ),
    _s(
        "error_429_write_short",
        "text_to_embedding",
        input="one",
        errors={
            "POST embeddings": [
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "2"}),
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "2"}),
            ]
        },
    ),
    _s(
        "error_429_read",
        "get_balance",
        errors={
            "GET account/balance": [
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "3"}),
            ]
        },
    ),
    _s(
        "error_429_job_status",
        "text_to_embedding",
        input="one",
        errors={
            "GET jobs/job-1": [
                (429, {"message": "Too Many Attempts."}, {"Retry-After": "20"}),
            ]
            * 4
        },
    ),
    _s(
        "error_404_web",
        "web_search",
        query="deapi",
        errors={"POST web/search": [(404, {"message": "Not Found"}, {})]},
    ),
    _s(
        "error_404_sync",
        "audio_transcription_sync",
        audio=AUDIO,
        errors={"POST audio/transcriptions/sync": [(404, {"message": "Not Found"}, {})]},
    ),
    _s(
        "error_404_job",
        "check_job_status",
        job_id="job-missing",
        errors={"GET jobs/job-missing": [(404, {"message": "No query results for model."}, {})]},
    ),
    _s(
        "error_500_read",
        "get_balance",
        errors={
            "GET account/balance": [
                (500, {"message": "Server Error"}, {}),
                (500, {"message": "Server Error"}, {}),
                (500, {"message": "Server Error"}, {}),
                (500, {"message": "Server Error"}, {}),
            ]
        },
    ),
    _s(
        "error_500_write",
        "text_to_embedding",
        input="one",
        errors={"POST embeddings": [(500, {"message": "Server Error"}, {})]},
    ),
]


async def run_scenario(scenario: Scenario, tool: Callable[..., Any]) -> Dict[str, Any]:
    """Run one scenario against a fresh FakeDeapi and return what was sent and returned."""
    from deapi_mcp.config import settings

    token = f"golden-{scenario['name']}"
    errors = {
        key: [tuple(answer) for answer in answers] for key, answers in scenario["errors"].items()
    }
    saved = {key: getattr(settings, key) for key in scenario["settings"]}
    for key, value in scenario["settings"].items():
        setattr(settings, key, value)
    try:
        with fake_deapi(token, errors=errors) as fake:  # type: ignore[arg-type]
            result = await tool(**scenario["kwargs"])
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
    assert not fake.foreign_auth, f"requests without the caller's key: {fake.foreign_auth}"
    return {"requests": fake.requests, "result": normalise_result(result)}
