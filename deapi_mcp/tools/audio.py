"""Audio processing tools for deAPI MCP server."""

import re
from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ..deapi_client import DeapiAPIError, get_client
from ..middleware import ensure_model_cache, get_cached_model
from ..polling_manager import PollingManager
from ..utils import form_bool, prepare_audio_upload_async, prepare_video_upload_async
from ._price_helpers import _to_number, get_model_defaults, get_model_features, get_model_limits
from ._responses import (
    build_job_response,
    build_price_response,
    decode_transcript,
    input_error_response,
)

# Each TTS model supports exactly one mode and rejects the others with a 422,
# so the mode can be derived from the model card instead of being asked for.
_TTS_MODE_BY_FEATURE = (
    ("supports_voice_clone", "voice_clone"),
    ("supports_voice_design", "voice_design"),
    ("supports_custom_voice", "custom_voice"),
)


TimestampLevel = Literal["segment", "word", "char"]

_TS_LEVEL_HELP = (
    "Timestamp granularity: 'segment', 'word' or 'char'; implies include_ts. Only the levels "
    "a model lists under 'ts_level' in the model list are accepted; others are rejected. "
    "Finer than segment costs 1.5x on models that price it"
)
_DIARIZE_HELP = (
    "Label who is speaking; implies include_ts. Only on models marked 'diarize' in the model "
    "list; other models reject it. Costs 1.5x, not stacked with a finer ts_level"
)

# The default transcription model: it honours `lang`, returns segments and supports
# diarize and word timestamps.
DEFAULT_TRANSCRIPTION_MODEL = "WhisperLargeV3Ct2"
_MODEL_HELP = (
    "Whisper model from the model list. Default WhisperLargeV3Ct2: honours lang, returns "
    "segments, supports diarize and word timestamps"
)
_LANG_HELP = (
    "Language of the recording as an ISO code, e.g. 'en', 'pl'. Set it whenever you know the "
    "language: auto-detection can pick the wrong one, e.g. on short or accented audio. It forces "
    "the output language, so a wrong code returns a translation instead of a transcript. "
    "Auto-detected when unset"
)


def _add_transcription_params(
    form_data: dict[str, Any],
    ts_level: Optional[str] = None,
    diarize: Optional[bool] = None,
    lang: Optional[str] = None,
    include_metadata: Optional[bool] = None,
) -> dict[str, Any]:
    """Add the optional transcription controls to a form payload.

    Each is omitted when unset so the API applies its own default, and each is
    supported only by some models — `ts_level='word'` and `diarize` in
    particular are rejected by models that do not declare them in
    `info.limits.timestamp_levels`.

    A `ts_level` only means something with timestamps on: without `include_ts`
    the API silently collapses it back to 'segment' and returns no timestamps
    at all, so asking for a level turns them on.
    """
    if ts_level:
        form_data["ts_level"] = ts_level
        form_data["include_ts"] = form_bool(True)
    if diarize is not None:
        form_data["diarize"] = form_bool(diarize)
    if lang:
        form_data["lang"] = lang
    if include_metadata is not None:
        form_data["include_metadata"] = form_bool(include_metadata)
    return form_data


def _pinned_limit(model_slug: str, key: str) -> Any:
    """The value a model fixes a knob at (`min_<key>` == `max_<key>`), else None.

    The music cards publish no defaults for steps or guidance, only a range
    that every current model pins to one value (steps 8, guidance 1).
    """
    limits = get_model_limits(model_slug)
    lo, hi = limits.get(f"min_{key}"), limits.get(f"max_{key}")
    return _to_number(lo) if lo is not None and str(lo) == str(hi) else None


def _tts_defaults(model_slug: str, lang: Optional[str] = None) -> dict[str, Any]:
    """Voice, language and format defaults from the model's own card.

    These differ per model in ways a fixed default cannot satisfy: Kokoro
    speaks "en-us" while the Qwen3 models want "English", and every current
    TTS model emits mp3 only. A hardcoded lang/format sent the wrong value to
    at least one model in every case, which the API rejected with a 422.

    The voice has to belong to the language: the API checks it against that
    language's own voice list, so Kokoro's default 'af_alloy' is a 422 with
    lang='fr-fr'. Given a `lang`, the card default is kept only when that
    language offers it, otherwise the language's first voice is used.
    """
    defaults = get_model_defaults(model_slug)
    card = get_cached_model(model_slug)
    languages = card.languages if card and card.languages else []

    # When the card's defaults are silent, the first listed language and its
    # first voice are at least values the model is known to accept.
    resolved_lang = lang or defaults.get("lang") or (languages[0].slug if languages else None)
    language = next((entry for entry in languages if entry.slug == resolved_lang), None)
    if language is None and languages and not lang:
        language = languages[0]
    voices = [v.slug for v in language.voices] if language else []

    voice = defaults.get("voice")
    if voices and voice not in voices:
        voice = voices[0]

    return {
        "voice": voice or (voices[0] if voices else None),
        "lang": resolved_lang,
        "format": defaults.get("format"),
        "speed": _to_number(defaults.get("speed")),
        "sample_rate": _to_number(defaults.get("sample_rate")),
    }


def _music_format_default(model_slug: str) -> str:
    """Output format for a music model when the caller leaves it unset.

    The card's own default first, then the first format it lists as
    supported, then mp3 — the one format every current model accepts.
    """
    fmt = get_model_defaults(model_slug).get("format")
    if not fmt:
        formats = get_model_limits(model_slug).get("output_formats")
        if isinstance(formats, list) and formats:
            fmt = formats[0]
    return str(fmt) if fmt else "mp3"


def _resolve_tts_mode(model_slug: str) -> Optional[str]:
    """Derive the TTS mode a model supports from its cached model card.

    Returns None when the model card is unavailable or advertises nothing, in
    which case the field is omitted and the API applies its own default
    ('custom_voice').
    """
    features = get_model_features(model_slug)
    for feature, mode in _TTS_MODE_BY_FEATURE:
        value = features.get(feature)
        # Feature flags arrive as "0"/"1" strings on some cards and as booleans
        # on others; "0" is truthy as a string, so compare explicitly.
        if value in (True, 1, "1", "true", "True"):
            return mode
    return None


async def audio_transcription(
    audio: Annotated[str, Field(description="Audio file (base64 encoded or URL)")],
    include_ts: Annotated[bool, Field(description="Include timestamps in transcription")],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[
        Optional[str],
        Field(
            max_length=16,
            description=_LANG_HELP,
        ),
    ] = None,
    return_result_in_response: Annotated[
        bool,
        Field(
            description="Return transcription inline. Set to False for large files to get download URL instead"
        ),
    ] = True,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Transcribe audio file to text using Whisper models.

    Converts audio files to text transcription with optional timestamps.
    Automatically polls until transcription is complete.

    Returns:
        dict: Contains 'success', 'job_id', 'result_url' and, inline, 'result' with
              the transcript text. Models marked 'output=json' in the model list
              (WhisperLargeV3Ct2) also return 'segments' (start/end in seconds, text,
              speaker and words when asked for) and 'language'. Other models write
              timestamps into the text itself, e.g. '[0:50 - 1:49] ...'
    """
    try:
        client = get_client()
        async with client:
            # Prepare audio file for multipart upload
            field_name, file_tuple = await prepare_audio_upload_async(audio, "source_file")

            # Prepare form data (non-file parameters)
            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
                "return_result_in_response": form_bool(return_result_in_response),
            }
            _add_transcription_params(form_data, ts_level, diarize, lang)

            job_response = await client.submit_job(
                endpoint="audio/transcriptions",
                data=form_data,
                files={field_name: file_tuple},
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
            )
            job_id = job_response.data.request_id

            # Poll for completion
            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return decode_transcript(build_job_response(result, job_id))

    except ValueError as e:
        return {"success": False, "error": f"Invalid audio format: {str(e)}"}
    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def audio_transcription_price(
    include_ts: Annotated[bool, Field(description="Include timestamps")],
    duration_seconds: Annotated[
        float, Field(gt=0, description="Length of the audio in seconds, which the price follows")
    ],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[Optional[str], Field(max_length=16, description=_LANG_HELP)] = None,
) -> dict[str, Any]:
    """Calculate price for audio transcription.

    Quotes an uploaded audio file by its length. For a URL use
    video_url_transcription_price or audio_url_transcription_price.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
            }
            _add_transcription_params(form_data, ts_level, diarize, lang)

            form_data["duration_seconds"] = str(duration_seconds)

            price_response = await client.calculate_price(
                endpoint="audio/transcriptions/price",
                data=form_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


# Synchronous transcription: fast transcription for short audio only. One request, the
# transcript in the response, no job. Longer or larger audio goes to audio_transcription.
DEFAULT_SYNC_TRANSCRIPTION_MODEL = "FluidSpeechPro"
SYNC_TRANSCRIPTION_MAX_SECONDS = 60
SYNC_TRANSCRIPTION_MAX_BYTES = 16 * 1024 * 1024
SYNC_LIMIT = f"short audio only, up to {SYNC_TRANSCRIPTION_MAX_SECONDS} s and 16 MiB per file"
SYNC_AVAILABILITY_NOTE = (
    "Synchronous transcription is in limited availability; accounts without access get a "
    "404 or a 422 on `model`."
)
_SYNC_MODEL_HELP = (
    "Synchronous transcription model. Default FluidSpeechPro; detects the language itself"
)
_SYNC_TS_LEVEL_HELP = (
    "Timestamp granularity: 'segment' or 'word'; implies include_ts. Words keep their "
    "punctuation"
)
# The API's 422 for a clip over the limit reads "The audio is 66.0 s long; synchronous
# transcription takes up to 60 s. ..." under `source_file`; a file over the size cap is a
# 422 there too ("... must not be greater than ... kilobytes").
_TOO_LONG = re.compile(r"\d+(?:\.\d+)?\s*s long|takes up to|too long", re.IGNORECASE)
_TOO_LARGE = re.compile(r"greater than|too large|kilobytes", re.IGNORECASE)


def _use_async(
    reason: str,
    alternative: str = "audio_transcription (regular transcription) with the same audio",
) -> str:
    """A refusal that sends the caller to the regular (async) transcription."""
    return (
        f"{reason} Fast transcription takes {SYNC_LIMIT}. "
        f"For longer or larger audio use {alternative}."
    )


def _field_errors(e: DeapiAPIError, field: str) -> list[str]:
    """The API's validation messages for one field of a 422 body, if any."""
    errors = (e.response or {}).get("errors")
    if not isinstance(errors, dict):
        return []
    messages = errors.get(field)
    if messages is None:
        return []
    return [str(m) for m in (messages if isinstance(messages, list) else [messages])]


def _sync_transcription_error(e: DeapiAPIError) -> dict[str, Any]:
    """Explain the sync endpoint's refusals the caller can act on.

    A 404, or a 422 on `model`, means this account has no access to synchronous
    transcription; a 422 on `source_file` saying the clip is too long or too large
    means the async tool is the way. Anything else is reported as the API worded it.
    """
    if e.status_code == 404 or (e.status_code == 422 and _field_errors(e, "model")):
        return {
            "success": False,
            "error": (
                "Synchronous transcription is not available for this account. "
                f"{SYNC_AVAILABILITY_NOTE} Use audio_transcription instead. (API: {e})"
            ),
        }
    file_errors = _field_errors(e, "source_file") if e.status_code == 422 else []
    if any(_TOO_LONG.search(m) for m in file_errors):
        return {"success": False, "error": _use_async(f"The audio is too long. (API: {e})")}
    if any(_TOO_LARGE.search(m) for m in file_errors):
        return {"success": False, "error": _use_async(f"The file is too large. (API: {e})")}
    return {"success": False, "error": f"API error: {str(e)}"}


async def audio_transcription_sync(
    audio: Annotated[
        str,
        Field(
            description=(
                f"Audio file (base64 encoded or URL): {SYNC_LIMIT}. Longer audio: use "
                "audio_transcription"
            )
        ),
    ],
    include_ts: Annotated[bool, Field(description="Include timestamps in transcription")] = False,
    ts_level: Annotated[
        Optional[Literal["segment", "word"]], Field(description=_SYNC_TS_LEVEL_HELP)
    ] = None,
    model: Annotated[str, Field(description=_SYNC_MODEL_HELP)] = DEFAULT_SYNC_TRANSCRIPTION_MODEL,
) -> dict[str, Any]:
    """Fast transcription for short audio only: up to 60 s and 16 MiB per file.

    Use it for voice notes, spoken commands and short clips whose text is needed
    right away: the transcript comes back in this response, with no job and no
    polling. For anything longer or larger, or for diarization, a chosen `lang` or
    a download URL, use audio_transcription (regular transcription). The language
    is detected and returned.

    Synchronous transcription is in limited availability; accounts without access
    get a 404 or a 422 on `model`, which this tool reports as not available for the
    account: use audio_transcription then.

    Returns:
        dict: Contains 'success', 'result' with the transcript text, 'request_id',
              'language', 'duration' (seconds billed) and 'price' (USD charged). With
              timestamps also 'ts_level' and 'segments' (start/end in seconds, text,
              and 'words' at ts_level='word')
    """
    try:
        client = get_client()
        async with client:
            field_name, file_tuple = await prepare_audio_upload_async(audio, "source_file")
            size = file_tuple[1].getbuffer().nbytes
            if size > SYNC_TRANSCRIPTION_MAX_BYTES:
                return input_error_response(
                    _use_async(f"The file is {size / (1024 * 1024):.2f} MiB.")
                )

            form_data: dict[str, Any] = {"model": model, "include_ts": form_bool(include_ts)}
            if ts_level:
                # A level means nothing without timestamps; asking for one turns them on.
                form_data["include_ts"] = form_bool(True)
                form_data["ts_level"] = ts_level

            response = await client.post_sync(
                endpoint="audio/transcriptions/sync",
                data=form_data,
                files={field_name: file_tuple},
            )

            data = response.get("data") or {}
            if not isinstance(data, dict) or not isinstance(data.get("transcription"), str):
                return {
                    "success": False,
                    "error": "The API answered without a transcript.",
                }
            result: dict[str, Any] = {
                "success": True,
                "result": data["transcription"],
                "request_id": data.get("request_id"),
            }
            for key in ("language", "duration", "price", "ts_level", "segments"):
                if data.get(key) is not None:
                    result[key] = data[key]
            return result

    except ValueError as e:
        return {"success": False, "error": f"Invalid audio format: {str(e)}"}
    except DeapiAPIError as e:
        return _sync_transcription_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def audio_transcription_sync_price(
    duration_seconds: Annotated[
        float,
        Field(
            gt=0,
            description=(
                "Length of the audio in seconds, which the price follows. The sync tool takes "
                f"clips of up to {SYNC_TRANSCRIPTION_MAX_SECONDS} s"
            ),
        ),
    ],
    model: Annotated[str, Field(description=_SYNC_MODEL_HELP)] = DEFAULT_SYNC_TRANSCRIPTION_MODEL,
) -> dict[str, Any]:
    """Price of fast transcription for short audio only: up to 60 s per file.

    Quotes audio_transcription_sync, billed per second of audio. Quoting is free.
    For longer audio quote audio_transcription_price. Synchronous transcription is in
    limited availability; accounts without access get a 404 or a 422 on `model`.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            if duration_seconds > SYNC_TRANSCRIPTION_MAX_SECONDS:
                return input_error_response(
                    _use_async(
                        f"The audio is {duration_seconds:g} s long.",
                        alternative="audio_transcription and quote it with audio_transcription_price",
                    )
                )
            price_response = await client.calculate_price(
                endpoint="audio/transcriptions/sync/price",
                data={"model": model, "duration_seconds": str(duration_seconds)},
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return _sync_transcription_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def text_to_audio(
    text: Annotated[str, Field(description="Text to convert to speech")],
    model: Annotated[str, Field(description="TTS model name (e.g., 'Kokoro')")],
    voice: Annotated[
        Optional[str],
        Field(
            description="Voice name from the model list for the chosen lang (e.g. Kokoro en-us 'af_alloy'). Defaults to the model's default voice for that language"
        ),
    ] = None,
    lang: Annotated[
        Optional[str],
        Field(
            description="Language code as the model expects it (Kokoro: 'en-us'; Qwen3: 'English'). Defaults to the model's own"
        ),
    ] = None,
    speed: Annotated[
        Optional[float],
        Field(
            ge=0.5,
            description="Speech speed. Per model (see 'speed' in the model list; most fix it at 1). Defaults to the model's own",
        ),
    ] = None,
    audio_format: Annotated[
        Optional[str],
        Field(description="Output format. Defaults to the model's own; most models emit mp3 only"),
    ] = None,
    sample_rate: Annotated[
        Optional[int], Field(description="Sample rate in Hz. Defaults to the model's own")
    ] = None,
    mode: Annotated[
        Optional[str],
        Field(
            description="TTS mode: 'custom_voice', 'voice_clone' or 'voice_design'. Leave unset to use the mode the model supports"
        ),
    ] = None,
    ref_audio: Annotated[
        Optional[str],
        Field(
            description="Reference audio sample to clone (data URI, base64 or URL). Requires mode='voice_clone'"
        ),
    ] = None,
    ref_text: Annotated[
        Optional[str], Field(description="Transcript of ref_audio, improves cloning accuracy")
    ] = None,
    instruct: Annotated[
        Optional[str],
        Field(
            description="Voice description for voice_design models (required there), or style/emotion control in custom_voice mode, e.g. 'speak slowly and warmly'"
        ),
    ] = None,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Convert text to speech audio using TTS models.

    Generates natural-sounding speech from text with customizable voice and parameters.

    Supports three modes, and each model implements exactly one — passing the
    wrong one is rejected with a 422. Leave `mode` unset and it is taken from
    the model's own card:
      - custom_voice: pick a preset `voice` (e.g. Kokoro, Chatterbox)
      - voice_clone:  reproduce the speaker in `ref_audio` (+ optional `ref_text`)
      - voice_design: build a voice from an `instruct` description

    `lang` and `voice` values are per-model and listed under each model in the
    "Available models" section below (Kokoro: lang 'en-us', voice 'af_alloy';
    Qwen3: lang 'English'). Leave them unset to use the model's own defaults.

    Returns:
        dict: Contains 'success', 'result_url' with audio URL, 'job_id'
    """
    try:
        client = get_client()
        async with client:
            # Mode, lang and voice all come from the card; a cold cache (first call
            # after a restart) would send Kokoro's lang to a Qwen3 model.
            await ensure_model_cache(model=model)
            resolved_mode = mode or _resolve_tts_mode(model)

            card = _tts_defaults(model, lang)
            request_data = {
                "text": text,
                "model": model,
                "voice": voice if voice is not None else card["voice"],
                "lang": lang if lang is not None else (card["lang"] or "en-us"),
                "speed": speed if speed is not None else (card["speed"] or 1.0),
                "format": audio_format if audio_format is not None else (card["format"] or "mp3"),
                "sample_rate": (
                    sample_rate if sample_rate is not None else (card["sample_rate"] or 24000)
                ),
            }
            if resolved_mode:
                request_data["mode"] = resolved_mode
            if ref_text:
                request_data["ref_text"] = ref_text
            if instruct:
                request_data["instruct"] = instruct

            if ref_audio:
                # ref_audio is a file upload, so the whole request has to become
                # multipart; JSON cannot carry it.
                field_name, file_tuple = await prepare_audio_upload_async(
                    ref_audio, field_name="ref_audio"
                )
                form_data = {
                    key: form_bool(value) if isinstance(value, bool) else str(value)
                    for key, value in request_data.items()
                }
                job_response = await client.submit_job(
                    endpoint="audio/speech",
                    data=form_data,
                    files={field_name: file_tuple},
                    webhook_url=webhook_url,
                    webhook_secret=webhook_secret,
                )
            else:
                job_response = await client.submit_job(
                    endpoint="audio/speech",
                    json_data=request_data,
                    webhook_url=webhook_url,
                    webhook_secret=webhook_secret,
                )
            job_id = job_response.data.request_id

            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return build_job_response(result, job_id)

    except ValueError as e:
        return {"success": False, "error": f"Invalid audio format: {str(e)}"}
    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def text_to_audio_price(
    text: Annotated[str, Field(description="Text for price calculation")],
    model: Annotated[str, Field(description="TTS model name (e.g., 'Kokoro')")],
    voice: Annotated[
        Optional[str],
        Field(
            description="Voice name from the model list for the chosen lang (e.g. Kokoro en-us 'af_alloy'). Defaults to the model's default voice for that language"
        ),
    ] = None,
    lang: Annotated[
        Optional[str],
        Field(
            description="Language code as the model expects it (Kokoro: 'en-us'; Qwen3: 'English'). Defaults to the model's own"
        ),
    ] = None,
    speed: Annotated[
        Optional[float],
        Field(
            ge=0.5,
            description="Speech speed. Per model (see 'speed' in the model list; most fix it at 1). Defaults to the model's own",
        ),
    ] = None,
    audio_format: Annotated[
        Optional[str],
        Field(description="Output format. Defaults to the model's own; most models emit mp3 only"),
    ] = None,
    sample_rate: Annotated[
        Optional[int], Field(description="Sample rate in Hz. Defaults to the model's own")
    ] = None,
    mode: Annotated[
        Optional[str],
        Field(
            description="TTS mode: 'custom_voice', 'voice_clone' or 'voice_design'. Leave unset to use the mode the model supports"
        ),
    ] = None,
    instruct: Annotated[
        Optional[str],
        Field(
            description="Voice description or style instruction, as the job will send it. Validated, not priced"
        ),
    ] = None,
    count_text: Annotated[
        Optional[int],
        Field(ge=1, description="Price for this many characters instead of the given text"),
    ] = None,
) -> dict[str, Any]:
    """Calculate price for text-to-audio generation.

    The price follows the number of characters (text, or count_text), the
    language and the speed. `mode`, `voice` and `instruct` are only validated,
    so the quote fails where the job would. Left unset they are taken from the
    model's card, exactly as text_to_audio does.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            # Mode, lang and voice all come from the card; a cold cache (first call
            # after a restart) would send Kokoro's lang to a Qwen3 model.
            await ensure_model_cache(model=model)
            resolved_mode = mode or _resolve_tts_mode(model)

            card = _tts_defaults(model, lang)
            request_data = {
                "text": text,
                "model": model,
                "voice": voice if voice is not None else card["voice"],
                "lang": lang if lang is not None else (card["lang"] or "en-us"),
                "speed": speed if speed is not None else (card["speed"] or 1.0),
                "format": audio_format if audio_format is not None else (card["format"] or "mp3"),
                "sample_rate": (
                    sample_rate if sample_rate is not None else (card["sample_rate"] or 24000)
                ),
            }
            if resolved_mode:
                request_data["mode"] = resolved_mode
            if instruct:
                request_data["instruct"] = instruct
            if count_text is not None:
                request_data["count_text"] = count_text

            price_response = await client.calculate_price(
                endpoint="audio/speech/price",
                json_data=request_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def video_file_transcription(
    video: Annotated[
        str,
        Field(
            description="Video file as URL (preferred), data URI (data:video/mp4;base64,...), or base64 string. URLs are recommended to avoid base64 context bloat."
        ),
    ],
    include_ts: Annotated[bool, Field(description="Include timestamps in transcription")],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[
        Optional[str],
        Field(
            max_length=16,
            description=_LANG_HELP,
        ),
    ] = None,
    return_result_in_response: Annotated[
        bool,
        Field(
            description="Return transcription inline. Set to False for large files to get download URL instead"
        ),
    ] = True,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Transcribe video file to text using Whisper models.

    Extracts audio from video and converts it to text transcription with optional timestamps.
    Accepts video files as URLs (preferred), data URIs, or base64 strings.
    Automatically polls until transcription is complete.

    Returns:
        dict: Contains 'success', 'job_id', 'result_url' and, inline, 'result' with
              the transcript text. Models marked 'output=json' in the model list
              (WhisperLargeV3Ct2) also return 'segments' (start/end in seconds, text,
              speaker and words when asked for) and 'language'. Other models write
              timestamps into the text itself, e.g. '[0:50 - 1:49] ...'
    """
    try:
        client = get_client()
        async with client:
            # v2 unified transcription endpoint takes the video as a multipart file upload
            field_name, file_tuple = await prepare_video_upload_async(video, "source_file")

            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
                "return_result_in_response": form_bool(return_result_in_response),
            }
            _add_transcription_params(form_data, ts_level, diarize, lang)

            job_response = await client.submit_job(
                endpoint="audio/transcriptions",
                data=form_data,
                files={field_name: file_tuple},
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
            )
            job_id = job_response.data.request_id

            # Poll for completion using audio job type (same processing)
            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return decode_transcript(build_job_response(result, job_id))

    except ValueError as e:
        return {"success": False, "error": f"Invalid video format: {str(e)}"}
    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def video_file_transcription_price(
    include_ts: Annotated[bool, Field(description="Include timestamps")],
    duration_seconds: Annotated[
        float, Field(gt=0, description="Length of the video in seconds, which the price follows")
    ],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[Optional[str], Field(max_length=16, description=_LANG_HELP)] = None,
) -> dict[str, Any]:
    """Calculate price for video file transcription.

    Quotes an uploaded video file by its length. For a URL use
    video_url_transcription_price.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
            }
            _add_transcription_params(form_data, ts_level, diarize, lang)

            form_data["duration_seconds"] = str(duration_seconds)

            price_response = await client.calculate_price(
                endpoint="audio/transcriptions/price",
                data=form_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def video_url_transcription(
    video_url: Annotated[
        str,
        Field(
            description="URL of video to transcribe. Supports YouTube (e.g., 'https://www.youtube.com/watch?v=...'), Twitter/X (e.g., 'https://twitter.com/user/status/...' or 'https://x.com/user/status/...'), Twitch (e.g., 'https://www.twitch.tv/videos/...'), Kick (e.g., 'https://kick.com/video/...') and TikTok. A Twitter Spaces link is routed to audio transcription automatically"
        ),
    ],
    include_ts: Annotated[bool, Field(description="Include timestamps in transcription")],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[
        Optional[str],
        Field(
            max_length=16,
            description=_LANG_HELP,
        ),
    ] = None,
    include_metadata: Annotated[
        Optional[bool],
        Field(
            description="Include source metadata in the result. Carries a flat surcharge on models that price it"
        ),
    ] = None,
    return_result_in_response: Annotated[
        bool,
        Field(
            description="Return transcription inline. Set to False for large files to get download URL instead"
        ),
    ] = True,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Transcribe video from URL to text using Whisper models.

    Extracts audio from video URL and converts it to text transcription with optional timestamps.
    Supports YouTube, Twitter/X, Twitch, Kick and TikTok videos.
    Automatically polls until transcription is complete.

    Returns:
        dict: Contains 'success', 'job_id', 'result_url' and, inline, 'result' with
              the transcript text. Models marked 'output=json' in the model list
              (WhisperLargeV3Ct2) also return 'segments' (start/end in seconds, text,
              speaker and words when asked for) and 'language'. Other models write
              timestamps into the text itself, e.g. '[0:50 - 1:49] ...'
    """
    try:
        client = get_client()
        async with client:
            form_data = {
                "source_url": video_url,
                "include_ts": form_bool(include_ts),
                "model": model,
                "return_result_in_response": form_bool(return_result_in_response),
            }
            _add_transcription_params(form_data, ts_level, diarize, lang, include_metadata)

            job_response = await client.submit_job(
                endpoint="audio/transcriptions",
                data=form_data,
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
            )
            job_id = job_response.data.request_id

            # Poll for completion using audio job type (same processing)
            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return decode_transcript(build_job_response(result, job_id))

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def video_url_transcription_price(
    include_ts: Annotated[bool, Field(description="Include timestamps")],
    video_url: Annotated[
        Optional[str],
        Field(
            description="URL of video. Provide this or duration_seconds, not both. TikTok URLs cannot be quoted: use duration_seconds with platform='tiktok'"
        ),
    ] = None,
    duration_seconds: Annotated[
        Optional[float],
        Field(
            gt=0,
            description="Video duration in seconds, to quote without supplying a URL. Mutually exclusive with video_url",
        ),
    ] = None,
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[Optional[str], Field(max_length=16, description=_LANG_HELP)] = None,
    include_metadata: Annotated[
        Optional[bool],
        Field(
            description="Include source metadata. Carries a flat surcharge on models that price it"
        ),
    ] = None,
    platform: Annotated[
        Optional[str],
        Field(
            description="Source platform: 'youtube', 'twitter', 'twitch', 'kick' or 'tiktok'. Changes the price substantially — tiktok can be ~9x youtube. Only valid together with duration_seconds"
        ),
    ] = None,
) -> dict[str, Any]:
    """Calculate price for video URL transcription.

    Quote either from a URL or from a duration. The API accepts exactly one:
    given a URL it derives duration and platform from the source itself, so
    `duration_seconds` and `platform` are rejected alongside it.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            if video_url and duration_seconds is not None:
                return input_error_response(
                    "Pass either 'video_url' or 'duration_seconds', not both — the API rejects requests carrying both."
                )
            if not video_url and duration_seconds is None:
                return input_error_response(
                    "Provide 'video_url' or 'duration_seconds' to calculate a price."
                )
            if platform and video_url:
                return input_error_response(
                    "'platform' is only accepted with 'duration_seconds'; with a URL the API derives the platform from the source."
                )

            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
            }
            _add_transcription_params(form_data, ts_level, diarize, lang, include_metadata)

            if video_url:
                form_data["source_url"] = video_url
            if duration_seconds is not None:
                form_data["duration_seconds"] = str(duration_seconds)
            if platform:
                form_data["platform"] = platform

            price_response = await client.calculate_price(
                endpoint="audio/transcriptions/price",
                data=form_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def text_to_music(
    caption: Annotated[
        str,
        Field(
            description="Text description of the music to generate. Length bounds per model ('caption' in the model list)"
        ),
    ],
    model: Annotated[
        str,
        Field(
            description="Music generation model name that supports txt2music (e.g., 'AceStep_1_5_XL_Turbo_INT8')"
        ),
    ],
    lyrics: Annotated[
        str, Field(description="Song lyrics (max 10000 chars). Use '[Instrumental]' for no vocals")
    ],
    duration: Annotated[
        float,
        Field(
            ge=10,
            le=600,
            description="Audio duration in seconds. Bounds per model ('duration' in the model list)",
        ),
    ],
    inference_steps: Annotated[
        Optional[int],
        Field(
            ge=1,
            le=100,
            description="Number of inference steps. Leave unset when the model fixes it (see 'steps' in the model list)",
        ),
    ] = None,
    guidance_scale: Annotated[
        Optional[float],
        Field(
            ge=0.0,
            le=20.0,
            description="Guidance scale. Leave unset when the model fixes it (see 'guidance' in the model list)",
        ),
    ] = None,
    seed: Annotated[int, Field(description="Random seed (-1 for random)")] = -1,
    audio_format: Annotated[
        Optional[str],
        Field(
            description="Output format, e.g. 'mp3' or 'flac'. Per-model — see info.limits.output_formats; leave unset for the model's own default"
        ),
    ] = None,
    bpm: Annotated[
        Optional[int],
        Field(
            ge=30,
            le=300,
            description="Beats per minute (optional). Bounds per model ('bpm' in the model list)",
        ),
    ] = None,
    keyscale: Annotated[
        Optional[str], Field(description="Musical key/scale, e.g. 'C major', 'F# minor' (optional)")
    ] = None,
    timesignature: Annotated[
        Optional[int], Field(description="Time signature: 2, 3, 4, or 6 (optional)")
    ] = None,
    vocal_language: Annotated[
        Optional[str], Field(description="Vocal language code, e.g. 'en', 'es' (optional)")
    ] = None,
    reference_audio: Annotated[
        Optional[str],
        Field(
            description="Reference audio for style transfer (URL, data URI, or base64). Its length must be within the model's window ('ref_audio' in the model list, e.g. 5-60s)"
        ),
    ] = None,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Generate music from text description and lyrics.

    Creates music tracks from text prompts with customizable parameters including
    tempo, key, time signature, and optional style reference audio.

    IMPORTANT: Check model specifications using get_available_models() before calling.
    Pay attention to model limits for duration, inference_steps, guidance_scale, and bpm.

    Returns:
        dict: Contains 'success', 'result_url' with audio URL, 'job_id'
    """
    try:
        client = get_client()
        async with client:
            # The API requires `format` and accepts only what the card lists
            # under info.limits.output_formats; every current music model is
            # mp3-only, so a fixed default would fail on all of them.
            await ensure_model_cache(model=model)
            # Both are required by the API; every current model pins them
            # (steps 8, guidance 1) and publishes only the range, not a default.
            if inference_steps is None:
                inference_steps = _pinned_limit(model, "steps")
            if guidance_scale is None:
                guidance_scale = _pinned_limit(model, "guidance")
            if inference_steps is None or guidance_scale is None:
                return input_error_response(
                    "inference_steps and guidance_scale are required for this model: it does not fix them (see its limits in the model list)."
                )
            form_data = {
                "caption": caption,
                "model": model,
                "lyrics": lyrics,
                "duration": str(duration),
                "inference_steps": str(inference_steps),
                "guidance_scale": str(guidance_scale),
                "seed": str(seed),
                "format": audio_format or _music_format_default(model),
            }

            if bpm is not None:
                form_data["bpm"] = str(bpm)
            if keyscale is not None:
                form_data["keyscale"] = keyscale
            if timesignature is not None:
                form_data["timesignature"] = str(timesignature)
            if vocal_language is not None:
                form_data["vocal_language"] = vocal_language

            files = {}
            if reference_audio:
                field_name, file_tuple = await prepare_audio_upload_async(
                    reference_audio, "reference_audio"
                )
                files[field_name] = file_tuple

            job_response = await client.submit_job(
                endpoint="audio/music",
                data=form_data,
                files=files if files else None,
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
            )
            job_id = job_response.data.request_id

            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return build_job_response(result, job_id)

    except ValueError as e:
        return {"success": False, "error": f"Invalid audio format: {str(e)}"}
    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def text_to_music_price(
    model: Annotated[
        str, Field(description="Music generation model name (e.g., 'AceStep_1_5_XL_Turbo_INT8')")
    ],
    duration: Annotated[
        float,
        Field(ge=10, le=600, description="Audio duration in seconds, as the job will send it"),
    ],
    inference_steps: Annotated[
        Optional[int],
        Field(ge=1, le=100, description="Inference steps. Leave unset when the model fixes it"),
    ] = None,
) -> dict[str, Any]:
    """Calculate price for text-to-music generation.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            await ensure_model_cache(model=model)
            if inference_steps is None:
                inference_steps = _pinned_limit(model, "steps")
            if inference_steps is None:
                return input_error_response(
                    "inference_steps is required for this model: it does not fix it (see its limits in the model list)."
                )
            form_data = {
                "model": model,
                "duration": str(duration),
                "inference_steps": str(inference_steps),
            }

            price_response = await client.calculate_price(
                endpoint="audio/music/price",
                data=form_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def audio_url_transcription(
    audio_url: Annotated[
        str,
        Field(
            description="URL of Twitter Spaces audio to transcribe (e.g., 'https://twitter.com/i/spaces/1nAKEERkeLbKL')"
        ),
    ],
    include_ts: Annotated[bool, Field(description="Include timestamps in transcription")],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[
        Optional[str],
        Field(
            max_length=16,
            description=_LANG_HELP,
        ),
    ] = None,
    include_metadata: Annotated[
        Optional[bool],
        Field(
            description="Include source metadata in the result. Carries a flat surcharge on models that price it"
        ),
    ] = None,
    return_result_in_response: Annotated[
        bool,
        Field(
            description="Return transcription inline. Set to False for large files to get download URL instead"
        ),
    ] = True,
    webhook_url: Annotated[
        Optional[str],
        Field(
            description="HTTPS URL for deAPI to call when this job finishes. Notifies your own systems; the tool still returns the result here"
        ),
    ] = None,
    webhook_secret: Annotated[
        Optional[str],
        Field(
            description="32-255 char key deAPI signs the callback with (HMAC-SHA256). Needs webhook_url. A secret given in chat stays in the transcript"
        ),
    ] = None,
) -> dict[str, Any]:
    """Transcribe audio from Twitter Spaces URL to text using Whisper models.

    Extracts and transcribes audio from Twitter Spaces URLs.
    NOTE: This endpoint only works with Twitter Spaces URLs. For video content,
    use video_url_transcription instead.

    Returns:
        dict: Contains 'success', 'job_id', 'result_url' and, inline, 'result' with
              the transcript text. Models marked 'output=json' in the model list
              (WhisperLargeV3Ct2) also return 'segments' (start/end in seconds, text,
              speaker and words when asked for) and 'language'. Other models write
              timestamps into the text itself, e.g. '[0:50 - 1:49] ...'
    """
    try:
        client = get_client()
        async with client:
            form_data = {
                "source_url": audio_url,
                "include_ts": form_bool(include_ts),
                "model": model,
                "return_result_in_response": form_bool(return_result_in_response),
            }
            _add_transcription_params(form_data, ts_level, diarize, lang, include_metadata)

            job_response = await client.submit_job(
                endpoint="audio/transcriptions",
                data=form_data,
                webhook_url=webhook_url,
                webhook_secret=webhook_secret,
            )
            job_id = job_response.data.request_id

            # Poll for completion using audio job type
            polling_manager = PollingManager(client, job_type="audio")
            result = await polling_manager.poll_until_complete(job_id)

            return decode_transcript(build_job_response(result, job_id))

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def audio_url_transcription_price(
    include_ts: Annotated[bool, Field(description="Include timestamps")],
    model: Annotated[str, Field(description=_MODEL_HELP)] = DEFAULT_TRANSCRIPTION_MODEL,
    audio_url: Annotated[
        Optional[str],
        Field(description="Twitter Spaces URL (required if duration_seconds not provided)"),
    ] = None,
    duration_seconds: Annotated[
        Optional[float],
        Field(gt=0, description="Audio duration in seconds (required if audio_url not provided)"),
    ] = None,
    ts_level: Annotated[Optional[TimestampLevel], Field(description=_TS_LEVEL_HELP)] = None,
    diarize: Annotated[Optional[bool], Field(description=_DIARIZE_HELP)] = None,
    lang: Annotated[Optional[str], Field(max_length=16, description=_LANG_HELP)] = None,
    include_metadata: Annotated[
        Optional[bool],
        Field(
            description="Include source metadata. Carries a flat surcharge on models that price it"
        ),
    ] = None,
    platform: Annotated[
        Optional[str],
        Field(
            description="Pass 'twitter' when quoting a Twitter Spaces recording by duration_seconds, so it is priced as a platform source. Only valid together with duration_seconds"
        ),
    ] = None,
) -> dict[str, Any]:
    """Calculate price for Twitter Spaces audio transcription.

    Provide either audio_url or duration_seconds for price calculation.
    `platform` is only accepted alongside `duration_seconds`; with a URL the
    API derives the platform from the source.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            if audio_url and duration_seconds is not None:
                return input_error_response(
                    "Pass either 'audio_url' or 'duration_seconds', not both — the API rejects requests carrying both."
                )
            if not audio_url and duration_seconds is None:
                return input_error_response(
                    "Provide 'audio_url' or 'duration_seconds' to calculate a price."
                )
            if platform and audio_url:
                return input_error_response(
                    "'platform' is only accepted with 'duration_seconds'; with a URL the API derives the platform from the source."
                )

            form_data = {
                "include_ts": form_bool(include_ts),
                "model": model,
            }
            _add_transcription_params(form_data, ts_level, diarize, lang, include_metadata)

            if platform:
                form_data["platform"] = platform

            if audio_url:
                form_data["source_url"] = audio_url
            if duration_seconds is not None:
                form_data["duration_seconds"] = str(duration_seconds)

            price_response = await client.calculate_price(
                endpoint="audio/transcriptions/price",
                data=form_data,
            )

            return build_price_response(price_response)

    except DeapiAPIError as e:
        return {"success": False, "error": f"API error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}
