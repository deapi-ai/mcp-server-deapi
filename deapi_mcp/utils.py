"""Utility functions for deAPI MCP server."""

import asyncio
import base64
import concurrent.futures
import hashlib
import hmac
import io
import ipaddress
import logging
import re
import secrets
import socket
import threading
import weakref
from collections import OrderedDict, deque
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, cast
from urllib.parse import urljoin, urlsplit

import httpx

from .config import settings
from .observability import note_input_error

logger = logging.getLogger(__name__)


class InputError(ValueError):
    """The caller's input is unusable. A ValueError, so existing handlers still catch it."""

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        note_input_error()


def parse_image_input(image_input: str) -> Tuple[bytes, str]:
    """Parse image input and return file data with filename.

    Accepts:
    - Data URI: data:image/png;base64,iVBORw0KGg...
    - Base64 string: iVBORw0KGg...
    - URL: https://example.com/image.png (will raise error - not supported yet)

    Args:
        image_input: Image as data URI, base64 string, or URL

    Returns:
        Tuple of (image_bytes, filename_with_extension)

    Raises:
        ValueError: If input format is invalid or URLs are provided
    """
    # Check if it's a data URI
    data_uri_pattern = r"^data:image/(png|jpeg|jpg|gif|bmp|webp);base64,(.+)$"
    match = re.match(data_uri_pattern, image_input, re.IGNORECASE)

    if match:
        # Extract mime type and base64 data
        mime_subtype = match.group(1).lower()
        base64_data = match.group(2)

        # Normalize mime type
        if mime_subtype == "jpeg":
            mime_subtype = "jpg"

        try:
            image_bytes = base64.b64decode(base64_data)
            filename = f"image.{mime_subtype}"
            return image_bytes, filename
        except Exception as e:
            raise InputError(f"Failed to decode base64 data: {str(e)}")

    # Check if it's a URL
    if image_input.startswith(("http://", "https://")):
        # URLs are fetched by prepare_image_upload_async before this parser is
        # reached; landing here means a caller used the sync path with a URL.
        raise InputError(
            "Expected a data URI (data:image/png;base64,...) or a base64 string, got a URL. "
            "Use prepare_image_upload_async for URL inputs."
        )

    # Assume it's raw base64 without data URI wrapper
    try:
        image_bytes = base64.b64decode(image_input)
        # Default to PNG if no mime type specified
        filename = "image.png"
        return image_bytes, filename
    except Exception as e:
        raise InputError(
            f"Invalid image input. Expected data URI (data:image/png;base64,...) "
            f"or base64 string, but got: {str(e)}"
        )


def prepare_image_upload(
    image_input: str, field_name: str = "image"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare image for multipart/form-data upload.

    Args:
        image_input: Image as data URI or base64 string
        field_name: Form field name (default: "image")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter

    Example:
        >>> field_name, file_tuple = prepare_image_upload(data_uri, "first_frame_image")
        >>> files = {field_name: file_tuple}
        >>> response = await client.post(url, files=files)
    """
    image_bytes, filename = parse_image_input(image_input)

    # Extract mime type from filename extension
    ext = filename.split(".")[-1].lower()
    mime_mapping = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "bmp": "image/bmp",
        "webp": "image/webp",
    }
    mime_type = mime_mapping.get(ext, "image/png")

    # Create BytesIO object for httpx
    file_obj = io.BytesIO(image_bytes)

    return field_name, (filename, file_obj, mime_type)


# Audio data URI types -> file extension. Browser recordings (MediaRecorder) arrive as
# audio/webm, audio/mp4, video/webm or video/mp4, often with a codecs parameter that may
# itself hold a comma (";codecs=vp8,opus"), so parameters run up to ";base64,".
AUDIO_DATA_URI_TYPES = {
    "audio/aac": "aac",
    "audio/mp3": "mp3",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/webm": "webm",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "video/webm": "webm",
    "video/mp4": "mp4",
}

# File extension -> MIME type sent with an audio upload.
AUDIO_UPLOAD_MIME = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "aac": "audio/aac",
    "webm": "audio/webm",
    "m4a": "audio/mp4",
    "mp4": "video/mp4",
}

_AUDIO_DATA_URI = re.compile(r"^data:([\w.+-]+/[\w.+-]+)((?:;[^;]*?)*?);base64,(.+)$", re.S | re.I)


def parse_audio_input(audio_input: str) -> Tuple[bytes, str]:
    """Parse audio input and return file data with filename.

    Accepts:
    - Data URI: data:audio/mp3;base64,SUQzBAA... (any type in AUDIO_DATA_URI_TYPES,
      with or without parameters such as ;codecs=opus)
    - Base64 string: SUQzBAA...

    Args:
        audio_input: Audio as data URI or base64 string

    Returns:
        Tuple of (audio_bytes, filename_with_extension)

    Raises:
        ValueError: If input format is invalid
    """
    # Check if it's a data URI
    match = _AUDIO_DATA_URI.match(audio_input)

    if match:
        mime_type = match.group(1).lower()
        base64_data = match.group(3)
        ext = AUDIO_DATA_URI_TYPES.get(mime_type)
        if ext is None:
            raise InputError(
                f"Unsupported audio data URI type '{mime_type}'. Supported: "
                f"{', '.join(AUDIO_DATA_URI_TYPES)}"
            )

        try:
            audio_bytes = base64.b64decode(base64_data)
            filename = f"audio.{ext}"
            return audio_bytes, filename
        except Exception as e:
            raise InputError(f"Failed to decode base64 audio data: {str(e)}")

    if audio_input[:5].lower() == "data:":
        # Decoding it as bare base64 would upload garbage.
        raise InputError(
            "Invalid audio data URI. Expected data:<type>;base64,<data> with a type from: "
            f"{', '.join(AUDIO_DATA_URI_TYPES)}"
        )

    # Check if it's a URL (handled separately by fetch_audio_from_url)
    if audio_input.startswith(("http://", "https://")):
        raise InputError(
            "URL inputs should be handled by fetch_audio_from_url. "
            "Use prepare_audio_upload_async for URL support."
        )

    # Assume it's raw base64 without data URI wrapper
    try:
        audio_bytes = base64.b64decode(audio_input)
        filename = "audio.mp3"
        return audio_bytes, filename
    except Exception as e:
        raise InputError(
            f"Invalid audio input. Expected data URI (data:audio/mp3;base64,...) "
            f"or base64 string, but got: {str(e)}"
        )


def parse_video_input(video_input: str) -> Tuple[bytes, str]:
    """Parse video input and return file data with filename.

    Accepts:
    - Data URI: data:video/mp4;base64,AAAAIGZ0eXBpc29t...
    - Base64 string: AAAAIGZ0eXBpc29t...
    - URL: https://example.com/video.mp4 (will raise error - not supported yet)

    Args:
        video_input: Video as data URI, base64 string, or URL

    Returns:
        Tuple of (video_bytes, filename_with_extension)

    Raises:
        ValueError: If input format is invalid or URLs are provided
    """
    # Check if it's a data URI
    data_uri_pattern = r"^data:video/(mp4|avi|mov|webm|mkv|mpeg|mpg|flv|wmv);base64,(.+)$"
    match = re.match(data_uri_pattern, video_input, re.IGNORECASE)

    if match:
        # Extract mime type and base64 data
        mime_subtype = match.group(1).lower()
        base64_data = match.group(2)

        # Normalize mime type
        if mime_subtype == "mpeg":
            mime_subtype = "mpg"

        try:
            video_bytes = base64.b64decode(base64_data)
            filename = f"video.{mime_subtype}"
            return video_bytes, filename
        except Exception as e:
            raise InputError(f"Failed to decode base64 video data: {str(e)}")

    # Check if it's a URL
    if video_input.startswith(("http://", "https://")):
        # URLs are fetched by prepare_video_upload_async before this parser is
        # reached; landing here means a caller used the sync path with a URL.
        raise InputError(
            "Expected a data URI (data:video/mp4;base64,...) or a base64 string, got a URL. "
            "Use prepare_video_upload_async for URL inputs."
        )

    # Assume it's raw base64 without data URI wrapper
    try:
        video_bytes = base64.b64decode(video_input)
        # Default to MP4 if no mime type specified
        filename = "video.mp4"
        return video_bytes, filename
    except Exception as e:
        raise InputError(
            f"Invalid video input. Expected data URI (data:video/mp4;base64,...) "
            f"or base64 string, but got: {str(e)}"
        )


def prepare_video_upload(
    video_input: str, field_name: str = "video"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare video for multipart/form-data upload.

    Args:
        video_input: Video as data URI or base64 string
        field_name: Form field name (default: "video")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter

    Example:
        >>> field_name, file_tuple = prepare_video_upload(data_uri, "video")
        >>> files = {field_name: file_tuple}
        >>> response = await client.post(url, files=files)
    """
    video_bytes, filename = parse_video_input(video_input)

    # Extract mime type from filename extension
    ext = filename.split(".")[-1].lower()
    mime_mapping = {
        "mp4": "video/mp4",
        "avi": "video/x-msvideo",
        "mov": "video/quicktime",
        "webm": "video/webm",
        "mkv": "video/x-matroska",
        "mpeg": "video/mpeg",
        "mpg": "video/mpeg",
        "flv": "video/x-flv",
        "wmv": "video/x-ms-wmv",
    }
    mime_type = mime_mapping.get(ext, "video/mp4")

    # Create BytesIO object for httpx
    file_obj = io.BytesIO(video_bytes)

    return field_name, (filename, file_obj, mime_type)


def prepare_audio_upload(
    audio_input: str, field_name: str = "audio"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare audio for multipart/form-data upload.

    Args:
        audio_input: Audio as data URI or base64 string
        field_name: Form field name (default: "audio")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter
    """
    audio_bytes, filename = parse_audio_input(audio_input)

    ext = filename.split(".")[-1].lower()
    mime_type = AUDIO_UPLOAD_MIME.get(ext, "audio/mpeg")

    file_obj = io.BytesIO(audio_bytes)

    return field_name, (filename, file_obj, mime_type)


def is_url(value: str) -> bool:
    """Check if the given string is a URL."""
    return value.startswith(("http://", "https://"))


# --- SSRF-safe URL fetching -------------------------------------------------
# A caller-supplied media URL is fetched by the server, so it must never be used
# to reach internal addresses, to follow a redirect onto one, or to exhaust
# memory. This mirrors the guard the backend already applies to webhook
# delivery: resolve the host, require every resolved IP to be public, pin the
# connection to a validated IP (so DNS rebinding cannot swap it between the
# check and the connect), refuse auto-redirects and re-validate each hop, cap
# the body, and return one generic error so nothing becomes a status oracle.
# The body is read raw and must arrive uncompressed: httpx would otherwise inflate
# a gzip body a whole network chunk at a time, before the cap could see it.

_FETCH_GENERIC_ERROR = "Could not retrieve the file from the provided URL."
_MAX_REDIRECTS = 3
_CGNAT_RANGE = ipaddress.ip_network("100.64.0.0/10")
# Never-media content types; refused so the fetchers cannot pull internal pages.
_REFUSED_CONTENT_TYPES = ("text/", "application/json", "application/xml")

# This server's own cap on the media inputs one list parameter takes, a guard against a
# runaway list, not the API's limit: how many files a model takes is on its card, and the
# API refuses more with a 422.
MAX_MEDIA_INPUTS = 16


def max_upload_bytes() -> int:
    """What one tool call may upload in all (``DEAPI_MAX_UPLOAD_MB``).

    This server's own limit, which bounds the memory one call can take. The API applies
    its own size limits and answers a file it refuses with an error of its own.
    """
    return settings.max_upload_mb * 1024 * 1024


_MB = 1024 * 1024


def media_fetch_cap(kind: str) -> int:
    """The most one fetched media file of ``kind`` (image, audio, video) may take, in bytes.

    ``DEAPI_MAX_{IMAGE,AUDIO,VIDEO}_FETCH_MB``, never above ``DEAPI_MAX_UPLOAD_MB`` nor the
    whole ``DEAPI_MEDIA_FETCH_BUDGET_MB`` (a cap above the budget is clamped to it, so one
    fetch can always run alone). Memory guards of this server, which reads a fetched file
    whole before uploading it; the API's own file size limits are separate and answered by
    the API.
    """
    per_type = {
        "image": settings.max_image_fetch_mb,
        "audio": settings.max_audio_fetch_mb,
        "video": settings.max_video_fetch_mb,
    }[kind]
    return min(per_type * _MB, max_upload_bytes(), settings.media_fetch_budget_mb * _MB)


# Media fetches of one caller: how many at once, how long to wait for a slot, how long one
# fetch may take and the slowest it may go. All server limits (see config.py).
MEDIA_FETCH_GRACE_SECONDS = 5.0  # the first seconds of a fetch, before its speed is judged
MAX_TRACKED_CALLERS = 1024  # idle callers' slots kept (least recently used dropped first)
TOO_MANY_FETCHES = "Too many media downloads are in progress for this API key; try again shortly."


# Host lookups one caller may have running at once on the media lookup threads.
LOOKUPS_PER_CALLER = 1


def caller_budget_share() -> int:
    """The part of the memory budget one caller may hold reserved at once, in bytes.

    An eighth of ``DEAPI_MEDIA_FETCH_BUDGET_MB``, and never less than the largest type cap
    (so a caller can always run its largest fetch): 64 MB with the defaults.
    """
    largest = max(media_fetch_cap(kind) for kind in ("image", "audio", "video"))
    return max(settings.media_fetch_budget_mb * _MB // 8, largest)


class _CallerSlot:
    __slots__ = ("semaphore", "lookups", "budget", "users")

    def __init__(self, limit: int) -> None:
        self.semaphore = asyncio.Semaphore(limit)
        # This caller's share of the process's memory budget
        self.budget = _ByteBudget(caller_budget_share())
        # A lookup holds this until its thread returns, also after its fetch was stopped.
        self.lookups = asyncio.Semaphore(LOOKUPS_PER_CALLER)
        self.users = 0  # fetches holding or waiting for a slot


class _CallerSlots:
    """The media-fetch slots of each caller, keyed by an HMAC of the caller's token.

    One table per event loop (an asyncio semaphore belongs to the loop it waits on). Idle
    callers beyond MAX_TRACKED_CALLERS are dropped, least recently used first; a caller with
    a fetch in progress is always kept.
    """

    def __init__(self) -> None:
        self._secret = secrets.token_bytes(32)
        self._tables: (
            "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, OrderedDict[str, _CallerSlot]]"
        ) = weakref.WeakKeyDictionary()

    def _key(self) -> str:
        from .auth import current_deapi_token

        token = current_deapi_token.get() or ""
        return hmac.new(self._secret, token.encode(), hashlib.sha256).hexdigest()

    def slot(self) -> _CallerSlot:
        loop = asyncio.get_running_loop()
        table = self._tables.get(loop)
        if table is None:
            table = OrderedDict()
            self._tables[loop] = table
        key = self._key()
        slot = table.get(key)
        if slot is None:
            slot = _CallerSlot(settings.max_media_fetches_per_caller)
            table[key] = slot
        table.move_to_end(key)
        if len(table) > MAX_TRACKED_CALLERS:
            for idle in [k for k, v in table.items() if v.users == 0 and v is not slot]:
                del table[idle]
                if len(table) <= MAX_TRACKED_CALLERS:
                    break
        return slot

    def tracked(self) -> int:
        """Callers with slots in the current loop's table (for tests)."""
        return len(self._tables.get(asyncio.get_running_loop(), {}))

    def clear(self) -> None:
        self._tables.clear()


_caller_slots = _CallerSlots()


MEDIA_BUSY = "The server is busy with media downloads; try again shortly."

# Per event loop (an asyncio semaphore belongs to the loop it waits on): the process-wide
# ceiling on media fetches, and the free threads of the media lookup pool.
_process_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)
_lookup_slots: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)
_lookup_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
_lookup_pool_lock = threading.Lock()
# What the lookup threads call; a test replaces it with a stub.
_getaddrinfo = socket.getaddrinfo


def _loop_semaphore(
    table: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]", size: int
) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = table.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(size)
        table[loop] = semaphore
    return semaphore


def _media_lookup_pool() -> concurrent.futures.ThreadPoolExecutor:
    """The threads that resolve media hosts: a pool nothing else uses."""
    global _lookup_pool
    with _lookup_pool_lock:
        if _lookup_pool is None:
            _lookup_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=settings.media_dns_threads, thread_name_prefix="media-dns"
            )
        return _lookup_pool


def reset_media_fetch_state() -> None:
    """Forget every slot table and the lookup pool (tests)."""
    global _lookup_pool
    _caller_slots.clear()
    _process_slots.clear()
    _lookup_slots.clear()
    _budgets.clear()
    with _lookup_pool_lock:
        if _lookup_pool is not None:
            _lookup_pool.shutdown(wait=False, cancel_futures=True)
        _lookup_pool = None


def _call_on_loop(loop: asyncio.AbstractEventLoop, callback: Callable[[], None]) -> None:
    """Run ``callback`` on ``loop`` from any thread (nothing to do once the loop is closed)."""
    try:
        loop.call_soon_threadsafe(callback)
    except RuntimeError:
        pass


async def _acquire(semaphore: asyncio.Semaphore, busy: str) -> None:
    try:
        async with asyncio.timeout(settings.media_fetch_slot_wait):
            await semaphore.acquire()
    except TimeoutError:
        raise InputError(busy)


class _ByteBudget:
    """Bytes media fetches may hold reserved at once out of a fixed total.

    The process's budget (``DEAPI_MEDIA_FETCH_BUDGET_MB``), or one caller's share of it. A
    fetch reserves its type's cap before it starts; reservations are served in order, so a
    large one is not passed over for ever by small ones. Belongs to one event loop.
    """

    def __init__(self, total: int) -> None:
        self.total = total
        self.free = total
        self._waiting: "deque[Tuple[int, asyncio.Future[None]]]" = deque()

    async def reserve(self, size: int) -> None:
        if not self._waiting and self.free >= size:
            self.free -= size
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (size, future)
        self._waiting.append(entry)
        try:
            await future
        except BaseException:
            # The wait was given up (cancelled, or its timeout ran out). The original error
            # always goes on; only the bytes and the queue are settled here.
            if future.done() and not future.cancelled():
                self.release(size)  # granted just as the wait was given up: give it back
            else:
                # Still queued, or already dropped by a release that found it cancelled
                # before this task resumed.
                try:
                    self._waiting.remove(entry)
                except ValueError:
                    pass
                self._grant()
            raise

    def release(self, size: int) -> None:
        self.free += size
        self._grant()

    def _grant(self) -> None:
        while self._waiting and self.free >= self._waiting[0][0]:
            size, future = self._waiting.popleft()
            if future.done():
                continue
            self.free -= size
            future.set_result(None)


_budgets: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _ByteBudget]" = (
    weakref.WeakKeyDictionary()
)


def _fetch_budget() -> _ByteBudget:
    loop = asyncio.get_running_loop()
    budget = _budgets.get(loop)
    if budget is None:
        budget = _ByteBudget(settings.media_fetch_budget_mb * _MB)
        _budgets[loop] = budget
    return budget


async def _reserve(budget: _ByteBudget, size: int, busy: str) -> None:
    try:
        async with asyncio.timeout(settings.media_fetch_slot_wait):
            await budget.reserve(size)
    except TimeoutError:
        raise InputError(busy)


class _FetchLease:
    """What one media fetch holds: its caller's slot, a process slot and its reserved memory.

    The memory is held twice over, from the caller's share and from the process's budget,
    always the same figure in both (``reserved``, lowered by ``shrink``).

    Given back when the fetch ends, or, if a host lookup it started is still running in
    its thread (the fetch was stopped meanwhile), when that thread returns: a caller can
    never have more lookups running than slots.
    """

    def __init__(
        self, caller: _CallerSlot, process: asyncio.Semaphore, budget: _ByteBudget, reserved: int
    ) -> None:
        self.loop = asyncio.get_running_loop()
        self.caller = caller
        self.process = process
        self.budget = budget
        self.reserved = reserved
        self.lookups: List[concurrent.futures.Future[Any]] = []
        self.waiting_for_lookup: Optional[str] = None  # the error a stop while waiting means

    def shrink(self, declared: Optional[int]) -> int:
        """Lower the reservation to a declared body size below it; return the figure to enforce."""
        if declared is not None and 0 <= declared < self.reserved:
            freed = self.reserved - declared
            self.reserved = declared
            self.caller.budget.release(freed)
            self.budget.release(freed)
        return self.reserved

    def _give_back(self) -> None:
        self.caller.budget.release(self.reserved)
        self.budget.release(self.reserved)
        self.process.release()
        self.caller.semaphore.release()
        self.caller.users -= 1

    def release(self) -> None:
        running = [f for f in self.lookups if not f.done()]
        if not running:
            self._give_back()
            return
        left = [len(running)]
        lock = threading.Lock()

        def one_done(_: Any) -> None:
            with lock:
                left[0] -= 1
                last = left[0] == 0
            if last:
                _call_on_loop(self.loop, self._give_back)

        for future in running:
            future.add_done_callback(one_done)

    async def lookup(self, host: str, port: int) -> List[Any]:
        """``getaddrinfo`` on the media lookup pool, waiting bounded for a free thread."""
        loop = asyncio.get_running_loop()
        mine = self.caller.lookups
        threads = _loop_semaphore(_lookup_slots, settings.media_dns_threads)
        # While these wait, a stop by the fetch's deadline means busy, not a bad URL: first
        # this caller's one lookup at a time, then a free thread of the pool.
        self.waiting_for_lookup = TOO_MANY_FETCHES
        await _acquire(mine, TOO_MANY_FETCHES)
        self.waiting_for_lookup = MEDIA_BUSY
        try:
            await _acquire(threads, MEDIA_BUSY)
        except BaseException:
            mine.release()
            raise
        self.waiting_for_lookup = None
        try:
            future = _media_lookup_pool().submit(
                _getaddrinfo, host, port, 0, socket.SOCK_STREAM, socket.IPPROTO_TCP
            )
        except BaseException:
            threads.release()
            mine.release()
            raise

        def returned(_: Any) -> None:
            # The thread and the caller's lookup are free when the lookup returns, whatever
            # became of this fetch meanwhile.
            threads.release()
            mine.release()

        future.add_done_callback(lambda f: _call_on_loop(loop, lambda: returned(f)))
        self.lookups.append(future)
        infos: List[Any] = await asyncio.wrap_future(future)
        return infos


async def _fetch_media(url: str, kind: str, timeout: float) -> Tuple[bytes, str]:
    """Fetch one media file within its type's cap, the slots and the time limits."""
    caller = _caller_slots.slot()
    caller.users += 1
    try:
        await _acquire(caller.semaphore, TOO_MANY_FETCHES)
    except BaseException:
        caller.users -= 1
        raise
    process = _loop_semaphore(_process_slots, settings.max_media_fetches)
    try:
        await _acquire(process, MEDIA_BUSY)
    except BaseException:
        caller.semaphore.release()
        caller.users -= 1
        raise
    # The memory this fetch may take, reserved before it starts: from the caller's share of
    # the budget (beyond it, that caller waits), then from the process's budget.
    budget = _fetch_budget()
    cap = media_fetch_cap(kind)
    try:
        await _reserve(caller.budget, cap, TOO_MANY_FETCHES)
    except BaseException:
        process.release()
        caller.semaphore.release()
        caller.users -= 1
        raise
    try:
        await _reserve(budget, cap, MEDIA_BUSY)
    except BaseException:
        caller.budget.release(cap)
        process.release()
        caller.semaphore.release()
        caller.users -= 1
        raise
    lease = _FetchLease(caller, process, budget, cap)
    try:
        floor = settings.media_fetch_min_kbps * 1024
        return await safe_fetch(
            url,
            max_bytes=cap,
            timeout=timeout,
            total_timeout=settings.media_fetch_timeout,
            min_bytes_per_second=floor or None,
            grace=MEDIA_FETCH_GRACE_SECONDS,
            lookup=lease.lookup,
            on_headers=lease.shrink,
        )
    except InputError:
        if lease.waiting_for_lookup:
            # Stopped while waiting for a lookup: busy (this caller's, or the server's), not a
            # bad URL.
            raise InputError(lease.waiting_for_lookup)
        raise
    finally:
        lease.release()


def _ip_is_public(ip_str: str) -> bool:
    """True only for a routable public address (IPv4-mapped IPv6 and CGNAT handled)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.is_site_local:
            return False
        # An IPv4 address carried inside IPv6 (mapped, 6to4, Teredo) is judged as itself
        embedded = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embedded is not None:
            ip = embedded
    if ip.version == 4 and ip in _CGNAT_RANGE:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


Lookup = Callable[[str, int], Awaitable[List[Any]]]


async def _resolve_public_ip(host: str, port: int, lookup: Optional[Lookup] = None) -> str:
    """Resolve host; require EVERY resolved address to be public; return one to pin.

    ``lookup`` resolves the name (default: the event loop's ``getaddrinfo``); media fetches
    pass one that runs on their own thread pool.
    """
    try:
        if lookup is not None:
            infos = await lookup(host, port)
        else:
            loop = asyncio.get_running_loop()
            infos = await loop.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except InputError:
        raise  # already worded (the lookup threads are busy)
    except (socket.gaierror, UnicodeError, ValueError):
        # A name the resolver cannot even encode (e.g. a label over 63 characters)
        raise InputError(_FETCH_GENERIC_ERROR)
    ips = {cast(str, info[4][0]) for info in infos}
    if not ips or not all(_ip_is_public(ip) for ip in ips):
        raise InputError(_FETCH_GENERIC_ERROR)
    return sorted(ips)[0]


async def safe_fetch(
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    total_timeout: Optional[float] = None,
    max_redirects: int = _MAX_REDIRECTS,
    schemes: Tuple[str, ...] = ("http", "https"),
    refused_content_types: Tuple[str, ...] = _REFUSED_CONTENT_TYPES,
    accept: str = "*/*",
    extra_headers: Optional[Dict[str, str]] = None,
    min_bytes_per_second: Optional[float] = None,
    grace: float = 5.0,
    lookup: Optional[Lookup] = None,
    on_headers: Optional[Callable[[Optional[int]], int]] = None,
) -> Tuple[bytes, str]:
    """Fetch an http(s) URL with SSRF protections; return (body, content_type).

    Blocks non-public hosts, pins the connection to a validated IP, handles
    redirects manually and re-validates each hop, caps the body, and raises a
    single generic ``InputError`` on any failure. The defaults suit media; a
    caller fetching a small JSON document narrows them (no redirects, https only,
    JSON allowed).

    ``timeout`` bounds each network operation; ``total_timeout`` (default four times
    ``timeout``) bounds the whole fetch, so a server trickling bytes cannot hold it open.
    ``min_bytes_per_second``: after ``grace`` seconds, a body arriving slower than this on
    average (counted from the start of the fetch) is refused at once.
    ``on_headers``: called once with the final response's Content-Length (None when absent);
    it returns the limit the body is then held to (at most ``max_bytes``).
    """
    deadline = total_timeout if total_timeout is not None else timeout * 4
    loop = asyncio.get_running_loop()
    start = loop.time()
    end = start + deadline
    floor = min_bytes_per_second if min_bytes_per_second and min_bytes_per_second > 0 else None

    def due(received: int) -> float:
        # With a floor, the fetch must have received `received` bytes by start + received/floor
        # once the grace period is over: the next byte is due then, or the speed is too low.
        if floor is None:
            return end
        return min(end, start + max(grace, (received + 1) / floor))

    try:
        async with asyncio.timeout_at(due(0)) as watchdog:

            def progress(received: int) -> None:
                watchdog.reschedule(due(received))

            return await _safe_fetch(
                url,
                max_bytes=max_bytes,
                timeout=timeout,
                max_redirects=max_redirects,
                schemes=schemes,
                refused_content_types=refused_content_types,
                accept=accept,
                extra_headers=extra_headers,
                on_progress=progress,
                lookup=lookup,
                on_headers=on_headers,
            )
    except TimeoutError:
        raise InputError(_FETCH_GENERIC_ERROR)


def _declared_length(headers: Any) -> Optional[int]:
    """The response's Content-Length as a number, or None when absent or unreadable."""
    raw = headers.get("content-length")
    try:
        value = int(raw) if raw is not None else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def _ascii_host(host: str) -> str:
    """The host as it goes on the wire: an internationalised name in its IDNA (ASCII) form."""
    if host.isascii():
        return host
    return host.encode("idna").decode("ascii")


def _target(url: str, schemes: Tuple[str, ...]) -> Tuple[Any, str, int]:
    """The parsed URL, its ASCII host and its port; any malformed URL is the generic input error.

    A port out of range, a host label too long for IDNA, a host that is no name at all:
    each is refused the same way, never as a raw exception.
    """
    try:
        parts = urlsplit(url)
        if parts.scheme not in schemes or not parts.hostname:
            raise InputError(_FETCH_GENERIC_ERROR)
        host = _ascii_host(parts.hostname)
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except InputError:
        raise
    except (ValueError, UnicodeError):
        raise InputError(_FETCH_GENERIC_ERROR)
    return parts, host, port


async def _safe_fetch(
    url: str,
    *,
    max_bytes: int,
    timeout: float,
    max_redirects: int,
    schemes: Tuple[str, ...],
    refused_content_types: Tuple[str, ...],
    accept: str,
    extra_headers: Optional[Dict[str, str]],
    on_progress: Optional[Callable[[int], None]] = None,
    lookup: Optional[Lookup] = None,
    on_headers: Optional[Callable[[Optional[int]], int]] = None,
) -> Tuple[bytes, str]:
    current = url
    # trust_env=False: no proxy from the environment, so the pinned address is what we reach
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, trust_env=False
    ) as client:
        for _ in range(max_redirects + 1):
            parts, host, port = _target(current, schemes)
            pin = await _resolve_public_ip(host, port, lookup)

            authority = host if parts.port is None else f"{host}:{parts.port}"
            pin_host = f"[{pin}]" if ":" in pin else pin
            try:
                pinned_url = parts._replace(netloc=f"{pin_host}:{port}").geturl()
                request = client.build_request(
                    "GET",
                    pinned_url,
                    headers={
                        **(extra_headers or {}),
                        "Host": authority,
                        "Accept": accept,
                        "Accept-Encoding": "identity",
                    },
                    # Keep TLS SNI and certificate verification bound to the real host
                    # even though we connect to the pinned IP.
                    extensions={"sni_hostname": host},
                )
            except (ValueError, UnicodeError, httpx.HTTPError):
                raise InputError(_FETCH_GENERIC_ERROR)
            try:
                response = await client.send(request, stream=True)
            except httpx.HTTPError:
                raise InputError(_FETCH_GENERIC_ERROR)
            try:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise InputError(_FETCH_GENERIC_ERROR)
                    current = urljoin(current, location)
                    continue
                if response.status_code >= 400:
                    raise InputError(_FETCH_GENERIC_ERROR)
                content_type = response.headers.get("content-type", "").lower()
                if refused_content_types and content_type.startswith(refused_content_types):
                    raise InputError(_FETCH_GENERIC_ERROR)
                # Asked for identity; a compressed body anyway is refused, never inflated
                encoding = response.headers.get("content-encoding", "identity").strip().lower()
                if encoding not in ("", "identity"):
                    raise InputError(_FETCH_GENERIC_ERROR)
                declared = _declared_length(response.headers)
                if on_headers is not None:
                    # The caller may lower the limit to the declared size (and give back the
                    # memory it held for more); the body is then held to that figure, so one
                    # longer than its Content-Length is still refused.
                    max_bytes = min(max_bytes, on_headers(declared))
                if declared is not None and declared > max_bytes:
                    raise InputError(_FETCH_GENERIC_ERROR)
                chunks = []
                total = 0
                async for chunk in response.aiter_raw():
                    total += len(chunk)
                    if total > max_bytes:
                        raise InputError(_FETCH_GENERIC_ERROR)
                    chunks.append(chunk)
                    if on_progress is not None:
                        on_progress(total)
                return b"".join(chunks), content_type
            except httpx.HTTPError:
                raise InputError(_FETCH_GENERIC_ERROR)
            finally:
                await response.aclose()
    raise InputError(_FETCH_GENERIC_ERROR)


async def fetch_image_from_url(url: str, timeout: float = 30.0) -> Tuple[bytes, str]:
    """Fetch image from URL and return bytes with filename.

    Fetched through ``safe_fetch``: non-public hosts, redirects onto them,
    oversized bodies and non-media content are refused.
    """
    content, content_type = await _fetch_media(url, "image", timeout)
    ext = "png"  # default
    if "jpeg" in content_type or "jpg" in content_type:
        ext = "jpg"
    elif "png" in content_type:
        ext = "png"
    elif "gif" in content_type:
        ext = "gif"
    elif "webp" in content_type:
        ext = "webp"
    elif "bmp" in content_type:
        ext = "bmp"
    else:
        url_lower = url.lower()
        for img_ext in ["jpg", "jpeg", "png", "gif", "webp", "bmp"]:
            if f".{img_ext}" in url_lower:
                ext = "jpg" if img_ext == "jpeg" else img_ext
                break
    return content, f"image.{ext}"


async def prepare_image_upload_async(
    image_input: str, field_name: str = "image"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare image for multipart/form-data upload, supporting URLs.

    This is an async version that can fetch images from URLs.

    Args:
        image_input: Image as data URI, base64 string, or URL
        field_name: Form field name (default: "image")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter
    """
    # Check if it's a URL - if so, fetch it first
    if is_url(image_input):
        image_bytes, filename = await fetch_image_from_url(image_input)
    else:
        # Use existing sync parser for data URI / base64
        image_bytes, filename = parse_image_input(image_input)

    # Extract mime type from filename extension
    ext = filename.split(".")[-1].lower()
    mime_mapping = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "bmp": "image/bmp",
        "webp": "image/webp",
    }
    mime_type = mime_mapping.get(ext, "image/png")

    # Create BytesIO object for httpx
    file_obj = io.BytesIO(image_bytes)

    return field_name, (filename, file_obj, mime_type)


async def fetch_audio_from_url(url: str, timeout: float = 30.0) -> Tuple[bytes, str]:
    """Fetch audio from URL and return bytes with filename.

    Args:
        url: URL of the audio to fetch
        timeout: Request timeout in seconds

    Returns:
        Tuple of (audio_bytes, filename_with_extension)

    Raises:
        ValueError: If URL cannot be fetched or is not valid audio
    """
    content, content_type = await _fetch_media(url, "audio", timeout)
    ext = "mp3"  # default
    if "wav" in content_type:
        ext = "wav"
    elif "flac" in content_type:
        ext = "flac"
    elif "ogg" in content_type:
        ext = "ogg"
    elif "aac" in content_type:
        ext = "aac"
    elif "webm" in content_type:
        ext = "webm"
    elif "audio/mp4" in content_type or "m4a" in content_type:
        ext = "m4a"
    elif "video/mp4" in content_type:
        ext = "mp4"
    elif "mpeg" in content_type or "mp3" in content_type:
        ext = "mp3"
    else:
        url_lower = url.lower()
        for audio_ext in ["mp3", "wav", "flac", "ogg", "aac", "webm", "m4a", "mp4"]:
            if f".{audio_ext}" in url_lower:
                ext = audio_ext
                break
    return content, f"audio.{ext}"


async def prepare_audio_upload_async(
    audio_input: str, field_name: str = "audio"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare audio for multipart/form-data upload, supporting URLs.

    Args:
        audio_input: Audio as data URI, base64 string, or URL
        field_name: Form field name (default: "audio")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter
    """
    if is_url(audio_input):
        audio_bytes, filename = await fetch_audio_from_url(audio_input)
    else:
        audio_bytes, filename = parse_audio_input(audio_input)

    ext = filename.split(".")[-1].lower()
    mime_type = AUDIO_UPLOAD_MIME.get(ext, "audio/mpeg")

    file_obj = io.BytesIO(audio_bytes)

    return field_name, (filename, file_obj, mime_type)


async def fetch_video_from_url(url: str, timeout: float = 60.0) -> Tuple[bytes, str]:
    """Fetch video from URL and return bytes with filename.

    Args:
        url: URL of the video to fetch
        timeout: Request timeout in seconds

    Returns:
        Tuple of (video_bytes, filename_with_extension)

    Raises:
        ValueError: If URL cannot be fetched or is not valid video
    """
    content, content_type = await _fetch_media(url, "video", timeout)
    ext = "mp4"  # default
    if "webm" in content_type:
        ext = "webm"
    elif "avi" in content_type or "x-msvideo" in content_type:
        ext = "avi"
    elif "quicktime" in content_type or "mov" in content_type:
        ext = "mov"
    elif "x-matroska" in content_type or "mkv" in content_type:
        ext = "mkv"
    elif "mpeg" in content_type:
        ext = "mpg"
    elif "x-flv" in content_type:
        ext = "flv"
    elif "x-ms-wmv" in content_type:
        ext = "wmv"
    else:
        url_lower = url.lower()
        for vid_ext in ["mp4", "webm", "avi", "mov", "mkv", "mpg", "flv", "wmv"]:
            if f".{vid_ext}" in url_lower:
                ext = vid_ext
                break
    return content, f"video.{ext}"


async def prepare_video_upload_async(
    video_input: str, field_name: str = "video"
) -> Tuple[str, Tuple[str, io.BytesIO, str]]:
    """Prepare video for multipart/form-data upload, supporting URLs.

    Args:
        video_input: Video as data URI, base64 string, or URL
        field_name: Form field name (default: "video")

    Returns:
        Tuple of (field_name, (filename, file_obj, mime_type))
        Ready for httpx files parameter
    """
    if is_url(video_input):
        video_bytes, filename = await fetch_video_from_url(video_input)
    else:
        video_bytes, filename = parse_video_input(video_input)

    ext = filename.split(".")[-1].lower()
    mime_mapping = {
        "mp4": "video/mp4",
        "avi": "video/x-msvideo",
        "mov": "video/quicktime",
        "webm": "video/webm",
        "mkv": "video/x-matroska",
        "mpeg": "video/mpeg",
        "mpg": "video/mpeg",
        "flv": "video/x-flv",
        "wmv": "video/x-ms-wmv",
    }
    mime_type = mime_mapping.get(ext, "video/mp4")

    file_obj = io.BytesIO(video_bytes)

    return field_name, (filename, file_obj, mime_type)


def _upload_size(body: Any) -> int:
    """Bytes in one upload: raw bytes or an in-memory file."""
    if isinstance(body, (bytes, bytearray)):
        return len(body)
    if isinstance(body, io.BytesIO):
        return len(body.getbuffer())
    return 0


def check_upload_budget(files: Sequence[Tuple[str, Tuple[str, Any, str]]]) -> None:
    """Refuse a call whose media inputs add up to more than ``DEAPI_MAX_UPLOAD_MB``.

    Call it after each input is added, so a long list stops at the first one over.
    """
    limit = max_upload_bytes()
    total = sum(_upload_size(item[1][1]) for item in files)
    if total > limit:
        raise InputError(
            f"The media inputs add up to more than {limit // (1024 * 1024)} MB, "
            "this server's limit for one call; send fewer or smaller files."
        )


def sdk_file(upload: Tuple[str, Tuple[str, Any, str]]) -> Tuple[str, bytes, str]:
    """A prepared upload as the deAPI SDK takes a file: ``(filename, content, content_type)``.

    ``upload`` is what the ``prepare_*_upload*`` helpers return; the content type they
    detected is passed on as it is.
    """
    filename, body, mime = upload[1]
    data = body.getvalue() if isinstance(body, io.BytesIO) else bytes(body)
    return filename, data, mime
