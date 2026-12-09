"""Install-source attribution: values, signed header and the outbound request hook."""

import base64
import hashlib
import hmac
import json
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass

import httpx

from deapi_mcp.config import secret_value, settings

logger = logging.getLogger(__name__)

HEADER = "X-DeAPI-MCP-Attribution"
MAX_SOURCE = 32
MAX_NAME = 64
MAX_VERSION = 32

_SOURCE_RE = re.compile(r"[a-z0-9_-]{1,%d}" % MAX_SOURCE)
# Control characters, and lone surrogates (JSON lets a client send "\ud83d"; no UTF-8 holds it)
_REMOVED_RE = re.compile("[\u0000-\u001f\u007f-\u009f\ud800-\udfff]")
_WARN_INTERVAL = 60.0


@dataclass(frozen=True)
class Attribution:
    """Where a connection came from: install source and the MCP client's own identity."""

    source: str | None = None
    client_name: str | None = None
    client_version: str | None = None


current_attribution: ContextVar[Attribution | None] = ContextVar("deapi_attribution", default=None)


def clean_source(value: object) -> str | None:
    """The install source in lower case, or None; only ASCII is folded."""
    if not isinstance(value, str) or not value.isascii():
        return None
    value = value.lower()
    return value if _SOURCE_RE.fullmatch(value) else None


def clean_text(value: object, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = _REMOVED_RE.sub("", value).strip()[:limit].strip()
    return text or None


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def sign(key: str, bearer: str, attribution: Attribution, now: int) -> str:
    """The header value binding ``attribution`` to this bearer token at time ``now``."""
    obj = {"s": attribution.source, "n": attribution.client_name, "v": attribution.client_version}
    payload = _b64url(json.dumps(obj, separators=(",", ":")).encode("utf-8"))
    ts = str(now)
    bearer_hash = hashlib.sha256(bearer.encode("utf-8")).hexdigest()
    message = f"v1|{ts}|{payload}|{bearer_hash}".encode()
    sig = _b64url(hmac.new(key.encode("utf-8"), message, hashlib.sha256).digest())
    return f"v1.{ts}.{payload}.{sig}"


def token_fingerprint(key: str, token: str) -> str:
    """A stable, non-reversible identifier of a token (hex HMAC-SHA256 under the key)."""
    return hmac.new(key.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


_last_warning: float | None = None


def warn_throttled(message: str, *args: object) -> None:
    """Log a warning at most once per minute."""
    global _last_warning
    now = time.monotonic()
    if _last_warning is not None and now - _last_warning < _WARN_INTERVAL:
        return
    _last_warning = now
    logger.warning(message, *args)


def _port(url: httpx.URL) -> int | None:
    if url.port is not None:
        return url.port
    return {"http": 80, "https": 443}.get(url.scheme)


def is_api_request(url: httpx.URL) -> bool:
    """True when ``url`` points at the configured deAPI API host and port."""
    api = httpx.URL(settings.deapi_api_base_url)
    return url.host == api.host and _port(url) == _port(api)


async def sign_outbound(request: httpx.Request) -> None:
    """httpx request hook: sign requests to the deAPI API that carry a Bearer token."""
    key = secret_value(settings.attribution_key)
    if not key:
        return
    if not is_api_request(request.url):
        return
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return
    bearer = auth[len("Bearer ") :]
    if not bearer:
        return
    request.headers[HEADER] = sign(
        key, bearer, current_attribution.get() or Attribution(), int(time.time())
    )
