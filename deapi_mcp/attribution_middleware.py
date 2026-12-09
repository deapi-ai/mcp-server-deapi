"""Attribute each MCP request to its install source and client, and report connections.

``AttributionMiddleware`` reads ``?source=`` from the /mcp URL and the client's own
``clientInfo``, and sets ``current_attribution`` for the request, so the outbound hook signs it
into every API call the request makes. Once per hour per token and attribution it also reports
the connection to the deAPI API, from a background task: nothing on the request path waits on
the API, and the only store read on it is bounded by the store's timeout and breaker.

An ``initialize`` counts only once the server has accepted it. Requests without their own
client info take the client remembered for their token, source and User-Agent: the first
client to initialize on that key keeps it until the key expires.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Coroutine
from contextvars import Token
from typing import Any

from fastmcp.server.dependencies import get_http_request
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from .attribution import (
    MAX_NAME,
    MAX_VERSION,
    Attribution,
    clean_source,
    clean_text,
    current_attribution,
    token_fingerprint,
    warn_throttled,
)
from .attribution_store import client_key, conn_key, get_attribution_store
from .auth import current_deapi_token
from .config import secret_value, settings
from .deapi_client import _shared_http_client
from .observability import current_call_id

logger = logging.getLogger(__name__)

REPORT_TIMEOUT = 2.0
SOURCE_WARN_INTERVAL = 60.0
LOGGED_SOURCE_MAX = 64
LOCAL_INFO_MAX = 4096
LOCAL_INFO_TTL = 600.0
# One entry per token and attribution seen this hour; past this the set starts over and the
# shared store's claim alone keeps reports to one per hour.
REPORTED_MAX = 65536

ClientInfo = tuple[str | None, str | None]

# Strong references: the event loop keeps only weak ones to running tasks
_pending: set[asyncio.Task[None]] = set()
_reported: set[str] = set()
_reported_hour = ""
# Client info by stash key, in front of the store: (name, version, expiry on the monotonic clock)
_local_info: OrderedDict[str, tuple[str | None, str | None, float]] = OrderedDict()
_last_source_warning: float | None = None


def _utc_hour() -> str:
    return time.strftime("%Y%m%d%H", time.gmtime())


def _remember(key: str, info: ClientInfo) -> None:
    _local_info[key] = (info[0], info[1], time.monotonic() + LOCAL_INFO_TTL)
    _local_info.move_to_end(key)
    while len(_local_info) > LOCAL_INFO_MAX:
        _local_info.popitem(last=False)


def _recall(key: str) -> ClientInfo | None:
    entry = _local_info.get(key)
    if entry is None:
        return None
    if entry[2] <= time.monotonic():
        del _local_info[key]
        return None
    _local_info.move_to_end(key)
    return entry[0], entry[1]


def _spawn(coro: Coroutine[Any, Any, None]) -> None:
    try:
        task = asyncio.get_running_loop().create_task(coro)
    except Exception as exc:  # attribution must never fail a request
        coro.close()
        warn_throttled("MCP attribution task not started: %s", type(exc).__name__)
        return
    _pending.add(task)
    task.add_done_callback(_pending.discard)


async def _stash(key: str, info: ClientInfo) -> None:
    """Offer the client to the shared store and remember whichever client holds the key."""
    store = get_attribution_store()
    try:
        if await store.add_client_info(key, info[0], info[1]):
            _remember(key, info)
            return
        first = await store.get_client_info(key)
        if first is not None:
            _remember(key, first)
    except Exception as exc:  # a lost stash must never surface
        warn_throttled("MCP client info not stored: %s", type(exc).__name__)


def _accept_initialize(key: str, info: ClientInfo) -> None:
    # Until the store answers, this pod's own first client stands
    if _recall(key) is None:
        _remember(key, info)
    _spawn(_stash(key, info))


async def report_connection(token: str, attribution: Attribution, hour: str) -> None:
    """Report a connection to the deAPI API, unless another replica already did this hour."""
    key = secret_value(settings.attribution_key)
    if not key:
        return
    # Signed by the outbound hook with this attribution, also when called outside a request
    reset = current_attribution.set(attribution)
    # A background report must not carry the id of the call that happened to start it
    reset_call = current_call_id.set(None)
    try:
        if not await get_attribution_store().claim(
            conn_key(token_fingerprint(key, token), attribution, hour)
        ):
            return
        base = settings.deapi_api_base_url.rstrip("/")
        response = await _shared_http_client().post(
            f"{base}/api/{settings.deapi_api_version}/mcp/connections",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=REPORT_TIMEOUT,
        )
        if response.status_code != 204:
            warn_throttled("MCP connection report answered HTTP %s", response.status_code)
    except Exception as exc:  # a lost report must never surface
        warn_throttled("MCP connection report failed: %s", type(exc).__name__)
    finally:
        current_call_id.reset(reset_call)
        current_attribution.reset(reset)


def _warn_ignored_source(raw: str) -> None:
    """At most once a minute, apart from the other warnings: a broken install link shows."""
    global _last_source_warning
    now = time.monotonic()
    if _last_source_warning is not None and now - _last_source_warning < SOURCE_WARN_INTERVAL:
        return
    _last_source_warning = now
    logger.warning("MCP install source ignored: %r", raw[:LOGGED_SOURCE_MAX])


def _from_http_request() -> tuple[str | None, str]:
    try:
        request = get_http_request()
    except RuntimeError:
        return None, ""
    raw = request.query_params.get("source")
    source = clean_source(raw)
    if source is None and raw:
        _warn_ignored_source(raw)
    return source, request.headers.get("user-agent", "")


def _info_of(implementation: Any) -> ClientInfo:
    return (
        clean_text(getattr(implementation, "name", None), MAX_NAME),
        clean_text(getattr(implementation, "version", None), MAX_VERSION),
    )


def _session_info(context: MiddlewareContext[Any]) -> ClientInfo | None:
    """Client info the request carries itself (protocol revision 2026-07-28)."""
    try:
        params = context.fastmcp_context.session.client_params  # type: ignore[union-attr]
    except (AttributeError, RuntimeError):
        return None
    implementation = getattr(params, "client_info", None)
    return None if implementation is None else _info_of(implementation)


async def _resolve(
    context: MiddlewareContext[Any], key: str, token: str
) -> tuple[Attribution, str, str]:
    source, user_agent = _from_http_request()
    fingerprint = token_fingerprint(key, token)
    stash_key = client_key(fingerprint, source, user_agent)
    info: ClientInfo | None
    if context.method == "initialize":
        info = _info_of(getattr(getattr(context.message, "params", None), "client_info", None))
    else:
        info = _session_info(context) or _recall(stash_key)
        if info is None:
            info = await get_attribution_store().get_client_info(stash_key)
            if info is not None:
                _remember(stash_key, info)
    name, version = info or (None, None)
    attribution = Attribution(source, clean_text(name, MAX_NAME), clean_text(version, MAX_VERSION))
    return attribution, fingerprint, stash_key


def _report_once(token: str, fingerprint: str, attribution: Attribution) -> None:
    global _reported_hour
    hour = _utc_hour()
    if hour != _reported_hour or len(_reported) >= REPORTED_MAX:
        _reported.clear()
        _reported_hour = hour
    marker = conn_key(fingerprint, attribution, hour)
    if marker in _reported:
        return
    _reported.add(marker)
    # report_connection sets the attribution itself: it may run after the request's is reset
    _spawn(report_connection(token, attribution, hour))


class AttributionMiddleware(Middleware):
    """Sets ``current_attribution`` for each authenticated request and reports connections."""

    async def on_request(
        self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]
    ) -> Any:
        key = secret_value(settings.attribution_key)
        token = current_deapi_token.get(None)
        if not key or not token or not token.strip():
            return await call_next(context)
        initialize = context.method == "initialize"
        resolved: tuple[Attribution, str, str] | None = None
        reset: Token[Attribution | None] | None = None
        try:
            resolved = await _resolve(context, key, token)
            reset = current_attribution.set(resolved[0])
            if not initialize:
                _report_once(token, resolved[1], resolved[0])
        except Exception as exc:  # attribution must never fail a request: serve it unattributed
            resolved = None
            if reset is not None:
                current_attribution.reset(reset)
                reset = None
            warn_throttled("MCP request not attributed: %s", type(exc).__name__)
        # Outside the except block, so a tool's own error is never chained to this one
        try:
            result = await call_next(context)
        finally:
            if reset is not None:
                current_attribution.reset(reset)
        if initialize and resolved is not None:
            # Only an initialize the server accepted is a connection with a known client
            attribution, fingerprint, stash_key = resolved
            try:
                # A client without a usable name does not take the key from one that has it
                if attribution.client_name is not None:
                    _accept_initialize(
                        stash_key, (attribution.client_name, attribution.client_version)
                    )
                _report_once(token, fingerprint, attribution)
            except Exception as exc:  # the client already has its answer
                warn_throttled("MCP connection not recorded: %s", type(exc).__name__)
        return result
