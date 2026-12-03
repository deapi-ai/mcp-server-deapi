"""Attribute each MCP request to its install source and client, and report connections.

``AttributionMiddleware`` reads ``?source=`` from the /mcp URL and the client's own
``clientInfo``, and sets ``current_attribution`` for the request, so the outbound hook signs it
into every API call the request makes. Once per hour per token and attribution it also reports
the connection to the deAPI API, from a background task: nothing on the request path waits on
the API, and the only store read on it is bounded by the store's timeout and breaker.
"""

import asyncio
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

REPORT_TIMEOUT = 2.0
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
    try:
        await get_attribution_store().put_client_info(key, info[0], info[1])
    except Exception as exc:  # a lost stash must never surface
        warn_throttled("MCP client info not stored: %s", type(exc).__name__)


async def report_connection(token: str, attribution: Attribution, hour: str) -> None:
    """Report a connection to the deAPI API, unless another replica already did this hour."""
    key = secret_value(settings.attribution_key)
    if not key:
        return
    # Signed by the outbound hook with this attribution, also when called outside a request
    reset = current_attribution.set(attribution)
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
        current_attribution.reset(reset)


def _from_http_request() -> tuple[str | None, str]:
    try:
        request = get_http_request()
    except RuntimeError:
        return None, ""
    return clean_source(request.query_params.get("source")), request.headers.get("user-agent", "")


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
) -> tuple[Attribution, str]:
    source, user_agent = _from_http_request()
    fingerprint = token_fingerprint(key, token)
    stash_key = client_key(fingerprint, source, user_agent)
    info: ClientInfo | None
    if context.method == "initialize":
        info = _info_of(getattr(getattr(context.message, "params", None), "client_info", None))
        _remember(stash_key, info)
        _spawn(_stash(stash_key, info))
    else:
        info = _session_info(context) or _recall(stash_key)
        if info is None:
            info = await get_attribution_store().get_client_info(stash_key)
            if info is not None:
                _remember(stash_key, info)
    name, version = info or (None, None)
    attribution = Attribution(source, clean_text(name, MAX_NAME), clean_text(version, MAX_VERSION))
    return attribution, fingerprint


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
    # The task copies this context, so the outbound hook sees the request's attribution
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
        reset: Token[Attribution | None] | None = None
        try:
            attribution, fingerprint = await _resolve(context, key, token)
            reset = current_attribution.set(attribution)
            _report_once(token, fingerprint, attribution)
        except Exception as exc:  # attribution must never fail a request: serve it unattributed
            if reset is not None:
                current_attribution.reset(reset)
                reset = None
            warn_throttled("MCP request not attributed: %s", type(exc).__name__)
        # Outside the except block, so a tool's own error is never chained to this one
        try:
            return await call_next(context)
        finally:
            if reset is not None:
                current_attribution.reset(reset)
