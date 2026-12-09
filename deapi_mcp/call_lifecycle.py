"""Own the life of one tool call: its id, its outcome label and the observer notifications.

``CallLifecycleMiddleware`` is the only place that opens and closes a call's outcome record.
It gives the call a fresh id on ``current_call_id``, tells the observer when the call starts
and finishes, and classifies the result once. The observer is a hook for deployments to watch
tool calls; with none installed nothing happens.
"""

import asyncio
import re
import time
import uuid
from typing import Any

from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext

from .attribution import current_attribution
from .observability import begin_call, classify, current_call_id, end_call, notify

_TOOL_NAME_RE = re.compile(r"[a-z0-9_.]{1,48}")


def _tool_label(name: Any) -> str:
    """The tool name when it is a plain one; clients can call names that do not exist."""
    return name if isinstance(name, str) and _TOOL_NAME_RE.fullmatch(name) else "other"


def _client_label() -> str | None:
    attribution = current_attribution.get()
    if attribution is None or not attribution.client_name:
        return None
    if attribution.client_version:
        return f"{attribution.client_name}/{attribution.client_version}"
    return attribution.client_name


def _safe_client_label() -> str | None:
    """The client label, or ``None`` when it cannot be worked out; never raises."""
    try:
        return _client_label()
    except Exception:
        return None


def _safe_classify(structured: dict[str, Any] | None, outcome: Any, exc: Exception | None) -> str:
    """The call's outcome label, or ``internal_error`` when classifying fails.

    Observing a call must never change its result, so a failure here stays here.
    """
    try:
        return classify(structured, outcome, exc)
    except Exception:
        return "internal_error"


class CallLifecycleMiddleware(Middleware):
    async def on_call_tool(
        self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]
    ) -> Any:
        tool = _tool_label(getattr(context.message, "name", None))
        call_id = str(uuid.uuid4())
        id_token = current_call_id.set(call_id)
        outcome, outcome_token = begin_call()
        started = time.monotonic()
        try:
            notify("tool_started", call_id, tool, _safe_client_label())
            try:
                result = await call_next(context)
            except asyncio.CancelledError:
                notify("tool_finished", call_id, tool, "cancelled", time.monotonic() - started)
                raise
            except Exception as exc:
                notify(
                    "tool_finished",
                    call_id,
                    tool,
                    _safe_classify(None, outcome, exc),
                    time.monotonic() - started,
                )
                raise
            structured = getattr(result, "structured_content", None)
            label = _safe_classify(
                structured if isinstance(structured, dict) else None, outcome, None
            )
            notify("tool_finished", call_id, tool, label, time.monotonic() - started)
            return result
        finally:
            end_call(outcome_token)
            current_call_id.reset(id_token)
