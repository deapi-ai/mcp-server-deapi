"""Core observability sink: what happened during one tool call, classified once.

This is the lightweight, dependency-free half of observability that the core
genuinely needs: a per-call ``CallOutcome`` kept on a ContextVar, the ``note_*``
recorders the client/tools/polling call as they go, and the ``classify``
functions that turn an outcome into a single label.

It carries NO Prometheus/Redis dependency. A deployment that wants real metrics
injects its recorders through the sinks below; with nothing injected every sink
is a no-op, so the core records nothing and depends on nothing.
"""

import inspect
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, fields
from typing import Any, Callable, Iterator, Optional, Protocol

from fastmcp.exceptions import NotFoundError
from fastmcp.exceptions import ValidationError as FastMCPValidationError
from pydantic import ValidationError as PydanticValidationError

logger = logging.getLogger(__name__)

_NO_BALANCE_CODES = ("insufficient_balance", "key_limit_exceeded")
_REJECTED_REASONS = (
    "SOURCE_PRIVATE",
    "SOURCE_RESTRICTED",
    "SOURCE_UNPROCESSABLE",
    "INPUT_TOO_LARGE",
)


@dataclass
class CallOutcome:
    api_status: Optional[int] = None
    api_code: Optional[str] = None
    network_error: bool = False
    job_error_reason: Optional[str] = None
    job_failed: bool = False
    input_error: bool = False
    # When each kind of note was last made, in the order of this call's notes (0 =
    # never). A call can carry on past an early error, so the note that ended it is
    # the most recent one, not the first kind in a fixed list.
    api_seq: int = 0
    network_seq: int = 0
    job_seq: int = 0
    input_seq: int = 0
    last_seq: int = 0

    def next_seq(self) -> int:
        self.last_seq += 1
        return self.last_seq


_current: ContextVar[Optional[CallOutcome]] = ContextVar("deapi_mcp_call_outcome", default=None)


def begin_call() -> tuple[CallOutcome, Token[Optional[CallOutcome]]]:
    outcome = CallOutcome()
    return outcome, _current.set(outcome)


def end_call(token: Token[Optional[CallOutcome]]) -> None:
    _current.reset(token)


def note_api_error(status: Optional[int], body: Optional[dict[str, Any]]) -> None:
    outcome = _current.get()
    if outcome is None:
        return
    outcome.api_status = status
    code = body.get("code") if isinstance(body, dict) else None
    outcome.api_code = code if isinstance(code, str) else None
    outcome.api_seq = outcome.next_seq()


def note_network_error() -> None:
    outcome = _current.get()
    if outcome is not None:
        outcome.network_error = True
        outcome.network_seq = outcome.next_seq()


def note_job_failure(error_reason: Optional[str]) -> None:
    outcome = _current.get()
    if outcome is not None:
        outcome.job_failed = True
        outcome.job_error_reason = error_reason
        outcome.job_seq = outcome.next_seq()


def note_input_error() -> None:
    outcome = _current.get()
    if outcome is not None:
        outcome.input_error = True
        outcome.input_seq = outcome.next_seq()


def forget_api_error() -> None:
    """Drop the API error noted so far: the caller recovered from it (e.g. by retrying)."""
    outcome = _current.get()
    if outcome is not None:
        outcome.api_status = None
        outcome.api_code = None
        outcome.api_seq = 0


@contextmanager
def errors_tolerated() -> Iterator[None]:
    """Discard whatever is noted inside the block.

    For work whose failure the call deliberately survives, such as an optional
    lookup: an error there did not end the call, so it must not label it. The
    sequence keeps counting, so notes made after the block still order correctly.
    """
    outcome = _current.get()
    saved = {f.name: getattr(outcome, f.name) for f in fields(CallOutcome)} if outcome else {}
    try:
        yield
    finally:
        if outcome is not None:
            for name, value in saved.items():
                if name != "last_seq":
                    setattr(outcome, name, value)


def classify_api(status: Optional[int], code: Optional[str]) -> str:
    if status == 401:
        return "bad_key"
    if code in _NO_BALANCE_CODES:
        return "no_balance"
    if status == 429:
        return "rate_limited"
    if status is not None and 400 <= status < 500:
        return "invalid_input"
    return "deapi_error"


def classify_job(error_reason: Optional[str]) -> str:
    return "job_rejected" if error_reason in _REJECTED_REASONS else "job_failed"


def classify(
    result: Optional[dict[str, Any]], outcome: CallOutcome, exc: Optional[BaseException]
) -> str:
    if exc is not None:
        if isinstance(exc, (FastMCPValidationError, PydanticValidationError, NotFoundError)):
            return "invalid_input"
        return "internal_error"
    if isinstance(result, dict) and result.get("success") is True:
        return "pending" if result.get("done") is False else "ok"
    # Every kind of note made during the call, in precedence order. The most recent
    # one decides, since it is what ended the call; an outcome built by hand (no
    # sequence numbers) falls back to the precedence order alone.
    candidates: list[tuple[int, str]] = []
    if outcome.job_failed:
        candidates.append((outcome.job_seq, classify_job(outcome.job_error_reason)))
    if outcome.api_status is not None or outcome.api_code is not None:
        candidates.append((outcome.api_seq, classify_api(outcome.api_status, outcome.api_code)))
    if outcome.network_error:
        candidates.append((outcome.network_seq, "deapi_error"))
    if outcome.input_error:
        candidates.append((outcome.input_seq, "invalid_input"))
    if not candidates:
        return "internal_error"
    # max() keeps the first of equal keys, so ties go to the earlier (higher-precedence) kind.
    return max(candidates, key=lambda candidate: candidate[0])[1]


# ---------------------------------------------------------------------------
# Injectable sinks (dependency inversion for the optional metrics overlay)
#
# The core calls these; by default they do nothing. A metrics overlay registers
# its real recorder once at startup (alongside the overlay it passes to
# ``create_app``), and from then on the core's calls reach it. This keeps the core
# free of any Prometheus/Redis dependency.
# ---------------------------------------------------------------------------

AuthRejectedSink = Callable[[str], None]


def _noop_auth_rejected(reason: str) -> None:
    """Default auth-rejected sink: record nothing."""


_auth_rejected_sink: AuthRejectedSink = _noop_auth_rejected


def set_auth_rejected_sink(sink: Optional[AuthRejectedSink]) -> None:
    """Install the auth-rejected recorder (or reset to the no-op with ``None``)."""
    global _auth_rejected_sink
    _auth_rejected_sink = sink if sink is not None else _noop_auth_rejected


def record_auth_rejected(reason: str) -> None:
    """Report a rejected authentication to whatever sink is installed.

    A no-op unless a metrics overlay installs a recorder via
    :func:`set_auth_rejected_sink`.
    """
    _auth_rejected_sink(reason)


# ---------------------------------------------------------------------------
# Call observer: an optional hook for deployments, plus a per-call id
# ---------------------------------------------------------------------------

current_call_id: ContextVar[Optional[str]] = ContextVar("deapi_mcp_call_id", default=None)


class CallObserver(Protocol):
    """Hook for deployments to observe tool calls.

    Methods are called synchronously on the request path, so an implementation
    must return at once and never block; an exception is ignored and logged.
    Every method does nothing by default.

    ``outcome`` (``tool_finished``) is the single label the core classifies the
    call into (the value ``classify`` returns), or ``cancelled`` when the call was
    cancelled. In ``wait_finished``, ``result`` is one of ``done``, ``failed``,
    ``pending``, ``rate_limited`` or ``error``, and ``outcome`` is ``None`` for
    ``done``, otherwise one of ``job_failed``, ``job_rejected``, ``rate_limited``,
    ``wait-budget``, ``network``, ``deapi_error`` or ``cancelled``.
    """

    def tool_started(self, call_id: str, tool: str, client: str | None) -> None: ...

    def tool_finished(self, call_id: str, tool: str, outcome: str, duration_s: float) -> None: ...

    def request_known(
        self,
        call_id: str,
        request_id: str,
        category: str | None,
        model: str | None,
        duration_s: float,
    ) -> None: ...

    def wait_started(self, call_id: str, request_id: str) -> None: ...

    def wait_finished(
        self, call_id: str, request_id: str, result: str, polls: int, outcome: str | None
    ) -> None: ...


class _NoopObserver:
    """Default observer: observe nothing."""

    def tool_started(self, call_id: str, tool: str, client: str | None) -> None:
        """Do nothing."""

    def tool_finished(self, call_id: str, tool: str, outcome: str, duration_s: float) -> None:
        """Do nothing."""

    def request_known(
        self,
        call_id: str,
        request_id: str,
        category: str | None,
        model: str | None,
        duration_s: float,
    ) -> None:
        """Do nothing."""

    def wait_started(self, call_id: str, request_id: str) -> None:
        """Do nothing."""

    def wait_finished(
        self, call_id: str, request_id: str, result: str, polls: int, outcome: str | None
    ) -> None:
        """Do nothing."""


_observer: CallObserver = _NoopObserver()
_OBSERVER_WARNING_INTERVAL_S = 60.0
_last_observer_warning: Optional[float] = None


def set_observer(observer: Optional[CallObserver]) -> None:
    """Install the call observer (or reset to the default, which does nothing, with ``None``)."""
    global _observer
    _observer = observer if observer is not None else _NoopObserver()


def get_observer() -> CallObserver:
    """Return the installed call observer."""
    return _observer


def notify(event: str, *args: Any) -> None:
    """Call ``event`` on the observer, never letting it affect the tool call.

    Any ``Exception`` is swallowed (including the ``AttributeError`` of an observer
    that lacks the method), a returned coroutine is closed, and at most one
    warning a minute is logged, naming only the exception class.
    """
    global _last_observer_warning
    try:
        result = getattr(get_observer(), event)(*args)
        if inspect.iscoroutine(result):
            result.close()
    except Exception as exc:
        now = time.monotonic()
        if (
            _last_observer_warning is None
            or now - _last_observer_warning >= _OBSERVER_WARNING_INTERVAL_S
        ):
            _last_observer_warning = now
            logger.warning("Call observer failed: %s", type(exc).__name__)


def notify_request_known(
    request_id: str, category: Optional[str], model: Optional[str], duration_s: float
) -> None:
    """Tell the observer which API request the current call created."""
    call_id = current_call_id.get()
    if call_id is not None:
        notify("request_known", call_id, request_id, category, model, duration_s)


def notify_wait_started(request_id: str) -> None:
    """Tell the observer the current call began waiting for ``request_id``."""
    call_id = current_call_id.get()
    if call_id is not None:
        notify("wait_started", call_id, request_id)


def notify_wait_finished(request_id: str, result: str, polls: int, outcome: Optional[str]) -> None:
    """Tell the observer the wait for ``request_id`` ended."""
    call_id = current_call_id.get()
    if call_id is not None:
        notify("wait_finished", call_id, request_id, result, polls, outcome)
