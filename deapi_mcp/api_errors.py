"""How a refusal from deAPI reaches the agent: one translation of the SDK's typed errors.

The deAPI SDK raises a typed exception for every error status (``AuthenticationError``,
``IpNotAllowedError``, ``ModelRetiredError``, ``ValidationError``, ``RateLimitError``, ...).
:func:`api_error` turns one into the :class:`DeapiAPIError` the tools catch, with a message
that says what happened and what to do about it. The tools add only what depends on the
tool itself (which alternative to use, which dashboard screen).
"""

import math
from typing import Any, Dict, Optional

from deapi_sdk import (
    AccountSuspendedError,
    AuthenticationError,
    DeapiError,
    InsufficientPermissionsError,
    IpNotAllowedError,
    ModelRetiredError,
    PermissionDeniedError,
    RateLimitError,
    ValidationError,
    format_error_detail,
)

from .observability import note_api_error

KEYS_DASHBOARD_URL = "https://app.deapi.ai/settings/api-keys"

# Appended to a 401 from deAPI: the key was refused, and reconnecting is the fix.
KEY_REFUSED_HINT = (
    "deAPI did not accept the API key (revoked, deleted or mistyped). Reconnect with a valid "
    f"key from {KEYS_DASHBOARD_URL}."
)

# Codes the API sends with a 403 (an absent code means the account is suspended).
FORBIDDEN_IP_NOT_ALLOWED = "ip_not_allowed"
FORBIDDEN_INSUFFICIENT_PERMISSIONS = "insufficient_permissions"


class DeapiAPIError(Exception):
    """A refusal from deAPI, worded for the agent.

    ``retry_after`` is the wait the API asked for with a 429, in seconds (0 when it
    named none), and None for any other error. ``cause`` is the SDK's typed error it
    came from (None for a request refused on this side before it was sent).
    """

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response: Optional[Dict[str, Any]] = None,
        retry_after: Optional[float] = None,
        cause: Optional[DeapiError] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response = response
        self.retry_after = retry_after
        self.cause = cause
        note_api_error(status_code, response)

    @property
    def code(self) -> Optional[str]:
        """The machine-readable code the API sent with the error, if any."""
        return _body_str(self.response, "code")

    def field_errors(self, field: str) -> list[str]:
        """The API's messages for one request field (a 422), or an empty list."""
        if isinstance(self.cause, ValidationError):
            return list(self.cause.errors.get(field, []))
        return []


class DeapiRequestError(DeapiAPIError):
    """A request rejected on this side before it was sent.

    Raised by the checks that mirror the API's own validation rules, so the
    caller sees the same 422-style message it would have got from the server,
    without the round trip. Being a DeapiAPIError, every tool already reports
    it as an API error rather than an unexpected one.
    """

    def __init__(self, message: str):
        super().__init__(message, status_code=422)


# Longest text taken from an API error body into a tool's error (the API's message with its
# field errors; a code or a model name: SHORT_TEXT_LENGTH). The same bound as the SDK's, so
# an unexpected body (an HTML page, a huge field list) cannot flood a tool result or a log.
MAX_MESSAGE_LENGTH = 2000
SHORT_TEXT_LENGTH = 200


def clip(text: str, limit: int = MAX_MESSAGE_LENGTH) -> str:
    """``text`` cut to ``limit`` characters, ending in an ellipsis when it was longer."""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _body_str(body: Optional[Dict[str, Any]], key: str) -> Optional[str]:
    value = (body or {}).get(key)
    return clip(value, SHORT_TEXT_LENGTH) if isinstance(value, str) and value else None


def _base_message(exc: DeapiError, body: Optional[Dict[str, Any]]) -> str:
    """The API's own message, or the status when a JSON answer carries none."""
    status = exc.status_code
    fallback = f"HTTP {status}" if status else str(exc)
    if body is None:
        return clip(exc.message or fallback)
    message = body.get("message") or body.get("error")
    return clip(message) if isinstance(message, str) and message else fallback


def _with_field_errors(message: str, exc: ValidationError) -> str:
    """Every field the API refused, not just the first (the SDK's ``format_error_detail``).

    The API's own 422 summary only repeats the first field error ("... (and 1 more
    error)"), and some endpoints answer "The given data was invalid.", leaving the
    actual cause in `errors`. The caller can only fix what it is told.
    """
    return clip(format_error_detail(message, exc.errors))


def _rate_limited(message: str, retry_after: float, write: bool) -> str:
    """A 429 the retries did not get past: when to try again, and that nothing ran."""
    when = f"in {math.ceil(retry_after)} s" if retry_after > 0 else "shortly"
    text = f"{message} Rate limited by deAPI: try again {when}."
    if write:
        # A 429 is answered before the request is processed: no job, no charge.
        text += " The request was not processed and nothing was charged."
    return text


def _model_retired(message: str, exc: ModelRetiredError, model: Optional[str]) -> str:
    """A 410 `model_retired`: which model, since when, and what to use instead."""
    name = f"The model '{clip(model, SHORT_TEXT_LENGTH)}'" if model else "The requested model"
    retired_at = clip(exc.retired_at, SHORT_TEXT_LENGTH) if exc.retired_at else None
    replacement = clip(exc.replacement, SHORT_TEXT_LENGTH) if exc.replacement else None
    text = f"{name} has been retired" + (f" (on {retired_at})" if retired_at else "") + "."
    if replacement:
        text += f" Use '{replacement}' instead."
    else:
        text += " Pick another model from get_available_models."
    return f"{text} Nothing was charged. (API: {message})"


def _forbidden(message: str, exc: PermissionDeniedError, body: Optional[Dict[str, Any]]) -> str:
    """A 403, by the reason the SDK read from its code.

    Only a JSON answer from the API counts: a 403 page from a proxy in between (no
    JSON body) says nothing about the account, so it keeps its own text.
    """
    if not body:
        return message
    if isinstance(exc, IpNotAllowedError):
        return (
            "The API key does not accept requests from this address: it has an IP allowlist, "
            "and calls reach deAPI from this MCP server, not from your device. Allow the "
            "server's address or remove the allowlist in the deAPI dashboard "
            f"({KEYS_DASHBOARD_URL}), or connect with another key. (API: {message})"
        )
    if isinstance(exc, InsufficientPermissionsError):
        return (
            "The API key's role does not allow this: it needs an ADMIN key. Use the deAPI "
            f"dashboard ({KEYS_DASHBOARD_URL}) or connect with an ADMIN key. (API: {message})"
        )
    if isinstance(exc, AccountSuspendedError):
        return (
            "The deAPI account is suspended, so the API refuses every request. Contact deAPI "
            f"support. (API: {message})"
        )
    return f"{message} (code: {clip(str(exc.code), SHORT_TEXT_LENGTH)})"


def api_error(
    exc: DeapiError,
    *,
    write: bool,
    model: Optional[str] = None,
    api_token: Optional[str] = None,
) -> DeapiAPIError:
    """The :class:`DeapiAPIError` for an error the SDK raised, worded for the agent.

    ``write``: the request was a POST/PATCH/DELETE (a 429 then says nothing was charged).
    ``model``: the model the request named, for a retired-model message. ``api_token``:
    the caller's key, remembered as refused on a 401 so the client signs in again.
    """
    body = exc.body if isinstance(exc.body, dict) else None
    message = _base_message(exc, body)
    retry_after: Optional[float] = None
    if isinstance(exc, AuthenticationError):
        if api_token:
            from .key_verifier import note_key_refused

            note_key_refused(api_token)
        message = f"{message} {KEY_REFUSED_HINT}"
    elif isinstance(exc, PermissionDeniedError):
        message = _forbidden(message, exc, body)
    elif isinstance(exc, ModelRetiredError):
        message = _model_retired(message, exc, model)
    elif isinstance(exc, RateLimitError):
        # The API's own Retry-After, not the (capped) time the SDK slept on it.
        retry_after = exc.retry_after
        message = _rate_limited(message, retry_after, write)
    elif isinstance(exc, ValidationError):
        message = _with_field_errors(message, exc)
    return DeapiAPIError(
        message=message,
        status_code=exc.status_code,
        response=body,
        retry_after=retry_after,
        cause=exc,
    )
