"""The deAPI client of one tool call: the deAPI SDK's client, with the user's key.

Every tool call builds an ``AsyncDeapiClient`` (from the deAPI SDK) for the key on the
request, over one connection pool and one model catalogue cache shared by the whole
process. Tools call the SDK's typed methods; an SDK error comes back as a
:class:`DeapiAPIError` worded for the agent (``deapi_mcp/api_errors.py``). ``request()``, the
SDK's raw path, is for an endpoint the SDK has no method for yet (marked ``TODO(sdk)`` at
the call) and for the account tools, which return the API's answer unchanged.
"""

import http.cookiejar
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import IO, Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple, Union

import httpx
import pydantic
from deapi_sdk import AsyncDeapiClient, ModelCardCache, webhook_fields
from deapi_sdk import DeapiError as SdkError
from deapi_sdk import NetworkError as SdkNetworkError

from .api_errors import (
    FORBIDDEN_INSUFFICIENT_PERMISSIONS,
    FORBIDDEN_IP_NOT_ALLOWED,
    KEY_REFUSED_HINT,
    KEYS_DASHBOARD_URL,
    DeapiAPIError,
    DeapiRequestError,
    api_error,
)
from .attribution import sign_outbound
from .config import secret_value, settings
from .observability import note_network_error, notify_request_known
from .outbound import identify_outbound
from .schemas import (
    JobStatusResponse,
    ModelInfo,
    ModelsResponse,
)
from .webhooks import get_job_registry, internal_webhooks_enabled

__all__ = [
    "CARDS",
    "FORBIDDEN_INSUFFICIENT_PERMISSIONS",
    "FORBIDDEN_IP_NOT_ALLOWED",
    "KEYS_DASHBOARD_URL",
    "KEY_REFUSED_HINT",
    "DeapiAPIError",
    "DeapiClient",
    "DeapiRequestError",
    "UploadFiles",
    "aclose_shared_http_client",
    "get_client",
    "webhook_payload_fields",
]

# Rate limits (429). The SDK retries a 429 after the Retry-After the API sends, as long
# as that is at most `max_retry_after`; a longer one is raised at once, since an earlier
# retry would only be refused again. Many MCP clients drop a call after ~60 s, and a job
# submitted after the client gave up still runs and is charged, so this server waits at
# most RATE_LIMIT_MAX_SLEEP for one retry, and resends a write (a job submission, a price
# quote, a key change) at most WRITE_MAX_RETRIES times after a 429: a rate-limited
# submission then gives up within a few seconds, and the caller is told when to try
# again. Reads keep DEAPI_MAX_RETRIES.
RATE_LIMIT_MAX_SLEEP = 5.0
WRITE_MAX_RETRIES = 1

# One model catalogue cache for the process: each account's catalogue (keyed by an HMAC
# of its key) is fetched once and shared by every tool call of that account, for card
# defaults and for the model list in the tool descriptions. A failed fetch is retried
# after five minutes, serving the previous catalogue meanwhile. One catalogue takes about
# 0.2 MiB, so the most recently used MODEL_CACHE_ACCOUNTS accounts keep about 60 MiB per
# process at most; a less recent account's catalogue is fetched again when needed.
MODEL_CACHE_ACCOUNTS = 256
CARDS = ModelCardCache(
    ttl=settings.model_cache_ttl, retry_cooldown=300.0, max_entries=MODEL_CACHE_ACCOUNTS
)

# Multipart uploads in either shape httpx accepts: a mapping of field name to
# (filename, content, mime type), or a sequence of (field name, that tuple) pairs,
# which allows a repeated field. Content is raw bytes or a binary file object.
UploadPart = Tuple[str, Union[bytes, IO[bytes]], str]
UploadFiles = Union[Mapping[str, UploadPart], Sequence[Tuple[str, UploadPart]]]

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


# What a job id looks like (the API's are UUIDs): letters, digits, "-" and "_", starting with
# a letter or digit. Anything else is refused before a request, so an id can only ever name
# one job, never another path of the API.
JOB_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
JOB_ID_ERROR = "Invalid job_id: expected the id a generation tool returned (letters, digits, '-')."


def check_job_id(job_id: str) -> str:
    """``job_id`` if it is a plain job id; else :class:`DeapiRequestError`, before any request."""
    if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
        raise DeapiRequestError(JOB_ID_ERROR)
    return job_id


def webhook_payload_fields(
    webhook_url: Optional[str], webhook_secret: Optional[str]
) -> Dict[str, str]:
    """Return the webhook fields to add to a job payload, checked locally.

    The SDK's ``webhook_fields`` checks the rules that are not limits (a secret needs a
    URL, the URL must be https); lengths are the API's to set, so a URL or secret of the
    wrong length is sent and the API's 422 says why. A broken rule is reported like the
    API's own 422, before any file is uploaded. Returns an empty dict when neither is given.
    """
    try:
        return webhook_fields(webhook_url, webhook_secret)
    except ValueError as exc:
        raise DeapiRequestError(str(exc)) from exc


# One shared httpx.AsyncClient (connection pool) for the whole process, injected
# into every per-request SDK client so users share a single transport instead of
# each request opening its own pool. Auth is sent per request by the SDK client,
# so one transport safely serves every user.
_shared_http: Optional[httpx.AsyncClient] = None


class _NoCookies(http.cookiejar.CookieJar):
    """A cookie jar that never keeps a cookie."""

    def set_cookie(self, cookie: http.cookiejar.Cookie) -> None:
        return None

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None


# Every request hook of the shared pool, in order
OUTBOUND_HOOKS: list[Callable[[httpx.Request], Awaitable[None]]] = [
    sign_outbound,
    identify_outbound,
]


def _shared_http_client() -> httpx.AsyncClient:
    global _shared_http
    if _shared_http is None or _shared_http.is_closed:
        # No cookie jar: this one client serves every user, so a cookie one user's response
        # set must never be sent with another user's request
        _shared_http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.http_timeout),
            cookies=_NoCookies(),
            event_hooks={"request": list(OUTBOUND_HOOKS)},
        )
    return _shared_http


async def aclose_shared_http_client() -> None:
    """Close the shared transport. Call once on server shutdown."""
    global _shared_http
    if _shared_http is not None and not _shared_http.is_closed:
        await _shared_http.aclose()
    _shared_http = None


class DeapiClient:
    """The deAPI client of one tool call.

    ``sdk`` is the deAPI SDK's ``AsyncDeapiClient`` for the caller's key, built on entry
    over the process-wide connection pool and model cache. Tools call its typed methods
    inside :meth:`call` (or through :meth:`submit` and :meth:`quote`), which turn an SDK
    error into a :class:`DeapiAPIError`. :meth:`request` is the raw path (see the module
    docstring).
    """

    def __init__(self, api_token: str):
        """Initialize deAPI client with user's API token.

        Args:
            api_token: User's deAPI Bearer token
        """
        self.api_token = api_token
        self.base_url = settings.deapi_api_base_url
        self.api_version = settings.deapi_api_version
        self._sdk: Optional[AsyncDeapiClient] = None

    @property
    def sdk(self) -> AsyncDeapiClient:
        """The SDK client of this call (inside ``async with`` only)."""
        if self._sdk is None:
            raise RuntimeError("Client not initialized. Use async context manager.")
        return self._sdk

    def _build_sdk(self) -> AsyncDeapiClient:
        try:
            return AsyncDeapiClient(
                api_key=self.api_token,
                base_url=self.base_url,
                timeout=settings.http_timeout,
                max_retries=settings.max_retries,
                api_version=self.api_version,
                max_retry_after=RATE_LIMIT_MAX_SLEEP,
                post_rate_limit_retries=WRITE_MAX_RETRIES,
                http_client=_shared_http_client(),
                owns_http_client=False,
                model_cache=CARDS,
            )
        except ValueError as exc:
            # An empty key: nothing to send, so not an error from the API.
            raise DeapiRequestError(str(exc)) from exc

    async def __aenter__(self) -> "DeapiClient":
        """Build the SDK client for the caller's key.

        Auth rides each request, so the shared pool is safe to reuse across users; the
        pool is not ours, so closing this client leaves it open.
        """
        self._sdk = self._build_sdk()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """The transport is shared, so there is nothing to close."""
        self._sdk = None

    @asynccontextmanager
    async def call(self, *, write: bool, model: Optional[str] = None) -> AsyncIterator[None]:
        """Run SDK calls, turning an SDK error into a :class:`DeapiAPIError`.

        ``write``: the calls are POST/PATCH/DELETE (a 429 then says nothing was charged).
        ``model``: the model the request names, for a retired-model message. A transport
        failure is noted for the call's outcome and propagates as it is. A request the
        SDK refuses to send (a ``ValueError``: a path with ``..``, a webhook it rejects)
        is the caller's input, reported like the API's own 422.
        """
        try:
            yield
        except SdkNetworkError:
            note_network_error()
            raise
        except SdkError as exc:
            raise api_error(exc, write=write, model=model, api_token=self.api_token) from exc
        except pydantic.ValidationError:
            raise
        except ValueError as exc:
            raise DeapiRequestError(str(exc)) from exc

    def webhook(
        self, webhook_url: Optional[str], webhook_secret: Optional[str]
    ) -> Tuple[Dict[str, Optional[str]], bool]:
        """The webhook arguments for a job, and whether they are this server's own.

        The API takes one webhook per job. A caller's own URL always wins (checked here,
        so a secret without a URL fails before any upload); only when they gave none, and
        internal webhooks are on, does the job carry this server's receiver, so the poller
        can wait on the callback instead of sleeping.
        """
        fields: Dict[str, Optional[str]] = dict(webhook_payload_fields(webhook_url, webhook_secret))
        internal = not fields and internal_webhooks_enabled()
        if internal:
            fields = {
                "webhook_url": settings.webhook_receiver_url,
                "webhook_secret": secret_value(settings.webhook_secret),
            }
        return fields, internal

    async def submit(
        self,
        send: Callable[[Dict[str, Optional[str]]], Awaitable[Any]],
        *,
        webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None,
        model: Optional[str] = None,
        category: Optional[str] = None,
    ) -> str:
        """Submit a job with an SDK method and return its request id.

        ``send(webhook)`` calls the SDK method with ``**webhook`` (the webhook arguments
        from :meth:`webhook`) and returns its job. A job carrying this server's own
        webhook is tracked, so the poller wakes on the callback.
        """
        webhook, internal = self.webhook(webhook_url, webhook_secret)
        started = time.monotonic()
        async with self.call(write=True, model=model):
            job = await send(webhook)
        request_id = str(job.request_id)
        notify_request_known(request_id, category, model, time.monotonic() - started)
        if internal:
            # Tracking after submit is safe: a callback that beats us here is
            # kept by the registry and found already set.
            get_job_registry().track(request_id)
        return request_id

    async def quote(
        self, send: Callable[[], Awaitable[Any]], *, model: Optional[str] = None
    ) -> Dict[str, Any]:
        """A price quote from an SDK ``*_price`` method, as the API's fields.

        Only the fields the API sent are kept (``estimate_basis`` and others it adds
        included), so the quote reads as the API worded it.
        """
        async with self.call(write=True, model=model):
            price = await send()
        quoted: Dict[str, Any] = price.model_dump(exclude_unset=True)
        return quoted

    async def request(
        self,
        method: str,
        endpoint: str,
        *,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        params: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send one request through the SDK's raw path, ``request()``.

        For an endpoint, option or answer the SDK has no typed method for yet (the caller
        is marked ``TODO(sdk)`` with what is missing), or an answer a tool passes on
        unchanged. Auth, retries and errors are the SDK's, as for its typed methods.
        """
        if model is None:
            payload = json_data if json_data is not None else data
            named = payload.get("model") if isinstance(payload, dict) else None
            model = named if isinstance(named, str) else None
        async with self.call(write=method.upper() not in _SAFE_METHODS, model=model):
            response = await self.sdk.request(
                method, endpoint, json=json_data, data=data, files=files, params=params
            )
        return response if isinstance(response, dict) else {"data": response}

    async def get_job_status(self, job_id: str) -> JobStatusResponse:
        """Get status of a submitted job.

        The id is checked against :data:`JOB_ID_PATTERN` first: one that is not a plain id
        (``.``, ``..``, a slash, a query) is refused with :class:`DeapiRequestError` and
        nothing is sent.

        Args:
            job_id: Job request ID (UUID)

        Returns:
            JobStatusResponse with current status and result
        """
        async with self.call(write=False):
            status = await self.sdk.jobs.status(check_job_id(job_id))
        # The poller reads the fields the API sent, in this server's own status model.
        return JobStatusResponse(data=status.model_dump(mode="json", exclude_unset=True))

    async def get_models(self) -> ModelsResponse:
        """Every model of the account, from the shared catalogue cache.

        The SDK fetches the catalogue (every page) once per account and TTL and shares it
        with card defaulting and the tool descriptions, so a warm cache costs no request.
        """
        async with self.call(write=False):
            models = await self.sdk.models.cached_list()
        return ModelsResponse(data=[ModelInfo.model_validate(m.model_dump()) for m in models])


def get_client(api_token: Optional[str] = None) -> DeapiClient:
    """Get a new deAPI client instance.

    If no api_token is provided, attempts to get it from the request context
    (set by authentication middleware).

    Args:
        api_token: Optional deAPI Bearer token. If not provided,
                  uses token from authentication context.

    Returns:
        DeapiClient instance ready for use with async context manager

    Raises:
        ValueError: If no token available in context and none provided
    """
    if api_token is None:
        # Try to get token from auth context
        from .auth import get_current_token

        api_token = get_current_token()

    return DeapiClient(api_token)
