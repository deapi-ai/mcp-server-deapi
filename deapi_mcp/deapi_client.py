"""The deAPI client of one tool call: the deAPI SDK's client, with the user's key.

Every tool call builds an ``AsyncDeapiClient`` (from the deAPI SDK) for the key on the
request, over one connection pool and one model catalogue cache shared by the whole
process. Tools call the SDK's typed methods; an SDK error comes back as a
:class:`DeapiAPIError` worded for the agent (``deapi_mcp/api_errors.py``). Only an
endpoint the SDK has no method for yet goes through ``request()``, the SDK's raw path,
and each such call is marked ``TODO(sdk)``.
"""

import http.cookiejar
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import IO, Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple, Union
from urllib.parse import quote

import httpx
import pydantic
from deapi_sdk import AsyncDeapiClient, ModelCardCache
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
from .config import secret_value, settings
from .observability import note_network_error
from .schemas import (
    BalanceResponse,
    JobRequestResponse,
    JobStatusResponse,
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
# after five minutes, serving the previous catalogue meanwhile.
CARDS = ModelCardCache(retry_cooldown=300.0)

# Multipart uploads in either shape httpx accepts: a mapping of field name to
# (filename, content, mime type), or a sequence of (field name, that tuple) pairs,
# which allows a repeated field. Content is raw bytes or a binary file object.
UploadPart = Tuple[str, Union[bytes, IO[bytes]], str]
UploadFiles = Union[Mapping[str, UploadPart], Sequence[Tuple[str, UploadPart]]]

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# The models endpoint caps `limit` at 50 server-side.
MODELS_PAGE_SIZE = 50


def webhook_payload_fields(
    webhook_url: Optional[str], webhook_secret: Optional[str]
) -> Dict[str, str]:
    """Return the webhook fields to add to a job payload, checked locally.

    Only the rules that are not limits are checked here: a secret needs a URL,
    and the URL must be https. Lengths are the API's to set and may change, so
    a URL or secret of the wrong length is sent, and the API's 422 says why.

    Returns an empty dict when neither value is given.
    """
    if not webhook_url and not webhook_secret:
        return {}

    if webhook_secret and not webhook_url:
        raise DeapiRequestError("webhook_secret requires webhook_url")

    assert webhook_url  # both early exits above leave a non-empty URL here
    if not webhook_url.lower().startswith("https://"):
        raise DeapiRequestError("webhook_url must use https")

    fields = {"webhook_url": webhook_url}
    if webhook_secret:
        fields["webhook_secret"] = webhook_secret
    return fields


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


def _shared_http_client() -> httpx.AsyncClient:
    global _shared_http
    if _shared_http is None or _shared_http.is_closed:
        # No cookie jar: this one client serves every user, so a cookie one user's response
        # set must never be sent with another user's request
        _shared_http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.http_timeout), cookies=_NoCookies()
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
    error into a :class:`DeapiAPIError`. The remaining methods serve the job poller and
    the endpoints the SDK has no typed method for.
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

    async def __aenter__(self) -> "DeapiClient":
        """Build the SDK client for the caller's key.

        Auth rides each request, so the shared pool is safe to reuse across users; the
        pool is not ours, so closing this client leaves it open.
        """
        try:
            self._sdk = AsyncDeapiClient(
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
    ) -> str:
        """Submit a job with an SDK method and return its request id.

        ``send(webhook)`` calls the SDK method with ``**webhook`` (the webhook arguments
        from :meth:`webhook`) and returns its job. A job carrying this server's own
        webhook is tracked, so the poller wakes on the callback.
        """
        webhook, internal = self.webhook(webhook_url, webhook_secret)
        async with self.call(write=True, model=model):
            job = await send(webhook)
        request_id = str(job.request_id)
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

        Only for an endpoint, option or answer the SDK has no typed method for yet:
        every caller is marked ``TODO(sdk)`` with what is missing. Auth, retries and
        errors are the SDK's, as for its typed methods.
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

    async def _request(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The raw path with positional arguments, for callers not yet moved to the SDK."""
        return await self.request(
            method, endpoint, data=data, json_data=json_data, files=files, params=params
        )

    async def submit_job(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None,
    ) -> JobRequestResponse:
        """Submit a job through the raw path (``TODO(sdk)`` at each caller).

        Args:
            endpoint: API endpoint (e.g., 'audio/transcriptions', 'images/generations')
            data: Form data
            json_data: JSON data
            files: Files for upload
            webhook_url: HTTPS URL the API calls when the job finishes. Belongs to
                the caller, not to this server: the tool still polls and returns
                the result as usual, and the webhook is a side effect for the
                caller's own systems.
            webhook_secret: Key the API uses to sign the callback
                (HMAC-SHA256 over timestamp + "." + body). Requires webhook_url.

        Returns:
            JobRequestResponse with request_id

        Raises:
            DeapiRequestError: If the webhook fields break a rule the API would
                reject with a 422 (e.g. webhook_secret without webhook_url).
                Failing here keeps the message readable and saves the round trip.
        """
        webhook, internal = self.webhook(webhook_url, webhook_secret)
        if webhook:
            # Whichever body the tool built is the one the API will read; add the
            # webhook fields to that one rather than introducing a second body.
            if json_data is not None:
                json_data = {**json_data, **webhook}
            else:
                data = {**(data or {}), **webhook}

        response = JobRequestResponse(
            **await self._request(
                method="POST", endpoint=endpoint, data=data, json_data=json_data, files=files
            )
        )
        if internal:
            # Tracking after submit is safe: a callback that beats us here is
            # kept by the registry and found already set.
            get_job_registry().track(response.data.request_id)
        return response

    async def get_job_status(self, job_id: str) -> JobStatusResponse:
        """Get status of a submitted job.

        A job id that is not one path segment (``..``, a slash, a query) is refused by
        the SDK before anything is sent.

        Args:
            job_id: Job request ID (UUID)

        Returns:
            JobStatusResponse with current status and result
        """
        # TODO(sdk): jobs.status() parses into JobResult, which knows fewer statuses than
        # the poller reports (JobStatusResponse); the poller reads the raw answer.
        return JobStatusResponse(
            # Quoted whole: an id is one path segment, never "../" or a query
            **await self._request(method="GET", endpoint=f"jobs/{quote(job_id, safe='')}")
        )

    async def get_balance(self) -> BalanceResponse:
        """Get user's account balance.

        Returns:
            BalanceResponse with current balance
        """
        # TODO(sdk): balance() parses into Balance; read raw to keep `currency` as sent.
        return BalanceResponse(**await self._request(method="GET", endpoint="account/balance"))

    async def get_models(self) -> ModelsResponse:
        """Every model of the account, read through the raw path page by page."""
        response = ModelsResponse(
            **await self._request(
                method="GET", endpoint="models", params={"limit": MODELS_PAGE_SIZE}
            )
        )
        last_page = response.meta.last_page if response.meta else None
        for page in range(2, (last_page or 1) + 1):
            more = await self._request(
                method="GET", endpoint="models", params={"limit": MODELS_PAGE_SIZE, "page": page}
            )
            response.data.extend(ModelsResponse(**more).data)
        return response

    async def calculate_price(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
    ) -> Dict[str, Any]:
        """Calculate a price through the raw path (``TODO(sdk)`` at each caller)."""
        return await self._request(
            method="POST", endpoint=endpoint, data=data, json_data=json_data, files=files
        )

    async def post_sync(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
    ) -> Dict[str, Any]:
        """POST to a synchronous (non-job) endpoint through the raw path."""
        return await self._request(
            method="POST", endpoint=endpoint, data=data, json_data=json_data, files=files
        )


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
