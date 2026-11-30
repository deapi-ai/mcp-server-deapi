"""HTTP client for deAPI with authentication forwarding and retry logic."""

import http.cookiejar
import math
from collections.abc import Mapping, Sequence
from typing import IO, Any, Dict, Optional, Tuple, Union, cast
from urllib.parse import quote

import httpx

# Low-level request client from the deAPI SDK. The client and its config are
# SDK-internal modules for now; promote them to the SDK's public API in a later SDK
# release. The MCP keeps its own client surface (below) and delegates only transport,
# retry and auth forwarding to the SDK, so tool code is unchanged.
from deapi_sdk import DeapiError as SdkError
from deapi_sdk import NetworkError as SdkNetworkError
from deapi_sdk import RateLimitError as SdkRateLimitError
from deapi_sdk._client import AsyncHTTPClient
from deapi_sdk._config import ClientConfig

from .config import secret_value, settings
from .observability import note_api_error, note_network_error
from .schemas import (
    BalanceResponse,
    JobRequestResponse,
    JobStatusResponse,
    ModelsResponse,
)
from .webhooks import get_job_registry, internal_webhooks_enabled

# The models endpoint caps `limit` at 50 server-side and defaults to 25.
# Requesting the cap keeps the number of round trips low; the page loop in
# get_models() is what guarantees completeness.
MODELS_PAGE_SIZE = 50

# Rate limits (429). The SDK retries a 429 on any method, after the Retry-After the API
# sends, but never sleeps longer than its `max_retry_after` for one retry: a longer
# Retry-After still means "sleep the cap, then try again", not "give up". Its default
# cap (60 s) times DEAPI_MAX_RETRIES could hold one tool call for minutes, far past
# DEAPI_TOOL_MAX_WAIT and the ~60 s after which many MCP clients drop a call; a job
# submitted after the client gave up runs and is charged, and the agent's retry pays
# twice. So this server sleeps at most RATE_LIMIT_MAX_SLEEP per retry, and retries a
# write (a job submission, a price quote, a key change) at most WRITE_MAX_RETRIES
# times: a rate-limited submission then gives up within a few seconds, and the caller
# is told when to try again. Reads keep DEAPI_MAX_RETRIES.
RATE_LIMIT_MAX_SLEEP = 5.0
WRITE_MAX_RETRIES = 1
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Multipart uploads in either shape httpx accepts: a mapping of field name to
# (filename, content, mime type), or a sequence of (field name, that tuple) pairs,
# which allows a repeated field. Content is raw bytes or a binary file object.
UploadPart = Tuple[str, Union[bytes, IO[bytes]], str]
UploadFiles = Union[Mapping[str, UploadPart], Sequence[Tuple[str, UploadPart]]]

KEYS_DASHBOARD_URL = "https://app.deapi.ai/settings/api-keys"

# Appended to a 401 from deAPI: the key was refused, and reconnecting is the fix.
KEY_REFUSED_HINT = (
    "deAPI did not accept the API key (revoked, deleted or mistyped). Reconnect with a valid "
    f"key from {KEYS_DASHBOARD_URL}."
)

# Codes the API sends with a 403 (an absent code means the account is suspended).
FORBIDDEN_IP_NOT_ALLOWED = "ip_not_allowed"
FORBIDDEN_INSUFFICIENT_PERMISSIONS = "insufficient_permissions"


def _error_message(body: Dict[str, Any], fallback: str) -> str:
    """The most specific reason an error body gives.

    The API's own 422 summary only repeats the first field error ("... (and 1
    more error)"), and some endpoints answer "The given data was invalid." or a
    bare `{"error": ...}`, leaving the actual cause in `errors`. The caller can
    only fix what it is told, so every field message is included.
    """
    message = body.get("message") or body.get("error")
    if not isinstance(message, str) or not message:
        message = fallback

    details = []
    errors = body.get("errors")
    if isinstance(errors, dict):
        for field, msgs in errors.items():
            for msg in msgs if isinstance(msgs, list) else [msgs]:
                details.append(f"{field}: {msg}")
    if not details or len(details) == 1 and details[0].endswith(message):
        return message
    return f"{message} [{'; '.join(details)}]"


def _body_str(body: Optional[Dict[str, Any]], key: str) -> Optional[str]:
    value = (body or {}).get(key)
    return value if isinstance(value, str) and value else None


def _rate_limited_message(message: str, retry_after: float, write: bool) -> str:
    """A 429 the retries did not get past: when to try again, and that nothing ran."""
    when = f"in {math.ceil(retry_after)} s" if retry_after > 0 else "shortly"
    text = f"{message} Rate limited by deAPI: try again {when}."
    if write:
        # A 429 is answered before the request is processed: no job, no charge.
        text += " The request was not processed and nothing was charged."
    return text


def _model_retired_message(
    message: str, body: Optional[Dict[str, Any]], model: Optional[str]
) -> str:
    """A 410 `model_retired`: which model, since when, and what to use instead."""
    retired_at = _body_str(body, "retired_at")
    replacement = _body_str(body, "replacement")
    name = f"The model '{model}'" if model else "The requested model"
    text = f"{name} has been retired" + (f" (on {retired_at})" if retired_at else "") + "."
    if replacement:
        text += f" Use '{replacement}' instead."
    else:
        text += " Pick another model from get_available_models."
    return f"{text} Nothing was charged. (API: {message})"


def _forbidden_message(message: str, body: Optional[Dict[str, Any]]) -> str:
    """A 403, told apart by its code the way the API (and the deAPI SDK) does.

    Only a JSON answer from the API counts: a 403 page from a proxy in between (no
    JSON body) says nothing about the account, so it keeps its own text.
    """
    if not body:
        return message
    code = _body_str(body, "code")
    if code == FORBIDDEN_IP_NOT_ALLOWED:
        return (
            "The API key does not accept requests from this address: it has an IP allowlist, "
            "and calls reach deAPI from this MCP server, not from your device. Allow the "
            "server's address or remove the allowlist in the deAPI dashboard "
            f"({KEYS_DASHBOARD_URL}), or connect with another key. (API: {message})"
        )
    if code == FORBIDDEN_INSUFFICIENT_PERMISSIONS:
        return (
            "The API key's role does not allow this: it needs an ADMIN key. Use the deAPI "
            f"dashboard ({KEYS_DASHBOARD_URL}) or connect with an ADMIN key. (API: {message})"
        )
    if code is None:
        # Only a 403 without a code means the account itself is suspended.
        return (
            "The deAPI account is suspended, so the API refuses every request. Contact deAPI "
            f"support. (API: {message})"
        )
    return f"{message} (code: {code})"


class DeapiAPIError(Exception):
    """Custom exception for deAPI errors.

    ``retry_after`` is the wait the API asked for with a 429, in seconds (0 when it
    named none), and None for any other error.
    """

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        response: Optional[Dict[str, Any]] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.response = response
        self.retry_after = retry_after
        note_api_error(status_code, response)

    @property
    def code(self) -> Optional[str]:
        """The machine-readable code the API sent with the error, if any."""
        return _body_str(self.response, "code")


class DeapiRequestError(DeapiAPIError):
    """A request rejected on this side before it was sent.

    Raised by the checks that mirror the API's own validation rules, so the
    caller sees the same 422-style message it would have got from the server,
    without the round trip. Being a DeapiAPIError, every tool already reports
    it as an API error rather than an unexpected one.
    """

    def __init__(self, message: str):
        super().__init__(message, status_code=422)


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
    """Async client for the deAPI REST API.

    Keeps the MCP's own request surface (submit_job, get_job_status, ...) and
    delegates transport to the deAPI SDK's HTTP client over a shared connection
    pool, with per-request auth, safe retries and a capped Retry-After.
    """

    def __init__(self, api_token: str):
        """Initialize deAPI client with user's API token.

        Args:
            api_token: User's deAPI Bearer token
        """
        self.api_token = api_token
        self.base_url = settings.deapi_api_base_url
        self.api_version = settings.deapi_api_version
        self._http: Optional[AsyncHTTPClient] = None
        self._http_write: Optional[AsyncHTTPClient] = None

    def _sdk_client(self, max_retries: int) -> AsyncHTTPClient:
        config = ClientConfig(
            api_key=self.api_token,
            base_url=self.base_url,
            timeout=settings.http_timeout,
            max_retries=max_retries,
            api_version=self.api_version,
            max_retry_after=RATE_LIMIT_MAX_SLEEP,
        )
        # Share the process-wide transport; auth rides each request, so the pool
        # is safe to reuse across users. We don't own it, so our close is a no-op.
        return AsyncHTTPClient(config, _shared_http_client(), owns_http_client=False)

    async def __aenter__(self) -> "DeapiClient":
        """Async context manager entry.

        Two SDK clients over the one shared transport, differing only in how often
        they retry: the SDK takes one retry count for every method, and a write
        must give up on a rate limit sooner than a read (see WRITE_MAX_RETRIES).
        """
        self._http = self._sdk_client(settings.max_retries)
        self._http_write = self._sdk_client(min(settings.max_retries, WRITE_MAX_RETRIES))
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit. The transport is shared, so nothing to close."""
        self._http = None
        self._http_write = None

    async def _send(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send one request over the shared SDK transport.

        The SDK client forwards auth per request, retries only what is safe to
        resend (never a POST that may have reached the server) and caps the
        honoured Retry-After. A non-2xx response arrives as a typed SDK error,
        translated here to DeapiAPIError (preserving the message the tools show,
        and saying what to do for a rate limit, a retired model or a refusal);
        a transport failure propagates for _request to note and re-raise.
        """
        if self._http is None or self._http_write is None:
            raise RuntimeError("Client not initialized. Use async context manager.")

        write = method.upper() not in _SAFE_METHODS
        transport = self._http_write if write else self._http
        url = f"{self.base_url}/api/{self.api_version}/{endpoint}"
        try:
            return cast(
                Dict[str, Any],
                await transport.request(
                    method,
                    url,
                    json=json_data,
                    data=data,
                    files=files,
                    params=params,
                ),
            )
        except SdkNetworkError:
            raise
        except SdkError as exc:
            body = exc.body if isinstance(exc.body, dict) else None
            status = exc.status_code
            if body is not None:
                message = _error_message(body, f"HTTP {status}" if status else str(exc))
            else:
                message = exc.message or (f"HTTP {status}" if status else str(exc))
            retry_after: Optional[float] = None
            if status == 401:
                # The key itself is refused (revoked, deleted or wrong). Remember it, so the
                # client's next request fails authentication and it signs in again, and
                # say what to do instead of a bare "Unauthenticated.".
                from .key_verifier import note_key_refused

                note_key_refused(self.api_token)
                message = f"{message} {KEY_REFUSED_HINT}"
            elif status == 403:
                message = _forbidden_message(message, body)
            elif status == 410 and (
                _body_str(body, "code") == "model_retired" or "retired_at" in (body or {})
            ):
                payload = json_data if json_data is not None else data
                model = payload.get("model") if isinstance(payload, dict) else None
                message = _model_retired_message(
                    message, body, model if isinstance(model, str) else None
                )
            elif isinstance(exc, SdkRateLimitError):
                # The SDK keeps the API's own Retry-After here, not the capped sleep.
                retry_after = exc.retry_after
                message = _rate_limited_message(message, retry_after, write)
            raise DeapiAPIError(
                message=message, status_code=status, response=body, retry_after=retry_after
            ) from exc

    async def _request(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send a request, noting a transport failure for the call's outcome."""
        try:
            return await self._send(
                method, endpoint, data=data, json_data=json_data, files=files, params=params
            )
        except SdkNetworkError:
            note_network_error()
            raise

    async def submit_job(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
        webhook_url: Optional[str] = None,
        webhook_secret: Optional[str] = None,
    ) -> JobRequestResponse:
        """Submit a job to deAPI.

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
        webhook_fields: Mapping[str, Optional[str]] = webhook_payload_fields(
            webhook_url, webhook_secret
        )

        # The API takes one webhook per job. A caller's own URL always wins;
        # only when they gave none do we register ourselves, so the tool can
        # wait on the callback instead of polling.
        use_internal = not webhook_fields and internal_webhooks_enabled()
        if use_internal:
            webhook_fields = {
                "webhook_url": settings.webhook_receiver_url,
                "webhook_secret": secret_value(settings.webhook_secret),
            }

        if webhook_fields:
            # Whichever body the tool built is the one the API will read; add the
            # webhook fields to that one rather than introducing a second body.
            if json_data is not None:
                json_data = {**json_data, **webhook_fields}
            else:
                data = {**(data or {}), **webhook_fields}

        response_data = await self._request(
            method="POST",
            endpoint=endpoint,
            data=data,
            json_data=json_data,
            files=files,
        )
        response = JobRequestResponse(**response_data)

        if use_internal:
            # Tracking after submit is safe: a callback that beats us here is
            # kept by the registry and found already set.
            get_job_registry().track(response.data.request_id)

        return response

    async def get_job_status(self, job_id: str) -> JobStatusResponse:
        """Get status of a submitted job.

        Args:
            job_id: Job request ID (UUID)

        Returns:
            JobStatusResponse with current status and result
        """
        response_data = await self._request(
            method="GET",
            # Quoted whole: an id is one path segment, never "../" or a query
            endpoint=f"jobs/{quote(job_id, safe='')}",
        )
        return JobStatusResponse(**response_data)

    async def get_balance(self) -> BalanceResponse:
        """Get user's account balance.

        Returns:
            BalanceResponse with current balance
        """
        response_data = await self._request(
            method="GET",
            endpoint="account/balance",
        )
        return BalanceResponse(**response_data)

    async def get_models(self) -> ModelsResponse:
        """Get list of available models, following pagination to the last page.

        The endpoint is paginated and defaults to 25 items per page, while the API
        caps `limit` at 50. Requesting a large limit is therefore not sufficient on
        its own — once the catalogue exceeds the cap, a single request silently
        truncates again. The page loop is what actually makes this correct.

        Returns:
            ModelsResponse whose `data` holds every model across all pages, and
            whose `meta` is the first page's — `total` and `last_page` describe
            the whole catalogue, so they stay accurate after the pages are joined.
        """
        first_page = await self._request(
            method="GET",
            endpoint="models",
            params={"limit": MODELS_PAGE_SIZE},
        )
        response = ModelsResponse(**first_page)

        last_page = response.meta.last_page if response.meta else None
        if not last_page or last_page <= 1:
            return response

        for page in range(2, last_page + 1):
            page_data = await self._request(
                method="GET",
                endpoint="models",
                params={"limit": MODELS_PAGE_SIZE, "page": page},
            )
            response.data.extend(ModelsResponse(**page_data).data)

        return response

    async def calculate_price(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
    ) -> Dict[str, Any]:
        """Calculate price for an operation.

        Args:
            endpoint: Price calculation endpoint (e.g., 'images/generations/price')
            data: Form data
            json_data: JSON data
            files: Files for upload

        Returns:
            Price calculation response
        """
        return await self._request(
            method="POST",
            endpoint=endpoint,
            data=data,
            json_data=json_data,
            files=files,
        )

    async def post_sync(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[UploadFiles] = None,
    ) -> Dict[str, Any]:
        """POST to a synchronous (non-job) endpoint and return the raw response.

        For endpoints that return a result directly instead of a job_id (e.g.,
        prompt enhancements). Same retry/error semantics as submit_job.
        """
        return await self._request(
            method="POST",
            endpoint=endpoint,
            data=data,
            json_data=json_data,
            files=files,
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
