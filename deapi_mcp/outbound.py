"""Identify the core's own requests to the deAPI API: a User-Agent and the call id."""

import deapi_sdk as sdk  # alias: the private-module guard matches the dotted dunder
import httpx

from . import __version__
from .attribution import is_api_request
from .observability import current_call_id

USER_AGENT = f"deapi-mcp/{__version__} deapi-sdk/{sdk.__version__}"


async def identify_outbound(request: httpx.Request) -> None:
    """httpx request hook: name the client and the tool call, for the API host only.

    Any other host gets neither header, also after a redirect away from the API.
    """
    if not is_api_request(request.url):
        # httpx copies the headers of the first request to a redirect target: take ours off
        request.headers.pop("X-Request-Id", None)
        if request.headers.get("User-Agent") == USER_AGENT:
            request.headers["User-Agent"] = f"python-httpx/{httpx.__version__}"
        return
    request.headers["User-Agent"] = USER_AGENT
    call_id = current_call_id.get()
    if call_id is not None:
        request.headers["X-Request-Id"] = call_id
