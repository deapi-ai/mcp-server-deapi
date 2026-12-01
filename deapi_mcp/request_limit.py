"""A size cap on request bodies of the MCP endpoint.

Media sent inline (data URIs, base64) arrive in the JSON-RPC body of ``/mcp``, so its size is
bounded: a declared ``Content-Length`` above the cap is refused with 413 at once, and otherwise
the body is counted as the app reads it, and reading stops with 413 as soon as it passes the
cap. Nothing is read ahead of the app, so a request that authentication refuses is answered
without its body being read. This is a limit of this server (``DEAPI_MAX_REQUEST_MB``), not of
the API.
"""

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import settings

MCP_PATH = "/mcp"
_MB = 1024 * 1024


def max_request_bytes() -> int:
    """``DEAPI_MAX_REQUEST_MB`` in bytes (MiB; default 4, the MCP library's own limit).

    One setting for the whole ``/mcp`` body: this middleware refuses above it, and it is
    never above the MCP library's own limit, so the library never refuses first.
    """
    return settings.max_request_mb * _MB


def _too_large() -> JSONResponse:
    limit_mb = max_request_bytes() // _MB
    return JSONResponse(
        {
            "error": "request_too_large",
            "error_description": f"The request body is larger than this server takes ({limit_mb} MB).",
        },
        status_code=413,
    )


class RequestBodyLimitMiddleware:
    """Refuse a request body on ``/mcp`` larger than :func:`max_request_bytes` with 413."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not (path == MCP_PATH or path.startswith(MCP_PATH + "/")):
            await self.app(scope, receive, send)
            return

        limit = max_request_bytes()
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > limit
            except ValueError:
                too_large = True
            if too_large:
                await _too_large()(scope, receive, send)
                return

        # Count the body as the app reads it: nothing is read ahead, so authentication (and
        # anything else that answers without the body) still refuses before any of it arrives.
        received = 0
        started = False
        stopped = False

        async def counting_receive() -> Message:
            nonlocal received, stopped, started
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    stopped = True
                    if not started:
                        started = True
                        await _too_large()(scope, receive, send)
                    # The app sees the client gone and stops reading.
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if stopped:
                return  # the 413 has been sent; nothing of the app's own answer follows
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not stopped:
                raise
            # The app gave up on a body cut short; the 413 has been sent.
