"""A size cap on request bodies of the MCP endpoint.

Media sent inline (data URIs, base64) arrive in the JSON-RPC body of ``/mcp``, so its
size is bounded before the body is parsed: a declared ``Content-Length`` above the cap is
refused at once, and a body without one is counted while it streams in, never buffered past
the cap. Either way the answer is 413. This is a limit of this server (``DEAPI_MAX_REQUEST_MB``),
not of the API.
"""

import math
from typing import List

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import settings

MCP_PATH = "/mcp"
_MB = 1024 * 1024


def max_request_bytes() -> int:
    """``DEAPI_MAX_REQUEST_MB``, or ``DEAPI_MAX_UPLOAD_MB`` in base64 (4/3) plus 10 MB."""
    if settings.max_request_mb:
        return settings.max_request_mb * _MB
    return (math.ceil(settings.max_upload_mb * 4 / 3) + 10) * _MB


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

        # Read the body here, counting, so an unannounced or understated body stops at the cap.
        chunks: List[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            size += len(body)
            if size > limit:
                await _too_large()(scope, receive, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break

        buffered = b"".join(chunks)
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()  # later messages (a disconnect) come from the client

        await self.app(scope, replay, send)
