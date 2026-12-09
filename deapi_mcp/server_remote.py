"""Remote FastMCP server for deAPI with streamable-http transport.

This is the server seam of the ``deapi-mcp`` core. No metrics exposition lives
in the core: ``create_app`` takes one only as an optional injected overlay, and
the stock ``build_app`` passes nothing.
"""

import asyncio
import inspect
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable

import uvicorn
from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from starlette.applications import Starlette

# Import FastMCP-compatible auth provider
from . import __version__, auth_code_store
from .fastmcp_auth import (
    ApiKeyHeaderMiddleware,
    DeapiAuthProvider,
    InvalidTokenDescriptionMiddleware,
    OAuthCorsMiddleware,
)
from .icons import WEBSITE_URL, favicon, mcp_icons, sized_icon
from .observability import CallObserver, set_observer
from .request_limit import RequestBodyLimitMiddleware, install_cut_body_log_filter

# Import tool functions
from .tools.account import MANAGEMENT_TOOLS as ACCOUNT_MANAGEMENT_TOOLS
from .tools.account import READ_TOOLS as ACCOUNT_READ_TOOLS
from .tools.account import create_api_key
from .tools.audio import (
    audio_transcription,
    audio_transcription_price,
    audio_transcription_sync,
    audio_transcription_sync_price,
    audio_url_transcription,
    audio_url_transcription_price,
    text_to_audio,
    text_to_audio_price,
    text_to_music,
    text_to_music_price,
    video_file_transcription,
    video_file_transcription_price,
    video_url_transcription,
    video_url_transcription_price,
)
from .tools.embedding import text_to_embedding, text_to_embedding_price
from .tools.image import (
    image_remove_background,
    image_remove_background_price,
    image_to_image,
    image_to_image_price,
    image_to_text,
    image_to_text_price,
    image_upscale,
    image_upscale_price,
    text_to_image,
    text_to_image_price,
)
from .tools.prompt import prompt_booster, prompt_booster_price
from .tools.utility import check_job_status, get_available_models, get_balance
from .tools.video import (
    audio_to_video,
    audio_to_video_price,
    image_to_video,
    image_to_video_price,
    text_to_video,
    text_to_video_price,
    video_description,
    video_description_price,
    video_upscale,
    video_upscale_price,
)
from .tools.web import web_contents, web_contents_price, web_search, web_search_price
from .webhooks import JobRegistry, get_job_registry, set_job_registry

# Initialize FastMCP server WITHOUT auth (will be added later)
# Auth requires knowing the base URL which we don't have until runtime
mcp = FastMCP(
    name="deAPI AI API",
    version=__version__,
    website_url=WEBSITE_URL,
    icons=mcp_icons(os.getenv("PUBLIC_BASE_URL")),
    auth=None,
)


def _open_world(fn: Callable[..., Any]) -> bool:
    """Whether a tool reaches past the user's deAPI account: the open web or any URL.

    True for web search and for every tool that takes a URL, either a file or page the API
    fetches (`audio_url`, `video_url`, `urls`) or a `webhook_url` it posts the result to.
    Tools confined to the account, its jobs and deAPI's model catalogue are a closed world.
    """
    if fn is web_search:
        return True
    return any("url" in name for name in inspect.signature(fn).parameters)


def _reader(server: FastMCP, fn: Callable[..., Any], title: str) -> None:
    """Register a tool that only reads: a price quote, the balance, the model list, a job's
    status or the account. It neither starts a job nor charges the balance."""
    server.tool(
        title=title,
        annotations=ToolAnnotations(
            title=title,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=_open_world(fn),
        ),
    )(fn)


def _job(server: FastMCP, fn: Callable[..., Any], title: str) -> None:
    """Register a tool that runs inference: it starts a job and charges the account balance.

    Not read-only, because each call spends money and creates a new result; not destructive,
    because nothing that exists is changed or deleted; not idempotent, because calling it
    twice runs (and bills) two jobs.
    """
    server.tool(
        title=title,
        annotations=ToolAnnotations(
            title=title,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=_open_world(fn),
        ),
    )(fn)


# Titles of the account and API key tools, by function name.
_ACCOUNT_TITLES = {
    "get_account": "Show account",
    "get_account_usage": "Show account usage",
    "list_payments": "List balance top-ups",
    "list_api_keys": "List API keys",
    "get_api_key": "Show API key",
    "get_api_key_usage": "Show API key usage",
    "create_api_key": "Create API key",
    "update_api_key": "Update API key",
    "delete_api_key": "Delete API key",
}


def register_core_tools(server: FastMCP) -> None:
    """Register every deAPI core tool on the given FastMCP instance.

    Exposed so any consumer -- such as a thin deployment wrapper -- can assemble
    a server from the same tool set. The module registers them on its own ``mcp``
    just below, which preserves the current import-time behaviour.
    """
    # Audio & video transcription
    _job(server, audio_transcription, "Transcribe audio file")
    _job(server, text_to_audio, "Generate speech")
    _job(server, text_to_music, "Generate music")
    _reader(server, audio_transcription_price, "Price: audio transcription")
    _reader(server, text_to_audio_price, "Price: speech")
    _reader(server, text_to_music_price, "Price: music")
    _job(server, audio_url_transcription, "Transcribe audio from URL")
    _reader(server, audio_url_transcription_price, "Price: audio URL transcription")
    _job(server, video_file_transcription, "Transcribe video file")
    _job(server, video_url_transcription, "Transcribe video from URL")
    _reader(server, video_file_transcription_price, "Price: video file transcription")
    _reader(server, video_url_transcription_price, "Price: video URL transcription")
    _job(server, audio_transcription_sync, "Transcribe short audio clip")
    _reader(server, audio_transcription_sync_price, "Price: short clip transcription")
    # Image
    _job(server, text_to_image, "Generate image")
    _job(server, image_to_image, "Edit image")
    _job(server, image_to_text, "Read text from image (OCR)")
    _job(server, image_remove_background, "Remove image background")
    _job(server, image_upscale, "Upscale image")
    _reader(server, text_to_image_price, "Price: image generation")
    _reader(server, image_to_image_price, "Price: image edit")
    _reader(server, image_to_text_price, "Price: OCR")
    _reader(server, image_remove_background_price, "Price: background removal")
    _reader(server, image_upscale_price, "Price: image upscale")
    # Video
    _job(server, text_to_video, "Generate video")
    _job(server, image_to_video, "Animate image into video")
    _job(server, audio_to_video, "Generate video from audio")
    _reader(server, image_to_video_price, "Price: image to video")
    _reader(server, text_to_video_price, "Price: video generation")
    _reader(server, audio_to_video_price, "Price: audio to video")
    _job(server, video_description, "Describe video")
    _reader(server, video_description_price, "Price: video description")
    _job(server, video_upscale, "Upscale video")
    _reader(server, video_upscale_price, "Price: video upscale")
    # Web search and page contents
    _job(server, web_search, "Search the web")
    _reader(server, web_search_price, "Price: web search")
    _job(server, web_contents, "Read web pages")
    _reader(server, web_contents_price, "Price: reading web pages")
    # Embedding
    _job(server, text_to_embedding, "Create text embeddings")
    _reader(server, text_to_embedding_price, "Price: embeddings")
    # Prompt booster
    _job(server, prompt_booster, "Improve a prompt")
    _reader(server, prompt_booster_price, "Price: prompt improvement")
    # Utility
    _reader(server, get_balance, "Check balance")
    _reader(server, get_available_models, "List available models")
    _reader(server, check_job_status, "Check job status")
    # Account and API keys. Reading changes nothing. The key management tools are
    # destructive when DEAPI_KEY_MANAGEMENT_TOOLS is on (clients then ask the user first);
    # off, they only return the dashboard link, so they are marked read-only.
    for reader in ACCOUNT_READ_TOOLS:
        _reader(server, reader, _ACCOUNT_TITLES[reader.__name__])
    from .config import settings as deapi_settings

    managing = deapi_settings.key_management_tools
    for manager in ACCOUNT_MANAGEMENT_TOOLS:
        title = _ACCOUNT_TITLES[manager.__name__]
        server.tool(
            title=title,
            annotations=ToolAnnotations(
                title=title,
                read_only_hint=not managing,
                destructive_hint=managing,
                idempotent_hint=manager is not create_api_key,
                open_world_hint=False,
            ),
        )(manager)


# Register the core tools on this module's server instance (import-time behaviour).
register_core_tools(mcp)


# ============================================================================
# SERVER ENTRY POINT FOR REMOTE HOSTING
# ============================================================================


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable; unset or blank means the default.

    A secrets env may carry `NAME=` with no value, which reaches the process as an empty
    string -- a bare int() on it would crash-loop the rollout.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


MIN_JWT_SECRET_LENGTH = 32
PLACEHOLDER_SECRETS = {"your-secret-key-here", "changeme", "secret"}


def require_jwt_secret_key(host: str) -> None:
    """Exit non-zero when replicas could each sign with a different ephemeral JWT key.

    Without DEAPI_JWT_SECRET_KEY every process generates its own key, so a token issued by
    one pod is rejected by another. That is fatal for a multi-replica deploy (bound beyond
    loopback, or Redis configured); a local dev run keeps the warning and the ephemeral key.
    """
    from .config import settings as deapi_settings

    secret = os.getenv("DEAPI_JWT_SECRET_KEY")
    if secret:
        # The key signs every token and encrypts the API key inside it: a short or
        # example one can be guessed offline from any token the server issued
        if len(secret) < MIN_JWT_SECRET_LENGTH or secret in PLACEHOLDER_SECRETS:
            logging.getLogger(__name__).warning(
                "DEAPI_JWT_SECRET_KEY is weak (shorter than %d characters, or the example "
                "value). Use a long random one, e.g. secrets.token_urlsafe(32).",
                MIN_JWT_SECRET_LENGTH,
            )
        return
    if host in LOOPBACK_HOSTS and not deapi_settings.redis_host:
        return
    logging.getLogger(__name__).error(
        "DEAPI_JWT_SECRET_KEY is not set (host=%s, redis=%s). Each replica would sign tokens "
        "with its own ephemeral key and reject the others'. Set the same key on every replica.",
        host,
        "configured" if deapi_settings.redis_host else "unset",
    )
    raise SystemExit(1)


def _run_job_registry_with_lifespan(app: Starlette) -> None:
    """Start the job registry before the app serves and stop it after the app's own shutdown."""
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[Any]:
        job_registry = get_job_registry()
        await job_registry.start()
        try:
            async with inner(app) as state:
                yield state
        finally:
            await job_registry.stop()

    app.router.lifespan_context = lifespan


def create_app(
    server: "FastMCP | None" = None,
    *,
    metrics: Any = None,
    job_registry: JobRegistry | None = None,
    observer: CallObserver | None = None,
) -> Starlette:
    """Build the Starlette app from the core server, plus optional overlays.

    ``server`` defaults to this module's ``mcp``. ``metrics`` is an optional overlay
    that instruments tools and OAuth, adds the missing-token counter and mounts
    /metrics; the core carries no metrics dependency of its own, and the stock
    server passes nothing. ``job_registry`` replaces the in-process registry that
    completion webhooks wake waiting tools through; pass a shared one when several
    replicas serve the same receiver URL. Its ``start``/``stop`` run with the app's
    lifespan while webhooks are on. ``observer`` is a hook for deployments to observe tool
    calls (see ``CallObserver``); when given it replaces the one installed with
    ``set_observer``, and without it that one (if any) stays. Mutates ``server`` (auth,
    middleware) and the process-wide registry, so call it once per process per server.
    """
    server = server if server is not None else mcp
    logger = logging.getLogger(__name__)
    # Also for a deployment that builds the app itself with its own logging configuration
    quiet_http_client_logs()

    # Get configuration from environment
    host = os.getenv("MCP_HOST", "0.0.0.0")
    port = env_int("MCP_PORT", 8000)

    require_jwt_secret_key(host)

    logger.info("Starting deAPI MCP Server with HTTP transport")
    logger.info(f"Server will run on {host}:{port}")

    # Log which OAuth code store backs this process at startup (no I/O)
    auth_code_store.get_auth_code_store()

    # Create FastMCP auth provider
    #
    # FastMCP builds `resource_metadata` in every 401 challenge from this URL. The bind
    # address (0.0.0.0:8000) means nothing to a client behind the gateway, so the public
    # URL wins whenever it is set -- the same one oauth_endpoints.py advertises in discovery.
    base_url = os.getenv("PUBLIC_BASE_URL") or f"http://{host}:{port}"
    auth_provider = DeapiAuthProvider(base_url=base_url)

    # Set auth on the server instance BEFORE calling http_app
    server.auth = auth_provider

    # Conditionally enable model description enrichment middleware
    from .config import settings as deapi_settings

    if deapi_settings.enrich_tool_descriptions:
        from .middleware import ModelEnrichmentMiddleware

        server.add_middleware(ModelEnrichmentMiddleware())
        logger.info(
            "Model description enrichment enabled (TTL: %ss)",
            deapi_settings.model_cache_ttl,
        )

    # Install-source attribution: a pass-through without DEAPI_ATTRIBUTION_KEY. Outermost,
    # so API calls made by other middleware (the catalogue for enrichment) carry it too.
    from .attribution_middleware import AttributionMiddleware

    if not any(isinstance(m, AttributionMiddleware) for m in server.middleware):
        server.middleware.insert(0, AttributionMiddleware())

    # Owns each call's id, outcome label and observer notifications. Right inside attribution,
    # so the client is known; the metrics overlay installs its own middleware further in.
    from .call_lifecycle import CallLifecycleMiddleware

    if not any(isinstance(m, CallLifecycleMiddleware) for m in server.middleware):
        server.middleware.insert(1, CallLifecycleMiddleware())

    if metrics is not None:
        metrics.install(server)

    # Get the Starlette app from FastMCP with streamable-http transport
    # stateless_http: no Mcp-Session-Id, so any replica can serve any request
    starlette_app = server.http_app(transport="streamable-http", stateless_http=True)

    # Every tool call answers as an sse-starlette stream, and sse-starlette ends all of them
    # on SIGTERM by default, so uvicorn's graceful shutdown would find nothing to wait for and
    # a rollout would cut every in-flight call. Stateless mode has no standalone GET stream
    # (405), so each stream ends with its call; timeout_graceful_shutdown caps the wait.
    from sse_starlette.sse import AppStatus

    # sse-starlette ships py.typed but leaves this staticmethod unannotated.
    AppStatus.disable_automatic_graceful_drain()  # type: ignore[no-untyped-call]

    # Add health check endpoint for Docker/monitoring
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response
    from starlette.routing import Route

    from .oauth_endpoints import (
        authorize_endpoint,
        oauth_authorization_server_metadata,
        token_endpoint,
    )
    from .webhooks import WEBHOOK_ROUTE, internal_webhooks_enabled, webhook_receiver

    async def health_check(request: Request) -> JSONResponse:
        """Health check endpoint for Docker and monitoring."""
        return JSONResponse({"status": "healthy", "service": "deapi-mcp"})

    # Add the health route to the app
    starlette_app.routes.append(Route("/health", health_check))

    # Setup instructions at "/". The registry is fixed once the app is built, so the
    # tool list is read on the first visit and kept.
    from .landing import landing_response, public_base_url

    landing_tools: list[Any] = []

    async def landing_page(request: Request) -> Response:
        if not landing_tools:
            landing_tools.extend(await server.list_tools(run_middleware=False))
        return landing_response(public_base_url(request), landing_tools)

    starlette_app.routes.append(Route("/", landing_page, methods=["GET"]))
    # deAPI's icon: the pages' favicon and the picture announced in serverInfo
    starlette_app.routes.append(Route("/favicon.ico", favicon, methods=["GET"]))
    starlette_app.routes.append(Route("/icon-{size:int}.png", sized_icon, methods=["GET"]))

    if metrics is not None:
        metrics.wrap_app(starlette_app, server)

    # Add OAuth endpoints for MCP clients (Claude Desktop, etc.)
    # These enable OAuth Authorization Code flow for authentication
    starlette_app.routes.append(
        Route("/.well-known/oauth-authorization-server", oauth_authorization_server_metadata)
    )
    # Claude Desktop also tries path-based discovery on auth server
    starlette_app.routes.append(
        Route("/.well-known/oauth-authorization-server/mcp", oauth_authorization_server_metadata)
    )
    # OAuth Authorization Code flow endpoints
    authorize_handler = (
        metrics.instrument(authorize_endpoint, "authorize")
        if metrics is not None
        else authorize_endpoint
    )
    token_handler = (
        metrics.instrument(token_endpoint, metrics.token_step)
        if metrics is not None
        else token_endpoint
    )
    starlette_app.routes.append(Route("/authorize", authorize_handler, methods=["GET", "POST"]))
    # Dynamic client registration (RFC 7591) for public clients; a 404 when switched off
    if (
        deapi_settings.oauth_public_clients
        and host not in LOOPBACK_HOSTS
        and not deapi_settings.client_ip_header
    ):
        logger.warning(
            "DEAPI_CLIENT_IP_HEADER is not set: the sign-in screen counts wrong keys by the "
            "connection address, which behind a proxy is the proxy's (one shared limit) or "
            "whatever X-Forwarded-For says. Set it to a header your edge sets, e.g. "
            "CF-Connecting-IP behind Cloudflare."
        )
    if deapi_settings.oauth_public_clients:
        from .oauth_clients import register_endpoint

        starlette_app.routes.append(Route("/register", register_endpoint, methods=["POST"]))
    starlette_app.routes.append(Route("/token", token_handler, methods=["POST"]))

    if job_registry is not None:
        set_job_registry(job_registry)
    if observer is not None:
        set_observer(observer)

    # Completion webhooks: only mounted when configured, so a server
    # that isn't using them exposes no receiver at all.
    if internal_webhooks_enabled():
        starlette_app.routes.append(Route(WEBHOOK_ROUTE, webhook_receiver, methods=["POST"]))
        _run_job_registry_with_lifespan(starlette_app)
        logger.info(
            f"Completion webhooks: ON -- jobs will call back {deapi_settings.webhook_receiver_url} "
            f"(safety-net poll every {deapi_settings.webhook_fallback_poll_interval:.0f}s)"
        )
    else:
        logger.info("Completion webhooks: off -- jobs are polled to completion")

    # Added last, so it is the outermost layer: authentication and any overlay
    # middleware (a missing-token counter) see the key as a Bearer token.
    starlette_app.add_middleware(InvalidTokenDescriptionMiddleware)
    starlette_app.add_middleware(OAuthCorsMiddleware)
    starlette_app.add_middleware(ApiKeyHeaderMiddleware)
    # Outermost of all: a body on /mcp declared over the cap is refused at once, any other
    # is counted as it is read (nothing is read ahead of authentication).
    starlette_app.add_middleware(RequestBodyLimitMiddleware)

    logger.info(f"MCP endpoint: http://{host}:{port}/mcp")
    logger.info(f"OAuth server: http://{host}:{port}/.well-known/oauth-authorization-server")
    logger.info(
        "Authentication: OAuth 2.0 (Authorization Code + PKCE), Bearer tokens and X-API-Key"
    )

    return starlette_app


def build_app() -> Starlette:
    """The stock server app: the core with no overlay.

    A deployment with its own metrics builds its app with
    ``create_app(mcp, metrics=<overlay>)`` instead.
    """
    return create_app(mcp)


# Libraries that log what passes through them at INFO or DEBUG: the HTTP client every request
# URL (the result and media URLs of users' jobs can carry access tokens), the SSE response
# every chunk it sends (tool results, a created API key's secret), the MCP library's SSE
# transport every message. Their loggers, and any of their sub-loggers, report warnings only.
QUIET_LOGGERS = ("httpx", "httpcore", "sse_starlette", "mcp.server.sse")


def quiet_http_client_logs() -> None:
    """Keep the loggers in QUIET_LOGGERS at WARNING or above, whatever the root logging is.

    Idempotent, and touches only those loggers and their sub-loggers: a level a deployment set
    above WARNING is kept, anything lower becomes WARNING, so request URLs and response
    payloads are not logged.
    """
    existing = list(logging.Logger.manager.loggerDict)
    for name in QUIET_LOGGERS:
        children = [n for n in existing if n.startswith(name + ".")]
        for logger_name in (name, *children):
            log = logging.getLogger(logger_name)
            # A child left unset follows its parent (now WARNING); one set lower is raised.
            if log.level < logging.WARNING and (logger_name == name or log.level != logging.NOTSET):
                log.setLevel(logging.WARNING)
    # A /mcp body cut at the size cap is answered with 413; the MCP library's error record
    # (with a traceback) for the body ending early is dropped.
    install_cut_body_log_filter()


def configure_logging() -> None:
    """The server's log: INFO for its own lines, WARNING for the HTTP client's."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    quiet_http_client_logs()


def main() -> None:
    """Entry point for the MCP server (used by console_scripts and __main__)."""
    configure_logging()

    host = os.getenv("MCP_HOST", "0.0.0.0")
    port = env_int("MCP_PORT", 8000)
    starlette_app = build_app()

    # Configure and run uvicorn
    # proxy_headers=True: Trust X-Forwarded-Proto and X-Forwarded-For from ingress/proxy
    # (uvicorn does not read X-Forwarded-Host; set PUBLIC_BASE_URL for the public URL)
    # forwarded_allow_ips="*": Accept forwarded headers from any IP.
    #   IMPORTANT: Only safe when the server is behind a reverse proxy (nginx, ingress, etc.)
    #   that is the sole entry point. If the server is directly exposed to the internet,
    #   an attacker can forge X-Forwarded-For headers to spoof their IP.
    #   For direct exposure, set FORWARDED_ALLOW_IPS to your proxy's IP(s) instead.
    forwarded_ips = os.getenv("FORWARDED_ALLOW_IPS", "*")
    config = uvicorn.Config(
        starlette_app,
        host=host,
        port=port,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips=forwarded_ips,
        # Keep uvicorn's graceful drain inside the platform's pod termination grace period
        # so long polling calls can finish before the process is killed. Tune via the env var
        # to match your deployment's grace/preStop settings.
        timeout_graceful_shutdown=env_int("MCP_GRACEFUL_SHUTDOWN_SECONDS", 930),
    )
    server = uvicorn.Server(config)

    # Run the server
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()
