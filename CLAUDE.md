# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a production-ready MCP (Model Context Protocol) server for the [deAPI](https://deapi.ai) REST API — a DePIN AI inference service. It exposes all deAPI endpoints as MCP tools, enabling LLMs to perform audio transcription, image generation, OCR, video generation, text-to-speech, and more.

The OpenAPI 3.0 specification is available at https://docs.deapi.ai/.

## Development Commands

### Setup
- `uv pip install -e .` - Install dependencies (recommended)
- `uv pip install -e ".[dev]"` - Install with dev dependencies
- `pip install -e .` - Alternative install via pip

### Running
- `python -m deapi_mcp.server_remote` - Start the HTTP MCP server (localhost:8000)
- `MCP_HOST=0.0.0.0 MCP_PORT=8000 python -m deapi_mcp.server_remote` - Start for remote access

### Testing
- `pytest` - Run all tests
- `pytest tests/test_tools.py` - Run tool tests only
- `pytest -k "test_name"` - Run specific test

### Code Quality
- `black deapi_mcp/ tests/` - Format code
- `ruff check deapi_mcp/ tests/` - Lint code
- `mypy deapi_mcp` - Type-check (strict; CI runs ruff, black, mypy and pytest on Python 3.11-3.14)

## Architecture

### Server

The primary server is `deapi_mcp/server_remote.py` — a Streamable HTTP MCP server built with FastMCP. This is the only server entry point (stdio transport is not used).

### Authentication Flow

1. `DeapiAuthProvider` in `deapi_mcp/fastmcp_auth.py` handles OAuth 2.0 (Authorization Code + PKCE); `ApiKeyHeaderMiddleware` (outermost layer) turns `X-API-Key` into `Authorization: Bearer` when the latter is absent
2. Authenticated token is stored in `current_deapi_token` ContextVar (`deapi_mcp/auth.py`)
3. A plain key (not a JWT) is checked once against the API by `key_verifier.py`; a key the API refuses gets 401 at connect, and `/token` answers `invalid_client` for it. A 401 from deAPI on a real call marks the key refused, so a JWT carrying it is refused too (memory read, no probe)
4. Tools call `get_client()` from `deapi_mcp/deapi_client.py` which reads the token from the ContextVar
5. The client builds the deAPI SDK's `AsyncDeapiClient` for that token, which sends it as Bearer auth to the deAPI REST API

### Core Modules

- **`deapi_mcp/deapi_client.py`** - `DeapiClient`, the client of one tool call: the deAPI SDK's public `AsyncDeapiClient` (`client.sdk`) for the caller's token, over one shared connection pool and one shared `ModelCardCache` (`CARDS`). `submit()` sends a job with an SDK method (caller's webhook, or this server's own) and returns its id; `quote()` returns a price's fields; `call()` wraps any other SDK call; `request()` is the SDK's raw path for what it has no method for. Rate limits: one retry for a write, at most 5 s of Retry-After (longer fails at once)
- **`deapi_mcp/api_errors.py`** - `api_error()`: the one translation of the SDK's typed errors (401, 403 by reason, 410 retired model, 422 with every field, 429) into the `DeapiAPIError` text the tools return
- **`deapi_mcp/polling_manager.py`** - Smart adaptive polling for async job completion
- **`deapi_mcp/schemas.py`** - Pydantic models from the OpenAPI spec
- **`deapi_mcp/config.py`** - Configuration via environment variables (prefix: `DEAPI_`)
- **`deapi_mcp/middleware.py`** - The cards of the current call (`ensure_model_cache`, `get_cached_model`, read from the SDK's catalogue cache) and the middleware that enriches tool descriptions with available models
- **`deapi_mcp/request_limit.py`** - The size cap on `/mcp` request bodies (`DEAPI_MAX_REQUEST_MB`, default and maximum 4 MiB, the MCP library's own limit: inline base64 media up to about 3 MB, larger by URL; 413 at once for a declared `Content-Length` over it, else counted as the app reads the body, never read ahead of authentication); the outermost middleware
- **`deapi_mcp/key_verifier.py`** - Checks a plain API key (Bearer or OAuth `client_secret`) with one free `GET account/balance`; verdict cached under an HMAC of the key (valid 10 min, invalid 60 s, unknown 15 s), one probe per key at a time. Only a 401 rejects; 5xx, 429 and timeouts let the key through. Off with `DEAPI_VERIFY_API_KEYS=false`
- **`deapi_mcp/landing.py`** - The setup page at `GET /`: static HTML, inline CSS and one small inline script (copy buttons, hidden without it) allowed by their hashes in the CSP; endpoint from `PUBLIC_BASE_URL`, tool list from the registry (`list_tools(run_middleware=False)`). Keep client snippets in step with the clients' docs
- **`deapi_mcp/oauth_clients.py`** - Public OAuth clients: stateless DCR (`POST /register`; the `client_id` is HMAC-signed metadata) and Client ID Metadata Documents (fetched with `safe_fetch`, no redirects, 5 kB, cached 5 min). Every registration is public (`none`); extra grants are ignored. Redirect URIs match exactly; loopback `http` on any port, and the query may be left out (one that is sent must match)
- **`deapi_mcp/consent.py`** - The sign-in screen at `/authorize` for public clients: GET shows it, POST checks the key with deAPI and issues the code (key Fernet-encrypted in the code record). Signed request token between GET and POST, double-submit CSRF cookie, per-IP wrong-key limiter (Redis, in-memory fallback). The `deapi-mcp` client never sees it
- **`deapi_mcp/auth_code_store.py`** - Single-use OAuth authorization codes: Redis when `DEAPI_REDIS_HOST` is set (any replica can redeem a code), in-memory otherwise (single replica only)
- **`deapi_mcp/observability.py`** - Per-call outcome (`CallOutcome` on a ContextVar, `note_*` recorders, `classify`), the call id (`current_call_id`), the `CallObserver` hook (`set_observer`/`get_observer`; synchronous, no-op by default, every call guarded) and injectable no-op sinks; the core has no metrics dependency. `classify` labels a failed call from its most recent note; work whose failure the call survives runs inside `errors_tolerated()` (or calls `forget_api_error()` before a retry) so it never labels the call
- **`deapi_mcp/call_lifecycle.py`** - The middleware that owns a tool call: a fresh id on `current_call_id`, `begin_call`/`classify`/`end_call` and the observer notifications (`tool_started`/`tool_finished`); the only caller of those three
- **`deapi_mcp/outbound.py`** - The request hook (`OUTBOUND_HOOKS` in `deapi_client.py`) that adds `X-Request-Id` and `User-Agent: deapi-mcp/<version> deapi-sdk/<version>`, only for the API base URL's host and port
- **`deapi_mcp/server_remote.py`** - `register_core_tools(server)`, `create_app(server, *, metrics=None, job_registry=None, observer=None)` and `build_app()`; a deployment can import the core and inject a metrics overlay
- **`deapi_mcp/attribution.py`** - Install-source attribution values (`Attribution`, `current_attribution`), source/text cleaning, the signed `X-DeAPI-MCP-Attribution` header (`v1.<ts>.<payload>.<sig>`, HMAC-SHA256 bound to the request's Bearer) and the httpx hook that adds it only for Bearer requests to the API base URL's host and port. Needs `DEAPI_ATTRIBUTION_KEY` (>= 32 characters); unset = off
- **`deapi_mcp/attribution_store.py`** - State of attribution: the first client seen per user/source/User-Agent (`attr_client:*`, 7 days, never overwritten) and the once-an-hour report claim (`attr_conn:*`, 2 hours), in Redis under `DEAPI_REDIS_PREFIX` (short timeout, breaker) or in memory without a host
- **`deapi_mcp/attribution_middleware.py`** - Reads `?source=` (lower-cased, a rejected value logged) and `clientInfo`, sets the request's attribution and reports the connection in the background, for `initialize` only once the server accepted it (`POST mcp/connections`, 2 s, no retries, one WARNING a minute); a pass-through without the key, never fails a tool call
- **`deapi_mcp/webhooks.py`** - Internal completion webhooks: HMAC-verified receiver at `/webhooks/deapi`, `delivery_id` dedupe, and the job registry the poller waits on (`JobRegistry` protocol; default `JobCompletionRegistry` in process memory; replace it with `create_app(job_registry=...)`; code reads it through `get_job_registry()`, never a module global). Only mounted when `DEAPI_WEBHOOKS_INTERNAL` is set

### Tool Implementations (`deapi_mcp/tools/`)

Tools are organized by category:
- `audio.py` - Audio transcription (async and sync), TTS, and music generation (14 tools)
- `image.py` - Image generation, OCR, background removal, upscaling (10 tools)
- `video.py` - Video generation, image-to-video, audio-to-video, description, upscale (10 tools)
- `web.py` - Web search and page contents, synchronous (4 tools)
- `embedding.py` - Text embeddings (2 tools)
- `utility.py` - Balance, models, job status (3 tools)
- `account.py` - Account, usage, payments and API keys (9 tools). The three that create, change and delete keys act only with `DEAPI_KEY_MANAGEMENT_TOOLS=true` (then annotated destructive); off, they return the dashboard link and change nothing
- `prompt.py` - Prompt enhancement tools (2 tools, registered in `server_remote.py`)
- `_price_helpers.py` - Reads the model card for what the tools decide on top of the SDK's card defaults (music's pinned steps/guidance and format, a TTS model's mode)

### Key Patterns

- **Stateless**: Server never stores API tokens; they're passed per-request via HTTP headers
- **Stateless transport**: `stateless_http=True`: no `Mcp-Session-Id`, `GET /mcp` answers 405, any replica serves any request
- **Async polling**: `PollingManager` polls job status with type-specific strategies (audio: 1-5s, image: 2-8s, video: 5-30s)
- **Error handling**: `DeapiAPIError` for API errors; tools always return `{"success": bool, "error"?: str, "result_url"?: str, "job_id"?: str}`
- **Model cache**: the SDK's `ModelCardCache`, one per process (`deapi_client.CARDS`). Per account — accounts see different models, so each token has its own catalogue (keyed by an HMAC of the token, LRU-bounded to 256 accounts, TTL `DEAPI_MODEL_CACHE_TTL`, a failed fetch retried after 300 s). The SDK's card defaults, the tool descriptions and `get_available_models` all read it, so a tool call fetches the catalogue at most once and a warm call never. Tools that read a card themselves call `ensure_model_cache(model=model)`: a slug missing from the catalogue refetches it, at most once per 30 s
- **Long jobs**: one tool call waits at most `DEAPI_TOOL_MAX_WAIT` (45 s; many MCP clients drop a call at 60 s). A job still running then returns `success: true, done: false, job_id`, and `check_job_status(job_id, wait_seconds)` resumes the wait
- **Graceful drain**: on SIGTERM uvicorn lets in-flight tool calls finish for up to `MCP_GRACEFUL_SHUTDOWN_SECONDS` (930 s). `create_app()` disables sse-starlette's automatic drain on purpose, since every tool call answers as an SSE stream
- **Webhooks**: two independent features. Callers may pass `webhook_url`/`webhook_secret` to any generation tool (validated once in `DeapiClient.submit_job`); the API notifies *their* systems. Separately, with `DEAPI_WEBHOOKS_INTERNAL` the server registers itself and the poller waits on the callback instead of sleeping, polling only every `webhook_fallback_poll_interval` as a safety net. The API takes one webhook per job, so a caller's URL wins and that job polls normally. The callback is a wake-up signal only — the tool always makes one final `get_job_status()`, because the webhook payload carries `result_url` but not inline `result`
- **Card-driven defaults**: `steps`, `fps`, `frames`, `width`, `height` (and TTS voice/lang/format, music format/steps/guidance, an upscale's scale) have no fixed defaults in the tools — the API requires them and validates them against the model card, and no single number suits every model (Flux1schnell caps `steps` at 10, Ltxv fixes `fps` at 30, Ltx2 at 24). The tools leave them unset and the SDK's typed methods fill them from the card, for a job and its quote alike; nothing is guessed when the card is silent. `guidance` is sent only when the caller sets it. An image edit gets no width/height unless given (it keeps the source size)
- **Form booleans**: a multipart field is a string, and the API's form validation accepts only `"1"`/`"0"` for a boolean field — the SDK's typed methods render them; a hand-built form uses the SDK's `form_bool()`
- **Uploads**: the `prepare_*_upload*` helpers in `deapi_mcp/utils.py` fetch (public hosts only, within the media fetch caps) or decode an input; `sdk_file()` hands the result to an SDK method as `(filename, content, content_type)`

## New endpoints: SDK first

A new endpoint, a new field or a change in how the API behaves lands in the deAPI Python
SDK (`deapi-sdk`) first: its typed method, its card defaults, its error type. This server
then calls that SDK method and keeps only what is its own: polling with progress and the
webhook wake-up (`polling_manager`), handing back a job that is still running, the result
shape for the agent, the sign-in screens, tool descriptions and annotations.

- Only the SDK's public API (`from deapi_sdk import ...`, names in `deapi_sdk.__all__`);
  never a private module (`deapi_sdk._client`, ...), in code or in a test patch.
  `tests/test_sdk_public_api.py` checks it.
- No hard-coded API limits (lengths, sizes, counts, prices): the API's 422 says what it
  refused. Only trivial lower bounds, or a value the card pins (`min == max`).
- An endpoint, option or answer the SDK does not have yet goes through
  `client.request()` (the SDK's public raw path), with a `# TODO(sdk): <what is missing>`
  comment at the call. Remove it when the SDK method exists. (The account and key tools
  also use it, on purpose: they return the API's fields unchanged.)

## Adding New Tools

1. Check the OpenAPI spec at https://docs.deapi.ai/ for endpoint details, and the SDK for its method (add it there first, see above)
2. Add request/response schemas to `deapi_mcp/schemas.py` if needed
3. Create tool function in the appropriate file under `deapi_mcp/tools/`
4. Register in `register_core_tools()` in `deapi_mcp/server_remote.py` with `server.tool()(your_function)` — registration is call-style, NOT the `@mcp.tool()` decorator
5. Tool must:
   - NOT accept `deapi_api_token` parameter (handled by server auth)
   - Use `get_client()` to get the authenticated client, and call the SDK inside it: `client.submit(...)` for a job, `client.quote(...)` for a price, `async with client.call(...)` for anything else
   - Use `PollingManager` for async jobs
   - Return dict with `success`, `error` (if failed), `result_url`/`result`, `job_id`
6. Add tests in `tests/`, including a scenario in `tests/golden_harness.py` (regenerate with `GOLDEN_UPDATE=1`)
7. Update README.md with new tool documentation

## Configuration

Environment variables (prefix `DEAPI_`). An empty value counts as unset (the default
applies). Keep comments on their own line — never after a value, where `--env-file`-style
loaders keep them as part of it. Example-only values (hosts, URLs, secrets) stay commented out.

```bash
DEAPI_API_BASE_URL=https://api.deapi.ai
DEAPI_API_VERSION=v2
DEAPI_HTTP_TIMEOUT=30.0
DEAPI_MAX_RETRIES=3
# Media one tool call uploads, in MB (all its files): this server's own limit
DEAPI_MAX_UPLOAD_MB=75
# Largest media file fetched from a URL, by type, in MB: server limits
DEAPI_MAX_IMAGE_FETCH_MB=10
DEAPI_MAX_AUDIO_FETCH_MB=20
DEAPI_MAX_VIDEO_FETCH_MB=50
# Media fetches per caller at once, seconds to wait for a slot, seconds per fetch, and the
# slowest average speed (kB/s) a fetch may keep after its first 5 s
DEAPI_MAX_MEDIA_FETCHES_PER_CALLER=4
DEAPI_MEDIA_FETCH_SLOT_WAIT=10
DEAPI_MEDIA_FETCH_TIMEOUT=30
DEAPI_MEDIA_FETCH_MIN_KBPS=32
# Media fetches at once in the whole process, the memory (MB) they may reserve together (one
# caller at most an eighth of it, never less than the largest type cap), and the threads
# resolving media host names
DEAPI_MAX_MEDIA_FETCHES=64
DEAPI_MEDIA_FETCH_BUDGET_MB=256
DEAPI_MEDIA_DNS_THREADS=32
# Largest request body on /mcp, in MiB (at most 4): inline base64 media up to about 3 MB
DEAPI_MAX_REQUEST_MB=4

# Check plain API keys against deAPI at connect (deapi_mcp/key_verifier.py)
DEAPI_VERIFY_API_KEYS=true

# Let MCP create, change and delete API keys (off: those tools return the dashboard link)
DEAPI_KEY_MANAGEMENT_TOOLS=false

# OAuth for self-registering clients: DCR, CIMD and the sign-in screen (deapi_mcp/consent.py)
DEAPI_OAUTH_PUBLIC_CLIENTS=true
# Header with the real client IP from a trusted edge, e.g. CF-Connecting-IP (sign-in limiter)
# DEAPI_CLIENT_IP_HEADER=CF-Connecting-IP

# Per-job-type polling overrides
DEAPI_POLLING_AUDIO__INITIAL_DELAY=1.0
DEAPI_POLLING_AUDIO__MAX_DELAY=5.0
DEAPI_POLLING_AUDIO__TIMEOUT=300.0

# Internal completion webhooks (see deapi_mcp/webhooks.py). Off by default.
# Receiver URL must be reachable from api.deapi.ai; half-configured refuses to start.
DEAPI_WEBHOOKS_INTERNAL=false
# DEAPI_WEBHOOK_RECEIVER_URL=https://mcp.example.com/webhooks/deapi
# Secret the API signs callbacks with: 32-255 characters
# DEAPI_WEBHOOK_SECRET=
DEAPI_WEBHOOK_FALLBACK_POLL_INTERVAL=15.0

# OAuth authorization code store. Unset host = in-memory store, single replica only.
# DEAPI_REDIS_HOST=redis.example.com
DEAPI_REDIS_DB=0
DEAPI_REDIS_PREFIX=deapi_mcp_database_
DEAPI_REDIS_REQUIRED=false

# Seconds in-flight tool calls may finish after SIGTERM
MCP_GRACEFUL_SHUTDOWN_SECONDS=930
```

`.env.example` is the full list. Keep it, the README and `deapi_mcp/config.py` in step.

## Releasing

1. Bump the version in `pyproject.toml` and `server.json`, then run `uv lock`.
2. Add the release to `CHANGELOG.md`.
3. Merge to `main`, then tag `vX.Y.Z` (annotated) on the merge commit.
4. Pushing the tag runs `.github/workflows/publish-registry.yml`, which publishes `server.json`
   to the MCP Registry (it fails if the `server.json` version differs from the tag). Rerun it
   from the Actions tab on `main` if a publish needs repeating.

This repository is public. Commits, tests, fixtures and docs carry no infrastructure values
(real hosts, IPs, usernames, keys): use `example.com`-style placeholders. Security reports go
through the private channel in `SECURITY.md`, never public issues.

## Testing Notes

- pytest-asyncio in AUTO mode (no `@pytest.mark.asyncio` decorator needed)
- Fixtures in `tests/conftest.py`: `fake_api` (a fake deAPI on the HTTP layer, from `tests/golden_harness.py`: read what a tool sent with `fake_api.fields(path)` / `files(path)`), `mock_context`, `sample_*_response`
- Golden results: `tests/test_golden_tools.py` replays every tool against the fake deAPI and compares the requests sent and the result with `tests/fixtures/golden/tools.json`; after an intended change regenerate with `GOLDEN_UPDATE=1 pytest tests/test_golden_tools.py` and explain each difference
- The API key check is off in tests (autouse fixture in `conftest.py`) so made-up keys never reach the real API; `test_key_verifier.py` and `test_auth_matrix.py` turn it on against a fake API
- When patching imports, patch at the source module (`deapi_mcp.deapi_client.get_client`), not the consumer

## Important Notes

- The API field is **`guidance`**, not `guidance_scale`. `guidance_scale` is only the tools' own
  parameter name; a payload key of `guidance_scale` is silently dropped.
- `supports_guidance` is `False` on every model in the catalogue, so guidance has no effect today.
  Leave it unset and the model's `info.defaults` applies. Re-check this before assuming it still
  holds — the code must start honouring it the day a model ships with it enabled.
- An unknown field is accepted with `200` and silently discarded; only a bad value on a *known*
  field returns `422`. Verify new fields against the API's validation rules, not by observing a `200`.
- After every code change, run tests and linter before committing
