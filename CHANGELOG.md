# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/);
releases are git tags `vX.Y.Z`.

## 0.13.0

Every tool call gets an id, sent to the deAPI API as a header, and deployments get a hook to observe tool calls. Tools, parameters and results are unchanged.

### Added
- `deapi_mcp.observability.current_call_id`: the id of the running tool call (a random UUID, lower case).
- `CallObserver`, `set_observer()` and `get_observer()` in `deapi_mcp.observability`, and `create_app(observer=)`: a hook that sees each call's id, tool name, client, outcome and duration, the jobs it created and its waiting. It does nothing by default, runs synchronously and must return at once; an exception in it is ignored.
- `deapi_mcp.deapi_client.OUTBOUND_HOOKS`, the request hooks of the shared connection pool.
- `X-Request-Id` (the call id) and `User-Agent: deapi-mcp/<version> deapi-sdk/<version>` on requests to the host and port of `DEAPI_API_BASE_URL`, and to no other host.

### Fixed
- `video_description_price` accepts `platform='instagram'`. Instagram links, like TikTok links, cannot be quoted from the URL; quote them with `duration_seconds` and the platform.

### Changed
- The life of a call (`begin_call`, `classify`, `end_call`) is now run by a core middleware, so an overlay must stop calling `begin_call` itself: a nested one writes its notes to its own `CallOutcome`, so the observer would get `internal_error` for calls that failed.
- `report_connection` sends the same `User-Agent`.
- Transcription and video description tools list Instagram among the supported link sources.
- Image tool descriptions no longer name the retired `gpt-image-1.5`; the quality-tier example is `gpt-image-2.6`.
- `tests/fixtures/catalogue_slugs.json` refreshed from `/api/v2/models` (adds `FluidSpeechPro`, drops `gpt-image-1.5`).

## 0.12.1

Fixes to install-source attribution. Tools, parameters and results are unchanged.

### Fixed
- An `initialize` the server rejects (for example a `clientInfo` that is not a name and version) is no longer reported as a connection, and no longer replaces the client remembered for that user, source and User-Agent.

### Changed
- Requests without their own `clientInfo` take the first client that initialized for their user, source and User-Agent, not the latest one. The remembered client lasts 7 days from that first `initialize` and is not overwritten, so attribution no longer flips between two clients that share all three; both are counted as the first. The client version stays the one first seen for those 7 days. An `initialize` whose `clientInfo` has no usable name is still reported, but does not take the key.
- `?source=` is folded to lower case (ASCII only), so `?source=Raycast` counts as `raycast` instead of being ignored.
- A `?source=` that is still not accepted is logged as a WARNING, at most once a minute and apart from the other attribution warnings.

## 0.12.0

Optional install-source attribution: a deployment can tell which install link and which MCP client a connection came from. Off unless `DEAPI_ATTRIBUTION_KEY` is set; tools, parameters and results are unchanged.

### Added
- `DEAPI_ATTRIBUTION_KEY` (at least 32 characters; shorter refuses to start). Unset, nothing is signed or reported.
- A signed `X-DeAPI-MCP-Attribution` header (`v1.<timestamp>.<payload>.<signature>`; the payload is base64url JSON of the install source, client name and client version, the signature an HMAC-SHA256 bound to the request's own Bearer token), sent only to the host and port of `DEAPI_API_BASE_URL`, only on Bearer requests, only through the shared connection pool.
- The install source is read from `?source=` on the MCP URL (`^[a-z0-9_-]{1,32}$`), the client from `clientInfo` in `initialize` or, on protocol revisions that send it per request, from each request (control characters removed, cut to 64 and 32 characters).
- A background connection report, `POST /api/<version>/mcp/connections`, at most once per user, source and client per hour per pod and across pods through Redis. 2 s timeout, no retries, at most one WARNING a minute on failure; it never slows or fails a tool call.
- Redis keys under `DEAPI_REDIS_PREFIX`: `attr_client:*` (7 days) and `attr_conn:*` (2 hours); in-memory fallback without `DEAPI_REDIS_HOST`.

## 0.11.0

Every tool now has a title and explicit annotations, which MCP clients and directories use to
decide how to present a tool and whether to ask before calling it. Tool names, parameters,
results and prices are unchanged; only what `tools/list` returns changes.

### Changed
- Every tool has a title (for example "Generate video", "Price: OCR", "Check balance"), which
  clients can show instead of the function name.
- Every tool sets `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`:
  - price quotes, `get_balance`, `get_available_models`, `check_job_status` and the account
    reads are read-only, not destructive and idempotent;
  - tools that run a job are not read-only (each call is billed and creates a new result), not
    destructive (nothing that exists is changed) and not idempotent (two calls run and bill two
    jobs);
  - `openWorldHint` is true for `web_search` and for every tool that takes a URL: a file or
    page the API fetches, or a `webhook_url` it posts the result to. Tools confined to the
    account, its jobs and the model catalogue set it to false;
  - the API key tools keep their read-only and destructive hints (destructive only with
    `DEAPI_KEY_MANAGEMENT_TOOLS` on) and now set `openWorldHint` to false.
- Clients that decide from these hints whether to ask before a call may stop asking for price
  quotes and lookups, and treat the job tools as actions that write.

## 0.10.0

The server now talks to deAPI only through the deAPI Python SDK's public API (`deapi-sdk` 0.8),
answers rate limits within the tool call, words the API's refusals so an agent can act on them,
and no longer publishes API limits of its own. Tool names and annotations are unchanged;
parameter and result changes are listed below.

### Fixed
- A rate-limited (429) call no longer outlasts the tool call. Before, a 429 was retried after a
  `Retry-After` of up to 60 s on each of `DEAPI_MAX_RETRIES` retries, so one job submission could
  wait about three minutes: past `DEAPI_TOOL_MAX_WAIT` and the call timeout of many MCP clients.
  The job could then be created after the client gave up, and a retry by the agent paid twice.
  Now a 429 is retried only when its `Retry-After` is at most 5 s, and a write (job submission,
  price quote, key change) at most once; reads keep `DEAPI_MAX_RETRIES`. A longer `Retry-After`
  is reported at once. Either way the result says how long to wait (from `Retry-After`) and, for
  a write, that nothing was processed or charged.
- A 429 while waiting for a job that was already submitted no longer ends the call as a failure,
  which could lead an agent to submit the paid job again. The tool answers as for a job still
  running (`success: true`, `done: false`, `job_id`, and the `check_job_status` call to make),
  with `rate_limited: true` and how long to wait from `Retry-After`. `check_job_status` answers a
  429 the same way. Other errors while waiting keep their handling.
- A request naming a retired model (410 `model_retired`) now says which model, the date it was
  retired and the model to use instead, from the API's response, rather than a bare API error.
- A 403 is told apart by the API's code: a key whose IP allowlist does not include this server, a
  key whose role needs ADMIN (`insufficient_permissions`), and a suspended account (the API's
  JSON 403 without a code; a 403 page from a proxy in between keeps its own text). Before, every
  403 from the account tools read "needs an ADMIN key".
- Job ids are validated before any request: `check_job_status` (and the job poller) accept only a
  plain id (letters, digits, `-`, `_`, as the generation tools return them) and refuse anything
  else, such as `.` or `..`, as an input error, so an id can only ever name a job.
- A caller token made only of whitespace is treated as no token, the same as a missing one.
- Text taken from an API error into a tool's error is bounded: the API's message with its field
  errors at most 2000 characters (the SDK's bound), a code or a model name at most 200, cut
  with an ellipsis.
- The server's log keeps request URLs and response content out: the HTTP client's loggers
  (`httpx`, `httpcore`), `sse_starlette` and the MCP library's SSE transport log at WARNING, also
  when a deployment builds the app with `create_app()` and its own logging configuration (a
  stricter level it sets is kept). The server's own log lines are unchanged.

### Changed
- Synchronous (fast) transcription is now available to all accounts; the limited-availability
  notes were removed from the README and the `audio_transcription_sync` and
  `audio_transcription_sync_price` descriptions. A 404 / 422 on `model` is still reported with a
  pointer to `audio_transcription`, now saying that synchronous transcription is not available
  for this request rather than for the account.
- Every tool calls the SDK's typed method for its endpoint (`images.generate`,
  `video.animate`, `audio.synthesize`, `transcription.create`, `web.search`, ... and their
  `*_price` quotes). Unset card-driven parameters (`width`, `height`, `steps`, `frames`, `fps`,
  the TTS voice of the requested language, music format, steps and guidance, an upscale's
  `scale`) are filled by the SDK from the model card, for a job and its quote alike. Nothing is
  guessed when the card is silent: the quotes no longer send a fixed 512x512, 4 steps or
  guidance 0, and speech no longer falls back to en-us / mp3 / 1.0 / 24000.
- One model catalogue cache for the process (the SDK's `ModelCardCache`, per account, the 256
  most recently used accounts, TTL `DEAPI_MODEL_CACHE_TTL`): card defaults, tool descriptions and `get_available_models` share it,
  so a tool call fetches the catalogue at most once, and not at all while it is fresh.
- Refusals are worded from the SDK's typed errors (401, 403 by reason, 410 retired model, 422
  with every field error, 429), in one place.
- The tools no longer publish or enforce API limits of their own. These bounds are gone from the
  tool schemas, so the API (and the model card) decides: `text_to_music` and
  `text_to_music_price` `duration` (was 10-600 s, which no model allows in full),
  `inference_steps`, `guidance_scale` and `bpm` ceilings; `speed` floor on the TTS tools (now
  only above 0); `lang` length on the transcription tools; `width`/`height` ceilings on the
  image and video price tools; `scale` ceiling on `video_upscale`; the 3-character minimum of
  the prompt booster's prompts; the `name`, `spend_limit`, `ip_whitelist` and page `limit`
  ceilings on the account tools. Only sanity floors (`>= 0`, `>= 1`, `> 0`) and this server's
  own cap on media list length remain. Out-of-range values come back as the API's 422.
- Tool descriptions quote no limits, sizes or price multipliers; they point to the model list
  (`get_available_models`) instead. A caller's `webhook_url` and `webhook_secret` are no longer
  checked for length here (the https and secret-needs-URL rules stay); the API's 422 says why.
- Media fetched from a URL is bounded by this server's own memory guards, configurable and not
  the API's limits: one fetched file at most `DEAPI_MAX_IMAGE_FETCH_MB` (10),
  `DEAPI_MAX_AUDIO_FETCH_MB` (20) or `DEAPI_MAX_VIDEO_FETCH_MB` (50), each never above
  `DEAPI_MAX_UPLOAD_MB`. Each caller (API key) runs at most `DEAPI_MAX_MEDIA_FETCHES_PER_CALLER`
  (4) media fetches at once; another waits at most `DEAPI_MEDIA_FETCH_SLOT_WAIT` (10 s) for a slot
  and is then refused with "try again shortly", so no caller can hold up another's. The whole
  process runs at most `DEAPI_MAX_MEDIA_FETCHES` (64) at once, and all its fetches together
  reserve at most `DEAPI_MEDIA_FETCH_BUDGET_MB` (256 MB; each reserves its type's cap before it
  starts, lowered to the response's declared size once it is known, and a cap above the budget
  is clamped to it), each with the same bounded wait. One caller may hold at most an eighth of
  that budget, never less than the largest type cap (50 MB with the defaults); beyond it, that
  caller's own fetches wait and then get the per-key "too many media downloads" error. Media
  host names are resolved on a thread pool of their own (`DEAPI_MEDIA_DNS_THREADS`, 32), so a
  slow name server holds up only media fetches. Each caller has at most one lookup running at a
  time, and a lookup still running after its fetch was stopped keeps its caller's slot and
  lookup until it returns. One fetch
  takes at most `DEAPI_MEDIA_FETCH_TIMEOUT` (30 s), and one whose average speed stays below
  `DEAPI_MEDIA_FETCH_MIN_KBPS` (32 kB/s) after its first 5 seconds is stopped. A media URL with
  an internationalised host name is fetched (its name is sent in IDNA form), and any malformed
  media URL is reported as the usual input error.
- Request bodies on `/mcp` are capped by one setting, `DEAPI_MAX_REQUEST_MB` (MiB, default and
  maximum 4, the limit the MCP library under this server already applied): a larger declared
  size is refused with 413 at once, and a body is otherwise counted as it is read and refused as
  soon as it passes the cap. Nothing is read ahead of authentication. A body stopped at the cap
  is answered with 413 and leaves no error traceback in the server log. Media sent inline (data
  URIs, base64) travel in that body, so about 3 MB of media fit in one request, as before;
  larger files go by URL (up to 10 MB per image, 20 MB per audio file, 50 MB per video, 75 MB
  per call).
- Some requests are encoded differently, same fields: `text_to_video`, URL transcriptions,
  `text_to_music` without a reference file and several quotes are sent as JSON; the prompt
  booster and the fast transcription quote as multipart; `image_to_video` reference files as
  numbered parts (`ref_images[0]`, ...), in the same order. Uploads carry the content type this
  server detected.
- `guidance` is sent on a generation only when the caller sets it (no current model takes it;
  the card's default applies).
- Speech: outside `custom_voice` mode no voice is sent unless the caller gives one (the API
  needs a voice only there: a clone takes `ref_audio`, a design takes `instruct`); the job and
  its quote send the same fields.
- `video_upscale` and its quote: an unset `scale` is the card's default factor, else the
  smallest of the range. A `scale` given for a fixed-factor model is no longer refused here; the
  API's 422 says why.
- `audio_transcription_sync`: an empty, null or missing transcript is an empty result
  (`success: true`, `result: ""`) instead of "The API answered without a transcript."

### Added
- `text_to_music_price` takes `audio_format`, so the quote is checked against the format the job
  will use.
- `CLAUDE.md`: "New endpoints: SDK first". New endpoints and API behaviour changes land in the
  SDK first; this server then calls the SDK method. The raw `client.request()` path only for
  what the SDK lacks, marked `TODO(sdk)`.
- Golden results: every tool's requests and result, replayed against a fake deAPI
  (`tests/test_golden_tools.py`).

### Removed
- From the Python API of the package: `DeapiClient.submit_job`, `calculate_price`, `post_sync`,
  `get_balance`, `_request` (use `submit`, `quote`, `call` or `request`); the server's own model
  cache and its pagination; `resolve_generation_params`; `ensure_model_cache(ttl=)` and
  `ModelEnrichmentMiddleware(ttl=)`.

### Dependencies
- `deapi-sdk>=0.8,<0.9`, used only through its public API (no private SDK modules).

## 0.9.0

### Added
- `audio_transcription_sync` and `audio_transcription_sync_price`: fast transcription for short
  audio clips (`POST /api/v2/audio/transcriptions/sync`; currently up to 60 s, see the
  [deAPI docs](https://docs.deapi.ai)). For voice notes, commands, short clips; for anything
  longer use the regular transcription, `audio_transcription`. The transcript, the detected
  language, the billed duration and the price come back in the response, with segment or word
  timestamps on request; there is no job to poll. The limits are the API's and are not checked
  or quoted by the tools: a refusal of the audio comes back with the API's own message, which
  states the current limit, and a pointer to `audio_transcription`. Synchronous transcription is in limited
  availability; accounts without access get a 404 or a 422 on `model`, which the tools report
  as not available for the account.
- `web_search`, `web_search_price`, `web_contents` and `web_contents_price`: search the live web
  (`POST /api/v2/web/search`) and read known pages (`POST /api/v2/web/contents`), with each
  page's text, the passages relevant to a question or a summary in the same call. Both are
  synchronous, and their price endpoints are free. A page that cannot be read comes back with
  its `status` and, when the API gives one, a `reason` such as `fetch_failed`; such pages are
  also listed under `not_read` and are not charged. Web search is in limited availability;
  accounts without access get a 404, which the tools report as not available for the account.
  Limits and prices are the API's: the tools neither check nor quote them.
- The tool count is 54 (README, `server.json`).

### Fixed
- Audio given as a data URI of type `audio/mp4`, `audio/x-m4a`, `audio/x-wav`, `video/webm` or
  `video/mp4`, or with a parameter such as `;codecs=opus` (browser voice notes), is uploaded as
  that file. Before, it was decoded as bare base64 and uploaded as garbage. A data URI of any
  other type is refused with the list of supported types. Audio URLs served as MP4/M4A keep
  their type too. This applies to every tool that takes audio.

## 0.8.2

### Changed
- `server.json` no longer declares an `Authorization` header: the remote is the URL alone
  (`https://mcp.deapi.ai/mcp?source=mcp-registry`). With the header required, goose asked for
  a key and never offered the sign-in window, and VS Code prompted for a key before falling
  back to OAuth. Clients that import the MCP Registry now sign in with OAuth, as they discover
  it from the server. An API key still works when set by hand (`Authorization: Bearer` or
  `X-API-Key`; see the README).
- The `ts_level` and `diarize` help no longer names `WhisperLargeV3`, which deAPI has
  retired: it says what a model must list in the model list instead. The default
  transcription model stays `WhisperLargeV3Ct2`. Tests follow the current models.

### Documentation
- README, AUTH.md and DEPLOYMENT.md lead with the sign-in window for Claude; the
  `claude_desktop_config.json` examples are gone (Claude Desktop takes remote servers from
  Connectors only), and so are the Heroku steps, which never produced a working process.
- The tool count is 48 (README, `server.json`). The OAuth metadata example in AUTH.md matches
  what the server returns, and the key check's 10-minute verdict for a key refused on a real
  call is documented.
- `.env.example`: `PUBLIC_BASE_URL` is required behind a proxy, and `DEAPI_JWT_SECRET_KEY` is
  required off loopback (the server refuses to start without it there).
- README: reads are retried up to 3 times (4 attempts), and `enhance_prompt` is on the video
  tools too.

## 0.8.1

### Changed
- Tool descriptions name current models: `LightOnOcr_3_4B_Q8` for OCR (instead of the
  retired `Nanonets_Ocr_S_F16`), `Ltx2_5_22B_Dist_INT8` for video and
  `AceStep_1_5_XL_Turbo_INT8` for music. The catalogue snapshot used by
  `test_description_slugs` is refreshed (2026-11-24).
- The remote URL in `server.json` is `https://mcp.deapi.ai/mcp?source=mcp-registry`, so
  sessions started from MCP Registry imports can be counted.
- `server.json` declares the key as an `Authorization` header instead of the OAuth
  `oauth_client_id` / `oauth_client_secret` URL variables. Clients that import the MCP Registry
  (goose among them) skip remote servers with `variables`; a secret header is what they read.
  OAuth sign-in is unchanged: clients still discover it from the server.

## 0.8.0

### Added
- Account and API key tools (`deapi_mcp/tools/account.py`): `get_account`,
  `get_account_usage`, `list_payments`, `list_api_keys`, `get_api_key` and
  `get_api_key_usage` read, marked read-only. They need an ADMIN key, except a key's own
  details and usage; an API-role key gets a message with the dashboard link.
- `create_api_key`, `update_api_key` and `delete_api_key`, behind
  `DEAPI_KEY_MANAGEMENT_TOOLS` (default `false`). Off, they change nothing and answer with
  the dashboard link (marked read-only, so clients do not ask first). On, they act and are
  marked destructive, so clients ask the user before each call. A created key's secret is
  returned once, in the tool result.
- The sign-in screen shows the application's picture for well-known clients (Claude,
  ChatGPT, VS Code, GitHub Copilot, Zed, Raycast, Goose, Cursor) identified by their metadata
  document: its `logo_uri` when that is on the client's own site (or a logo host known for
  it, such as ChatGPT's), else the favicon of its host. The server fetches it (public
  addresses only, no redirects, 160 kB, 1.5 s), keeps only PNG, ICO, GIF, JPEG or WebP
  (never SVG), and puts it into the page as a `data:` URI, so the browser loads nothing
  from elsewhere. Cached a day. Every other client, and every self-registered one, keeps a
  letter: whoever runs a host decides what its favicon shows, so a picture is shown only
  where it cannot be someone else's.
- deAPI's icon: served at `/favicon.ico` and `/icon-{32,64,128}.png`, linked from the setup
  page and the sign-in screen, and announced in the MCP `serverInfo` (`icons`, `websiteUrl`)
  for clients that show a connector's picture.

### Changed
- The links on the sign-in screen (API keys page, docs, logo) open in a new tab, so
  getting a key never leaves the sign-in under way.
- The setup page gives each client its choices side by side: the deAPI sign-in window
  (recommended: the key never goes into a config file) and the key in a header, with the
  commands for each (`claude mcp add --scope user`, `codex mcp login`, `gemini mcp add`,
  `/mcp auth`, VS Code's MCP: Add Server). It also says that key management is off on this
  server, and why.

## 0.7.3

Connecting from more clients. Each popular MCP client's own registration or metadata
document, and the requests it sends, was run through the whole sign-in flow; these are the
fixes that run turned up.

### Fixed
- ChatGPT can connect with the sign-in window. Its client metadata document prefers
  `private_key_jwt` and lists `none` among its supported methods; a document is now
  accepted when it allows `none` either way. A token request that carries only a
  `private_key_jwt` assertion and no `client_id` is matched to the client named in the
  assertion (not verified: PKCE and the redirect bind the code).
- Dynamic registration accepts any requested token endpoint auth method and registers the
  client as public (`none`), which the response says (RFC 7591 §3.2.1). LibreChat and Open
  WebUI ask for `client_secret_post` and were refused.
- Up to 16 redirect URIs per client (was 5), 2,048 characters in all: the Gemini app
  registers six, Raycast lists eight. `raycast:` is a known native scheme.
- VS Code in remote or web mode (and any client whose callback redirects again, such as a
  desktop deep link) could not finish the sign-in in Chromium browsers: the sign-in page's
  CSP `form-action` was applied to the second redirect too. The page no longer sets
  `form-action`; it still loads nothing and runs no script.
- A loopback redirect may leave out its registered query and takes an empty path as `/`
  (Continue registers `http://localhost:3000/?state=...` and then sends
  `http://localhost:3000`). A query that is sent must be the registered one, and a `#`
  anywhere in a redirect URI is refused, so no `code` of someone else's can be slipped in.
- CORS on the discovery documents, `/register` and `/token` (any origin, no credentials),
  for clients that run in a browser such as MCP Inspector.
- A client name may end with exactly `(deapi)` or `(deapi mcp)` after its own name, so
  `Claude Code (deapi)` keeps its name instead of becoming "Unnamed application". Any other
  mention of deAPI still replaces the name.
- `Authorization: Basic` with an `https` client ID that was not URL-encoded is read
  correctly; an empty `Authorization` header no longer hides an `X-API-Key`.

- Without `PUBLIC_BASE_URL`, the setup page uses the request's Host only when it is a plain
  host and port; otherwise it shows a placeholder, so no `;` or `$(...)` can end up in the
  commands people copy from it. Set `PUBLIC_BASE_URL` in production.

### Added
- The setup page has copy buttons for the endpoint, the client ID, the headers and every
  snippet. One small inline script, allowed by its hash in the CSP, shows them; without
  JavaScript they stay hidden and each value is still selected with one click.

## 0.7.2

### Fixed
- Claude (claude.ai and Claude Desktop) can connect with the sign-in window. Its client
  metadata document, and its dynamic registration, list a JWT-bearer grant besides
  `authorization_code` and `refresh_token`, and the server refused any client that listed a
  grant it does not offer, so both ways ended on "This application is not registered". A
  client must now list `authorization_code` (and the `code` response type); other grants and
  response types are ignored, and only the code flow and refresh are ever honoured.

## 0.7.1

Security hardening after a review of 0.7.0. No known exploit; nothing changes for a client
that worked before, except that media uploads now stop at deAPI's own limits.

### Security
- A client ID metadata document (or a media URL) served compressed could make the server
  inflate far more than the size cap, since the body was decompressed a network chunk at a
  time before the cap was checked. Fetched bodies are now read raw: `Accept-Encoding:
  identity` is sent and a compressed answer is refused, never inflated.
- A media fetch has an overall deadline (four times the per-read timeout), so a server that
  trickles bytes cannot hold it open; proxy settings from the environment are ignored, so
  the connection always goes to the address that was checked; IPv6 site-local addresses and
  IPv4 addresses wrapped in 6to4 or Teredo are judged like the address inside.
- Media uploads stop at deAPI's limits: an image at 10 MB, audio at 20 MB, video at 50 MB,
  and one tool call's files together at `DEAPI_MAX_UPLOAD_MB` (new, default 75, deAPI's own
  request cap; it also caps each file). List parameters (`images`, `ref_images`,
  `ref_videos`, `ref_audios`) take at most 16 entries. Before, one call could make the
  server hold several hundred megabytes.
- The authorization codes of the sign-in screen are kept apart from those of the
  pre-registered client, each with a cap of 10,000 (was one shared cap of 1,000). Anyone can
  have a pre-registered code issued, so a flood of them could push out a code a person had
  just signed in for.
- A redirect URI's host must be a plain DNS name (ASCII, an IDN in `xn--` form) or an IP
  literal, without user info; the same holds for a metadata document's host. A `;` in the
  host could add a directive to the sign-in page's CSP header, and a host outside Latin-1
  failed with a 500. Look-alike hosts in other scripts cannot appear on the sign-in screen.
  An IPv6 zone (`%...`) is refused too. A dynamically registered `client_id` issued by 0.7.0
  with a redirect URI these rules now refuse stops working; that client registers again.
- Wrong-key limit on the sign-in screen: an attempt is counted before the key is checked and
  given back when the key is good, so concurrent attempts no longer get past the limit; an
  IPv6 address counts as its /64. The sign-in screen has key-check slots of its own, so a
  flood of keys on `/token` or `/mcp` cannot make it answer "could not be checked".
- Metadata documents: one fetch per `client_id` at a time (everyone signing in with that
  client meanwhile shares it), and at most 4 at once for one site (waiting up to 2 seconds
  for a slot), so one party's slow hosts cannot take every fetch slot.
- Only requests to `/mcp` have their bearer token checked with deAPI. Authentication runs on
  every route, so a token sent elsewhere (a metrics scraper's, for example) used to be sent
  to deAPI as if it were an API key.
- The shared HTTP client keeps no cookies. It serves every user's requests, so a cookie set
  on one user's response would have been sent with the next user's.
- A key that is not printable ASCII is refused without a check (it was let through with a
  token, because the check itself failed).
- A sign-in code is refused at `/token` when deAPI has refused its key since it was issued.
- `check_job_status` sends the job id as one path segment (`../`, `?` and `#` are escaped).
- A status read that fails (a 404 for another account's job id, an API error) no longer stops
  the internal webhook from waking the call that is waiting on that job.
- Two log lines quote the client's `response_type` and `code_challenge_method` with `repr`,
  so they cannot forge a log line. A failure to create tokens no longer returns its error
  message to the client, and an unexpected error while verifying a token logs only its type.
- `DEAPI_WEBHOOK_SECRET` is a `SecretStr`: it no longer appears in a `repr` of the settings.
  Read it with `config.secret_value()`.
- A warning at startup when `DEAPI_JWT_SECRET_KEY` is shorter than 32 characters or an
  example value.

### Upgrade notes
- Sign-in codes move to their own Redis keys (`<prefix>signin_oauth_code:*`). During a
  rolling upgrade from 0.7.0, a sign-in finished on one version and redeemed on the other
  fails with `invalid_grant`; the client signs in again. Codes live 10 minutes.
- A media URL whose server sends the body compressed (for example an object stored with
  `Content-Encoding: gzip`) is refused instead of inflated.
- Redirect hosts with an underscore are refused: a CSP host source cannot name them, so the
  sign-in form could never have redirected there anyway.

## 0.7.0

### Added
- A plain deAPI API key is checked against the API before it is accepted
  (`deapi_mcp/key_verifier.py`). Until now any string that was not a JWT passed as a bearer
  token: `initialize` and `tools/list` succeeded and every tool call then failed with
  `success: false` and "Unauthenticated.", which gave a client no reason to ask the user for
  a new key. Now:
  - `Authorization: Bearer <key>` with a key the API refuses gets `401`
    (`WWW-Authenticate: Bearer error="invalid_token"`), already at `initialize`;
  - `POST /token` answers `401 invalid_client` when the `client_secret` (the key) is refused,
    for both the `authorization_code` and `client_credentials` grants.

  The check is one free `GET /api/v2/account/balance` with the key. The verdict is cached
  under an HMAC of the key (accepted 10 minutes, refused 60 seconds, at most 10,000 keys) and
  concurrent requests with one key share a single check. Only a `401` refuses a key: when the
  API is down, slow (5-second limit) or rate-limiting, the key is let through as before. JWTs,
  refresh tokens and the OAuth flow with a valid key are unchanged.
- `DEAPI_VERIFY_API_KEYS` (default `true`) turns the check off.
- Authentication failures report the new reason `invalid_key` to the auth-rejected sink
  (`observability.set_auth_rejected_sink`).
- The key is also accepted in an `X-API-Key` header, for clients that let a user set one named
  header. It goes through the same checks as `Authorization: Bearer`, which wins when a request
  carries both. A key in the URL is still never read.
- `GET /` serves a setup page: the endpoint, where to get a key, a section per client (Claude,
  ChatGPT, Claude Code, Cursor, VS Code, Codex CLI, Gemini CLI, any other client), a way to check the
  connection and the tool list, generated from the server's own registry. One static document
  with no script and no external resource, under a strict Content-Security-Policy. It follows
  the deapi.ai look (dark, amber accents, the deAPI logo inline as SVG).

- OAuth for clients that register themselves: hosted connectors and apps no longer need a
  Client ID and Secret typed in by hand.
  - `POST /register` (RFC 7591 dynamic client registration) for public clients. The returned
    `client_id` is the registration itself, signed with a key derived from
    `DEAPI_JWT_SECRET_KEY`, so nothing is stored and any replica can verify it.
  - Client ID Metadata Documents: an `https` `client_id` is fetched (public addresses only, no
    redirects, 5 kB, cached 5 minutes) and its `redirect_uris` and name are used.
  - A deAPI sign-in screen at `/authorize` for these clients: it names the application and
    where the browser will return, warns about unverified applications and apps on this
    computer, and asks for an API key, which is checked with deAPI before a code is issued.
    Signed authorization request, CSRF cookie, a limit on wrong keys per client IP (shared
    through Redis), no script, no framing, nothing cached.
  - Public clients use PKCE without a secret; their codes and refresh tokens are bound to the
    `client_id` they were issued to. Redirect URIs must match a registered one exactly
    (loopback `http` on any port, RFC 8252).
  - Authorization responses carry `iss` (RFC 9207), and a `resource` (RFC 8707) that names
    another server is refused with `invalid_target`.
  - `DEAPI_OAUTH_PUBLIC_CLIENTS` (default `true`) turns all of this off.
  - `DEAPI_CLIENT_IP_HEADER` names a header with the real client address from a trusted edge
    (e.g. `CF-Connecting-IP`), for the wrong-key limit.
- A `401` from deAPI on a real call (a key revoked or deleted after sign-in) ends the session:
  the client's next request is refused with `401 invalid_token`, its refresh with
  `invalid_grant`, so it signs in again. The tool result says what happened.

### Changed
- Published on PyPI as `deapi-mcp` (`pip install deapi-mcp`, `uvx deapi-mcp`). A GitHub Release
  (tag `vX.Y.Z`) builds and uploads it with PyPI trusted publishing; the sdist ships only the
  package and its docs.
- The deAPI SDK comes from PyPI (`deapi-sdk>=0.6.1,<0.7`) instead of a GitHub tag tarball.
- A `401 invalid_token` on `/mcp` now says how to fix it: check the deAPI API key, or sign in
  again with OAuth. FastMCP's own text told clients to re-register, which this server does not
  support. Status, error code and `resource_metadata` are unchanged.
- OAuth stays a pre-registered client (`client_id=deapi-mcp`, the API key as `client_secret`),
  now tightened where it fell short of the spec:
  - `POST /token` accepts `client_secret_basic`, which the metadata already advertised but the
    endpoint ignored. A failed Basic authentication gets the `WWW-Authenticate: Basic` challenge.
  - Every `/token` answer carries `Cache-Control: no-store` (RFC 6749 §5.1).
  - A refresh whose key deAPI now refuses (revoked or rotated) gets `invalid_grant`, so the
    client signs in again instead of minting access tokens no tool call can use. An API outage
    still lets the refresh through.
  - `/authorize` accepts Cursor's documented callback `cursor://anysphere.cursor-mcp/oauth/callback`
    as an exact string (RFC 8252 private-use scheme); any other non-http(s) callback is refused
    as before.
  - `/authorize` checks that `code_challenge` is a well-formed S256 value (43 base64url
    characters), not only that one is present.
  - `service_documentation` in the authorization server metadata points to the MCP server docs.

  Nothing is removed: tokens issued by 0.6.x stay valid, and the `deapi-mcp` flow works as
  before (no sign-in screen).

### Fixed
- README: Claude Desktop takes remote servers from Connectors; the `claude_desktop_config.json`
  example with a URL and headers, which Claude Desktop does not read for remote servers, is gone.

## 0.6.3

### Fixed
- The links to the deAPI API key page (README, `AUTH.md` and the `server.json` key description
  shown in the MCP Registry) pointed to a page that does not exist. They now go to
  https://app.deapi.ai/settings/api-keys.

## 0.6.2

### Changed
- Every transcription tool and its price tool (`audio_transcription`, `audio_url_transcription`,
  `video_file_transcription`, `video_url_transcription`) defaults to `WhisperLargeV3Ct2` instead
  of `WhisperLargeV3`. WhisperLargeV3 ignores `lang`; Ct2 costs the same, honours `lang`,
  returns segments and supports `diarize` and word timestamps.
- `lang` now tells the agent to set it whenever the language is known (auto-detection can pick
  the wrong one) and warns that it forces the output language, so a wrong code returns a
  translation instead of a transcript.
- `server.json`: the API key placeholder shows the current format `sk-dp-<id>-<secret>`
  (`<id>|<secret>` keys keep working), and the description fits the registry's 100-character
  limit and names video description and music.
- README lists TikTok among the `video_url_transcription` sources.

## 0.6.1

### Fixed
- A tool call whose wait ran to the end of its budget gave up without reading the job status
  again. With completion webhooks on and a callback that never arrived, the wait on that callback
  could take the whole budget, so a job that had long finished came back as still running
  (`done: false`). The last wait is now always followed by one more status read.

### Changed
- `DEAPI_WEBHOOK_FALLBACK_POLL_INTERVAL` defaults to 15 s (was 45 s, the same as
  `DEAPI_TOOL_MAX_WAIT`). A callback that does not arrive now costs at most about 15 s.

## 0.6.0

### Added
- Pluggable job registry for completion webhooks: `create_app(server, job_registry=...)` takes any
  implementation of `deapi_mcp.webhooks.JobRegistry`, so replicas that share one receiver URL can
  relay callbacks to each other. Its `start`/`stop` run with the app's lifespan while webhooks
  are on. The default stays in process memory.
- Webhook deliveries are deduplicated on `delivery_id`: a replayed delivery is acknowledged and
  wakes nobody.

### Changed
- `JobCompletionRegistry.signal` is a coroutine; the synchronous local wake-up is `wake`.
- The module-level `deapi_mcp.webhooks.registry` is gone: use `get_job_registry()` /
  `set_job_registry()`.
- The receiver answers `400` when `job_request_id` is not a non-empty string. A registry failure
  is logged and the callback acknowledged; the job completes on the fallback poll.

## 0.5.2

### Added
- `deapi_mcp.__version__`. The server reports its version in the MCP `serverInfo`.
- `py.typed`: type checkers now use the package's annotations.
- `CHANGELOG.md` and `SECURITY.md` (how to report a vulnerability privately).

### Changed
- Default Redis databases are now `0` for OAuth codes (`DEAPI_REDIS_DB`) and `1` for a metrics
  overlay (`DEAPI_METRICS_REDIS_DB`). If you relied on the previous defaults, set both explicitly.

### Removed
- The `DEAPI_RETRY_BACKOFF_FACTOR` setting. Nothing read it since retries moved to the deAPI SDK.
  An existing value is ignored.

### Docs
- `.env.example` lists the embedding and default polling settings and the settings an optional
  metrics overlay can use (`DEAPI_METRICS_*`).
- README: polling table covers every job type; `PUBLIC_BASE_URL` and `FORWARDED_ALLOW_IPS` in
  the configuration block.
- DEPLOYMENT.md: set `PUBLIC_BASE_URL` behind a reverse proxy, or OAuth discovery fails.

## 0.5.1

### Changed
- Polling status is sent as MCP progress notifications instead of log notifications.
- A blank `DEAPI_*` value means the default.
- deapi-sdk 0.5.2.

### Fixed
- `/token` answers `503` with `Retry-After` when the code store is unreachable.
- The authorization code store takes the time from Redis, not from the application clock.
- The code index TTL can only grow.
- A corrupt stored code counts as an unknown code (`invalid_grant`) instead of a `500`.
- A call's outcome is labelled by the note that ended it. Tolerated catalogue errors and retried
  status errors no longer change it.

## 0.5.0

### Breaking
- The import package is `deapi_mcp` (was `src`). Run the server with
  `python -m deapi_mcp.server_remote`.
- Python 3.11 is the minimum.
- `video_replace` and `video_remove_background` (and their price tools) are removed. The API no
  longer offers them.

### Added
- HTTP goes through the deAPI SDK over one shared connection pool. A job submission is retried
  only when it provably was not processed, so a job is never submitted twice.
- Importable server: `register_core_tools(server)`, `create_app(server, *, metrics=None)` and
  `build_app()`. A deployment can inject its own metrics overlay.
- Optional Redis store for OAuth authorization codes, so several replicas can serve one login.
- Optional completion webhooks (`DEAPI_WEBHOOKS_INTERNAL`) wake the poller.
- Graceful drain of in-flight tool calls on SIGTERM (`MCP_GRACEFUL_SHUTDOWN_SECONDS`).
- `video_description` and `video_description_price`.
- mypy `--strict` and GitHub Actions CI (ruff, black, mypy, pytest on Python 3.11-3.14).

### Fixed
- `/token` answered `500` when a form field was sent as a multipart file part. It now answers
  `400`/`401`.
- The model catalogue treated "never fetched" as fresh on a host up for less than the cache TTL.

## Before 0.5.0

Untagged releases from February to May 2026: the initial server, deAPI API v2, music,
audio-to-video, video upscale, prompt boosters and MCP registry metadata.
