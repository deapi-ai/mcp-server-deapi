"""Media fetches: slots per caller, a bounded wait for one, and a time limit per fetch.

Each caller (API key) has DEAPI_MAX_MEDIA_FETCHES_PER_CALLER slots; a fetch waits at most
DEAPI_MEDIA_FETCH_SLOT_WAIT for one, so one caller's fetches never hold up another's. One
fetch takes at most DEAPI_MEDIA_FETCH_TIMEOUT, and one whose average speed stays below
DEAPI_MEDIA_FETCH_MIN_KBPS after the first seconds is stopped.
"""

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import deapi_mcp.utils as u
from deapi_mcp.auth import current_deapi_token
from deapi_mcp.config import settings
from deapi_mcp.utils import InputError, fetch_image_from_url


@pytest.fixture(autouse=True)
def fresh_slots():
    u.reset_media_fetch_state()
    yield
    u.reset_media_fetch_state()


async def as_caller(token, coro):
    """Run ``coro`` with ``token`` as the caller's key (in this task's own context)."""
    current_deapi_token.set(token)
    return await coro


# --- slots per caller -------------------------------------------------------------------------


@pytest.fixture
def held(monkeypatch):
    """Fetches of the URL "https://media.example.com/hold" wait until the event is set."""
    release = asyncio.Event()

    async def fake_safe_fetch(url, *, max_bytes, timeout, **kwargs):
        if url.endswith("/hold"):
            await release.wait()
        return b"x", "image/png"

    monkeypatch.setattr(u, "safe_fetch", fake_safe_fetch)
    return release


async def test_one_caller_filling_its_slots_does_not_hold_up_another(monkeypatch, held):
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 2)
    hold = "https://media.example.com/hold"
    busy = [asyncio.create_task(as_caller("key-a", fetch_image_from_url(hold))) for _ in range(5)]
    await asyncio.sleep(0.01)

    started = time.monotonic()
    other = await as_caller("key-b", fetch_image_from_url("https://media.example.com/ok"))
    assert other[0] == b"x"
    assert time.monotonic() - started < 0.5

    held.set()
    await asyncio.gather(*busy)


async def test_a_caller_waits_at_most_the_slot_wait(monkeypatch, held):
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 1)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)
    first = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://media.example.com/hold"))
    )
    await asyncio.sleep(0.01)

    started = time.monotonic()
    with pytest.raises(InputError, match="Too many media downloads"):
        await as_caller("key-a", fetch_image_from_url("https://media.example.com/ok"))
    assert time.monotonic() - started < 1.0

    held.set()
    await first


async def test_a_slot_is_given_back_after_a_failed_fetch(monkeypatch):
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 1)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)

    async def failing(url, *, max_bytes, timeout, **kwargs):
        raise InputError("refused")

    monkeypatch.setattr(u, "safe_fetch", failing)
    for _ in range(3):
        with pytest.raises(InputError, match="refused"):
            await as_caller("key-a", fetch_image_from_url("https://media.example.com/x"))


async def test_idle_callers_are_not_kept_without_bound(monkeypatch, held):
    monkeypatch.setattr(u, "MAX_TRACKED_CALLERS", 3)
    for i in range(10):
        await as_caller(f"key-{i}", fetch_image_from_url("https://media.example.com/ok"))
    assert u._caller_slots.tracked() <= 3


async def test_callers_are_kept_apart_by_an_hmac_of_their_key(monkeypatch, held):
    await as_caller("key-secret-0123", fetch_image_from_url("https://media.example.com/ok"))
    table = next(iter(u._caller_slots._tables.values()))
    assert all("key-secret" not in key for key in table)


# --- time limits of one fetch (a real slow server) -------------------------------------------


class Drip(BaseHTTPRequestHandler):
    """``/drip``: 1 byte every 0.2 s; ``/ok``: 7 bytes at once."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/ok":
            body = b"\x89PNG\r\n\x1a"
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", "100")
        self.end_headers()
        try:
            for _ in range(100):
                self.wfile.write(b"x")
                self.wfile.flush()
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture(scope="module")
def slow_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Drip)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def allow_loopback(monkeypatch):
    """Treat loopback as public so the local server stands in for a public host."""
    real = u._ip_is_public
    monkeypatch.setattr(u, "_ip_is_public", lambda ip: ip in ("127.0.0.1", "::1") or real(ip))


async def test_a_slow_drip_is_stopped_after_the_grace_period(
    monkeypatch, slow_server, allow_loopback
):
    monkeypatch.setattr(u, "MEDIA_FETCH_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(settings, "media_fetch_min_kbps", 32)
    started = time.monotonic()
    with pytest.raises(InputError):
        await as_caller("key-a", fetch_image_from_url(f"{slow_server}/drip"))
    assert time.monotonic() - started < 2.0


async def test_one_fetch_takes_at_most_the_fetch_timeout(monkeypatch, slow_server, allow_loopback):
    monkeypatch.setattr(settings, "media_fetch_min_kbps", 0)  # no speed floor: the deadline alone
    monkeypatch.setattr(settings, "media_fetch_timeout", 0.8)
    started = time.monotonic()
    with pytest.raises(InputError):
        await as_caller("key-a", fetch_image_from_url(f"{slow_server}/drip"))
    assert time.monotonic() - started < 2.5


async def test_a_small_file_is_fetched_with_the_floor_on(monkeypatch, slow_server, allow_loopback):
    monkeypatch.setattr(settings, "media_fetch_min_kbps", 32)
    content, name = await as_caller("key-a", fetch_image_from_url(f"{slow_server}/ok"))
    assert content == b"\x89PNG\r\n\x1a" and name == "image.png"


async def test_a_slow_drip_holds_no_slot_of_another_caller(
    monkeypatch, slow_server, allow_loopback
):
    monkeypatch.setattr(u, "MEDIA_FETCH_GRACE_SECONDS", 1.0)
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 1)
    drips = [
        asyncio.create_task(as_caller("key-a", fetch_image_from_url(f"{slow_server}/drip")))
        for _ in range(3)
    ]
    await asyncio.sleep(0.05)
    started = time.monotonic()
    content, _ = await as_caller("key-b", fetch_image_from_url(f"{slow_server}/ok"))
    assert len(content) == 7
    assert time.monotonic() - started < 0.5
    await asyncio.gather(*drips, return_exceptions=True)


# --- the process-wide ceiling ----------------------------------------------------------------


async def test_the_process_ceiling_bounds_all_callers_together(monkeypatch, held):
    monkeypatch.setattr(settings, "max_media_fetches", 2)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)
    hold = "https://media.example.com/hold"
    busy = [
        asyncio.create_task(as_caller(f"key-{i}", fetch_image_from_url(hold))) for i in range(2)
    ]
    await asyncio.sleep(0.01)
    with pytest.raises(InputError, match="busy with media downloads"):
        await as_caller("key-other", fetch_image_from_url("https://media.example.com/ok"))
    held.set()
    await asyncio.gather(*busy)
    # free again once those finish
    await as_caller("key-other", fetch_image_from_url("https://media.example.com/ok"))


# --- host lookups on their own threads -------------------------------------------------------


@pytest.fixture
def blocking_resolver(monkeypatch):
    """Lookups of hosts ending in ".stuck" block until the event is set; others answer."""
    gate = threading.Event()
    calls = []

    def getaddrinfo(host, port, *args, **kwargs):
        calls.append(host)
        if host.endswith(".stuck"):
            gate.wait(10)
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(u, "_getaddrinfo", getaddrinfo)
    yield gate, calls
    gate.set()


async def test_a_stuck_lookup_keeps_its_callers_slot_until_its_thread_returns(
    monkeypatch, blocking_resolver
):
    gate, _ = blocking_resolver
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 1)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)
    monkeypatch.setattr(settings, "media_fetch_timeout", 0.2)
    monkeypatch.setattr(settings, "media_fetch_min_kbps", 0)

    with pytest.raises(InputError):  # stopped by the deadline while the lookup still runs
        await as_caller("key-a", fetch_image_from_url("https://host.stuck/a.png"))

    current_deapi_token.set("key-a")
    slot = u._caller_slots.slot()
    # The lookup thread still runs, so key-a's only slot is still taken...
    assert slot.semaphore.locked()
    with pytest.raises(InputError, match="Too many media downloads"):
        await fetch_image_from_url("https://host.stuck/b.png")

    # ...until the thread returns.
    gate.set()
    for _ in range(50):
        if not slot.semaphore.locked():
            break
        await asyncio.sleep(0.02)
    assert not slot.semaphore.locked()


async def test_busy_lookup_threads_give_the_busy_error(monkeypatch, blocking_resolver):
    monkeypatch.setattr(settings, "media_dns_threads", 1)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.2)
    first = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://host.stuck/a.png"))
    )
    await asyncio.sleep(0.05)
    with pytest.raises(InputError, match="busy with media downloads"):
        await as_caller("key-b", fetch_image_from_url("https://other.stuck/b.png"))
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)


async def test_stuck_media_lookups_leave_the_servers_own_lookups_alone(
    monkeypatch, blocking_resolver
):
    monkeypatch.setattr(settings, "media_dns_threads", 2)
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 4)
    stuck = [
        asyncio.create_task(as_caller(f"key-{i}", fetch_image_from_url(f"https://h{i}.stuck/")))
        for i in range(4)
    ]
    await asyncio.sleep(0.05)
    started = time.monotonic()
    # The loop's default executor (the SDK's and the key check's lookups) is untouched.
    await asyncio.get_running_loop().getaddrinfo("localhost", 80)
    assert time.monotonic() - started < 2.0
    for task in stuck:
        task.cancel()
    await asyncio.gather(*stuck, return_exceptions=True)


async def test_one_caller_runs_one_lookup_at_a_time(monkeypatch, blocking_resolver):
    """Several fetches of one key hold at most one lookup thread; another key still resolves."""
    gate, calls = blocking_resolver
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 4)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.3)
    fetches = [
        asyncio.create_task(as_caller("key-a", fetch_image_from_url(f"https://a{i}.stuck/")))
        for i in range(3)
    ]
    await asyncio.sleep(0.1)
    assert calls == ["a0.stuck"]  # one lookup thread for key-a, the others wait

    other = asyncio.create_task(as_caller("key-b", fetch_image_from_url("https://b.stuck/")))
    await asyncio.sleep(0.1)
    assert calls == ["a0.stuck", "b.stuck"]  # key-b gets a thread of its own

    # key-a's waiting fetches give up after the bounded wait, with the per-key error
    results = await asyncio.gather(*fetches[1:], return_exceptions=True)
    assert all(isinstance(r, InputError) and "Too many media downloads" in str(r) for r in results)
    gate.set()
    for task in (fetches[0], other):
        task.cancel()
    await asyncio.gather(fetches[0], other, return_exceptions=True)


# --- the process-wide memory budget ----------------------------------------------------------


async def test_a_full_budget_gives_the_busy_error_after_the_wait(monkeypatch, held):
    # 20 MB for the process: two 10 MB image fetches fill it
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 20)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)
    hold = "https://media.example.com/hold"
    busy = [
        asyncio.create_task(as_caller(f"key-{i}", fetch_image_from_url(hold))) for i in range(2)
    ]
    await asyncio.sleep(0.01)
    started = time.monotonic()
    with pytest.raises(InputError, match="busy with media downloads"):
        await as_caller("key-other", fetch_image_from_url("https://media.example.com/ok"))
    assert time.monotonic() - started < 1.0
    held.set()
    await asyncio.gather(*busy)
    # given back when those finished
    await as_caller("key-other", fetch_image_from_url("https://media.example.com/ok"))


async def test_the_budget_comes_back_after_an_error_and_a_cancel(monkeypatch, held):
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 10)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)

    async def failing(url, *, max_bytes, timeout, **kwargs):
        raise InputError("refused")

    real = u.safe_fetch
    monkeypatch.setattr(u, "safe_fetch", failing)
    with pytest.raises(InputError, match="refused"):
        await as_caller("key-a", fetch_image_from_url("https://media.example.com/x"))
    monkeypatch.setattr(u, "safe_fetch", real)  # back to the held fake

    cancelled = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://media.example.com/hold"))
    )
    await asyncio.sleep(0.01)
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)

    # the whole 10 MB is free again: another image fetch runs
    content, _ = await as_caller("key-b", fetch_image_from_url("https://media.example.com/ok"))
    assert content == b"x"


async def test_a_waiting_reservation_is_served_when_memory_comes_back(monkeypatch, held):
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 10)
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 2.0)
    first = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://media.example.com/hold"))
    )
    await asyncio.sleep(0.01)
    second = asyncio.create_task(
        as_caller("key-b", fetch_image_from_url("https://media.example.com/ok"))
    )
    await asyncio.sleep(0.05)
    assert not second.done()  # waiting for the budget
    held.set()
    await first
    assert (await second)[0] == b"x"


def test_a_cap_above_the_budget_is_clamped_to_it(monkeypatch):
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 30)
    assert u.media_fetch_cap("video") == 30 * 1024 * 1024
    assert u.media_fetch_cap("image") == 10 * 1024 * 1024
