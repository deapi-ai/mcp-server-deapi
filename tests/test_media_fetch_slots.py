"""Media fetches: slots per caller, a bounded wait for one, and a time limit per fetch.

Each caller (API key) has DEAPI_MAX_MEDIA_FETCHES_PER_CALLER slots; a fetch waits at most
DEAPI_MEDIA_FETCH_SLOT_WAIT for one, so one caller's fetches never hold up another's. One
fetch takes at most DEAPI_MEDIA_FETCH_TIMEOUT, and one whose average speed stays below
DEAPI_MEDIA_FETCH_MIN_KBPS after the first seconds is stopped. Memory is reserved before a
fetch starts, from its caller's share and from the process's DEAPI_MEDIA_FETCH_BUDGET_MB, and
all of it comes back however the fetch ends.
"""

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import deapi_mcp.utils as u
from deapi_mcp.auth import current_deapi_token
from deapi_mcp.config import settings
from deapi_mcp.utils import InputError, fetch_image_from_url, fetch_video_from_url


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


# --- a wait for the budget that is given up --------------------------------------------------


async def test_a_cancelled_wait_already_dropped_by_a_release_stays_a_cancellation():
    """A release may drop a cancelled waiter before its task resumes; the cancel still surfaces."""
    budget = u._ByteBudget(10)
    await budget.reserve(10)
    waiter = asyncio.create_task(budget.reserve(5))
    await asyncio.sleep(0)  # the waiter is queued
    waiter.cancel()  # its future is cancelled now...
    budget.release(10)  # ...and this drops it from the queue before the task resumes
    assert not budget._waiting
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert budget.free == 10
    await budget.reserve(10)  # the whole budget is still usable


async def test_a_timed_out_wait_dropped_by_a_release_gives_the_busy_error(monkeypatch):
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.05)
    budget = u._ByteBudget(10)
    await budget.reserve(10)
    waiter = asyncio.create_task(u._reserve(budget, 5, u.MEDIA_BUSY))
    await asyncio.sleep(0)
    future = budget._waiting[0][1]
    # The timeout cancels the queued future and schedules the waiter; this task runs first in
    # the next turn of the loop, so the release below lands before the waiter resumes.
    while not future.cancelled():
        await asyncio.sleep(0)
    assert budget._waiting and not waiter.done()
    budget.release(10)  # drops the cancelled entry
    assert not budget._waiting
    with pytest.raises(InputError, match="busy with media downloads"):
        await waiter
    assert budget.free == 10


async def test_a_wait_granted_just_as_it_is_cancelled_gives_the_bytes_back():
    budget = u._ByteBudget(10)
    await budget.reserve(10)
    waiter = asyncio.create_task(budget.reserve(5))
    await asyncio.sleep(0)
    budget.release(10)  # grants the waiter its 5...
    assert budget.free == 5
    waiter.cancel()  # ...but it is cancelled before it resumes
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert budget.free == 10


# --- each caller's share of the budget -------------------------------------------------------


def test_the_callers_share_is_an_eighth_of_the_budget_or_the_largest_cap(monkeypatch):
    assert u.caller_budget_share() == 50 * 1024 * 1024  # 256 / 8 is below the 50 MB video cap
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 512)
    assert u.caller_budget_share() == 64 * 1024 * 1024  # an eighth once it is above the largest cap
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 200)
    assert u.caller_budget_share() == 50 * 1024 * 1024  # never below the largest cap
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 30)
    assert u.caller_budget_share() == 30 * 1024 * 1024  # the cap itself clamped to the budget


def assert_all_given_back():
    """The budget, every caller's share and slots, and the process and lookup slots are full."""
    loop = asyncio.get_running_loop()
    budget = u._budgets.get(loop)
    if budget is not None:
        assert (budget.free, len(budget._waiting)) == (budget.total, 0)
    process = u._process_slots.get(loop)
    if process is not None:
        assert process._value == settings.max_media_fetches
    threads = u._lookup_slots.get(loop)
    if threads is not None:
        assert threads._value == settings.media_dns_threads
    for slot in u._caller_slots._tables.get(loop, {}).values():
        assert slot.users == 0
        assert slot.semaphore._value == settings.max_media_fetches_per_caller
        assert slot.lookups._value == u.LOOKUPS_PER_CALLER
        assert (slot.budget.free, len(slot.budget._waiting)) == (slot.budget.total, 0)


async def all_given_back_soon():
    """As above, allowing for a lookup thread's slot, which comes back a loop turn later."""
    for _ in range(100):
        try:
            assert_all_given_back()
            return
        except AssertionError:
            await asyncio.sleep(0.02)
    assert_all_given_back()


async def test_one_caller_cannot_hold_more_than_its_share(monkeypatch, held):
    monkeypatch.setattr(settings, "media_fetch_slot_wait", 0.1)
    hold = "https://media.example.com/hold"
    # Three keys try four 50 MB video fetches each: one of each fits its 64 MB share
    fetches = [
        asyncio.create_task(as_caller(f"key-{i}", fetch_video_from_url(hold)))
        for i in range(3)
        for _ in range(4)
    ]
    await asyncio.sleep(0.01)
    budget = u._fetch_budget()
    assert budget.total - budget.free == 3 * 50 * 1024 * 1024

    # another caller still gets budget meanwhile, at once
    started = time.monotonic()
    content, _ = await as_caller("key-d", fetch_video_from_url("https://media.example.com/ok"))
    assert content == b"x"
    assert time.monotonic() - started < 0.5

    # each key's other fetches wait, then get the per-key error
    extra = [task for n, task in enumerate(fetches) if n % 4]
    results = await asyncio.gather(*extra, return_exceptions=True)
    assert all(isinstance(r, InputError) and "Too many media downloads" in str(r) for r in results)
    held.set()
    await asyncio.gather(*fetches[::4])
    assert_all_given_back()


@pytest.fixture
def media_host(monkeypatch):
    """Media URLs on a stand-in host: ``responses[path] = (headers, chunks)``.

    While ``gate`` is unset a body stops after its first chunk, and ``started`` is set then.
    Host names resolve to a public address on the media lookup threads.
    """
    responses = {}
    gate = asyncio.Event()
    gate.set()
    started = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        def __init__(self, chunks):
            self.chunks = chunks

        async def __aiter__(self):
            for n, chunk in enumerate(self.chunks):
                if n:
                    started.set()
                    await gate.wait()
                yield chunk

    def handler(request):
        headers, chunks = responses[request.url.path]
        return httpx.Response(200, headers=headers, stream=Body(chunks))

    real_client = httpx.AsyncClient

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(u.httpx, "AsyncClient", client)
    monkeypatch.setattr(
        u, "_getaddrinfo", lambda host, port, *a, **k: [(2, 1, 6, "", ("93.184.216.34", port))]
    )
    return responses, gate, started


async def test_a_declared_length_shrinks_the_reservation(media_host):
    responses, gate, started = media_host
    responses["/a.png"] = ({"content-type": "image/png", "content-length": "1000"}, [b"x"] * 2)
    gate.clear()
    fetch = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://media.example.com/a.png"))
    )
    await asyncio.wait_for(started.wait(), 2)
    current_deapi_token.set("key-a")
    share = u._caller_slots.slot().budget
    budget = u._fetch_budget()
    # the rest of the 10 MB image reservation came back, to the budget and to the share
    assert budget.free == budget.total - 1000
    assert share.free == share.total - 1000
    gate.set()
    assert (await fetch)[0] == b"xx"
    await all_given_back_soon()


async def test_a_body_longer_than_its_declared_length_is_refused(media_host):
    responses, _, _ = media_host
    responses["/a.png"] = ({"content-type": "image/png", "content-length": "5"}, [b"x" * 20])
    with pytest.raises(InputError):
        await as_caller("key-a", fetch_image_from_url("https://media.example.com/a.png"))
    await all_given_back_soon()
    # one that keeps to it is fetched
    responses["/b.png"] = ({"content-type": "image/png", "content-length": "5"}, [b"x" * 5])
    content, _ = await as_caller("key-a", fetch_image_from_url("https://media.example.com/b.png"))
    assert content == b"x" * 5
    await all_given_back_soon()


async def test_a_declared_length_above_the_cap_is_refused(media_host):
    responses, _, _ = media_host
    big = str(11 * 1024 * 1024)
    responses["/a.png"] = ({"content-type": "image/png", "content-length": big}, [b"x"])
    with pytest.raises(InputError):
        await as_caller("key-a", fetch_image_from_url("https://media.example.com/a.png"))
    await all_given_back_soon()


# --- nothing is kept after a fetch is cancelled, whatever it was waiting for -----------------


async def cancel(task):
    await asyncio.sleep(0.02)
    assert not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_cancelled_while_waiting_for_a_callers_slot(monkeypatch, held):
    monkeypatch.setattr(settings, "max_media_fetches_per_caller", 1)
    hold = "https://media.example.com/hold"
    first = asyncio.create_task(as_caller("key-a", fetch_image_from_url(hold)))
    await cancel(asyncio.create_task(as_caller("key-a", fetch_image_from_url(hold))))
    held.set()
    await first
    assert_all_given_back()


async def test_cancelled_while_waiting_for_a_process_slot(monkeypatch, held):
    monkeypatch.setattr(settings, "max_media_fetches", 1)
    hold = "https://media.example.com/hold"
    first = asyncio.create_task(as_caller("key-b", fetch_image_from_url(hold)))
    await cancel(asyncio.create_task(as_caller("key-a", fetch_image_from_url(hold))))
    held.set()
    await first
    assert_all_given_back()


async def test_cancelled_while_waiting_for_the_callers_share(held):
    hold = "https://media.example.com/hold"
    first = asyncio.create_task(as_caller("key-a", fetch_video_from_url(hold)))
    second = asyncio.create_task(as_caller("key-a", fetch_video_from_url(hold)))
    await asyncio.sleep(0.01)
    current_deapi_token.set("key-a")
    assert u._caller_slots.slot().budget._waiting  # the second waits for key-a's share
    await cancel(second)
    held.set()
    await first
    assert_all_given_back()


async def test_cancelled_while_waiting_for_the_budget(monkeypatch, held):
    monkeypatch.setattr(settings, "media_fetch_budget_mb", 10)
    hold = "https://media.example.com/hold"
    first = asyncio.create_task(as_caller("key-b", fetch_image_from_url(hold)))
    second = asyncio.create_task(as_caller("key-a", fetch_image_from_url(hold)))
    await asyncio.sleep(0.01)
    assert u._fetch_budget()._waiting  # key-a holds its share and waits for the budget
    await cancel(second)
    held.set()
    await first
    assert_all_given_back()


async def test_cancelled_during_a_lookup(blocking_resolver):
    gate, _ = blocking_resolver
    # the first runs its lookup on a thread, the second waits for key-a's one lookup
    fetches = [
        asyncio.create_task(as_caller("key-a", fetch_image_from_url(f"https://h{n}.stuck/")))
        for n in range(2)
    ]
    await asyncio.sleep(0.05)
    for task in fetches:
        await cancel(task)
    # the running lookup keeps what its fetch held until its thread returns...
    budget = u._fetch_budget()
    assert budget.free == budget.total - 10 * 1024 * 1024
    gate.set()
    # ...and then gives back all of it
    await all_given_back_soon()


async def test_cancelled_during_the_transfer(media_host):
    responses, gate, started = media_host
    responses["/a.png"] = ({"content-type": "image/png", "content-length": "1000"}, [b"x"] * 2)
    gate.clear()
    fetch = asyncio.create_task(
        as_caller("key-a", fetch_image_from_url("https://media.example.com/a.png"))
    )
    await asyncio.wait_for(started.wait(), 2)  # the reservation is down to 1000 bytes now
    await cancel(fetch)
    await all_given_back_soon()
