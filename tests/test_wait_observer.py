"""The poller tells the call observer when a wait starts and stops, exactly once each."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from deapi_sdk import NetworkError as SdkNetworkError

from deapi_mcp.deapi_client import DeapiAPIError
from deapi_mcp.observability import current_call_id, set_observer
from deapi_mcp.polling_manager import PollingManager
from deapi_mcp.tools.utility import _wait_for_job, check_job_status

from .recording_observer import RecordingObserver
from .test_long_jobs import fast_settings, status

UUID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def observer():
    obs = RecordingObserver()
    set_observer(obs)
    token = current_call_id.set("c1")
    yield obs
    current_call_id.reset(token)
    set_observer(None)


async def poll(side_effect, max_wait=5.0, job_id="job-1"):
    client = AsyncMock()
    client.get_job_status = AsyncMock(side_effect=side_effect)
    with patch("deapi_mcp.polling_manager.settings") as settings:
        fast_settings(settings, max_wait=max_wait)
        return await PollingManager(client, "audio", max_wait=max_wait).poll_until_complete(job_id)


BRANCHES = [
    ("done", [status("done")], 5.0, ("done", 1, None)),
    (
        "rejected",
        [status("error", error_reason="SOURCE_PRIVATE")],
        5.0,
        ("failed", 1, "job_rejected"),
    ),
    ("failed", [status("error", error_reason="gpu_error")], 5.0, ("failed", 1, "job_failed")),
    ("pending", [status("processing")], 0.0, ("pending", 1, "wait-budget")),
    ("rate_limited", [DeapiAPIError("x", 429, None)], 5.0, ("rate_limited", 1, "rate_limited")),
    ("not_found", [DeapiAPIError("x", 404, None)], 5.0, ("error", 1, "deapi_error")),
    ("api_errors", [DeapiAPIError("x", 502, None)] * 3, 5.0, ("error", 3, "deapi_error")),
    ("network", [SdkNetworkError("down")], 5.0, ("error", 1, "network")),
    ("other", [ValueError("odd")], 5.0, ("error", 1, "deapi_error")),
]


@pytest.mark.parametrize(
    "effects,max_wait,expected", [b[1:] for b in BRANCHES], ids=[b[0] for b in BRANCHES]
)
async def test_every_branch_finishes_exactly_once(observer, effects, max_wait, expected):
    await poll(effects, max_wait)
    calls = observer.calls
    assert [m for m, _ in calls] == ["wait_started", "wait_finished"]
    assert calls[0][1] == ("c1", "job-1")
    assert calls[1][1] == ("c1", "job-1", *expected)


async def test_status_error_retry_then_done_finishes_once(observer):
    await poll([DeapiAPIError("x", 502, None), status("done")])
    assert [m for m, _ in observer.calls] == ["wait_started", "wait_finished"]
    assert observer.calls[1][1] == ("c1", "job-1", "done", 2, None)


async def test_poll_outside_a_call_notifies_nobody(observer):
    current_call_id.set(None)
    await poll([status("done")])
    assert observer.calls == []


async def test_raising_observer_leaves_the_poll_result_unchanged():
    class Raising:
        def __getattr__(self, name):
            def fail(*args):
                raise RuntimeError("boom")

            return fail

    expected = {
        "done": (await poll([status("done")])).model_dump(exclude={"metadata"}),
        "limit": (await poll([status("processing")], max_wait=0.0)).model_dump(
            exclude={"metadata"}
        ),
    }
    set_observer(Raising())  # type: ignore[arg-type]
    token = current_call_id.set("c1")
    try:
        done = await poll([status("done")])
        limit = await poll([status("processing")], max_wait=0.0)
    finally:
        current_call_id.reset(token)
        set_observer(None)
    assert done.model_dump(exclude={"metadata"}) == expected["done"]
    assert limit.model_dump(exclude={"metadata"}) == expected["limit"]


async def test_check_job_status_with_wait_uses_the_new_call_id(observer):
    current_call_id.set("c2")
    client = AsyncMock()
    client.get_job_status = AsyncMock(return_value=status("done"))
    client.__aenter__.return_value = client
    with (
        patch("deapi_mcp.tools.utility.get_client", return_value=client),
        patch("deapi_mcp.polling_manager.settings") as settings,
    ):
        fast_settings(settings, max_wait=5.0)
        await _wait_for_job(UUID, 5)
        assert observer.calls[0] == ("wait_started", ("c2", UUID))
        observer.calls.clear()
        await check_job_status(UUID)
    assert observer.calls == []


async def test_cancelled_wait_finishes_as_cancelled(observer):
    with pytest.raises(asyncio.CancelledError):
        await poll([status("processing"), asyncio.CancelledError()], max_wait=5.0)
    assert [m for m, _ in observer.calls] == ["wait_started", "wait_finished"]
    assert observer.calls[1] == ("wait_finished", ("c1", "job-1", "error", 2, "cancelled"))


@pytest.mark.parametrize(
    "effects,max_wait",
    [
        ([status("done")], 5.0),
        ([status("error", error_reason="gpu_error")], 5.0),
        ([status("processing")], 0.0),
    ],
    ids=["done", "failed", "pending"],
)
async def test_failure_building_the_result_does_not_finish_the_wait_twice(
    observer, monkeypatch, effects, max_wait
):
    def broken(*args, **kwargs):
        raise RuntimeError("cannot build the result")

    monkeypatch.setattr("deapi_mcp.polling_manager.ToolResult", broken)
    with pytest.raises(RuntimeError):
        await poll(effects, max_wait)

    assert [m for m, _ in observer.calls].count("wait_finished") == 1
