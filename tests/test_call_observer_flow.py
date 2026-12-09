"""A tool call through a real server: what the observer is told, and what the API sees."""

from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastmcp import Client, FastMCP

from deapi_mcp.call_lifecycle import CallLifecycleMiddleware
from deapi_mcp.observability import set_observer
from deapi_mcp.outbound import USER_AGENT
from deapi_mcp.server_remote import register_core_tools

from .golden_harness import SCENARIOS, FakeDeapi, fake_deapi, normalise_result
from .recording_observer import RecordingObserver
from .test_long_jobs import fast_settings

TOKEN = "flow-token"
IMAGE_KWARGS = next(s for s in SCENARIOS if s["name"] == "text_to_image")["kwargs"]
METHODS = ["tool_started", "request_known", "wait_started", "wait_finished", "tool_finished"]


@pytest.fixture
def observer():
    obs = RecordingObserver()
    set_observer(obs)
    yield obs
    set_observer(None)


def make_server() -> FastMCP:
    server = FastMCP("flow")
    register_core_tools(server)
    server.add_middleware(CallLifecycleMiddleware())
    return server


def recording_fake(*, processing: int = 0) -> tuple[FakeDeapi, list[httpx.Headers]]:
    """A FakeDeapi that also keeps each request's headers; the first ``processing``
    job-status answers say the job is still running."""
    fake = FakeDeapi(TOKEN)
    headers: list[httpx.Headers] = []
    delegate = fake.handler
    left = [processing]

    def handler(request: httpx.Request) -> httpx.Response:
        headers.append(request.headers)
        if "/jobs/" in request.url.path and left[0] > 0:
            left[0] -= 1
            return httpx.Response(200, json={"data": {"status": "processing", "progress": 10}})
        return delegate(request)

    fake.handler = handler  # type: ignore[method-assign]
    return fake, headers


def by_method(obs: RecordingObserver, name: str) -> list[tuple[Any, ...]]:
    return [args for method, args in obs.calls if method == name]


async def test_image_call_reports_the_whole_path(observer):
    fake, headers = recording_fake()
    with patch("deapi_mcp.polling_manager.settings") as settings, fake_deapi(TOKEN, fake=fake):
        fast_settings(settings, max_wait=5)
        async with Client(make_server()) as client:
            await client.call_tool("text_to_image", IMAGE_KWARGS)

    assert [name for name, _ in observer.calls] == METHODS
    (call_id,) = {args[0] for _, args in observer.calls}
    assert by_method(observer, "request_known")[0][2] == "image"
    assert by_method(observer, "wait_finished")[0][2:] == ("done", 1, None)
    assert by_method(observer, "tool_finished")[0][2] == "ok"
    assert headers
    for sent in headers:
        assert sent["X-Request-Id"] == call_id
        assert sent["User-Agent"] == USER_AGENT


async def test_resumed_wait_is_a_new_call_with_the_same_request(observer):
    fake, headers = recording_fake(processing=1)
    with patch("deapi_mcp.polling_manager.settings") as settings, fake_deapi(TOKEN, fake=fake):
        fast_settings(settings, max_wait=0)
        async with Client(make_server()) as client:
            first = await client.call_tool("text_to_image", IMAGE_KWARGS)
            job_id = first.data["job_id"]
            assert by_method(observer, "tool_finished")[0][2] == "pending"
            assert by_method(observer, "wait_finished")[0][2:] == ("pending", 1, "wait-budget")
            fast_settings(settings, max_wait=5)
            first_count = len(headers)
            await client.call_tool("check_job_status", {"job_id": job_id, "wait_seconds": 1})

    first_call = by_method(observer, "tool_started")[0][0]
    second_call = by_method(observer, "tool_started")[1][0]
    assert first_call != second_call
    first_wait, second_wait = by_method(observer, "wait_started")
    assert first_wait == (first_call, job_id)
    assert second_wait == (second_call, job_id)
    second_requests = headers[first_count:]
    assert second_requests
    for sent in second_requests:
        assert sent["X-Request-Id"] == second_call
    assert any(
        args[0] == second_call and args[2] == "done"
        for args in by_method(observer, "wait_finished")
    )
    assert any(args[0] == second_call for args in by_method(observer, "tool_finished"))


class _RaisingObserver:
    def __getattr__(self, name: str):
        def boom(*args: Any) -> None:
            raise RuntimeError("observer failure")

        return boom


async def _image_result() -> Any:
    fake, _ = recording_fake()
    with patch("deapi_mcp.polling_manager.settings") as settings, fake_deapi(TOKEN, fake=fake):
        fast_settings(settings, max_wait=5)
        async with Client(make_server()) as client:
            result = await client.call_tool("text_to_image", IMAGE_KWARGS)
    return normalise_result(result.structured_content)


async def test_raising_observer_leaves_the_tool_result_unchanged():
    set_observer(None)
    without = await _image_result()
    recording = RecordingObserver()
    set_observer(recording)
    try:
        recorded = await _image_result()
    finally:
        set_observer(None)
    set_observer(_RaisingObserver())  # type: ignore[arg-type]
    try:
        raising = await _image_result()
    finally:
        set_observer(None)

    assert recording.calls
    assert without
    assert raising == without
    assert recorded == without
