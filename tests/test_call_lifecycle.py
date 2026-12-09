"""The call lifecycle middleware: ids, observer notifications and outcome labels."""

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware

from deapi_mcp.attribution import Attribution, current_attribution
from deapi_mcp.call_lifecycle import CallLifecycleMiddleware
from deapi_mcp.observability import (
    current_call_id,
    get_observer,
    note_api_error,
    note_job_failure,
    set_observer,
)

from .recording_observer import RecordingObserver


@pytest.fixture
def observer():
    obs = RecordingObserver()
    set_observer(obs)
    yield obs
    set_observer(None)


class _SetAttribution(Middleware):
    def __init__(self, attribution: Attribution | None) -> None:
        self.attribution = attribution

    async def on_call_tool(self, context, call_next):
        token = current_attribution.set(self.attribution)
        try:
            return await call_next(context)
        finally:
            current_attribution.reset(token)


def make_server(attribution: Attribution | None = None, *, with_attribution: bool = False):
    server = FastMCP("t")
    if with_attribution:
        server.add_middleware(_SetAttribution(attribution))
    server.add_middleware(CallLifecycleMiddleware())
    return server


def started(obs: RecordingObserver) -> list[tuple[Any, ...]]:
    return [args for name, args in obs.calls if name == "tool_started"]


def finished(obs: RecordingObserver) -> list[tuple[Any, ...]]:
    return [args for name, args in obs.calls if name == "tool_finished"]


async def test_each_call_gets_its_own_uuid4(observer):
    server = make_server()
    seen: list[str | None] = []

    @server.tool()
    def ping() -> dict:
        seen.append(current_call_id.get())
        return {"success": True}

    async with Client(server) as client:
        await client.call_tool("ping", {})
        await client.call_tool("ping", {})

    ids = [args[0] for args in started(observer)]
    assert len(set(ids)) == 2
    for call_id in ids:
        assert uuid.UUID(call_id).version == 4
        assert call_id == call_id.lower()
    assert seen == ids
    assert [args[0] for args in finished(observer)] == ids


async def test_order_and_arguments(observer):
    server = make_server()

    @server.tool()
    def ping() -> dict:
        return {"success": True}

    async with Client(server) as client:
        await client.call_tool("ping", {})

    (call_id,) = [args[0] for args in started(observer)]
    assert observer.calls[0] == ("tool_started", (call_id, "ping", None))
    name, args = observer.calls[1]
    assert name == "tool_finished"
    assert args[:3] == (call_id, "ping", "ok")
    assert isinstance(args[3], float) and args[3] >= 0
    assert len(observer.calls) == 2


@pytest.mark.parametrize(
    "case, expected",
    [
        ("pending", "pending"),
        ("rate_limited", "rate_limited"),
        ("job_rejected", "job_rejected"),
        ("invalid_input", "invalid_input"),
        ("internal_error", "internal_error"),
    ],
)
async def test_outcomes_are_classified_like_the_metrics_overlay(observer, case, expected):
    server = make_server()

    @server.tool()
    def pending() -> dict:
        return {"success": True, "done": False}

    @server.tool()
    def rate_limited() -> dict:
        note_api_error(429, None)
        return {"success": False}

    @server.tool()
    def job_rejected() -> dict:
        note_job_failure("SOURCE_PRIVATE")
        return {"success": False}

    @server.tool()
    def invalid_input(required: str) -> dict:
        return {"success": True}

    @server.tool()
    def internal_error() -> dict:
        raise ValueError("boom")

    async with Client(server) as client:
        if case in ("invalid_input", "internal_error"):
            with pytest.raises(ToolError):
                await client.call_tool(case, {})
        else:
            await client.call_tool(case, {})

    (args,) = finished(observer)
    assert args[1] == case
    assert args[2] == expected


async def test_concurrent_calls_keep_their_own_ids(observer):
    server = make_server()
    seen: list[str | None] = []

    @server.tool()
    async def work() -> dict:
        await asyncio.sleep(0)
        seen.append(current_call_id.get())
        return {"success": True}

    async with Client(server) as client:
        await asyncio.gather(*(client.call_tool("work", {}) for _ in range(5)))

    ids = [args[0] for args in started(observer)]
    assert len(set(ids)) == 5
    assert set(seen) == set(ids) and len(seen) == 5


async def test_id_is_reset_after_success_error_and_cancellation(observer):
    stub = SimpleNamespace(message=SimpleNamespace(name="t"))
    middleware = CallLifecycleMiddleware()

    async def ok(context):
        return SimpleNamespace(structured_content={"success": True})

    async def fails(context):
        raise ValueError("boom")

    async def cancelled(context):
        raise asyncio.CancelledError()

    assert current_call_id.get() is None
    await middleware.on_call_tool(stub, ok)
    assert current_call_id.get() is None
    assert finished(observer)[-1][:3] == (started(observer)[-1][0], "t", "ok")

    with pytest.raises(ValueError):
        await middleware.on_call_tool(stub, fails)
    assert current_call_id.get() is None
    assert finished(observer)[-1][2] == "internal_error"

    with pytest.raises(asyncio.CancelledError):
        await middleware.on_call_tool(stub, cancelled)
    assert current_call_id.get() is None
    name, args = observer.calls[-1]
    assert name == "tool_finished"
    assert args[:3] == (started(observer)[-1][0], "t", "cancelled")
    assert isinstance(args[3], float) and args[3] >= 0


async def test_unknown_or_hostile_tool_name_is_other(observer):
    server = make_server()

    @server.tool()
    def ping() -> dict:
        return {"success": True}

    async with Client(server) as client:
        for name in ("Drop;Table", "a" * 49):
            with pytest.raises(ToolError):
                await client.call_tool(name, {})

    assert [args[1] for args in started(observer)] == ["other", "other"]


@pytest.mark.parametrize(
    "attribution, expected",
    [
        (Attribution(client_name="Raycast", client_version="1.2"), "Raycast/1.2"),
        (Attribution(client_name="Raycast"), "Raycast"),
        (Attribution(source="npm"), None),
        (None, None),
    ],
)
async def test_client_label_from_attribution(observer, attribution, expected):
    server = make_server(attribution, with_attribution=True)

    @server.tool()
    def ping() -> dict:
        return {"success": True}

    async with Client(server) as client:
        await client.call_tool("ping", {})

    assert started(observer)[0][2] == expected


class _RaisingObserver:
    def __getattr__(self, name: str):
        def raiser(*args: Any) -> None:
            raise RuntimeError("observer failure")

        return raiser


async def test_raising_observer_does_not_change_the_result():
    async def run() -> tuple[Any, str]:
        server = make_server()

        @server.tool()
        def ping() -> dict:
            return {"success": True, "value": 7}

        async with Client(server) as client:
            result = await client.call_tool("ping", {})
        return result.data, str(result.is_error)

    set_observer(None)
    baseline = await run()
    set_observer(_RaisingObserver())  # type: ignore[arg-type]
    try:
        assert await run() == baseline
    finally:
        set_observer(None)


def test_create_app_installs_the_observer_and_the_middleware_once(monkeypatch):
    monkeypatch.setenv("DEAPI_JWT_SECRET_KEY", "x" * 40)
    from deapi_mcp.server_remote import create_app

    obs = RecordingObserver()
    server = FastMCP("a")
    try:
        create_app(server, observer=obs)
        create_app(server, observer=obs)
        assert get_observer() is obs
    finally:
        set_observer(None)
    names = [type(m).__name__ for m in server.middleware]
    assert names[:2] == ["AttributionMiddleware", "CallLifecycleMiddleware"]
    assert names.count("CallLifecycleMiddleware") == 1


async def test_failing_classify_or_client_label_does_not_change_the_result(observer, monkeypatch):
    def boom(*args: Any) -> Any:
        raise RuntimeError("cannot label")

    monkeypatch.setattr("deapi_mcp.call_lifecycle.classify", boom)
    monkeypatch.setattr("deapi_mcp.call_lifecycle._client_label", boom)
    server = make_server()

    @server.tool()
    def ping() -> dict:
        return {"success": True, "value": 7}

    @server.tool()
    def fails() -> dict:
        raise ValueError("tool failure")

    async with Client(server) as client:
        result = await client.call_tool("ping", {})
        with pytest.raises(ToolError, match="tool failure"):
            await client.call_tool("fails", {})

    assert result.data == {"success": True, "value": 7}
    assert [args[2] for args in started(observer)] == [None, None]
    assert [args[2] for args in finished(observer)] == ["internal_error", "internal_error"]
