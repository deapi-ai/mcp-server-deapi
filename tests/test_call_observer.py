"""The call observer hook: defaults, safe notification, and the per-call id helpers."""

import gc
import inspect
import logging
import warnings
from typing import Any

import pytest

from deapi_mcp import observability
from deapi_mcp.observability import (
    current_call_id,
    get_observer,
    notify,
    notify_request_known,
    notify_wait_finished,
    notify_wait_started,
    set_observer,
)
from tests.recording_observer import RecordingObserver

EVENT_ARGS: dict[str, tuple[Any, ...]] = {
    "tool_started": ("c", "t", None),
    "tool_finished": ("c", "t", "ok", 0.1),
    "request_known": ("c", "r", "image", "M", 0.1),
    "wait_started": ("c", "r"),
    "wait_finished": ("c", "r", "done", 1, None),
}


@pytest.fixture(autouse=True)
def _clean_observer(monkeypatch):
    set_observer(None)
    monkeypatch.setattr(observability, "_last_observer_warning", None)
    token = current_call_id.set(None)
    yield
    current_call_id.reset(token)
    set_observer(None)


def test_default_observer_does_nothing():
    observer = get_observer()
    for event, args in EVENT_ARGS.items():
        assert getattr(observer, event)(*args) is None


def test_set_observer_none_restores_the_default():
    obs = RecordingObserver()
    set_observer(obs)
    assert get_observer() is obs
    set_observer(None)
    assert get_observer() is not obs


@pytest.mark.parametrize("event", list(EVENT_ARGS))
def test_notify_swallows_every_observer_failure(event, caplog):
    class Failing:
        pass

    def boom(*args: Any) -> None:
        raise RuntimeError("secret-body")

    failing = Failing()
    setattr(failing, event, boom)
    set_observer(failing)  # type: ignore[arg-type]
    caplog.set_level(logging.WARNING, logger=observability.logger.name)

    notify(event, *EVENT_ARGS[event])
    notify(event, *EVENT_ARGS[event])

    assert "secret-body" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_partial_observer_is_tolerated():
    class Partial:
        def tool_started(self, *args: Any) -> None:
            pass

    set_observer(Partial())  # type: ignore[arg-type]
    notify("wait_started", "c", "r")


def test_async_observer_coroutine_is_closed():
    created: list[Any] = []

    class AsyncObserver:
        def tool_started(self, *args: Any) -> Any:
            async def body() -> None:
                pass

            coroutine = body()
            created.append(coroutine)
            return coroutine

    set_observer(AsyncObserver())  # type: ignore[arg-type]
    gc.collect()  # let garbage left by earlier tests go first, so only our coroutine is judged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        notify("tool_started", "c", "t", None)
        assert inspect.getcoroutinestate(created[0]) == inspect.CORO_CLOSED
        del created[:]
        gc.collect()


def test_helpers_do_nothing_without_a_call_id():
    obs = RecordingObserver()
    set_observer(obs)
    notify_request_known("r1", "image", "M", 1.5)
    notify_wait_started("r1")
    notify_wait_finished("r1", "done", 2, None)
    assert obs.calls == []


def test_helpers_pass_the_current_call_id():
    obs = RecordingObserver()
    set_observer(obs)
    current_call_id.set("c1")
    notify_request_known("r1", "image", "M", 1.5)
    notify_wait_started("r1")
    notify_wait_finished("r1", "done", 2, None)
    assert obs.calls == [
        ("request_known", ("c1", "r1", "image", "M", 1.5)),
        ("wait_started", ("c1", "r1")),
        ("wait_finished", ("c1", "r1", "done", 2, None)),
    ]
