"""A call observer that records every notification, for tests."""

from typing import Any


class RecordingObserver:
    """Stores ``(method, arguments)`` for each of the five observer calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def tool_started(self, *args: Any) -> None:
        self.calls.append(("tool_started", args))

    def tool_finished(self, *args: Any) -> None:
        self.calls.append(("tool_finished", args))

    def request_known(self, *args: Any) -> None:
        self.calls.append(("request_known", args))

    def wait_started(self, *args: Any) -> None:
        self.calls.append(("wait_started", args))

    def wait_finished(self, *args: Any) -> None:
        self.calls.append(("wait_finished", args))
