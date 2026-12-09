"""The observer learns which API request a tool call created."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deapi_sdk import DeapiError as SdkError

from deapi_mcp.deapi_client import DeapiAPIError, DeapiClient
from deapi_mcp.observability import current_call_id, set_observer
from tests.golden_harness import SCENARIOS, run_scenario

from .recording_observer import RecordingObserver

TOOLS = Path(__file__).resolve().parents[1] / "deapi_mcp" / "tools"


@pytest.fixture
def observer():
    obs = RecordingObserver()
    set_observer(obs)
    token = current_call_id.set("c1")
    yield obs
    current_call_id.reset(token)
    set_observer(None)


def _job(request_id: str = "r1") -> Any:
    async def send(webhook: dict[str, Any]) -> Any:
        return SimpleNamespace(request_id=request_id)

    return send


async def test_submit_reports_the_request_once(observer):
    request_id = await DeapiClient("tok").submit(_job(), model="Flux1schnell", category="image")

    assert request_id == "r1"
    [(name, args)] = observer.calls
    assert name == "request_known"
    assert args[:4] == ("c1", "r1", "image", "Flux1schnell")
    assert 0 <= args[4] < 5


async def test_submit_without_a_call_id_reports_nothing(observer):
    current_call_id.set(None)

    assert await DeapiClient("tok").submit(_job(), category="image") == "r1"
    assert observer.calls == []


async def test_failed_submit_reports_nothing(observer):
    async def send(webhook: dict[str, Any]) -> Any:
        raise SdkError("boom")

    with pytest.raises(DeapiAPIError):
        await DeapiClient("tok").submit(send, category="image")
    assert observer.calls == []


async def test_submit_survives_a_raising_observer():
    class Raising:
        def request_known(self, *args: Any) -> None:
            raise RuntimeError("observer broke")

    set_observer(Raising())  # type: ignore[arg-type]
    token = current_call_id.set("c1")
    try:
        assert await DeapiClient("tok").submit(_job(), category="image") == "r1"
    finally:
        current_call_id.reset(token)
        set_observer(None)


def _polling_job_type(function: ast.AST, after: int) -> str | None:
    """The `job_type` of the first PollingManager(...) in the function after a line."""
    found = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PollingManager"
        and node.lineno > after
    ]
    if not found:
        return None
    first = min(found, key=lambda node: node.lineno)
    for keyword in first.keywords:
        if keyword.arg == "job_type" and isinstance(keyword.value, ast.Constant):
            return str(keyword.value.value)
    return None


def test_every_submit_site_passes_the_polling_job_type():
    sites = 0
    for name in ("audio", "image", "video", "embedding"):
        tree = ast.parse((TOOLS / f"{name}.py").read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.AsyncFunctionDef, ast.FunctionDef)):
                continue
            for call in ast.walk(function):
                if not (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "submit"
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "client"
                ):
                    continue
                sites += 1
                expected = _polling_job_type(function, call.lineno)
                categories = {
                    keyword.arg: keyword.value.value
                    for keyword in call.keywords
                    if isinstance(keyword.value, ast.Constant)
                }
                assert expected is not None, f"{name}.{function.name}: no PollingManager"
                assert categories.get("category") == expected, f"{name}.{function.name}"
    assert sites == 17


@pytest.fixture
def _fresh_model_caches():
    from deapi_mcp import middleware

    clear = getattr(middleware, "clear_model_caches", None) or middleware._caches.clear
    clear()
    yield
    clear()


async def _tool(name: str) -> Any:
    from deapi_mcp.server_remote import mcp

    return {tool.name: tool.fn for tool in await mcp.list_tools(run_middleware=False)}[name]


def _scenario(name: str) -> dict[str, Any]:
    return next(scenario for scenario in SCENARIOS if scenario["name"] == name)


@pytest.mark.parametrize(
    ("name", "request_id", "category"),
    [
        ("audio_transcription_sync", "sync-1", "audio"),
        ("web_search", "web-1", "web"),
        ("web_contents", "web-1", "web"),
    ],
)
async def test_sync_tools_report_their_request_id(
    observer, _fresh_model_caches, name, request_id, category
):
    scenario = _scenario(name)

    await run_scenario(scenario, await _tool(scenario["tool"]))

    [(method, args)] = observer.calls
    assert method == "request_known"
    assert args[:3] == ("c1", request_id, category)
    assert 0 <= args[4] < 5


async def test_prompt_booster_reports_no_request(observer, _fresh_model_caches):
    """The API answers a prompt booster call without a request id, so there is nothing to report."""
    scenario = _scenario("prompt_booster")

    result = await run_scenario(scenario, await _tool(scenario["tool"]))

    assert result["result"]["success"] is True
    assert observer.calls == []
