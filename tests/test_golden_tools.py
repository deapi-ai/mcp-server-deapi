"""Golden results: what every tool sends to deAPI and what it returns, call by call.

The scenarios and the fake API are in ``tests/golden_harness.py``; the recorded answers
in ``tests/fixtures/golden/tools.json``. A failure here is a change in what a tool sends
or returns. If it is intended, regenerate with ``GOLDEN_UPDATE=1 pytest
tests/test_golden_tools.py`` and explain each difference in the change's description.
"""

import json
import os
from typing import Any, Dict

import pytest

from tests.golden_harness import GOLDEN_FILE, SCENARIOS, run_scenario

UPDATE = os.environ.get("GOLDEN_UPDATE") == "1"


@pytest.fixture(scope="module")
def golden() -> Dict[str, Any]:
    if UPDATE or not GOLDEN_FILE.exists():
        return {}
    data: Dict[str, Any] = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def recorded() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    yield out
    if UPDATE:
        GOLDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        ordered = {s["name"]: out[s["name"]] for s in SCENARIOS if s["name"] in out}
        GOLDEN_FILE.write_text(
            json.dumps(ordered, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


@pytest.fixture(autouse=True)
def _fresh_model_caches():
    """Each scenario starts with an empty catalogue cache, so it records the fetch it makes."""
    from deapi_mcp import middleware

    clear = getattr(middleware, "clear_model_caches", None) or middleware._caches.clear
    clear()
    yield
    clear()


async def _registry() -> Dict[str, Any]:
    from deapi_mcp.server_remote import mcp

    return {tool.name: tool.fn for tool in await mcp.list_tools(run_middleware=False)}


async def test_every_registered_tool_has_a_scenario():
    registered = set(await _registry())
    covered = {scenario["tool"] for scenario in SCENARIOS}
    assert registered - covered == set(), "tools without a golden scenario"
    assert covered - registered == set(), "scenarios for tools that are not registered"


def test_scenario_names_are_unique():
    names = [scenario["name"] for scenario in SCENARIOS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["name"] for s in SCENARIOS])
async def test_golden(scenario, golden, recorded):
    tool = (await _registry())[scenario["tool"]]
    got = json.loads(json.dumps(await run_scenario(scenario, tool)))
    recorded[scenario["name"]] = got
    if UPDATE:
        return
    assert scenario["name"] in golden, "no golden result: regenerate with GOLDEN_UPDATE=1"
    want = golden[scenario["name"]]
    assert got["requests"] == want["requests"]
    assert got["result"] == want["result"]
