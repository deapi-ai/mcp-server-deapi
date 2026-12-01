"""Account and API key tools, and the switch that lets MCP change keys."""

import asyncio

import pytest

from deapi_mcp.config import settings
from deapi_mcp.tools import account
from deapi_mcp.tools.account import KEYS_DASHBOARD_URL
from tests.golden_harness import fake_deapi


@pytest.fixture
def api():
    """A fake deAPI (tests/golden_harness.py); script an answer with ``answer()``."""
    with fake_deapi("tok-account") as fake:
        yield fake


def answer(api, route, status, body):
    """Make the next request to ``route`` ("METHOD path") get this answer."""
    api.errors.setdefault(route, []).append((status, body, {}))


@pytest.fixture
def managing(monkeypatch):
    monkeypatch.setattr(settings, "key_management_tools", True)


# --- reading ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call, endpoint, params",
    [
        (lambda: account.get_account(), "account", None),
        (
            lambda: account.get_account_usage(from_date="2026-11-01", group_by="model"),
            "account/usage",
            {"from": "2026-11-01", "group_by": "model"},
        ),
        (
            lambda: account.list_payments(page=2, limit=10),
            "account/payments",
            {"page": 2, "limit": 10},
        ),
        (lambda: account.list_api_keys(), "keys", None),
        (lambda: account.get_api_key(), "key", None),
        (lambda: account.get_api_key(key_id=7), "keys/7", None),
        (lambda: account.get_api_key_usage(), "key/usage", None),
        (
            lambda: account.get_api_key_usage(key_id=7, to_date="2026-11-20"),
            "keys/7/usage",
            {"to": "2026-11-20"},
        ),
    ],
)
async def test_reads_call_the_right_endpoint(api, call, endpoint, params):
    result = await call()
    assert result["success"] is True
    sent = {"method": "GET", "path": endpoint}
    if params:
        sent["query"] = {key: str(value) for key, value in params.items()}
    assert api.requests == [sent]


async def test_an_api_key_gets_a_clear_admin_message_and_the_link(api):
    answer(api, "GET keys", 403, {"message": "Forbidden", "code": "insufficient_permissions"})
    result = await account.list_api_keys()
    assert result["success"] is False
    assert "ADMIN key" in result["error"]
    assert result["action_url"] == KEYS_DASHBOARD_URL


async def test_unknown_key_is_not_found(api):
    assert "Not found" in (await account.get_api_key(key_id=99))["error"]


# --- managing, switched off (the default) ----------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: account.create_api_key(name="Cursor"),
        lambda: account.update_api_key(key_id=3, active=False),
        lambda: account.delete_api_key(key_id=3),
    ],
    ids=["create", "update", "delete"],
)
async def test_management_off_changes_nothing_and_gives_the_link(api, call):
    assert settings.key_management_tools is False
    result = await call()
    assert result == {
        "success": False,
        "error": account.MANAGEMENT_OFF,
        "action_url": KEYS_DASHBOARD_URL,
        "changed": False,
    }
    assert api.requests == []


# --- managing, switched on --------------------------------------------------------------------


async def test_create_sends_only_the_given_fields_and_warns_about_the_secret(api, managing):
    answer(api, "POST keys", 200, {"data": {"id": 9, "name": "Cursor", "secret": "example"}})
    result = await account.create_api_key(name="Cursor", spend_limit=5.0, reset_interval="daily")
    assert api.requests == [
        {
            "method": "POST",
            "path": "keys",
            "json": {"name": "Cursor", "limit": 5.0, "reset_interval": "daily"},
        }
    ]
    assert result["success"] is True and result["key"]["secret"] == "example"
    assert "only once" in result["note"]


async def test_update_sends_a_patch_and_needs_a_field(api, managing):
    await account.update_api_key(key_id=7, active=False)
    assert api.requests == [{"method": "PATCH", "path": "keys/7", "json": {"active": False}}]
    result = await account.update_api_key(key_id=7)
    assert result["success"] is False
    assert len(api.requests) == 1


async def test_delete_sends_a_delete(api, managing):
    result = await account.delete_api_key(key_id=7)
    assert api.requests == [{"method": "DELETE", "path": "keys/7"}]
    assert result == {"success": True, "deleted": 7}


# --- registration -----------------------------------------------------------------------------


def _tools():
    from deapi_mcp.server_remote import mcp

    return {t.name: t for t in asyncio.run(mcp.list_tools(run_middleware=False))}


def test_tools_are_registered_and_annotated():
    tools = _tools()
    for name in (
        "get_account",
        "get_account_usage",
        "list_payments",
        "list_api_keys",
        "get_api_key",
        "get_api_key_usage",
    ):
        assert tools[name].annotations.read_only_hint is True, name
    # The module's server is built with the switch off: management tools only point to the
    # dashboard, so they are read-only and clients need not ask before calling them
    for name in ("create_api_key", "update_api_key", "delete_api_key"):
        assert tools[name].annotations.read_only_hint is True, name
        assert tools[name].annotations.destructive_hint is False, name


def test_switched_on_the_management_tools_are_destructive(monkeypatch):
    from fastmcp import FastMCP

    from deapi_mcp.server_remote import register_core_tools

    monkeypatch.setattr(settings, "key_management_tools", True)
    server = FastMCP(name="t")
    register_core_tools(server)
    tools = {t.name: t for t in asyncio.run(server.list_tools(run_middleware=False))}
    for name in ("create_api_key", "update_api_key", "delete_api_key"):
        assert tools[name].annotations.destructive_hint is True, name
        assert tools[name].annotations.read_only_hint is False, name
    assert tools["create_api_key"].annotations.idempotent_hint is False
    assert tools["delete_api_key"].annotations.idempotent_hint is True


def test_date_and_id_parameters_are_validated_in_the_schema():
    tools = _tools()
    usage = tools["get_account_usage"].parameters["properties"]["from_date"]
    assert any("pattern" in o for o in usage.get("anyOf", [usage]))
    key_id = tools["delete_api_key"].parameters["properties"]["key_id"]
    assert key_id.get("minimum") == 1


def test_every_tool_has_a_title_and_explicit_hints():
    """Every tool states its title and all four hints explicitly, so no client falls back to
    the protocol's defaults."""
    tools = _tools()
    assert len(tools) == 54
    account = {
        "get_account",
        "get_account_usage",
        "list_payments",
        "list_api_keys",
        "get_api_key",
        "get_api_key_usage",
    }
    keys = {"create_api_key", "update_api_key", "delete_api_key"}
    lookups = {"get_balance", "get_available_models", "check_job_status"}
    for name, tool in tools.items():
        hints = tool.annotations
        assert hints is not None, name
        assert tool.title and hints.title == tool.title, name
        assert len(name) <= 64, name
        for hint in ("read_only_hint", "destructive_hint", "idempotent_hint", "open_world_hint"):
            assert isinstance(getattr(hints, hint), bool), (name, hint)
        # open world: the web, or any URL the API fetches or posts a webhook to
        takes_url = any("url" in p for p in tool.parameters.get("properties", {}))
        assert hints.open_world_hint is (name == "web_search" or takes_url), name
        if name in keys:
            continue
        # price quotes, lookups and account reads read; everything else runs a billed job
        reads = name.endswith("_price") or name in lookups | account
        assert hints.read_only_hint is reads, name
        assert hints.idempotent_hint is reads, name
        assert hints.destructive_hint is False, name
    assert tools["text_to_image"].annotations.open_world_hint is True  # webhook_url
    assert tools["text_to_image_price"].annotations.open_world_hint is False
    assert tools["video_url_transcription_price"].annotations.open_world_hint is True
