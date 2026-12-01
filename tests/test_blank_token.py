"""A blank caller token is no token: it never falls back to a key in the server's environment."""

import pytest

from deapi_mcp import deapi_client
from deapi_mcp.auth import current_deapi_token, get_current_token
from tests.golden_harness import FakeDeapi, fake_deapi

SERVER_KEY = "server-environment-key-0123456789"


@pytest.fixture(autouse=True)
def server_key_in_env(monkeypatch):
    monkeypatch.setenv("DEAPI_API_KEY", SERVER_KEY)


@pytest.mark.parametrize("token", [None, "", " ", "\t\n "])
def test_a_blank_token_is_refused(token):
    reset = current_deapi_token.set(token)
    try:
        with pytest.raises(ValueError):
            get_current_token()
    finally:
        current_deapi_token.reset(reset)


@pytest.mark.parametrize("token", ["", "   "])
async def test_a_blank_key_never_reaches_the_api_with_the_servers_key(token):
    from deapi_mcp.tools.utility import get_balance

    api = FakeDeapi(SERVER_KEY)
    with fake_deapi(SERVER_KEY, fake=api):
        reset = current_deapi_token.set(token)
        try:
            out = await get_balance()
        finally:
            current_deapi_token.reset(reset)
    assert out["success"] is False
    assert api.requests == []


async def test_a_client_built_with_a_blank_key_sends_nothing():
    api = FakeDeapi(SERVER_KEY)
    with fake_deapi(SERVER_KEY, fake=api):
        with pytest.raises(deapi_client.DeapiRequestError):
            async with deapi_client.DeapiClient(api_token="   "):
                pass
    assert api.requests == []
