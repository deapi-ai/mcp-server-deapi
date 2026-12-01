"""The model catalogue is per account: one user's catalogue never serves another user.

The catalogue lives in the deAPI SDK's ``ModelCardCache`` (``deapi_client.CARDS``), which
keys it by an HMAC of the API key, bounds it (LRU) and refetches a missing slug at most
once per ``miss_cooldown``; the SDK's own tests cover those mechanics. These check what
the server builds on them: each call reads its own account's cards, and the catalogue is
fetched once per account, not once per call.
"""

import asyncio
import contextlib
from unittest.mock import MagicMock

import httpx
import pytest

from deapi_mcp import deapi_client
from deapi_mcp.auth import current_deapi_token
from deapi_mcp.middleware import (
    ModelEnrichmentMiddleware,
    clear_model_caches,
    ensure_model_cache,
    get_cached_model,
)

TOKEN_A = "token-a-0123456789"
TOKEN_B = "token-b-0123456789"


def model(slug: str, steps: int = 4) -> dict:
    return {
        "name": slug,
        "slug": slug,
        "inference_types": ["txt2img"],
        "info": {"defaults": {"steps": steps}},
    }


# Account A has a private model; account B has a different one. Both share Flux.
CATALOGUES = {
    TOKEN_A: [model("Flux1schnell"), model("PrivateA", steps=8)],
    TOKEN_B: [model("Flux1schnell"), model("PrivateB", steps=12)],
}


class Api:
    """/models answering each key with its own account's catalogue."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.catalogues = {token: list(models) for token, models in CATALOGUES.items()}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        token = request.headers["authorization"].removeprefix("Bearer ")
        self.calls.append(token)
        data = self.catalogues[token]
        return httpx.Response(200, json={"data": data, "meta": {"last_page": 1}})


@pytest.fixture
def api(monkeypatch):
    handler = Api()
    pool = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(deapi_client, "_shared_http_client", lambda: pool)
    clear_model_caches()
    yield handler
    clear_model_caches()


@contextlib.contextmanager
def as_user(token: str):
    reset = current_deapi_token.set(token)
    try:
        yield
    finally:
        current_deapi_token.reset(reset)


async def _cards_of(token: str, slug: str):
    with as_user(token):
        await ensure_model_cache(model=slug)
        return get_cached_model(slug)


async def test_each_user_sees_only_their_own_models(api):
    assert (await _cards_of(TOKEN_A, "PrivateA")) is not None
    assert (await _cards_of(TOKEN_B, "PrivateA")) is None
    card_b = await _cards_of(TOKEN_B, "PrivateB")
    assert card_b is not None and card_b.info["defaults"]["steps"] == 12


async def test_tool_descriptions_never_show_another_users_models(api):
    tool = MagicMock()
    tool.name = "text_to_image"
    tool.description = "Generate images"
    tool.model_copy = lambda update: MagicMock(name="copy", description=update["description"])

    async def call_next(ctx):
        return [tool]

    with as_user(TOKEN_A):
        listed_a = await ModelEnrichmentMiddleware().on_list_tools(MagicMock(), call_next)
    with as_user(TOKEN_B):
        listed_b = await ModelEnrichmentMiddleware().on_list_tools(MagicMock(), call_next)

    assert "PrivateA" in listed_a[0].description and "PrivateB" not in listed_a[0].description
    assert "PrivateB" in listed_b[0].description and "PrivateA" not in listed_b[0].description


async def test_catalogue_is_fetched_once_per_user_within_ttl(api):
    for _ in range(3):
        await _cards_of(TOKEN_A, "Flux1schnell")
        await _cards_of(TOKEN_B, "Flux1schnell")
    assert sorted(api.calls) == [TOKEN_A, TOKEN_B]


async def test_a_model_missing_from_the_catalogue_refetches_it(api, monkeypatch):
    """A model the account just gained is found without waiting out the TTL."""
    monkeypatch.setattr(deapi_client.CARDS, "miss_cooldown", 0.0)
    assert (await _cards_of(TOKEN_A, "NewModel")) is None
    api.catalogues[TOKEN_A].append(model("NewModel"))
    assert (await _cards_of(TOKEN_A, "NewModel")) is not None
    assert api.calls == [TOKEN_A, TOKEN_A]


async def test_the_miss_refresh_is_rate_limited(api, monkeypatch):
    monkeypatch.setattr(deapi_client.CARDS, "miss_cooldown", 3600.0)
    for _ in range(5):
        assert (await _cards_of(TOKEN_A, "Unknown")) is None
    assert api.calls == [TOKEN_A]


async def test_concurrent_calls_of_one_user_fetch_once(api):
    await asyncio.gather(*(_cards_of(TOKEN_A, "Flux1schnell") for _ in range(10)))
    assert api.calls == [TOKEN_A]


async def test_concurrent_users_in_separate_tasks_stay_apart(api):
    async def private_of(token: str):
        slug = "PrivateA" if token == TOKEN_A else "PrivateB"
        other = "PrivateB" if token == TOKEN_A else "PrivateA"
        mine = await _cards_of(token, slug)
        theirs = await _cards_of(token, other)
        return mine is not None, theirs is None

    results = await asyncio.gather(*(private_of(t) for t in [TOKEN_A, TOKEN_B] * 5))
    assert all(mine and not_theirs for mine, not_theirs in results)


async def test_one_calls_cards_are_not_seen_by_another_call(api):
    """The cards a call loaded live in its own context, not in a module global."""

    async def call_a():
        return await _cards_of(TOKEN_A, "PrivateA")

    assert await asyncio.create_task(call_a()) is not None
    # This task never loaded a card, so it reads none, whatever another call loaded.
    assert get_cached_model("PrivateA") is None


def test_the_cache_keeps_a_bounded_number_of_accounts():
    """About 0.2 MiB per catalogue: 256 accounts bound the cache to tens of MiB per process."""
    assert deapi_client.CARDS.max_entries == deapi_client.MODEL_CACHE_ACCOUNTS == 256
