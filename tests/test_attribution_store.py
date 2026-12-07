import fakeredis
import pytest
from redis.exceptions import RedisError

from deapi_mcp import attribution_store as mod
from deapi_mcp.attribution import Attribution
from deapi_mcp.attribution_store import (
    BREAKER_SECONDS,
    CLIENT_TTL,
    CONN_TTL,
    InMemoryAttributionStore,
    RedisAttributionStore,
    client_key,
    conn_key,
    get_attribution_store,
    reset_attribution_store,
)
from deapi_mcp.config import settings


@pytest.fixture(autouse=True)
def _prefix(monkeypatch):
    monkeypatch.setattr(settings, "redis_prefix", "test_")
    yield
    reset_attribution_store()


@pytest.fixture
def redis_client():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


async def test_add_then_get_round_trips_and_sets_ttl(redis_client):
    store = RedisAttributionStore(redis_client)
    assert await store.get_client_info("attr_client:a") is None
    assert await store.add_client_info("attr_client:a", "Raycast", None) is True
    assert await store.get_client_info("attr_client:a") == ("Raycast", None)
    ttl = await redis_client.ttl("test_attr_client:a")
    assert CLIENT_TTL - 5 < ttl <= CLIENT_TTL


async def test_add_keeps_the_first_client_and_its_expiry(redis_client):
    store = RedisAttributionStore(redis_client)
    assert await store.add_client_info("attr_client:a", "Raycast", "1") is True
    await redis_client.expire("test_attr_client:a", 100)
    assert await store.add_client_info("attr_client:a", "Cursor", "2") is False
    assert await store.get_client_info("attr_client:a") == ("Raycast", "1")
    assert await redis_client.ttl("test_attr_client:a") <= 100


async def test_claim_is_true_once_then_false_and_has_ttl(redis_client):
    store = RedisAttributionStore(redis_client)
    assert await store.claim("attr_conn:a") is True
    assert await store.claim("attr_conn:a") is False
    ttl = await redis_client.ttl("test_attr_conn:a")
    assert CONN_TTL - 5 < ttl <= CONN_TTL


async def test_keys_carry_the_configured_prefix(redis_client, monkeypatch):
    monkeypatch.setattr(settings, "redis_prefix", "other_")
    store = RedisAttributionStore(redis_client)
    await store.add_client_info("attr_client:a", "n", "v")
    await store.claim("attr_conn:a")
    assert sorted(await redis_client.keys("*")) == ["other_attr_client:a", "other_attr_conn:a"]


class _FailingClient:
    def __init__(self):
        self.calls = 0

    async def get(self, *args, **kwargs):
        self.calls += 1
        raise RedisError("down")

    set = get


async def test_redis_error_opens_the_breaker(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    client = _FailingClient()
    store = RedisAttributionStore(client)
    assert await store.get_client_info("k") is None
    assert client.calls == 1
    assert await store.claim("k") is True
    assert await store.add_client_info("k", "n", "v") is False
    assert client.calls == 1
    now[0] += BREAKER_SECONDS + 1
    assert await store.get_client_info("k") is None
    assert client.calls == 2


async def test_add_error_opens_the_breaker():
    client = _FailingClient()
    store = RedisAttributionStore(client)
    assert await store.add_client_info("k", "n", "v") is False
    assert client.calls == 1
    assert await store.get_client_info("k") is None
    assert client.calls == 1


async def test_timeout_opens_the_breaker():
    class Slow:
        async def get(self, *a, **k):
            raise TimeoutError

    store = RedisAttributionStore(Slow())
    assert await store.get_client_info("k") is None


async def test_memory_store_expires_and_caps(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: now[0])
    store = InMemoryAttributionStore()
    assert await store.add_client_info("a", "n", "v") is True
    assert await store.add_client_info("a", "other", "2") is False
    assert await store.get_client_info("a") == ("n", "v")
    assert await store.claim("c") is True
    assert await store.claim("c") is False
    now[0] += CONN_TTL + 1
    assert await store.claim("c") is True
    assert await store.get_client_info("a") == ("n", "v")
    now[0] += CLIENT_TTL
    assert await store.get_client_info("a") is None
    # Expired: the next client is the first again
    assert await store.add_client_info("a", "other", "2") is True
    assert await store.get_client_info("a") == ("other", "2")

    capped = InMemoryAttributionStore(max_entries=3)
    for i in range(5):
        await capped.add_client_info(f"k{i}", str(i), None)
    assert await capped.get_client_info("k0") is None
    assert await capped.get_client_info("k1") is None
    assert await capped.get_client_info("k4") == ("4", None)


async def test_factory_picks_memory_without_a_host(monkeypatch):
    monkeypatch.setattr(settings, "redis_host", None)
    reset_attribution_store()
    store = get_attribution_store()
    assert isinstance(store, InMemoryAttributionStore)
    assert get_attribution_store() is store


async def test_factory_picks_redis_with_a_host(monkeypatch):
    monkeypatch.setattr(settings, "redis_host", "redis.example.com")
    reset_attribution_store()
    assert isinstance(get_attribution_store(), RedisAttributionStore)


def test_key_helpers():
    a = client_key("fp", "raycast", "UA/1")
    assert a.startswith("attr_client:fp:raycast:") and len(a.split(":")[-1]) == 16
    assert client_key("fp", None, "UA/1").startswith("attr_client:fp::")
    c = conn_key("fp", Attribution("raycast", "Raycast", "1"), "2026120212")
    assert c.startswith("attr_conn:fp:") and c.endswith(":2026120212")
    assert c != conn_key("fp", Attribution("raycast", "Raycast", "2"), "2026120212")
