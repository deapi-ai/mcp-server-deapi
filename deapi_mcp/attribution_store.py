"""Short-lived attribution state shared between replicas.

Holds the client identity remembered for a token (so tool calls without an initialize
request still know the client; the first client to initialize on a key keeps it until the key
expires) and the once-per-hour claim that throttles connection reports. Redis reads on the
request path time out quickly and are skipped for a while after a failure; nothing here ever
raises.
"""

import hashlib
import json
import logging
import time
from typing import Protocol

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from deapi_mcp.attribution import Attribution, warn_throttled
from deapi_mcp.auth_code_store import build_redis_client
from deapi_mcp.config import settings

logger = logging.getLogger(__name__)

CLIENT_TTL = 604800
CONN_TTL = 7200
REDIS_TIMEOUT = 0.2
BREAKER_SECONDS = 60.0
MEMORY_MAX_KEYS = 10000


class AttributionStore(Protocol):
    async def get_client_info(self, key: str) -> tuple[str | None, str | None] | None: ...

    async def add_client_info(self, key: str, name: str | None, version: str | None) -> bool:
        """Store the client unless the key already holds one; True if this call stored it."""
        ...

    async def claim(self, key: str) -> bool:
        """True the first time a key is claimed within its TTL."""
        ...


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def client_key(fingerprint: str, source: str | None, user_agent: str) -> str:
    return f"attr_client:{fingerprint}:{source or ''}:{_digest(user_agent)}"


def conn_key(fingerprint: str, attribution: Attribution, hour: str) -> str:
    parts = "|".join(
        (attribution.source or "", attribution.client_name or "", attribution.client_version or "")
    )
    return f"attr_conn:{fingerprint}:{_digest(parts)}:{hour}"


def _decode(raw: object) -> tuple[str | None, str | None] | None:
    try:
        data = json.loads(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    name, version = data.get("n"), data.get("v")
    return (
        name if isinstance(name, str) else None,
        version if isinstance(version, str) else None,
    )


class RedisAttributionStore:
    def __init__(self, client: aioredis.Redis) -> None:
        self._client = client
        self._skip_until = 0.0

    def _open(self) -> bool:
        return time.monotonic() < self._skip_until

    def _trip(self, exc: BaseException) -> None:
        self._skip_until = time.monotonic() + BREAKER_SECONDS
        warn_throttled("Attribution store unavailable, skipping Redis: %s", type(exc).__name__)

    def _key(self, key: str) -> str:
        return f"{settings.redis_prefix}{key}"

    async def get_client_info(self, key: str) -> tuple[str | None, str | None] | None:
        if self._open():
            return None
        try:
            raw = await self._client.get(self._key(key))
        except (RedisError, TimeoutError, OSError) as exc:
            self._trip(exc)
            return None
        if raw is None:
            return None
        return _decode(raw)

    async def add_client_info(self, key: str, name: str | None, version: str | None) -> bool:
        if self._open():
            return False
        try:
            return bool(
                await self._client.set(
                    self._key(key), json.dumps({"n": name, "v": version}), ex=CLIENT_TTL, nx=True
                )
            )
        except (RedisError, TimeoutError, OSError) as exc:
            self._trip(exc)
            return False

    async def claim(self, key: str) -> bool:
        if self._open():
            return True
        try:
            return bool(await self._client.set(self._key(key), "1", ex=CONN_TTL, nx=True))
        except (RedisError, TimeoutError, OSError) as exc:
            self._trip(exc)
            return True


class InMemoryAttributionStore:
    def __init__(self, max_entries: int = MEMORY_MAX_KEYS) -> None:
        self._max = max_entries
        self._data: dict[str, tuple[str | None, str | None, float]] = {}
        self._claims: dict[str, float] = {}

    def _prune(self, now: float) -> None:
        for table in (self._data, self._claims):
            for k in [k for k, v in table.items() if (v[2] if isinstance(v, tuple) else v) <= now]:
                del table[k]

    def _cap(self) -> None:
        for table in (self._data, self._claims):
            while len(table) > self._max:
                del table[next(iter(table))]

    async def get_client_info(self, key: str) -> tuple[str | None, str | None] | None:
        entry = self._data.get(key)
        if entry is None or entry[2] <= time.monotonic():
            return None
        return entry[0], entry[1]

    async def add_client_info(self, key: str, name: str | None, version: str | None) -> bool:
        now = time.monotonic()
        self._prune(now)
        if key in self._data:
            return False
        self._data[key] = (name, version, now + CLIENT_TTL)
        self._cap()
        return True

    async def claim(self, key: str) -> bool:
        now = time.monotonic()
        self._prune(now)
        if key in self._claims:
            return False
        self._claims[key] = now + CONN_TTL
        self._cap()
        return True


_store: AttributionStore | None = None


def get_attribution_store() -> AttributionStore:
    global _store
    if _store is None:
        if settings.redis_host:
            _store = RedisAttributionStore(
                build_redis_client(settings, timeout=REDIS_TIMEOUT, retries=0)
            )
        else:
            _store = InMemoryAttributionStore()
    return _store


def reset_attribution_store(store: AttributionStore | None = None) -> None:
    """Replace the store (tests); None means build the default again on next use."""
    global _store
    _store = store
