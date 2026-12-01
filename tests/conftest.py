"""Pytest configuration and fixtures for deAPI MCP Server tests."""

from unittest.mock import AsyncMock, Mock

import pytest
from starlette.testclient import TestClient

import deapi_mcp.oauth_endpoints as oauth_endpoints
from deapi_mcp.config import settings


@pytest.fixture(autouse=True)
def _no_client_icon_fetch(monkeypatch):
    """The sign-in screen never fetches a client's picture from the network in tests.

    tests/test_icons.py stubs the fetch itself to test it.
    """
    from deapi_mcp import client_icons

    async def no_icon(url):
        return None

    monkeypatch.setattr(client_icons, "_fetch_image", no_icon)
    client_icons.clear_icon_cache()
    yield
    client_icons.clear_icon_cache()


@pytest.fixture(autouse=True)
def _fresh_model_catalogue():
    """Every test starts with no catalogue cached and no cards loaded for its call."""
    from deapi_mcp.middleware import clear_model_caches

    clear_model_caches()
    yield
    clear_model_caches()


@pytest.fixture(autouse=True)
def _no_live_key_check(monkeypatch):
    """Tests carry made-up keys and must never ask the real API about them.

    The API key check is off by default in tests; the tests of the check turn it on
    and stub the probe (tests/test_key_verifier.py, tests/test_auth_matrix.py).
    """
    from deapi_mcp import key_verifier

    monkeypatch.setattr(settings, "verify_api_keys", False)
    key_verifier.set_key_verifier(None)
    yield
    key_verifier.set_key_verifier(None)


@pytest.fixture(scope="session")
def app_client():
    """The full app. build_app() mutates the module-level mcp, so it is built once per session."""
    from deapi_mcp.server_remote import build_app

    mp = pytest.MonkeyPatch()
    mp.setenv("DEAPI_JWT_SECRET_KEY", "x" * 40)
    mp.setenv("PUBLIC_BASE_URL", "https://mcp.test")
    mp.setattr(oauth_endpoints, "_jwt_secret_key", None)
    mp.setattr(oauth_endpoints, "_fernet", None)
    mp.setattr(settings, "enrich_tool_descriptions", False)
    app = build_app()
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        mp.undo()


@pytest.fixture(scope="session")
def auth_headers(app_client):
    return {
        "Authorization": f"Bearer {oauth_endpoints.create_jwt('test-deapi-token-123')}",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }


@pytest.fixture
def fake_api():
    """A fake deAPI on the HTTP layer (tests/golden_harness.py), with a caller's key set.

    The tools run for real against it: read what they sent with ``fake_api.fields(path)``
    and ``fake_api.files(path)``. Its catalogue is the recorded real one.
    """
    from tests.golden_harness import fake_deapi

    with fake_deapi("tok-fake-api") as api:
        yield api


@pytest.fixture
def mock_deapi_client():
    """Mock DeapiClient for testing."""
    client = AsyncMock()
    client.base_url = "https://api.deapi.ai"
    return client


@pytest.fixture
def mock_context():
    """Mock MCP context for testing."""
    context = Mock()
    context.info = Mock()
    context.warning = Mock()
    context.error = Mock()
    context.report_progress = Mock()
    return context


@pytest.fixture
def sample_job_response():
    """Sample job response from deAPI."""
    return {
        "success": True,
        "job_id": "test-job-123",
        "status": "pending",
        "message": "Job submitted successfully",
    }


@pytest.fixture
def sample_balance_response():
    """Sample balance response from deAPI."""
    return {"success": True, "balance": 100.50, "currency": "USD"}


@pytest.fixture
def sample_models_response():
    """Sample models list response from deAPI."""
    return {
        "success": True,
        "models": [
            {
                "id": "stable-diffusion-xl",
                "name": "Stable Diffusion XL",
                "type": "image",
                "capabilities": ["text-to-image", "image-to-image"],
            },
            {
                "id": "whisper-large-v3",
                "name": "Whisper Large V3",
                "type": "audio",
                "capabilities": ["transcription"],
            },
        ],
    }
