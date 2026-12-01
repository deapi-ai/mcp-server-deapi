"""Refusals from the API that need more than "API error": rate limits, retired models, 403s.

These go through the real client and SDK transport with HTTP mocked, so the number of
requests the API receives, the time spent waiting between them and the text the caller
reads are all checked.
"""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import deapi_mcp.deapi_client as dc
from deapi_mcp.config import settings
from deapi_mcp.deapi_client import (
    KEYS_DASHBOARD_URL,
    RATE_LIMIT_MAX_SLEEP,
    WRITE_MAX_RETRIES,
    DeapiAPIError,
    DeapiClient,
)
from deapi_mcp.tools import account
from deapi_mcp.tools.audio import text_to_music_price
from deapi_mcp.tools.web import web_search


class Api:
    """A MockTransport handler answering from a script of responses, keeping each request."""

    def __init__(self, *responses: httpx.Response):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        # The last response repeats once the script runs out.
        script = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        # A fresh copy each time: a response object is consumed by the client that reads it.
        return httpx.Response(script.status_code, headers=script.headers, content=script.content)

    def count(self, method: str) -> int:
        return sum(1 for r in self.requests if r.method == method)


@pytest.fixture
def api(monkeypatch):
    def install(*responses: httpx.Response) -> Api:
        handler = Api(*responses)
        transport = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(dc, "_shared_http_client", lambda: transport)
        return handler

    return install


@pytest.fixture
def sleeps(monkeypatch):
    """Record the SDK's retry sleeps instead of sleeping them."""
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    # The SDK sleeps through asyncio.sleep; patched on the module, not on the SDK's internals.
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return recorded


def rate_limited(retry_after: str | None = "30") -> httpx.Response:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return httpx.Response(429, json={"message": "Too Many Attempts."}, headers=headers)


JOB_ACCEPTED = httpx.Response(200, json={"data": {"request_id": "job-1"}})


# --- 429 ---------------------------------------------------------------------------------------


async def test_a_rate_limited_job_gives_up_within_the_tool_budget(api, sleeps):
    """A Retry-After longer than the cap fails at once: no sleep, no second POST.

    Waiting less than the API asks would only earn another 429, so the job is not
    resent; the caller is told when to try again.
    """
    recorder = api(rate_limited("120"))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "images/generations", json_data={"model": "m"})

    assert recorder.count("POST") == 1
    assert sleeps == []
    err = excinfo.value
    assert err.status_code == 429
    assert err.retry_after == 120
    assert "try again in 120 s" in str(err)
    assert "nothing was charged" in str(err)


async def test_a_short_rate_limit_is_retried_once_for_a_write(api, sleeps):
    """A paid POST is resent at most WRITE_MAX_RETRIES times, after the Retry-After."""
    recorder = api(rate_limited("2"))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "images/generations", json_data={"model": "m"})

    assert recorder.count("POST") == WRITE_MAX_RETRIES + 1 == 2
    assert sleeps == [2.0] * WRITE_MAX_RETRIES
    assert sum(sleeps) < settings.tool_max_wait
    assert "try again in 2 s" in str(excinfo.value)


async def test_the_wait_is_real_and_short(api):
    """Without a fake clock: a rate-limited submission comes back in seconds."""
    recorder = api(rate_limited("1"))
    started = time.monotonic()

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError):
            await client.request("POST", "images/generations", json_data={"model": "m"})

    assert time.monotonic() - started < RATE_LIMIT_MAX_SLEEP * WRITE_MAX_RETRIES + 5
    assert recorder.count("POST") == 2


async def test_a_rate_limit_that_clears_submits_the_job_once(api, sleeps):
    recorder = api(rate_limited("2"), JOB_ACCEPTED)

    async with DeapiClient("tok") as client:
        response = await client.request("POST", "images/generations", json_data={"model": "m"})

    assert response["data"]["request_id"] == "job-1"
    assert recorder.count("POST") == 2
    assert sleeps == [2.0]


async def test_reads_keep_their_retries_with_the_same_cap(api, sleeps):
    recorder = api(rate_limited("4"))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("GET", "account/balance")

    assert recorder.count("GET") == settings.max_retries + 1
    assert sleeps == [4.0] * settings.max_retries
    assert all(wait <= RATE_LIMIT_MAX_SLEEP for wait in sleeps)
    # A read changes nothing, so it does not talk about charges.
    assert "try again in 4 s" in str(excinfo.value)
    assert "charged" not in str(excinfo.value)


async def test_a_read_asked_to_wait_longer_than_the_cap_fails_at_once(api, sleeps):
    recorder = api(rate_limited("60"))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("GET", "account/balance")

    assert recorder.count("GET") == 1
    assert sleeps == []
    assert "try again in 60 s" in str(excinfo.value)


async def test_without_retry_after_the_caller_is_told_to_try_again_shortly(api, sleeps):
    api(rate_limited(None))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "images/generations/price", json_data={"model": "m"})

    assert excinfo.value.retry_after == 0
    assert "try again shortly" in str(excinfo.value)


async def test_a_tool_reports_when_to_try_again(api, sleeps):
    recorder = api(rate_limited("17"))

    with patch("deapi_mcp.tools.web.get_client", side_effect=lambda: DeapiClient("tok")):
        result = await web_search(query="q")

    assert result["success"] is False
    assert "Too Many Attempts." in result["error"]
    assert "try again in 17 s" in result["error"]
    # 17 s is past the 5 s this server waits, so the search is not resent.
    assert recorder.count("POST") == 1


# --- 410 model_retired ------------------------------------------------------------------------

RETIRED = {
    "message": "Model OldModel has been retired. Use NewModel instead.",
    "code": "model_retired",
    "retired_at": "2026-11-30",
    "replacement": "NewModel",
}


async def test_a_job_on_a_retired_model_names_the_replacement(api, sleeps):
    recorder = api(httpx.Response(410, json=RETIRED))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "images/generations", json_data={"model": "OldModel"})

    message = str(excinfo.value)
    assert "'OldModel'" in message
    assert "2026-11-30" in message
    assert "Use 'NewModel' instead" in message
    assert "Nothing was charged" in message
    assert excinfo.value.status_code == 410
    assert recorder.count("POST") == 1  # a 410 is final, never retried
    assert sleeps == []


async def test_a_price_on_a_retired_model_without_replacement(api):
    body = {**RETIRED, "message": "Model OldModel has been retired.", "replacement": None}
    recorder = api(httpx.Response(410, json=body))

    with (
        patch("deapi_mcp.tools.audio.get_client", side_effect=lambda: DeapiClient("tok")),
        patch("deapi_mcp.tools.audio.ensure_model_cache", new=AsyncMock(), create=True),
    ):
        result = await text_to_music_price(model="OldModel", duration=30, inference_steps=8)

    assert result["success"] is False
    assert "The model 'OldModel' has been retired (on 2026-11-30)" in result["error"]
    assert "get_available_models" in result["error"]
    assert recorder.count("POST") == 1


async def test_a_retired_model_in_a_form_body_is_named(api):
    api(httpx.Response(410, json={"message": "Retired.", "retired_at": "2026-11-30"}))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "audio/music/price", data={"model": "OldModel"})

    assert "'OldModel' has been retired (on 2026-11-30)" in str(excinfo.value)


async def test_another_410_keeps_the_api_message(api):
    api(httpx.Response(410, json={"message": "Gone", "code": "other"}))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("GET", "account/balance")

    assert str(excinfo.value) == "Gone"


# --- 403 --------------------------------------------------------------------------------------


@pytest.fixture
def account_api(api):
    def install(body: dict) -> Api:
        recorder = api(httpx.Response(403, json=body))
        return recorder

    with patch("deapi_mcp.tools.account.get_client", side_effect=lambda: DeapiClient("tok")):
        yield install


async def test_403_ip_not_allowed_points_at_the_allowlist(account_api):
    account_api({"message": "IP address not allowed.", "code": "ip_not_allowed"})

    result = await account.list_api_keys()

    assert result["success"] is False
    assert "IP allowlist" in result["error"]
    assert "ADMIN" not in result["error"]
    assert "IP address not allowed." in result["error"]
    assert result["action_url"] == KEYS_DASHBOARD_URL


async def test_403_insufficient_permissions_asks_for_an_admin_key(account_api):
    account_api({"message": "Insufficient permissions.", "code": "insufficient_permissions"})

    result = await account.list_api_keys()

    assert result["success"] is False
    assert "ADMIN key" in result["error"]
    assert result["action_url"] == KEYS_DASHBOARD_URL


async def test_403_without_a_code_is_a_suspended_account(account_api):
    account_api({"message": "Your account has been suspended."})

    result = await account.get_account()

    assert result["success"] is False
    assert "suspended" in result["error"]
    assert "ADMIN" not in result["error"]
    assert "action_url" not in result


async def test_403_with_another_code_keeps_the_api_message_and_code(account_api):
    account_api({"message": "Forbidden.", "code": "something_new"})

    result = await account.get_account()

    assert result == {"success": False, "error": "Forbidden. (code: something_new)"}


async def test_403_on_a_job_is_told_apart_too(api):
    api(httpx.Response(403, json={"message": "IP address not allowed.", "code": "ip_not_allowed"}))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("POST", "images/generations", json_data={"model": "m"})

    assert "IP allowlist" in str(excinfo.value)
    assert excinfo.value.code == "ip_not_allowed"


async def test_a_403_page_from_a_proxy_is_not_a_suspended_account(api):
    """No JSON body, so not the API's answer: nothing is said about the account."""
    api(httpx.Response(403, text="<html>Access denied</html>"))

    async with DeapiClient("tok") as client:
        with pytest.raises(DeapiAPIError) as excinfo:
            await client.request("GET", "account/balance")

    assert "suspended" not in str(excinfo.value)
    assert excinfo.value.status_code == 403


# --- 429 while waiting for a submitted job ----------------------------------------------------

JOB_ID = "7f0c1b0e-3c1d-4d55-9a8e-2b51d1f0a001"


async def test_a_rate_limit_while_polling_hands_back_the_running_job(api, sleeps):
    """The job is paid for: the answer is done=false with the job_id, never an error."""
    from deapi_mcp.tools.embedding import text_to_embedding

    recorder = api(
        httpx.Response(200, json={"data": {"request_id": JOB_ID}}),
        rate_limited("20"),
    )

    with patch("deapi_mcp.tools.embedding.get_client", side_effect=lambda: DeapiClient("tok")):
        result = await text_to_embedding(input="hello")

    assert result["success"] is True
    assert result["done"] is False
    assert result["job_id"] == JOB_ID
    assert result["rate_limited"] is True
    assert result["retry_after"] == 20
    assert "try again in 20 s" in result["message"]
    assert f"check_job_status(job_id='{JOB_ID}'" in result["message"]
    assert "Do not submit the job again" in result["message"]
    assert recorder.count("POST") == 1  # the job is never submitted twice
    # 20 s is past the 5 s this server waits, so the status read is not retried.
    assert recorder.count("GET") == 1


async def test_a_rate_limit_after_progress_keeps_the_last_status(api, sleeps):
    from deapi_mcp.polling_manager import PollingManager
    from deapi_mcp.tools._responses import build_job_response

    api(
        httpx.Response(200, json={"data": {"status": "processing", "progress": 40}}),
        rate_limited(None),
    )

    async with DeapiClient("tok") as client:
        result = await PollingManager(client, job_type="image").poll_until_complete(JOB_ID)

    response = build_job_response(result, JOB_ID)
    assert response["success"] is True and response["done"] is False
    assert response["status"] == "processing"
    assert response["progress"] == 40
    assert "try again shortly" in response["message"]
    assert "retry_after" not in response


@pytest.mark.parametrize("wait_seconds", [None, 10], ids=["no-wait", "wait"])
async def test_check_job_status_rate_limited_is_not_an_error(api, sleeps, wait_seconds):
    from deapi_mcp.tools.utility import check_job_status

    api(rate_limited("9"))

    with patch("deapi_mcp.tools.utility.get_client", side_effect=lambda: DeapiClient("tok")):
        result = await check_job_status(job_id=JOB_ID, wait_seconds=wait_seconds)

    assert result["success"] is True
    assert result["done"] is False
    assert result["job_id"] == JOB_ID
    assert result["rate_limited"] is True
    assert "try again in 9 s" in result["message"]


async def test_other_polling_errors_keep_their_tolerance(api, sleeps):
    """Only a 429 hands the job back early; a 500 is still retried, then reported."""
    from deapi_mcp.polling_manager import PollingManager

    recorder = api(httpx.Response(500, json={"message": "Server Error"}))

    async with DeapiClient("tok") as client:
        result = await PollingManager(client, job_type="image").poll_until_complete(JOB_ID)

    assert result.success is False
    assert result.job_id == JOB_ID
    assert not result.rate_limited
    # Three poll attempts, each with the read retries of the transport.
    assert recorder.count("GET") == 3 * (settings.max_retries + 1)
