"""Tests for caller-supplied webhooks on generation tools.

The API accepts webhook_url / webhook_secret on every generation endpoint and
MCP exposed neither. These belong to the caller: the tool still polls and
returns the result, and the webhook notifies the caller's own systems.

Validation is done once, in the client, so the eighteen tools that forward
the fields cannot drift from each other or from the API's rules.
"""

import inspect

import pytest

from deapi_mcp.deapi_client import DeapiClient, DeapiRequestError, webhook_payload_fields

URL = "https://hooks.example.com/deapi"
SECRET = "x" * 32


class TestWebhookPayloadFields:
    """The API's webhook rules that are not limits; lengths are left to the API."""

    def test_nothing_given_adds_nothing(self):
        assert webhook_payload_fields(None, None) == {}

    def test_url_alone_is_allowed(self):
        assert webhook_payload_fields(URL, None) == {"webhook_url": URL}

    def test_secret_requires_url(self):
        """required_with:webhook_secret — the API rejects a secret on its own."""
        with pytest.raises(DeapiRequestError, match="requires webhook_url"):
            webhook_payload_fields(None, SECRET)

    def test_url_must_be_https(self):
        with pytest.raises(DeapiRequestError, match="https"):
            webhook_payload_fields("http://hooks.example.com/x", None)

    @pytest.mark.parametrize("length", [1, 31, 32, 255, 256, 4096])
    def test_secret_length_is_left_to_the_api(self, length):
        """Lengths are the API's and may change: any secret is sent, and a 422 says why."""
        assert webhook_payload_fields(URL, "s" * length)["webhook_secret"] == "s" * length

    def test_url_length_is_left_to_the_api(self):
        long_url = URL + "/" + "p" * 5000
        assert webhook_payload_fields(long_url, None) == {"webhook_url": long_url}


class TestWebhookArguments:
    """The webhook a job carries: the caller's, checked before anything is sent."""

    async def test_the_callers_webhook_is_passed_on(self):
        async with DeapiClient(api_token="t") as client:
            assert client.webhook(URL, SECRET) == (
                {"webhook_url": URL, "webhook_secret": SECRET},
                False,
            )
            assert client.webhook(URL, None) == ({"webhook_url": URL}, False)

    async def test_absent_means_no_webhook_fields(self):
        async with DeapiClient(api_token="t") as client:
            assert client.webhook(None, None) == ({}, False)

    async def test_a_secret_without_a_url_is_refused(self):
        async with DeapiClient(api_token="t") as client:
            with pytest.raises(DeapiRequestError):
                client.webhook(None, SECRET)


class TestEveryGenerationToolForwardsWebhooks:
    """Each of the 18 generation tools must accept both fields and pass them on."""

    GENERATION_TOOLS = [
        ("deapi_mcp.tools.audio", "audio_transcription"),
        ("deapi_mcp.tools.audio", "text_to_audio"),
        ("deapi_mcp.tools.audio", "video_file_transcription"),
        ("deapi_mcp.tools.audio", "video_url_transcription"),
        ("deapi_mcp.tools.audio", "text_to_music"),
        ("deapi_mcp.tools.audio", "audio_url_transcription"),
        ("deapi_mcp.tools.image", "text_to_image"),
        ("deapi_mcp.tools.image", "image_to_image"),
        ("deapi_mcp.tools.image", "image_to_text"),
        ("deapi_mcp.tools.image", "image_remove_background"),
        ("deapi_mcp.tools.image", "image_upscale"),
        ("deapi_mcp.tools.video", "image_to_video"),
        ("deapi_mcp.tools.video", "text_to_video"),
        ("deapi_mcp.tools.video", "audio_to_video"),
        ("deapi_mcp.tools.video", "video_description"),
        ("deapi_mcp.tools.video", "video_upscale"),
        ("deapi_mcp.tools.embedding", "text_to_embedding"),
    ]

    @pytest.mark.parametrize("module,name", GENERATION_TOOLS)
    def test_signature_accepts_webhook_fields(self, module, name):
        import importlib

        fn = getattr(importlib.import_module(module), name)
        params = inspect.signature(fn).parameters
        assert "webhook_url" in params, f"{name} lacks webhook_url"
        assert "webhook_secret" in params, f"{name} lacks webhook_secret"
        assert params["webhook_url"].default is None
        assert params["webhook_secret"].default is None

    def test_price_tools_do_not_accept_webhooks(self):
        """Price endpoints don't accept webhook fields; exposing them there would mislead."""
        import deapi_mcp.tools.image as image

        assert "webhook_url" not in inspect.signature(image.text_to_image_price).parameters

    @pytest.mark.parametrize("module,name", GENERATION_TOOLS)
    async def test_every_tool_sends_the_callers_webhook(self, module, name):
        """What reaches the API: the job request carries both fields (JSON or form)."""
        import importlib

        from tests.golden_harness import SCENARIOS, fake_deapi

        scenario = next(s for s in SCENARIOS if s["tool"] == name)
        fn = getattr(importlib.import_module(module), name)
        with fake_deapi("tok-hooks") as api:
            result = await fn(**scenario["kwargs"], webhook_url=URL, webhook_secret=SECRET)

        assert result["success"] is True, result
        (job,) = [r for r in api.requests if r["method"] == "POST"]
        fields = job.get("json") or job.get("form") or job.get("multipart")
        assert fields["webhook_url"] == URL
        assert fields["webhook_secret"] == SECRET

    @pytest.mark.asyncio
    async def test_invalid_webhook_is_a_clean_tool_error(self):
        """A secret without a URL must not reach the API or surface as a traceback."""
        from tests.golden_harness import fake_deapi

        with fake_deapi("tok-hooks") as api:
            from deapi_mcp.tools.image import text_to_image

            result = await text_to_image(prompt="p", model="m", webhook_secret=SECRET)

        assert result["success"] is False
        # Regression: it read "Unexpected error: ..." — a rule the API enforces is not unexpected.
        assert result["error"] == "API error: webhook_secret requires webhook_url"
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_invalid_webhook_is_not_mistaken_for_a_bad_file(self):
        """Tools with a file-format ValueError handler must not relabel a webhook error."""
        from tests.golden_harness import fake_deapi

        with fake_deapi("tok-hooks") as api:
            from deapi_mcp.tools.video import video_upscale

            result = await video_upscale(
                video="data:video/mp4;base64,AAAA",
                model="m",
                webhook_url="http://insecure.example/x",
            )

        assert result["success"] is False
        assert result["error"] == "API error: webhook_url must use https"
        assert [r for r in api.requests if r["method"] == "POST"] == []
