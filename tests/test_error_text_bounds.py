"""Text taken from an API error body into a tool result is bounded.

An unexpected body (a huge message, a long field list, an odd code) reaches the agent cut to
MAX_MESSAGE_LENGTH characters, ending in an ellipsis, the same bound as the SDK's.
"""

import pytest

from deapi_mcp.api_errors import MAX_MESSAGE_LENGTH, SHORT_TEXT_LENGTH, clip
from deapi_mcp.tools.embedding import text_to_embedding
from deapi_mcp.tools.utility import get_balance
from deapi_mcp.tools.web import web_search
from tests.golden_harness import fake_deapi

HUGE = "x" * 50_000
# The tool's own prose around the API's text: "API error: " and the like.
SLACK = 400


def test_clip():
    assert clip("short") == "short"
    cut = clip("y" * 3000)
    assert len(cut) == MAX_MESSAGE_LENGTH and cut.endswith("…")


async def _error_of(tool, route, status, body, **kwargs):
    with fake_deapi("tok-bounds", errors={route: [(status, body, {})] * 4}):
        out = await tool(**kwargs)
    assert out["success"] is False
    return out["error"]


@pytest.mark.parametrize("status", [400, 500, 401, 429])
async def test_a_huge_message_is_cut(status):
    error = await _error_of(get_balance, "GET account/balance", status, {"message": HUGE})
    assert len(error) <= MAX_MESSAGE_LENGTH + SLACK
    assert "…" in error


async def test_a_huge_field_list_is_cut():
    body = {
        "message": "The given data was invalid.",
        "errors": {f"field_{i}": ["is wrong " * 20] for i in range(500)},
    }
    error = await _error_of(text_to_embedding, "POST embeddings", 422, body, input="one")
    assert len(error) <= MAX_MESSAGE_LENGTH + SLACK
    assert error.endswith("…")


async def test_a_huge_code_is_cut():
    body = {"message": "Forbidden.", "code": "c" * 10_000}
    error = await _error_of(get_balance, "GET account/balance", 403, body)
    assert len(error) <= SHORT_TEXT_LENGTH + SLACK


async def test_a_huge_code_on_a_web_error_is_cut():
    body = {"message": "Bad request.", "code": "c" * 10_000}
    error = await _error_of(web_search, "POST web/search", 400, body, query="q")
    assert len(error) <= SHORT_TEXT_LENGTH + SLACK
