"""Web search and web contents: web_search, web_contents and their price tools.

These go through the real client and SDK transport with HTTP mocked, so the JSON
body the API receives and the way its answers and refusals reach the caller are
both checked. Response shapes follow the public API reference.
"""

import json
import re
from unittest.mock import patch

import httpx
import pytest

import deapi_mcp.deapi_client as dc
from deapi_mcp.deapi_client import DeapiClient
from deapi_mcp.tools.web import web_contents, web_contents_price, web_search, web_search_price

REQUEST_ID = "dc260284-883c-44be-b61b-ef82a3486a50"

SEARCH_RESULTS = {
    "request_id": REQUEST_ID,
    "cost": 0.012,
    "results": [
        {
            "url": "https://example.com/flux-2",
            "title": "FLUX.2",
            "published_at": "2025-11-25T15:11:07+00:00",
            "text": "FLUX.2 ...",
        },
        {"url": "https://example.org/models", "title": "Models"},
    ],
}

CONTENTS_RESULTS = {
    "request_id": REQUEST_ID,
    "cost": 0.0012,
    "results": [
        {"url": "https://example.com/", "status": "ok", "title": "Example", "text": "Hello"},
        {"url": "https://example.com/missing", "status": "not_found"},
        {"url": "https://unreachable.example/page", "status": "unknown", "reason": "fetch_failed"},
    ],
}


class Recorder:
    """A MockTransport handler answering with one canned response; keeps the requests."""

    def __init__(self, status: int, body: dict):
        self.status = status
        self.body = body
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return httpx.Response(self.status, json=self.body)

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]

    def sent(self) -> dict:
        return json.loads(self.last.content)


@pytest.fixture
def api(monkeypatch):
    """Route the shared transport to a recorder and give the tools a real client."""

    def install(status: int, body: dict) -> Recorder:
        recorder = Recorder(status, body)
        transport = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        monkeypatch.setattr(dc, "_shared_http_client", lambda: transport)
        return recorder

    with patch("deapi_mcp.tools.web.get_client", side_effect=lambda: DeapiClient("tok")):
        yield install


# --- web_search ----------------------------------------------------------------------------------


async def test_search_returns_the_results_of_one_call(api):
    recorder = api(200, SEARCH_RESULTS)

    result = await web_search(query="FLUX.2 release")

    assert result == {
        "success": True,
        "request_id": REQUEST_ID,
        "cost": 0.012,
        "results": SEARCH_RESULTS["results"],
    }
    request = recorder.last
    assert request.method == "POST"
    assert request.url.path == "/api/v2/web/search"
    assert request.headers["authorization"] == "Bearer tok"
    assert request.headers["accept"] == "application/json"
    assert request.headers["content-type"].startswith("application/json")
    # Only what was asked for: the API applies its own defaults to the rest.
    assert recorder.sent() == {"query": "FLUX.2 release"}
    assert len(recorder.requests) == 1


async def test_search_maps_filters_and_content_options(api):
    recorder = api(200, SEARCH_RESULTS)

    await web_search(
        query="solid-state batteries",
        goal="peer-reviewed sources",
        mode="balanced",
        limit=5,
        only_domains=["arxiv.org"],
        skip_domains=["example.com"],
        published_after="2026-01-01",
        published_before="2026-06-30T00:00:00Z",
        country="PL",
        text_max_length=2000,
        excerpts=True,
        summary_query="What is new?",
        freshness_hours=24,
    )

    assert recorder.sent() == {
        "query": "solid-state batteries",
        "goal": "peer-reviewed sources",
        "mode": "balanced",
        "limit": 5,
        "only_domains": ["arxiv.org"],
        "skip_domains": ["example.com"],
        "published_after": "2026-01-01",
        "published_before": "2026-06-30T00:00:00Z",
        "country": "PL",
        "include": {
            "text": {"max_length": 2000},
            "excerpts": True,
            "summary": {"query": "What is new?"},
            "freshness_hours": 24,
        },
    }


async def test_search_options_switched_off_are_not_sent(api):
    recorder = api(200, SEARCH_RESULTS)

    await web_search(query="q", text=False, excerpts=True, excerpts_query="focus", summary=False)

    assert recorder.sent() == {"query": "q", "include": {"excerpts": {"query": "focus"}}}


async def test_search_price_quotes_the_same_body(api):
    recorder = api(200, {"price": 0.0048})

    result = await web_search_price(query="q", mode="quick", limit=3)

    assert result == {"success": True, "price": {"price": 0.0048}}
    assert recorder.last.url.path == "/api/v2/web/search/price"
    assert recorder.sent() == {"query": "q", "mode": "quick", "limit": 3}


# --- web_contents --------------------------------------------------------------------------------


async def test_contents_asks_for_text_when_nothing_is_requested(api):
    recorder = api(200, CONTENTS_RESULTS)

    await web_contents(urls=["https://example.com/"])

    assert recorder.last.url.path == "/api/v2/web/contents"
    assert recorder.sent() == {"urls": ["https://example.com/"], "text": True}


async def test_contents_maps_options_at_the_top_level(api):
    recorder = api(200, CONTENTS_RESULTS)

    await web_contents(
        urls=["https://example.com/", "https://example.org/"],
        excerpts_query="pricing",
        summary=True,
        freshness_hours=0,
    )

    assert recorder.sent() == {
        "urls": ["https://example.com/", "https://example.org/"],
        "excerpts": {"query": "pricing"},
        "summary": True,
        "freshness_hours": 0,
    }


async def test_pages_not_read_are_surfaced_with_status_and_reason(api):
    api(200, CONTENTS_RESULTS)

    result = await web_contents(
        urls=[
            "https://example.com/",
            "https://example.com/missing",
            "https://unreachable.example/page",
        ]
    )

    assert result["success"] is True
    assert result["cost"] == 0.0012
    # Every page stays in 'results', in the order of 'urls'...
    assert [page["url"] for page in result["results"]] == [
        "https://example.com/",
        "https://example.com/missing",
        "https://unreachable.example/page",
    ]
    # ...and the ones that could not be read are named on their own, so they never
    # pass for empty pages.
    assert result["not_read"] == [
        {"url": "https://example.com/missing", "status": "not_found"},
        {"url": "https://unreachable.example/page", "status": "unknown", "reason": "fetch_failed"},
    ]


async def test_contents_price_quotes_the_same_body(api):
    recorder = api(200, {"price": 0.0024})

    result = await web_contents_price(urls=["https://example.com/"], text=True, summary=True)

    assert result == {"success": True, "price": {"price": 0.0024}}
    assert recorder.last.url.path == "/api/v2/web/contents/price"
    assert recorder.sent() == {"urls": ["https://example.com/"], "text": True, "summary": True}


async def test_an_answer_without_results_is_a_failure(api):
    api(200, {"request_id": REQUEST_ID, "cost": 0})

    result = await web_contents(urls=["https://example.com/"])

    assert result["success"] is False


# --- refusals ------------------------------------------------------------------------------------

CALLS = [
    (web_search, {"query": "q"}),
    (web_search_price, {"query": "q"}),
    (web_contents, {"urls": ["https://example.com/"]}),
    (web_contents_price, {"urls": ["https://example.com/"]}),
]


@pytest.mark.parametrize("tool, kwargs", CALLS, ids=lambda x: getattr(x, "__name__", ""))
async def test_no_access_says_not_available_for_this_account(api, tool, kwargs):
    api(404, {"message": "Not Found"})

    result = await tool(**kwargs)

    assert result["success"] is False
    assert "not available for this account" in result["error"]
    assert "limited availability" in result["error"]


async def test_validation_errors_are_passed_through(api):
    message = "The limit field must not be greater than 25."
    api(422, {"message": message, "errors": {"limit": [message]}})

    result = await web_search(query="q", limit=100)

    assert result == {"success": False, "error": f"API error: {message}"}


@pytest.mark.parametrize(
    "status, body, code",
    [
        (
            503,
            {"message": "The service is at capacity. Please retry shortly.", "code": "capacity"},
            "capacity",
        ),
        (
            429,
            {"message": "Too many web calls in progress.", "code": "concurrency_limited"},
            "concurrency_limited",
        ),
        (
            422,
            {"message": "Not enough balance.", "code": "insufficient_balance"},
            "insufficient_balance",
        ),
    ],
    ids=["503", "429", "balance"],
)
async def test_errors_keep_the_api_message_and_code(api, status, body, code):
    api(status, body)

    result = await web_contents(urls=["https://example.com/"])

    assert result["success"] is False
    assert body["message"] in result["error"]
    assert f"code: {code}" in result["error"]


# --- registration --------------------------------------------------------------------------------


async def test_tools_are_registered_and_say_when_to_use_which():
    from deapi_mcp.server_remote import mcp

    tools = {t.name: t for t in await mcp.list_tools(run_middleware=False)}
    for name in ("web_search", "web_search_price", "web_contents", "web_contents_price"):
        assert name in tools, name
        assert "limited availability" in tools[name].description

    search, contents = tools["web_search"], tools["web_contents"]
    # Search finds pages; contents reads known ones; each points to the other.
    assert "use web_contents" in search.description
    assert "use web_search" in contents.description
    # Big requests are quoted first.
    assert "web_search_price" in search.description
    assert "web_contents_price" in contents.description
    assert search.parameters["required"] == ["query"]
    assert contents.parameters["required"] == ["urls"]

    # Limits and prices are the API's: no caps, no amounts in what the agent reads.
    for name in ("web_search", "web_search_price", "web_contents", "web_contents_price"):
        tool = tools[name]
        texts = [tool.description] + [
            p.get("description", "") for p in tool.parameters["properties"].values()
        ]
        for text in texts:
            assert not re.search(r"\b(20|25|50|720|2000|4096|100000)\b|\$|USD \d|\d\.\d", text), (
                name,
                text,
            )
