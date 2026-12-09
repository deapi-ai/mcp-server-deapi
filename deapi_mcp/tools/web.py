"""Web search and web page contents tools for deAPI MCP server.

Synchronous endpoints: the results are in the response body, with no job to poll.
Both answer with a bare body (no `data` wrapper), and their price endpoints answer
`{"price": ...}` at the top level.

Web search is in limited availability: an account without access gets a 404 on
every web endpoint, which the tools report in so many words. Limits and prices are
the API's and may change, so none is checked or quoted here; the API's own 422
says what it refused.
"""

import time
from typing import Annotated, Any, Literal, Optional

from deapi_sdk import is_web_search_unavailable
from pydantic import Field

from ..deapi_client import DeapiAPIError, get_client
from ..observability import notify_request_known

WEB_AVAILABILITY_NOTE = "Web search is in limited availability; accounts without access get a 404."

_TEXT_HELP = "Return each page as clean text"
_TEXT_MAX_HELP = (
    "Cap on the characters of text returned per page (implies text). Leave unset for the "
    "API's default cap"
)
_EXCERPTS_HELP = "Return the passages of each page most relevant to the query"
_EXCERPTS_QUERY_HELP = "Steer the excerpts towards this question instead (implies excerpts)"
_SUMMARY_HELP = "Return an AI-written summary of each page. Billed per page"
_SUMMARY_QUERY_HELP = "Focus the summary on this question (implies summary)"
_FRESHNESS_HELP = (
    "Re-fetch a page whose stored copy is older than this many hours; 0 always fetches it "
    "live. Leave unset to accept the stored copy"
)


def _option(flag: Optional[bool], refined: Any) -> Any:
    """One content option as the SDK takes it: the refinement, else True, else unset.

    ``text_max_length`` / ``excerpts_query`` / ``summary_query`` imply their option; a
    flag left unset (or False) asks for nothing, so nothing is sent.
    """
    if refined is not None:
        return refined
    return True if flag else None


def _options(
    text: Optional[bool],
    text_max_length: Optional[int],
    excerpts: Optional[bool],
    excerpts_query: Optional[str],
    summary: Optional[bool],
    summary_query: Optional[str],
    freshness_hours: Optional[int],
) -> dict[str, Any]:
    return {
        "text": _option(text, text_max_length),
        "excerpts": _option(excerpts, excerpts_query),
        "summary": _option(summary, summary_query),
        "freshness_hours": freshness_hours,
    }


def _contents_options(**kwargs: Any) -> dict[str, Any]:
    """Web contents options. The API refuses a call that asks for no content (it would be
    paid for nothing); asking for nothing here means the page text."""
    options = _options(**kwargs)
    if not any(options[key] for key in ("text", "excerpts", "summary")):
        options["text"] = True
    return options


def _web_error(e: DeapiAPIError) -> dict[str, Any]:
    """No web search for this account (a 404), or anything else as the API worded it."""
    if e.cause is not None and is_web_search_unavailable(e.cause):
        return {
            "success": False,
            "error": (
                f"Web search is not available for this account. {WEB_AVAILABILITY_NOTE} "
                f"(API: {e})"
            ),
        }
    code = e.code  # bounded, like the rest of the error text
    suffix = f" (code: {code})" if code else ""
    return {"success": False, "error": f"API error: {e}{suffix}"}


def _report_web_request(found: Any, started: float) -> None:
    """Tell the observer which request a web call created, when the answer names one."""
    request_id = found.model_dump(exclude_unset=True).get("request_id")
    if request_id is not None:
        notify_request_known(str(request_id), "web", None, time.monotonic() - started)


def _web_result(found: Any) -> dict[str, Any]:
    """The call's results, with the pages that could not be read listed on their own.

    A page that is not `ok` carries only `url`, `status` and sometimes `reason` (e.g.
    `fetch_failed`), and is not charged; listing them keeps them from passing for empty
    pages. Pages are given as the API sent them (only the fields it filled).
    """
    if "results" not in found.model_fields_set:
        return {"success": False, "error": "The API answered without results."}
    answer = found.model_dump(exclude_unset=True)
    results = answer["results"]
    response: dict[str, Any] = {
        "success": True,
        "request_id": answer.get("request_id"),
        "cost": answer.get("cost"),
        "results": results,
    }
    not_read = [
        {k: page[k] for k in ("url", "status", "reason") if k in page}
        for page in results
        if page.get("status") not in (None, "ok")
    ]
    if not_read:
        response["not_read"] = not_read
    return response


def _price_result(quote: dict[str, Any]) -> dict[str, Any]:
    # Same shape as the other price tools: 'price' holds the API's price object.
    return {"success": True, "price": {"price": quote.get("price")}}


# ----------------------------------------------------------------------------- parameters

Query = Annotated[str, Field(description="What to search for, in natural language")]
Goal = Annotated[
    Optional[str],
    Field(
        description="What the results are for, in your own words (e.g. 'peer-reviewed sources "
        "from the last year'). Helps rank them; not searched for itself"
    ),
]
Mode = Annotated[
    Optional[Literal["quick", "balanced"]],
    Field(
        description="'quick': fastest and cheapest, for fact lookups; no summary or "
        "freshness_hours. 'balanced' (the API's default): better ranking, for research"
    ),
]
Limit = Annotated[
    Optional[int],
    Field(ge=1, description="Maximum number of results. Leave unset for the API's default"),
]
OnlyDomains = Annotated[
    Optional[list[str]],
    Field(description="Return results from these hostnames only, e.g. ['arxiv.org']"),
]
SkipDomains = Annotated[
    Optional[list[str]], Field(description="Never return results from these hostnames")
]
PublishedAfter = Annotated[
    Optional[str],
    Field(description="Only pages published on or after this ISO 8601 date or date-time"),
]
PublishedBefore = Annotated[
    Optional[str],
    Field(description="Only pages published on or before this ISO 8601 date or date-time"),
]
Country = Annotated[
    Optional[str],
    Field(
        description="ISO 3166-1 alpha-2 code, e.g. 'PL'. A ranking preference, not a filter: "
        "the language of the query weighs more"
    ),
]
Text = Annotated[Optional[bool], Field(description=_TEXT_HELP)]
TextMaxLength = Annotated[Optional[int], Field(ge=1, description=_TEXT_MAX_HELP)]
Excerpts = Annotated[Optional[bool], Field(description=_EXCERPTS_HELP)]
ExcerptsQuery = Annotated[Optional[str], Field(description=_EXCERPTS_QUERY_HELP)]
Summary = Annotated[Optional[bool], Field(description=_SUMMARY_HELP)]
SummaryQuery = Annotated[Optional[str], Field(description=_SUMMARY_QUERY_HELP)]
Freshness = Annotated[Optional[int], Field(ge=0, description=_FRESHNESS_HELP)]
Urls = Annotated[
    list[str],
    Field(min_length=1, description="http(s) URLs of the pages to read, no duplicates"),
]


# ----------------------------------------------------------------------------- tools


async def web_search(
    query: Query,
    goal: Goal = None,
    mode: Mode = None,
    limit: Limit = None,
    only_domains: OnlyDomains = None,
    skip_domains: SkipDomains = None,
    published_after: PublishedAfter = None,
    published_before: PublishedBefore = None,
    country: Country = None,
    text: Text = None,
    text_max_length: TextMaxLength = None,
    excerpts: Excerpts = None,
    excerpts_query: ExcerptsQuery = None,
    summary: Summary = None,
    summary_query: SummaryQuery = None,
    freshness_hours: Freshness = None,
) -> dict[str, Any]:
    """Search the live web and get ranked results (url, title, date) in this response.

    Use it to find sources you do not have yet: fresh facts, news, documentation,
    citations. When you already know the URLs, use web_contents to read them instead.
    Results are links and metadata unless you ask for page content in the same call:
    text, excerpts (passages relevant to the query) or summary. Ask only for what you
    need: full text of many results makes a long answer. Before a large request (many
    results, summaries), quote it with web_search_price. Synchronous: no job, no polling.

    Web search is in limited availability; accounts without access get a 404, which
    this tool reports as not available for the account.

    Returns:
        dict: Contains 'success', 'results' (each with 'url' and, when the page has them,
              'title', 'published_at', 'author', 'image', plus the content asked for),
              'cost' (USD charged) and 'request_id'. Pages that could not be read are
              also listed under 'not_read' with their 'status' and 'reason'
    """
    try:
        client = get_client()
        async with client:
            started = time.monotonic()
            async with client.call(write=True):
                found = await client.sdk.web.search(
                    query=query,
                    goal=goal,
                    mode=mode,
                    limit=limit,
                    only_domains=only_domains,
                    skip_domains=skip_domains,
                    published_after=published_after,
                    published_before=published_before,
                    country=country,
                    **_options(
                        text=text,
                        text_max_length=text_max_length,
                        excerpts=excerpts,
                        excerpts_query=excerpts_query,
                        summary=summary,
                        summary_query=summary_query,
                        freshness_hours=freshness_hours,
                    ),
                )
            _report_web_request(found, started)
            return _web_result(found)

    except DeapiAPIError as e:
        return _web_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def web_search_price(
    query: Query,
    goal: Goal = None,
    mode: Mode = None,
    limit: Limit = None,
    only_domains: OnlyDomains = None,
    skip_domains: SkipDomains = None,
    published_after: PublishedAfter = None,
    published_before: PublishedBefore = None,
    country: Country = None,
    text: Text = None,
    text_max_length: TextMaxLength = None,
    excerpts: Excerpts = None,
    excerpts_query: ExcerptsQuery = None,
    summary: Summary = None,
    summary_query: SummaryQuery = None,
    freshness_hours: Freshness = None,
) -> dict[str, Any]:
    """Quote a web_search call with the same parameters, without running it. Free.

    The price follows the mode, the number of results and whether summaries are asked
    for. Web search is in limited availability; accounts without access get a 404.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            quote = await client.quote(
                lambda: client.sdk.web.search_price(
                    query=query,
                    goal=goal,
                    mode=mode,
                    limit=limit,
                    only_domains=only_domains,
                    skip_domains=skip_domains,
                    published_after=published_after,
                    published_before=published_before,
                    country=country,
                    **_options(
                        text=text,
                        text_max_length=text_max_length,
                        excerpts=excerpts,
                        excerpts_query=excerpts_query,
                        summary=summary,
                        summary_query=summary_query,
                        freshness_hours=freshness_hours,
                    ),
                )
            )
            return _price_result(quote)

    except DeapiAPIError as e:
        return _web_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def web_contents(
    urls: Urls,
    text: Text = None,
    text_max_length: TextMaxLength = None,
    excerpts: Excerpts = None,
    excerpts_query: ExcerptsQuery = None,
    summary: Summary = None,
    summary_query: SummaryQuery = None,
    freshness_hours: Freshness = None,
) -> dict[str, Any]:
    """Read web pages you already have the URLs of: their text, excerpts or a summary.

    Use it for known links (from the user, from web_search, from a document). To find
    pages first, use web_search, which can return the same content for its results.
    Ask for text, excerpts and/or summary; with none of them set you get the text.
    Each kind is billed per page read, so ask only for what you need, and quote many
    URLs or several kinds with web_contents_price first. Results come back in the order
    of `urls`; one page that cannot be read does not fail the others and is not charged.
    Synchronous: no job, no polling.

    Web search is in limited availability; accounts without access get a 404, which
    this tool reports as not available for the account.

    Returns:
        dict: Contains 'success', 'results' (per URL: 'url', 'status' and, when 'ok', the
              content asked for), 'cost' (USD charged, only for pages read) and
              'request_id'. Pages not read are also listed under 'not_read' with their
              'status' ('not_found', 'timeout', 'blocked', 'unknown', ...) and 'reason'
              (e.g. 'fetch_failed') when the API gives one
    """
    try:
        client = get_client()
        async with client:
            started = time.monotonic()
            async with client.call(write=True):
                found = await client.sdk.web.contents(
                    urls=urls,
                    **_contents_options(
                        text=text,
                        text_max_length=text_max_length,
                        excerpts=excerpts,
                        excerpts_query=excerpts_query,
                        summary=summary,
                        summary_query=summary_query,
                        freshness_hours=freshness_hours,
                    ),
                )
            _report_web_request(found, started)
            return _web_result(found)

    except DeapiAPIError as e:
        return _web_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}


async def web_contents_price(
    urls: Urls,
    text: Text = None,
    text_max_length: TextMaxLength = None,
    excerpts: Excerpts = None,
    excerpts_query: ExcerptsQuery = None,
    summary: Summary = None,
    summary_query: SummaryQuery = None,
    freshness_hours: Freshness = None,
) -> dict[str, Any]:
    """Quote a web_contents call with the same parameters, without running it. Free.

    The quote assumes every page can be read; pages that cannot are not charged, so the
    real cost can be lower, never higher. Web search is in limited availability;
    accounts without access get a 404.

    Returns:
        dict: Contains 'success' and 'price' information
    """
    try:
        client = get_client()
        async with client:
            quote = await client.quote(
                lambda: client.sdk.web.contents_price(
                    urls=urls,
                    **_contents_options(
                        text=text,
                        text_max_length=text_max_length,
                        excerpts=excerpts,
                        excerpts_query=excerpts_query,
                        summary=summary,
                        summary_query=summary_query,
                        freshness_hours=freshness_hours,
                    ),
                )
            )
            return _price_result(quote)

    except DeapiAPIError as e:
        return _web_error(e)
    except Exception as e:
        return {"success": False, "error": f"Unexpected error: {str(e)}"}
