"""Tool parameters and descriptions carry no API limits: those are the API's, and change.

A bound in a ``Field`` does two things: it is published in the tool schema as
a fact, and it rejects the call before the API sees it. Both are wrong when
the real limit lives on the model card or in the API's own validation, which
changes without a release of this server: ``frames<=200`` once refused Ltx2.5's
valid 241, and a music ``duration`` of 10-600 published a range wider than any model allows.
The API applies its limits itself and answers with a clear 422; the enrichment
block prints each model's card limits.

What stays is a plain sanity floor (``>= 0``, ``>= 1``, ``> 0``) and this
server's own guard on list length (``MAX_MEDIA_INPUTS``). The same goes for
the text an agent reads: no maxima, ranges, sizes, multipliers or prices.
"""

import inspect
import re
import typing
from collections.abc import Iterator
from typing import Any

from deapi_mcp.tools import account, audio, embedding, image, prompt, utility, video, web
from deapi_mcp.utils import MAX_MEDIA_INPUTS

TOOL_MODULES = (account, audio, embedding, image, prompt, utility, video, web)

# Parameters whose limits come from the model card: they may carry a floor,
# never a ceiling.
CARD_DRIVEN = {"width", "height", "steps", "guidance_scale", "guidance", "frames", "fps", "speed"}

# Ceilings that are API-wide base rules, not card limits. Key: (tool, parameter).
# Empty: limits are the API's to set and change, so none is pinned here.
API_CONSTANT_CEILINGS: dict[tuple[str, str], float] = {}


def bounded_parameters():
    """Yield (tool, parameter, {ge/le/gt/lt: value}) for every bounded parameter."""
    for module in TOOL_MODULES:
        for name, fn in inspect.getmembers(module, inspect.iscoroutinefunction):
            if name.startswith("_") or fn.__module__ != module.__name__:
                continue
            for pname, param in inspect.signature(fn).parameters.items():
                if typing.get_origin(param.annotation) is not typing.Annotated:
                    continue
                for meta in typing.get_args(param.annotation)[1:]:
                    for m in getattr(meta, "metadata", None) or []:
                        bounds = {
                            k: getattr(m, k)
                            for k in ("ge", "le", "gt", "lt")
                            if getattr(m, k, None) is not None
                        }
                        if bounds:
                            yield name, pname, bounds


def test_every_ceiling_is_an_api_constant():
    """A ceiling not listed as an API-wide base rule is a card limit typed by hand."""
    unexpected = {
        (tool, pname): bounds
        for tool, pname, bounds in bounded_parameters()
        if ("le" in bounds or "lt" in bounds)
        and API_CONSTANT_CEILINGS.get((tool, pname)) != bounds.get("le", bounds.get("lt"))
    }
    assert not unexpected, f"static ceilings on card-driven parameters: {unexpected}"


def test_card_driven_parameters_carry_no_ceiling():
    """Belt and braces for the names that have burned us: floor only."""
    offenders = {
        (tool, pname): bounds
        for tool, pname, bounds in bounded_parameters()
        if pname in CARD_DRIVEN
        and ("le" in bounds or "lt" in bounds)
        and (tool, pname) not in API_CONSTANT_CEILINGS
    }
    assert not offenders, offenders


def test_api_constant_list_is_not_stale():
    """Every listed constant still exists in a signature — a removed bound must leave the list."""
    present = {(tool, pname) for tool, pname, _ in bounded_parameters()}
    missing = set(API_CONSTANT_CEILINGS) - present
    assert not missing, f"listed as API constants but no longer bounded: {missing}"


# --- the published schema and descriptions ------------------------------------------------------

# Sanity floors a schema may carry, by JSON Schema keyword.
ALLOWED_FLOORS = {"minimum": {0, 1}, "exclusiveMinimum": {0}, "minLength": {1}, "minItems": {1}}


def _walk(schema: Any, path: str) -> Iterator[tuple[str, str, Any]]:
    if isinstance(schema, dict):
        for key, value in schema.items():
            yield path, key, value
            yield from _walk(value, f"{path}.{key}")
    elif isinstance(schema, list):
        for i, item in enumerate(schema):
            yield from _walk(item, f"{path}[{i}]")


async def _tools() -> list[Any]:
    from deapi_mcp.server_remote import mcp

    return list(await mcp.list_tools(run_middleware=False))


async def test_schemas_carry_only_sanity_floors():
    """No maximum anywhere; floors only at 0 or 1; list length only this server's own guard."""
    offenders = []
    for tool in await _tools():
        for path, key, value in _walk(tool.parameters, tool.name):
            if key in ("maximum", "exclusiveMaximum", "maxLength"):
                offenders.append((path, key, value))
            elif key == "maxItems" and value != MAX_MEDIA_INPUTS:
                offenders.append((path, key, value))
            elif key in ALLOWED_FLOORS and value not in ALLOWED_FLOORS[key]:
                offenders.append((path, key, value))
    assert not offenders, offenders


# What a limit or a price looks like in prose. Examples and identifiers stay allowed
# ("e.g. 'en'", "-1 for random", "ISO 3166-1", a model slug with digits in it).
LIMIT_PATTERNS = [
    r"\b(max|min|maximum|minimum|up to|at most|at least|caps? (it )?at|limit(ed)? to)\s*~?\d",
    r"\b\d+(\.\d+)?\s*(MB|MiB|KB|GB|chars?|characters|px|pixels|seconds|secs?|minutes|mins?)\b",
    r"\b\d+(\.\d+)?\s*s\b",
    r"(?<!ISO )\b\d+(\.\d+)?\s*[-–]\s*\d+(\.\d+)?\b",
    r"\b\d+(\.\d+)?x\b|\bx\d|~\d",
    r"\$\s*\d|\bUSD\s*\d|\d\s*(USD|cents?)\b",
    r"\b(doubles|triples|quadruples|halves) the price\b",
]


async def test_descriptions_quote_no_limits_or_prices():
    """Limits and prices are the API's and change: descriptions point to the model list."""
    offenders = []
    for tool in await _tools():
        texts = [("description", tool.description or "")]
        for name, prop in (tool.parameters.get("properties") or {}).items():
            texts.append((name, prop.get("description") or ""))
        for where, text in texts:
            for pattern in LIMIT_PATTERNS:
                match = re.search(pattern, text)
                if match:
                    offenders.append((tool.name, where, match.group(0)))
    assert not offenders, offenders
