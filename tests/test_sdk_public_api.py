"""The server uses the deAPI SDK only through its public API.

A private SDK module (``deapi_sdk._client``, ``deapi_sdk._cards``, ...) may change in any
SDK release, so neither the server nor its tests import or patch one. An endpoint the SDK
has no method for yet goes through the public ``AsyncDeapiClient.request()``.
"""

import re
from pathlib import Path

import deapi_sdk

ROOT = Path(__file__).resolve().parent.parent
PRIVATE = re.compile(r"deapi_sdk\._|from\s+deapi_sdk\s+import\s+\(?\s*_")


def _sources():
    for folder in ("deapi_mcp", "tests"):
        yield from sorted((ROOT / folder).rglob("*.py"))


def test_no_private_sdk_module_is_used():
    offenders = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in _sources()
        if path.name != Path(__file__).name
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if PRIVATE.search(line)
    ]
    assert offenders == []


def test_every_sdk_name_the_server_imports_is_public():
    imported = set()
    for path in (ROOT / "deapi_mcp").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"from deapi_sdk import \(([^)]*)\)", text):
            imported.update(name.strip() for name in block.split(",") if name.strip())
        for line in re.findall(r"^from deapi_sdk import ([^(\n]+)$", text, re.M):
            imported.update(name.split(" as ")[0].strip() for name in line.split(","))
    assert imported, "the server imports nothing from the SDK?"
    assert sorted(imported - set(deapi_sdk.__all__)) == []
