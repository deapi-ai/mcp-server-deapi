"""A tool call fetches the model catalogue at most once, and not at all when it is warm.

The tool reads the model's card (``ensure_model_cache``) and the SDK's typed method fills
unset parameters from the same card; both read the one shared ``ModelCardCache``, so a
cold call costs one catalogue fetch and a warm one none.
"""

import pytest

from deapi_mcp.tools.audio import text_to_audio
from deapi_mcp.tools.image import text_to_image, text_to_image_price
from deapi_mcp.tools.video import text_to_video
from tests.golden_harness import fake_deapi

CALLS = [
    (text_to_image, {"prompt": "a fox", "model": "Flux1schnell"}),
    (text_to_image_price, {"prompt": "a fox", "model": "Flux1schnell"}),
    (text_to_video, {"prompt": "waves", "model": "Ltx2_3_22B_Dist_INT8"}),
    (text_to_audio, {"text": "Hello there", "model": "Kokoro"}),
]


def _catalogue_fetches(api) -> int:
    return sum(1 for r in api.requests if r["path"] == "models")


@pytest.mark.parametrize("tool, kwargs", CALLS, ids=[c[0].__name__ for c in CALLS])
async def test_a_warm_catalogue_is_not_fetched_again(tool, kwargs):
    with fake_deapi("tok-warm") as cold:
        assert (await tool(**kwargs))["success"] is True
    with fake_deapi("tok-warm") as warm:
        assert (await tool(**kwargs))["success"] is True

    assert _catalogue_fetches(cold) == 1
    assert _catalogue_fetches(warm) == 0


async def test_each_account_fetches_its_own_catalogue_once():
    for token in ("tok-one", "tok-two"):
        with fake_deapi(token) as api:
            await text_to_image(prompt="a fox", model="Flux1schnell")
            await text_to_image(prompt="a fox", model="Flux1schnell")
        assert _catalogue_fetches(api) == 1
