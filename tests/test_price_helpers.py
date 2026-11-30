"""Tests for price calculation payload helpers."""

from deapi_mcp.middleware import forget_models, remember_models
from deapi_mcp.schemas import ModelInfo
from deapi_mcp.tools._price_helpers import (
    _to_number,
    get_model_defaults,
    get_model_features,
    resolve_from_card,
)


def _make_model(slug, info=None):
    return ModelInfo(
        name=slug,
        slug=slug,
        inference_types=["txt2img"],
        info=info,
        loras=None,
    )


def _reset_cache():
    forget_models()


class TestToNumber:
    def test_string_int(self):
        assert _to_number("4") == 4

    def test_string_float(self):
        assert _to_number("7.5") == 7.5

    def test_already_int(self):
        assert _to_number(4) == 4

    def test_already_float(self):
        assert _to_number(7.5) == 7.5

    def test_non_numeric_string(self):
        assert _to_number("hello") == "hello"


class TestGetModelDefaults:
    def setup_method(self):
        _reset_cache()

    def teardown_method(self):
        _reset_cache()

    def test_returns_defaults(self):
        model = _make_model(
            "Flux1schnell",
            info={
                "defaults": {"steps": 4, "width": 768, "height": 768},
            },
        )
        remember_models([model])
        result = get_model_defaults("Flux1schnell")
        assert result == {"steps": 4, "width": 768, "height": 768}

    def test_returns_empty_for_unknown_model(self):
        assert get_model_defaults("UnknownModel") == {}

    def test_returns_empty_for_no_info(self):
        model = _make_model("NoInfo", info=None)
        remember_models([model])
        assert get_model_defaults("NoInfo") == {}

    def test_returns_empty_for_list_info(self):
        model = _make_model("ListInfo", info=[])
        remember_models([model])
        assert get_model_defaults("ListInfo") == {}


class TestGetModelFeatures:
    def setup_method(self):
        _reset_cache()

    def teardown_method(self):
        _reset_cache()

    def test_returns_features(self):
        model = _make_model(
            "Flux1schnell",
            info={
                "features": {"supports_guidance": "0", "supports_steps": "1"},
            },
        )
        remember_models([model])
        result = get_model_features("Flux1schnell")
        assert result["supports_guidance"] == "0"

    def test_returns_empty_for_unknown_model(self):
        assert get_model_features("Unknown") == {}


class TestResolveFromCard:
    """Generation payloads: user value, else the card's default, else nothing."""

    def setup_method(self):
        _reset_cache()
        remember_models(
            [
                _make_model(
                    "Flux1schnell",
                    info={"defaults": {"steps": "4", "width": 768, "height": 768}},
                )
            ]
        )

    def teardown_method(self):
        _reset_cache()

    def test_user_value_wins(self):
        assert resolve_from_card("Flux1schnell", {"steps": 8})["steps"] == 8

    def test_card_fills_unset(self):
        result = resolve_from_card("Flux1schnell", {"steps": None, "width": None})
        assert result == {"steps": 4, "width": 768}
        assert isinstance(result["steps"], int), "card defaults arrive as strings"

    def test_key_without_user_or_card_value_is_omitted(self):
        """Nothing is invented: the API says what the model needs, not this client."""
        result = resolve_from_card("Flux1schnell", {"steps": None, "guidance": None, "fps": None})
        assert result == {"steps": 4}

    def test_unknown_model_sends_only_what_the_user_gave(self):
        assert resolve_from_card("NoSuchModel", {"steps": None, "width": 512}) == {"width": 512}
