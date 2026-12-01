"""Helpers for reading request parameters from the model's card.

The cards of the current call come from ``ensure_model_cache`` (the SDK's shared
catalogue cache). The SDK's typed methods fill unset card-driven parameters
themselves; these helpers cover what the tools decide on top of that (music's
pinned steps and guidance, a TTS model's mode). No
single number suits every model: a ``steps`` of 20 is over the limit on
Flux1schnell (max 10) and Flux_2_Klein (fixed at 4), and the video models each
fix ``fps`` at a different value.
"""

from typing import Any, Dict, Optional

from ..middleware import get_cached_model
from ..schemas import ModelInfo


def _get_model_info_section(model: Optional[ModelInfo], section: str) -> Dict[str, Any]:
    """Safely extract a section (defaults, features, limits) from model info."""
    if model is None or not isinstance(model.info, dict):
        return {}
    value = model.info.get(section)
    return value if isinstance(value, dict) else {}


def get_model_defaults(model_slug: str) -> Dict[str, Any]:
    """Get defaults dict from cached model info."""
    return _get_model_info_section(get_cached_model(model_slug), "defaults")


def get_model_features(model_slug: str) -> Dict[str, Any]:
    """Get features dict from cached model info."""
    return _get_model_info_section(get_cached_model(model_slug), "features")


def get_model_limits(model_slug: str) -> Dict[str, Any]:
    """Get limits dict from cached model info."""
    return _get_model_info_section(get_cached_model(model_slug), "limits")


def feature_enabled(model_slug: str, feature: str) -> bool:
    """True only when the card turns the flag on (true/1).

    Unknown or absent counts as off: a knob is sent only to a model known
    to take it, never guessed at a model whose card is not loaded.
    """
    value = get_model_features(model_slug).get(feature)
    return value is not None and str(value).lower() in ("1", "true")


def _to_number(value: Any) -> Any:
    """Convert string numbers from API defaults to int/float."""
    if isinstance(value, str):
        try:
            if "." in value:
                return float(value)
            return int(value)
        except (ValueError, TypeError):
            return value
    return value
