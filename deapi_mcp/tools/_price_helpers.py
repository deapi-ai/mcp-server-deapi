"""Helpers for reading request parameters from the model's card.

The cards of the current call come from ``ensure_model_cache`` (the SDK's shared
catalogue cache). The SDK's typed methods fill unset card-driven parameters
themselves; these helpers cover what the tools decide on top of that (the TTS
voice of a language, the upscale factor of a ranged model, an edit's steps). No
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


def upscale_factor_error(model_slug: str, scale: Optional[int]) -> Optional[str]:
    """Why a video upscale may not take ``scale``, or None.

    A model that publishes neither `min_scale` nor `max_scale` has a fixed factor and
    rejects the field (the video upscale endpoint's rules). A ranged model requires it,
    and the SDK fills an unset one from the card. With no card the caller's value is
    passed through for the API to judge.
    """
    if scale is None or get_cached_model(model_slug) is None:
        return None
    limits = get_model_limits(model_slug)
    if limits.get("min_scale") is None and limits.get("max_scale") is None:
        return f"{model_slug} has a fixed upscale factor and does not take 'scale'; leave it unset."
    return None


def resolve_from_card(model_slug: str, user_params: Dict[str, Any]) -> Dict[str, Any]:
    """Fill each unset parameter from the model card's defaults.

    A user value always wins. A key the caller left unset and the card does
    not default is omitted, so the API — which knows whether that model needs
    it — can say so, rather than this client inventing a number that might be
    out of range. Unlike ``resolve_generation_params`` nothing is guessed:
    this is for the payload that actually runs the job.
    """
    defaults = get_model_defaults(model_slug)
    resolved: Dict[str, Any] = {}
    for key, value in user_params.items():
        if value is None:
            value = _to_number(defaults.get(key))
        if value is not None:
            resolved[key] = value
    return resolved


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
