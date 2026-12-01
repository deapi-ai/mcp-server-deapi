"""Tests for model-aware tool description enrichment middleware."""

from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from deapi_mcp.middleware import (
    INFERENCE_TYPE_TO_TOOLS,
    ModelEnrichmentMiddleware,
    _build_enrichment_block,
    _format_model_info,
    build_enrichments,
    clear_model_caches,
    ensure_model_cache,
    get_cached_model,
    models_by_tool,
    remember_models,
)
from deapi_mcp.schemas import ModelInfo
from tests.golden_harness import fake_deapi

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_model(
    slug: str,
    inference_types: list,
    info=None,
    loras=None,
    status=None,
    tags=None,
) -> ModelInfo:
    """Create a ModelInfo for testing."""
    return ModelInfo(
        name=slug,
        slug=slug,
        inference_types=inference_types,
        info=info,
        loras=loras,
        status=status,
        tags=tags,
    )


class FakeTool(BaseModel):
    """Minimal Pydantic model that mimics FastMCP Tool for testing."""

    name: str
    description: str = ""


# ---------------------------------------------------------------------------
# _format_model_info tests
# ---------------------------------------------------------------------------


class TestFormatModelInfo:
    def test_full_image_model(self):
        model = make_model(
            "Flux1schnell",
            ["txt2img"],
            info={
                "limits": {
                    "min_steps": 1,
                    "max_steps": 10,
                    "min_width": 256,
                    "max_width": 2048,
                    "min_height": 256,
                    "max_height": 2048,
                    "min_guidance": 0,
                    "max_guidance": 20,
                },
                "defaults": {"steps": "4", "guidance": "0"},
                "features": {"supports_guidance": "0"},
            },
        )
        result = _format_model_info(model)
        assert "`Flux1schnell`" in result
        assert "steps=1-10" in result
        assert "default 4" in result
        assert "size=256-2048x256-2048" in result
        assert "FIXED" in result
        assert "guidance=0" in result

    def test_model_with_guidance_range(self):
        model = make_model(
            "SDModel",
            ["txt2img"],
            info={
                "limits": {
                    "min_steps": 1,
                    "max_steps": 50,
                    "min_guidance": 1,
                    "max_guidance": 20,
                },
                "defaults": {"steps": "20", "guidance": "7.5"},
                "features": {"supports_guidance": "1"},
            },
        )
        result = _format_model_info(model)
        assert "guidance=1-20" in result
        assert "default 7.5" in result
        assert "FIXED" not in result

    def test_empty_info_list(self):
        model = make_model("SimpleModel", ["img-rmbg"], info=[])
        result = _format_model_info(model)
        assert result == "  - `SimpleModel`"

    def test_none_info(self):
        model = make_model("NoneModel", ["img-rmbg"], info=None)
        result = _format_model_info(model)
        assert result == "  - `NoneModel`"

    def test_video_model_with_fps_and_frames(self):
        model = make_model(
            "VideoGen",
            ["txt2video"],
            info={
                "limits": {
                    "min_steps": 1,
                    "max_steps": 50,
                    "min_fps": 30,
                    "max_fps": 30,
                    "min_frames": 10,
                    "max_frames": 120,
                },
                "defaults": {"steps": "1"},
                "features": {},
            },
        )
        result = _format_model_info(model)
        assert "fps=30 (fixed)" in result
        assert "frames=10-120" in result
        assert "steps=1-50" in result

    def test_video_model_with_fps_range(self):
        model = make_model(
            "VideoFlex",
            ["txt2video"],
            info={
                "limits": {"min_fps": 24, "max_fps": 60},
                "defaults": {},
                "features": {},
            },
        )
        result = _format_model_info(model)
        assert "fps=24-60" in result
        assert "(fixed)" not in result

    def test_model_with_loras(self):
        model = make_model(
            "LoraModel",
            ["txt2img"],
            info={
                "limits": {},
                "defaults": {},
                "features": {},
            },
            loras=[{"name": "style1"}, {"name": "style2"}],
        )
        result = _format_model_info(model)
        # The API validates the name, so the names are what an LLM needs.
        assert "loras: style1, style2" in result

    def test_music_model_with_duration_and_bpm(self):
        model = make_model(
            "MusicGen",
            ["txt2music"],
            info={
                "limits": {
                    "min_steps": 8,
                    "max_steps": 100,
                    "min_duration": 10,
                    "max_duration": 300,
                    "min_bpm": 60,
                    "max_bpm": 200,
                    "min_guidance": 0,
                    "max_guidance": 15,
                },
                "defaults": {"steps": "32", "guidance": "3.5"},
                "features": {"supports_guidance": "1"},
            },
        )
        result = _format_model_info(model)
        assert "`MusicGen`" in result
        assert "duration=10-300s" in result
        assert "bpm=60-200" in result
        assert "steps=8-100" in result
        assert "guidance=0-15" in result

    def test_model_with_empty_sub_dicts(self):
        model = make_model(
            "Bare",
            ["txt2img"],
            info={
                "limits": {},
                "defaults": {},
                "features": {},
            },
        )
        result = _format_model_info(model)
        assert result == "  - `Bare`"


# ---------------------------------------------------------------------------
# _build_enrichment_block tests
# ---------------------------------------------------------------------------


class TestBuildEnrichmentBlock:
    def test_multiple_models(self):
        models = [
            make_model("Model1", ["txt2img"], info=None),
            make_model("Model2", ["txt2img"], info=None),
        ]
        result = _build_enrichment_block(models)
        assert "---" in result
        assert "Available models:" in result
        assert "`Model1`" in result
        assert "`Model2`" in result

    def test_empty_list(self):
        result = _build_enrichment_block([])
        assert result == ""

    def test_single_model_with_details(self):
        models = [
            make_model(
                "DetailedModel",
                ["txt2img"],
                info={
                    "limits": {"min_steps": 1, "max_steps": 50},
                    "defaults": {"steps": "20"},
                    "features": {},
                },
            )
        ]
        result = _build_enrichment_block(models)
        assert "---" in result
        assert "`DetailedModel`" in result
        assert "steps=1-50" in result


class TestTestModelOrdering:
    """The catalogue interleaves partner test models with ours and
    the enrichment used to keep that order, so gpt-image-* headed the
    text_to_image list with nothing to say they were experimental."""

    def _slugs_in_order(self, block: str) -> list:
        return [line.split("`")[1] for line in block.splitlines() if line.startswith("  - `")]

    def test_test_models_sort_after_standard_ones(self):
        models = [
            make_model("nano-banana-2", ["txt2img"], status="test_model", tags=["experimental"]),
            make_model("gpt-image-2", ["txt2img"], status="test_model", tags=["experimental"]),
            make_model("ZImageTurbo_INT8", ["txt2img"], status="standard_model"),
            make_model("Flux1schnell", ["txt2img"], status="standard_model", tags=["new"]),
        ]
        block = _build_enrichment_block(models)
        assert self._slugs_in_order(block) == [
            "ZImageTurbo_INT8",
            "Flux1schnell",
            "nano-banana-2",
            "gpt-image-2",
        ], "standard models first, catalogue order kept within each group"

    def test_test_models_are_marked_and_explained(self):
        models = [
            make_model("gpt-image-2", ["txt2img"], status="test_model"),
            make_model("Flux1schnell", ["txt2img"], status="standard_model"),
        ]
        block = _build_enrichment_block(models)
        assert "`gpt-image-2` (test model)" in block
        assert "`Flux1schnell` (test model)" not in block
        assert "experimental" in block, "the note explaining the marker is appended"

    def test_no_note_without_test_models(self):
        block = _build_enrichment_block(
            [make_model("Flux1schnell", ["txt2img"], status="standard_model")]
        )
        assert "test model" not in block

    def test_missing_status_is_a_standard_model(self):
        """Older API responses carry no status; enrichment must not break or demote them."""
        models = [
            make_model("gpt-image-2", ["txt2img"], status="test_model"),
            make_model("Legacy", ["txt2img"]),
        ]
        block = _build_enrichment_block(models)
        assert self._slugs_in_order(block) == ["Legacy", "gpt-image-2"]
        assert "`Legacy` (test model)" not in block

    def test_status_and_tags_are_declared_fields(self):
        m = ModelInfo.model_validate(
            {
                "name": "x",
                "slug": "x",
                "inference_types": ["txt2img"],
                "status": "test_model",
                "tags": ["experimental"],
            }
        )
        assert m.status == "test_model"
        assert m.tags == ["experimental"]
        assert (
            ModelInfo.model_validate({"name": "y", "slug": "y", "inference_types": []}).status
            is None
        )


# ---------------------------------------------------------------------------
# Indexing the catalogue by tool
# ---------------------------------------------------------------------------


class TestIndexByTool:
    def test_test_model_first_in_catalogue_lands_last(self):
        """The test model on position one of /models is listed last in the description."""
        block = build_enrichments(
            [
                make_model("gpt-image-2", ["txt2img"], status="test_model"),
                make_model("Flux1schnell", ["txt2img"], status="standard_model"),
            ]
        )["text_to_image"]
        assert block.index("`Flux1schnell`") < block.index("`gpt-image-2` (test model)")

    def test_indexes_models_by_tool_name(self):
        tools = models_by_tool(
            [
                make_model("ImgModel", ["txt2img"], info=None),
                make_model("VidModel", ["txt2video", "img2video"], info=None),
            ]
        )
        for name in ("text_to_image", "text_to_image_price", "text_to_video", "image_to_video"):
            assert name in tools

    def test_builds_enrichment_blocks(self):
        enrichments = build_enrichments(
            [
                make_model(
                    "ImgModel",
                    ["txt2img"],
                    info={
                        "limits": {"min_steps": 1, "max_steps": 50},
                        "defaults": {"steps": "20"},
                        "features": {},
                    },
                ),
            ]
        )
        assert "Available models:" in enrichments["text_to_image"]
        assert "`ImgModel`" in enrichments["text_to_image"]

    def test_ignores_unknown_inference_types(self):
        unknown = [make_model("UnknownModel", ["some_new_type"], info=None)]
        assert models_by_tool(unknown) == {}
        assert build_enrichments(unknown) == {}


# ---------------------------------------------------------------------------
# ModelEnrichmentMiddleware tests (catalogue from a fake deAPI)
# ---------------------------------------------------------------------------


def _raw(*models: ModelInfo) -> list:
    """Models as /models lists them."""
    return [m.model_dump(exclude_none=True) for m in models]


async def _list_tools(tools, token="tok-middleware", catalogue=None, errors=None):
    async def call_next(ctx):
        return tools

    with fake_deapi(token, catalogue=catalogue, errors=errors) as api:
        result = await ModelEnrichmentMiddleware().on_list_tools(MagicMock(), call_next)
    return result, api


def _fetches(api) -> int:
    return sum(1 for r in api.requests if r["path"] == "models")


class TestModelEnrichmentMiddleware:
    @pytest.fixture(autouse=True)
    def reset(self):
        clear_model_caches()
        yield
        clear_model_caches()

    async def test_enriches_matching_tools(self):
        tools = [
            FakeTool(name="text_to_image", description="Generate images"),
            FakeTool(name="get_balance", description="Check balance"),
        ]
        result, _ = await _list_tools(tools, catalogue=_raw(make_model("TestModel", ["txt2img"])))

        assert len(result) == 2
        assert "Available models:" in result[0].description
        assert "`TestModel`" in result[0].description
        assert result[0].description.startswith("Generate images")
        assert result[1].description == "Check balance"

    async def test_no_enrichment_when_catalogue_empty(self):
        tools = [FakeTool(name="text_to_image", description="Generate images")]
        result, _ = await _list_tools(tools, catalogue=[])
        assert result[0].description == "Generate images"

    async def test_warm_catalogue_is_not_fetched_again(self):
        tools = [FakeTool(name="text_to_image", description="Generate images")]
        catalogue = _raw(make_model("CachedModel", ["txt2img"]))
        _, first = await _list_tools(tools, catalogue=catalogue)
        result, second = await _list_tools(tools, catalogue=catalogue)
        assert _fetches(first) == 1
        assert _fetches(second) == 0
        assert "`CachedModel`" in result[0].description

    async def test_each_account_sees_its_own_catalogue(self):
        tools = [FakeTool(name="text_to_image", description="Generate images")]
        a, _ = await _list_tools(tools, "tok-a", catalogue=_raw(make_model("OnlyA", ["txt2img"])))
        b, _ = await _list_tools(tools, "tok-b", catalogue=_raw(make_model("OnlyB", ["txt2img"])))
        assert "`OnlyA`" in a[0].description and "OnlyB" not in a[0].description
        assert "`OnlyB`" in b[0].description and "OnlyA" not in b[0].description

    async def test_graceful_degradation_on_fetch_failure(self):
        tools = [FakeTool(name="text_to_image", description="Generate images")]
        down = {"GET models": [(503, {"message": "down"}, {})] * 8}
        result, _ = await _list_tools(tools, errors=down)
        assert result[0].description == "Generate images"

    async def test_fetch_failure_does_not_retry_on_every_call(self):
        tools = [FakeTool(name="text_to_image", description="Generate images")]
        down = {"GET models": [(503, {"message": "down"}, {})] * 8}
        _, first = await _list_tools(tools, errors=down)
        _, second = await _list_tools(tools, errors=down)
        assert _fetches(first) >= 1
        assert _fetches(second) == 0

    async def test_per_tool_enrichment_failure(self):
        """If model_copy fails for one tool, others still get enriched."""
        bad_tool = MagicMock()
        bad_tool.name = "text_to_image"
        bad_tool.description = "Generate images"
        bad_tool.model_copy = MagicMock(side_effect=RuntimeError("copy failed"))
        good_tool = FakeTool(name="image_to_image", description="Transform images")
        plain_tool = FakeTool(name="get_balance", description="Check balance")
        catalogue = _raw(make_model("Model1", ["txt2img"]), make_model("Model2", ["img2img"]))

        result, _ = await _list_tools([bad_tool, good_tool, plain_tool], catalogue=catalogue)

        assert result[0].description == "Generate images"
        assert "`Model2`" in result[1].description
        assert result[2].description == "Check balance"

    async def test_handles_tool_with_none_description(self):
        tools = [FakeTool(name="text_to_image")]  # description defaults to ""
        result, _ = await _list_tools(tools, catalogue=_raw(make_model("TestModel", ["txt2img"])))
        assert "Available models:" in result[0].description


# ---------------------------------------------------------------------------
# Mapping coverage
# ---------------------------------------------------------------------------


class TestInferenceTypeMapping:
    def test_all_inference_types_have_two_tools(self):
        """Each inference type should map to both a main tool and a price tool."""
        for itype, tool_names in INFERENCE_TYPE_TO_TOOLS.items():
            assert len(tool_names) == 2, f"{itype} should map to 2 tools"
            price_tools = [t for t in tool_names if t.endswith("_price")]
            main_tools = [t for t in tool_names if not t.endswith("_price")]
            assert len(price_tools) == 1, f"{itype} should have one price tool"
            assert len(main_tools) == 1, f"{itype} should have one main tool"

    def test_expected_inference_types_present(self):
        expected = [
            "txt2img",
            "img2img",
            "txt2video",
            "img2video",
            "audio2video",
            "txt2audio",
            "txt2music",
            "txt2embedding",
            "audio_file2text",
            "audio2text",
            "video2text",
            "video_file2text",
            "audio_sync2text",
            "img2txt",
            "img-rmbg",
            "img-upscale",
            "video2desc",
            "video_file2desc",
        ]
        for itype in expected:
            assert itype in INFERENCE_TYPE_TO_TOOLS, f"Missing mapping for {itype}"


# ---------------------------------------------------------------------------
# The cards of one call
# ---------------------------------------------------------------------------


class TestCallCards:
    @pytest.fixture(autouse=True)
    def reset(self):
        clear_model_caches()
        yield
        clear_model_caches()

    def test_get_cached_model_found(self):
        model = make_model("Flux1schnell", ["txt2img"], info={"defaults": {"steps": 4}})
        remember_models([model])
        assert get_cached_model("Flux1schnell") is model

    def test_get_cached_model_not_found(self):
        remember_models([make_model("Flux1schnell", ["txt2img"])])
        assert get_cached_model("NonExistentModel") is None

    def test_get_cached_model_nothing_loaded(self):
        assert get_cached_model("Flux1schnell") is None

    async def test_ensure_loads_the_card_from_the_api(self):
        catalogue = _raw(
            make_model("Flux1schnell", ["txt2img"], info={"defaults": {"steps": 4}}),
            make_model("WhisperLargeV3Ct2", ["audio_file2text"]),
        )
        with fake_deapi("tok-ensure", catalogue=catalogue):
            await ensure_model_cache(model="Flux1schnell")
        card = get_cached_model("Flux1schnell")
        assert card is not None and card.info == {"defaults": {"steps": 4}}

    async def test_ensure_without_a_model_loads_the_whole_catalogue(self):
        catalogue = _raw(make_model("A", ["txt2img"]), make_model("B", ["txt2audio"]))
        with fake_deapi("tok-ensure-all", catalogue=catalogue):
            await ensure_model_cache()
        assert get_cached_model("A") is not None and get_cached_model("B") is not None


class TestEnsureModelCache:
    """Tools load the cards on demand; they cannot rely on a prior tools/list."""

    @pytest.fixture(autouse=True)
    def reset(self):
        clear_model_caches()
        yield
        clear_model_caches()

    async def test_the_catalogue_is_fetched_once(self):
        with fake_deapi("tok-once") as api:
            await ensure_model_cache(model="Flux1schnell")
            await ensure_model_cache(model="Flux1schnell")
            await ensure_model_cache()
        assert _fetches(api) == 1

    async def test_failed_fetch_is_not_retried_on_every_call(self):
        down = {"GET models": [(503, {"message": "down"}, {})] * 8}
        with fake_deapi("tok-down", errors=down) as api:
            await ensure_model_cache(model="Flux1schnell")
            fetched = _fetches(api)
            await ensure_model_cache(model="Flux1schnell")
        assert fetched >= 1
        assert _fetches(api) == fetched
        assert get_cached_model("Flux1schnell") is None
