"""Tests that semantic selector works after dead stub removal."""

from unittest.mock import MagicMock


async def test_unavailable_semantics_preserve_only_enabled_planned_tools():
    from unittest.mock import AsyncMock, patch
    from victor.agent.tool_selection.selector import ToolSelector
    from victor.providers.base import ToolDefinition
    from victor.tools.semantic_selector import EmbeddingUnavailable

    registry = MagicMock()
    planned = [ToolDefinition(name=n, description=n, parameters={}) for n in ("read", "write")]
    registry.list_tools.return_value = planned
    semantics = MagicMock(embedding_provider="fixture")
    semantics.initialize_tool_embeddings = AsyncMock(side_effect=EmbeddingUnavailable())
    selector = ToolSelector(registry, semantic_selector=semantics)
    with (
        patch.object(selector, "_load_semantic_cached_selection", return_value=(None, None, None)),
        patch.object(selector, "_finalize_semantic_selection") as save,
    ):
        selector.set_enabled_tools({"read"})
        result = await selector.select_semantic("read", planned_tools=planned)
        assert [t.name for t in result] == ["read"]
        semantics.initialize_tool_embeddings.assert_awaited_once()
        selector.set_enabled_tools(set())
        assert await selector.select_semantic("read", planned_tools=planned) == []
        assert selector.select_keywords("read", planned_tools=planned) == []
        semantics.initialize_tool_embeddings.assert_awaited_once()
        save.assert_not_called()
    with patch.object(
        selector, "_load_semantic_cached_selection", return_value=(planned, None, None)
    ):
        selector.set_enabled_tools({"read"})
        assert await selector.select_semantic("read") == planned[:1]
        selector.set_enabled_tools(None)
        assert await selector.select_semantic("read") == planned


class TestCreateToolTextAfterCleanup:
    """Verify _create_tool_text works for tools with and without get_metadata."""

    def test_tool_with_get_metadata(self):
        """Tools with get_metadata() use it for descriptive text."""
        from victor.tools.semantic_selector import SemanticToolSelector

        tool = MagicMock()
        tool.name = "test_tool"
        tool.description = "A test tool"
        metadata = MagicMock()
        metadata.use_cases = ["search code", "find files"]
        metadata.keywords = ["search", "find"]
        metadata.examples = ["search for function"]
        tool.get_metadata.return_value = metadata

        result = SemanticToolSelector._create_tool_text(tool)
        assert "search code" in result
        assert "A test tool" in result

    def test_tool_without_get_metadata(self):
        """Tools without get_metadata() still get a description."""
        from victor.tools.semantic_selector import SemanticToolSelector

        tool = MagicMock(spec=[])  # No get_metadata attribute
        tool.name = "legacy_tool"
        tool.description = "A legacy tool"

        result = SemanticToolSelector._create_tool_text(tool)
        assert "A legacy tool" in result

    def test_dead_methods_not_in_source(self):
        """_build_use_case_text and _get_tool_use_cases are removed from source."""
        import inspect
        from victor.tools import semantic_selector

        source = inspect.getsource(semantic_selector)
        # The method definitions should no longer exist
        assert "def _build_use_case_text" not in source
        assert "def _get_tool_use_cases" not in source
