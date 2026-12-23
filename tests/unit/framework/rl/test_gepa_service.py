# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for GEPA v2 service, tier manager, and strategy adapter."""

import asyncio
import gc
import time
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from victor.config.gepa_settings import GEPASettings
from victor.framework.rl import prompt_hygiene
from victor.framework.rl.gepa_service import GEPAService, _get_background_loop
from victor.framework.rl.gepa_tier_manager import GEPATierManager
from victor.providers.zai_provider import ZAIProvider


class TestGEPAService:
    def _make_service(self, response_text="Improved prompt text here."):
        provider = MagicMock()
        response = MagicMock()
        response.content = response_text

        async def mock_chat(**kwargs):
            return response

        provider.chat = mock_chat
        return GEPAService(
            provider=provider,
            model="test-model",
            tier="balanced",
            max_prompt_chars=1500,
        )

    def test_reflect_returns_result(self):
        service = self._make_service("- Fix file paths\n- Add context")
        result = service.reflect("traces here", "TEST_SECTION", "current text")
        assert "Fix file paths" in result

    def test_mutate_returns_result(self):
        service = self._make_service("Better prompt guidance.")
        result = service.mutate("old text", "reflection", "TEST", max_chars=1500)
        assert result == "Better prompt guidance."

    def test_mutate_hard_truncates(self):
        long_text = "x" * 2000
        service = self._make_service(long_text)
        result = service.mutate("old", "reflection", "TEST", max_chars=100)
        assert len(result) <= 100

    def test_mutate_fallback_on_failure(self):
        provider = MagicMock()

        async def mock_chat(**kwargs):
            raise RuntimeError("API error")

        provider.chat = mock_chat
        service = GEPAService(provider=provider, model="test", tier="balanced")
        result = service.mutate("original text", "reflection", "TEST")
        assert result == "original text"

    def test_merge_returns_result(self):
        service = self._make_service("Merged: best of both.")
        result = service.merge("prompt A", "prompt B", "TEST", max_chars=1500)
        assert "Merged" in result

    def test_get_tier(self):
        service = self._make_service()
        assert service.get_tier() == "balanced"

    def test_strip_thinking_blocks(self):
        text = "<think>internal reasoning</think>Actual output here."
        result = GEPAService._strip_thinking(text)
        assert "internal reasoning" not in result
        assert "Actual output" in result


class _RecordingProvider:
    """Records each chat call's kwargs and answers the reasoning-effort capability query."""

    def __init__(
        self,
        content="Better prompt guidance.",
        *,
        efforts=(),
        query=True,
        query_error=None,
        query_delay=0.0,
    ):
        self.calls = []
        self.queries = []
        self._content = content
        if query:

            async def supports_reasoning_effort_async(model=None, *, effort=None):
                self.queries.append(effort)
                if query_delay:
                    await asyncio.sleep(query_delay)
                if query_error is not None:
                    raise query_error
                return effort in efforts

            self.supports_reasoning_effort_async = supports_reasoning_effort_async

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self._content)


class TestGEPAMutationReasoningEffort:
    """The rewrite asks for a low reasoning effort when the model advertises one.

    Without an intent a reasoning model runs at its default effort (glm-5.3: max),
    reasoning counts against max_tokens, and the reply is cut off before its
    first word; a larger budget only buys more reasoning.
    """

    @staticmethod
    def _service(provider):
        return GEPAService(provider=provider, model="test-model", tier="balanced")

    def test_mutate_asks_for_a_low_effort_the_model_advertises(self):
        provider = _RecordingProvider(efforts=("low", "high", "max"))

        self._service(provider).mutate("old text", "reflection", "TEST")

        assert provider.queries == ["low"]
        assert provider.calls[0]["thinking"] == {"enabled": True, "effort": "low"}

    def test_mutate_sends_no_effort_the_model_does_not_advertise(self):
        provider = _RecordingProvider(efforts=("medium", "high"))

        self._service(provider).mutate("old text", "reflection", "TEST")

        assert "thinking" not in provider.calls[0]

    def test_mutate_sends_no_effort_to_a_provider_without_the_capability(self):
        provider = _RecordingProvider(query=False)

        result = self._service(provider).mutate("old text", "reflection", "TEST")

        assert result == "Better prompt guidance."
        assert "thinking" not in provider.calls[0]

    def test_a_failed_capability_lookup_does_not_stop_the_mutation(self):
        provider = _RecordingProvider(
            efforts=("low",), query_error=RuntimeError("catalog unreachable")
        )

        result = self._service(provider).mutate("old text", "reflection", "TEST")

        assert result == "Better prompt guidance."
        assert "thinking" not in provider.calls[0]

    def test_the_capability_is_asked_once_per_provider_and_model(self):
        provider = _RecordingProvider(efforts=("low", "max"))
        service = self._service(provider)

        service.mutate("old text", "reflection", "TEST")
        service.mutate("old text", "other reflection", "TEST")

        assert provider.queries == ["low"]
        assert [call["thinking"] for call in provider.calls] == [
            {"enabled": True, "effort": "low"},
            {"enabled": True, "effort": "low"},
        ]

    def test_reflect_keeps_the_models_default_reasoning(self):
        """Reflection is analysis; its reasoning is what the mutation is built on."""
        provider = _RecordingProvider(efforts=("low", "max"))

        self._service(provider).reflect("traces here", "TEST_SECTION", "current text")

        assert provider.queries == []
        assert "thinking" not in provider.calls[0]

    def test_a_failover_resolves_the_effort_for_the_replacement_provider(self):
        """A rotation can hand over the same model name on another provider."""
        first = _RecordingProvider(efforts=("low",))
        second = _RecordingProvider(efforts=("high",))

        async def throttled(**kwargs):
            first.calls.append(kwargs)
            raise RuntimeError("rate limited (429)")

        first.chat = throttled
        service = GEPAService(
            provider=first,
            model="test-model",
            tier="balanced",
            failover=lambda model, error: (second, "test-model"),
        )

        result = service.mutate("old text", "reflection", "TEST")

        assert result == "Better prompt guidance."  # the replacement answered
        assert first.queries == ["low"] and second.queries == ["low"]
        assert first.calls[0]["thinking"] == {"enabled": True, "effort": "low"}
        assert "thinking" not in second.calls[0]  # asked anew, not inherited

    def test_a_replaced_provider_is_not_pinned_by_the_cache(self):
        first = _RecordingProvider(efforts=("low",))
        second = _RecordingProvider(efforts=("high",))

        async def throttled(**kwargs):
            raise RuntimeError("rate limited (429)")

        first.chat = throttled
        service = GEPAService(
            provider=first,
            model="test-model",
            tier="balanced",
            failover=lambda model, error: (second, "test-model"),
        )
        service.mutate("old text", "reflection", "TEST")
        replaced = weakref.ref(first)

        del first, throttled
        gc.collect()

        assert replaced() is None  # the provider it replaced was released
        assert len(service._thinking_intents) == 1  # and took its entry with it

    def test_an_empty_answer_escalates_with_the_same_intent_then_asks_the_replacement(self):
        """Empty at both budgets fails over to a peer, which is asked anew."""
        first = _RecordingProvider(content="", efforts=("low",))
        second = _RecordingProvider(efforts=("high",))
        service = GEPAService(
            provider=first,
            model="test-model",
            tier="balanced",
            failover=lambda model, error: (second, "test-model"),
        )

        result = service.mutate("old text", "reflection", "TEST")

        assert result == "Better prompt guidance."
        assert [call["thinking"] for call in first.calls] == [
            {"enabled": True, "effort": "low"},
            {"enabled": True, "effort": "low"},
        ]
        assert second.queries == ["low"] and "thinking" not in second.calls[0]

    def test_a_failed_lookup_is_asked_again_next_time(self):
        """One transient failure must not silence the rewrite for the rest of a run."""
        provider = _RecordingProvider(efforts=("low",))
        answers = [RuntimeError("catalog unreachable"), True]

        async def supports_reasoning_effort_async(model=None, *, effort=None):
            provider.queries.append(effort)
            answer = answers[len(provider.queries) - 1]
            if isinstance(answer, Exception):
                raise answer
            return answer

        provider.supports_reasoning_effort_async = supports_reasoning_effort_async
        service = self._service(provider)

        service.mutate("old text", "reflection", "TEST")
        service.mutate("old text", "other reflection", "TEST")

        assert provider.queries == ["low", "low"]
        assert "thinking" not in provider.calls[0]
        assert provider.calls[1]["thinking"] == {"enabled": True, "effort": "low"}

    def test_a_timed_out_lookup_sends_no_intent_and_the_rewrite_still_runs(self):
        provider = _RecordingProvider(efforts=("low",), query_delay=1.0)
        service = GEPAService(
            provider=provider, model="test-model", tier="balanced", capability_timeout_s=0.05
        )

        result = service.mutate("old text", "reflection", "TEST")

        assert result == "Better prompt guidance."
        assert "thinking" not in provider.calls[0]
        service.mutate("old text", "other reflection", "TEST")
        assert provider.queries == ["low", "low"]  # a timeout is not an answer; asked again

    def test_the_intent_reaches_the_wire_through_the_real_provider_class(self):
        """Bound to the provider's real query and catalog, not to a hand-written look-alike."""
        provider = ZAIProvider(api_key="synthetic", base_url="https://api.z.ai/api/coding/paas/v4")
        model = "glm-5.3"
        if not provider.supports_reasoning_effort(model):
            pytest.skip("the installed catalog advertises no reasoning effort for this model")
        returned = []
        real_query = provider.supports_reasoning_effort_async

        async def query(m=None, *, effort=None):
            returned.append(await real_query(m, effort=effort))
            return returned[-1]

        calls = []

        async def chat(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(content="Better prompt guidance.")

        provider.supports_reasoning_effort_async = query
        provider.chat = chat

        GEPAService(provider=provider, model=model, tier="balanced").mutate("old", "r", "T")

        assert returned == [True]  # the real method took the call and said yes
        assert calls[0]["thinking"] == {"enabled": True, "effort": "low"}

    def test_the_same_provider_under_another_model_is_asked_again(self):
        provider = _RecordingProvider(efforts=("low", "max"))

        async def throttled(**kwargs):
            raise RuntimeError("rate limited (429)")

        provider.chat = throttled
        service = GEPAService(
            provider=provider,
            model="test-model",
            tier="balanced",
            failover=lambda model, error: (provider, "second-model"),
        )

        service.mutate("old text", "reflection", "TEST")

        assert provider.queries == ["low", "low"]

    def test_a_provider_that_cannot_be_referenced_weakly_is_asked_every_time(self):
        class Slotted:
            __slots__ = ("calls", "queries")  # no __weakref__: the cache cannot hold it

            def __init__(self):
                self.calls = []
                self.queries = []

            async def supports_reasoning_effort_async(self, model=None, *, effort=None):
                self.queries.append(effort)
                return True

            async def chat(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(content="Better prompt guidance.")

        provider = Slotted()
        service = GEPAService(provider=provider, model="test-model", tier="balanced")

        service.mutate("old text", "reflection", "TEST")
        service.mutate("old text", "other reflection", "TEST")

        assert provider.queries == ["low", "low"]
        assert all(
            call["thinking"] == {"enabled": True, "effort": "low"} for call in provider.calls
        )

    def test_a_qwen_model_gets_the_intent_or_the_prefix_never_both(self):
        """The /no_think prefix was the only off switch before the intent existed."""
        intent_provider = _RecordingProvider(efforts=("low",))
        plain_provider = _RecordingProvider(query=False)

        GEPAService(provider=intent_provider, model="qwen3-max").mutate("old", "reflection", "T")
        GEPAService(provider=plain_provider, model="qwen3-max").mutate("old", "reflection", "T")

        assert intent_provider.calls[0]["thinking"] == {"enabled": True, "effort": "low"}
        assert not intent_provider.calls[0]["messages"][1].content.startswith("/no_think")
        assert "thinking" not in plain_provider.calls[0]
        assert plain_provider.calls[0]["messages"][1].content.startswith("/no_think")


def _varied_lines(count: int, first_word: int = 0) -> str:
    """``count`` lines in which every word occurs once, so the gate sees no repetition."""
    vocab = [f"w{n}" for n in range(1100)]
    return "\n".join(
        " ".join(vocab[first_word + 10 * i + k] for k in range(10)) + f" rule{i}."
        for i in range(count)
    )


class TestGEPAMutateTarget:
    """The rewrite is asked for what the growth gate will keep.

    Three of the sections GEPA rewrites by default are shorter than the cap
    minus the growth the gate allows. Asked for the cap, truncated to it, they
    were then rejected.
    """

    SHORT_SEED = _varied_lines(15)  # 749 chars: the growth gate, not the cap, binds
    LONG_SEED = _varied_lines(25)  # 1260 to 1500 chars: the cap binds
    OVER_CAP_SEED = _varied_lines(40, 100)  # over 1500: the seed's own length is the limit
    REWRITE = _varied_lines(60, 500)  # over 3500 chars of other words

    @staticmethod
    def _service(response_text: str) -> tuple:
        provider = _RecordingProvider(response_text, query=False)
        return GEPAService(provider=provider, model="test-model", tier="balanced"), provider

    def test_a_short_section_is_asked_for_at_most_the_growth_over_its_length(self):
        assert len(self.SHORT_SEED) < 1260
        service, provider = self._service(self.REWRITE)
        target = len(self.SHORT_SEED) + prompt_hygiene.MAX_GROWTH_CHARS

        result = service.mutate(self.SHORT_SEED, "reflection", "TEST")

        assert f"under {target} characters" in provider.calls[0]["messages"][0].content
        assert result != self.SHORT_SEED  # offered text that the gate keeps
        assert 0 < len(result) - len(self.SHORT_SEED) <= prompt_hygiene.MAX_GROWTH_CHARS

    def test_a_long_section_keeps_the_cap(self):
        assert 1260 <= len(self.LONG_SEED) <= 1500
        service, provider = self._service(self.REWRITE)

        service.mutate(self.LONG_SEED, "reflection", "TEST")

        assert "under 1500 characters" in provider.calls[0]["messages"][0].content

    def test_a_section_over_the_cap_is_asked_for_its_own_length(self):
        """The cap is a bloat control: it can never sit below the seed."""
        assert len(self.OVER_CAP_SEED) > 1500
        service, provider = self._service(self.REWRITE)

        result = service.mutate(self.OVER_CAP_SEED, "reflection", "TEST")

        assert (
            f"under {len(self.OVER_CAP_SEED)} characters"
            in provider.calls[0]["messages"][0].content
        )
        assert len(result) <= len(self.OVER_CAP_SEED)

    def test_an_explicit_cap_is_honoured_as_given(self):
        """A caller that passes max_chars has chosen the ask; growth tightens only the default cap."""
        service, provider = self._service(self.REWRITE)

        service.mutate(self.SHORT_SEED, "reflection", "TEST", 4000)

        assert "under 4000 characters" in provider.calls[0]["messages"][0].content

    def test_the_ask_reads_the_gate_s_limit_when_called(self, monkeypatch):
        """The limit is the gate's constant, read at call time, not a second copy of 240."""
        monkeypatch.setattr(prompt_hygiene, "MAX_GROWTH_CHARS", 50)
        service, provider = self._service(self.REWRITE)

        service.mutate(self.SHORT_SEED, "reflection", "TEST")

        target = len(self.SHORT_SEED) + 50
        assert f"under {target} characters" in provider.calls[0]["messages"][0].content


class TestBackgroundLoop:
    def test_a_timed_out_call_is_cancelled_not_left_running(self):
        """The bound is on the work, not only on the wait: the loop is shared."""
        outcome = []

        async def slow():
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                outcome.append("cancelled")
                raise

        with pytest.raises(TimeoutError):
            _get_background_loop().run(slow(), timeout=0.05)

        for _ in range(100):
            if outcome:
                break
            time.sleep(0.02)
        assert outcome == ["cancelled"]


class TestGEPATierManager:
    def _make_config(self, **overrides):
        defaults = {
            "default_tier": "balanced",
            "auto_tier_switch": True,
            "convergence_window": 3,
            "convergence_threshold": 0.02,
            "max_prompt_chars": 1500,
        }
        defaults.update(overrides)
        return GEPASettings(**defaults)

    def test_initial_tier(self):
        config = self._make_config()
        mgr = GEPATierManager(config)
        assert mgr.get_current_tier() == "balanced"

    def test_force_tier(self):
        config = self._make_config()
        mgr = GEPATierManager(config)
        mgr.force_tier("performance")
        assert mgr.get_current_tier() == "performance"

    def test_force_tier_invalid(self):
        config = self._make_config()
        mgr = GEPATierManager(config)
        with pytest.raises(ValueError):
            mgr.force_tier("invalid")

    def test_downgrade_on_convergence(self):
        config = self._make_config(convergence_window=3, convergence_threshold=0.05)
        mgr = GEPATierManager(config)
        assert mgr.get_current_tier() == "balanced"

        # Record 3 small deltas → convergence → downgrade
        for _ in range(3):
            mgr.record_evolution_delta("TEST", 0.01)
        assert mgr.get_current_tier() == "economic"

    def test_upgrade_on_regression(self):
        config = self._make_config(default_tier="economic")
        mgr = GEPATierManager(config)
        assert mgr.get_current_tier() == "economic"

        # Large negative delta → upgrade
        mgr.record_evolution_delta("TEST", -0.2)
        assert mgr.get_current_tier() == "balanced"

    def test_no_switch_when_auto_disabled(self):
        config = self._make_config(auto_tier_switch=False)
        mgr = GEPATierManager(config)
        for _ in range(10):
            mgr.record_evolution_delta("TEST", 0.001)
        assert mgr.get_current_tier() == "balanced"

    def test_metrics(self):
        config = self._make_config()
        mgr = GEPATierManager(config)
        mgr.record_evolution_delta("SEC1", 0.1)
        metrics = mgr.get_metrics()
        assert metrics["current_tier"] == "balanced"
        assert metrics["total_evolutions"] == 1
        assert "SEC1" in metrics["convergence_windows"]


class TestGEPAStrategyAdapter:
    def test_format_traces_as_asi_with_details(self):
        from victor.framework.rl.gepa_strategy_adapter import GEPAServiceStrategy
        from victor.framework.rl.learners.prompt_optimizer import ExecutionTrace
        from victor.framework.rl.learners.trace_analysis import ToolCallTrace

        mock_mgr = MagicMock()
        adapter = GEPAServiceStrategy(mock_mgr)

        detail = ToolCallTrace(
            tool_name="edit",
            arguments_summary="path='foo.py'",
            reasoning_before="I need to fix the import",
            success=False,
            error_detail="old_str not found",
            duration_ms=45.0,
        )
        trace = ExecutionTrace(
            session_id="s1",
            task_type="action",
            provider="ollama",
            model="qwen3",
            tool_calls=1,
            tool_failures={"edit_mismatch": 1},
            success=False,
            completion_score=0.3,
            tokens_used=500,
            tool_call_details=[detail],
        )

        result = adapter._format_traces_as_asi([trace])
        assert "edit" in result
        assert "FAILED" in result
        assert "old_str not found" in result
        assert "fix the import" in result

    def test_format_traces_fallback_for_v1(self):
        from victor.framework.rl.gepa_strategy_adapter import GEPAServiceStrategy
        from victor.framework.rl.learners.prompt_optimizer import ExecutionTrace

        mock_mgr = MagicMock()
        adapter = GEPAServiceStrategy(mock_mgr)

        trace = ExecutionTrace(
            session_id="s2",
            task_type="action",
            provider="ollama",
            model="qwen3",
            tool_calls=5,
            tool_failures={"file_not_found": 2},
            success=False,
            completion_score=0.4,
            tokens_used=800,
        )

        result = adapter._format_traces_as_asi([trace])
        assert "Tool calls: 5" in result
        assert "file_not_found" in result

    def test_categorize_tool(self):
        from victor.framework.rl.gepa_strategy_adapter import categorize_tool

        assert categorize_tool("read") == "exploration"
        assert categorize_tool("edit") == "mutation"
        assert categorize_tool("bash") == "execution"
        assert categorize_tool("list_directory") == "exploration"
        assert categorize_tool("create_file") == "mutation"
        assert categorize_tool("execute_bash") == "execution"
        assert categorize_tool("graph") == "analysis"
        assert categorize_tool("unknown_tool") == "general"


class TestGEPATierManagerBaseUrl:
    """Tests for GEPA base_url inheritance from session profile."""

    def test_gepa_model_spec_carries_base_url(self):
        """GEPAModelSpec preserves base_url for provider instantiation."""
        from victor.config.gepa_settings import GEPAModelSpec

        spec = GEPAModelSpec(
            provider="inferflux",
            model="qwen3-coder-30b",
            base_url="https://aiserver1:18788/v1",
        )
        assert spec.base_url == "https://aiserver1:18788/v1"
        assert spec.provider == "inferflux"
        assert spec.model == "qwen3-coder-30b"

    def test_gepa_model_spec_default_base_url_empty(self):
        """GEPAModelSpec defaults base_url to empty string."""
        from victor.config.gepa_settings import GEPAModelSpec

        spec = GEPAModelSpec(provider="ollama", model="qwen3:8b")
        assert spec.base_url == ""

    def test_tier_manager_get_service_passes_base_url(self):
        """get_service passes base_url from main_model_spec to provider build."""
        from unittest.mock import patch, MagicMock

        from victor.config.gepa_settings import GEPAModelSpec

        config = GEPASettings()
        spec = GEPAModelSpec(
            provider="inferflux",
            model="qwen3-coder-30b",
            base_url="https://aiserver1:18788/v1",
            timeout_s=60.0,
        )
        mgr = GEPATierManager(config, main_model_spec=spec)

        mock_provider = MagicMock()
        with patch.object(mgr, "_build_provider", return_value=mock_provider) as mock_build:
            service = mgr.get_service()

        mock_build.assert_called_once_with("inferflux", "https://aiserver1:18788/v1")
        assert service is not None
        assert service._model == "qwen3-coder-30b"

    def test_coordinator_set_session_provider_stores_base_url(self):
        """set_session_provider stores base_url and forwards it to GEPAModelSpec."""
        from victor.framework.rl.coordinator import get_rl_coordinator

        coordinator = get_rl_coordinator()
        coordinator.set_session_provider(
            "inferflux", "qwen3-coder-30b", base_url="https://aiserver1:18788/v1"
        )
        assert coordinator._session_provider == "inferflux"
        assert coordinator._session_model == "qwen3-coder-30b"
        assert coordinator._session_base_url == "https://aiserver1:18788/v1"

    def test_coordinator_set_session_provider_default_base_url_empty(self):
        """set_session_provider defaults base_url to empty string when not provided."""
        from victor.framework.rl.coordinator import get_rl_coordinator

        coordinator = get_rl_coordinator()
        coordinator.set_session_provider("ollama", "qwen3:8b")
        assert coordinator._session_base_url == ""

    def test_coordinator_set_session_provider_updates_gepa_after_init(self):
        """When GEPA already initialized with empty base_url, set_session_provider
        propagates the correct base_url to the tier manager and clears cached services.

        This is the timing bug: GEPA init runs during orchestrator __init__ (before
        set_session_provider is called), so the GEPAModelSpec starts with base_url=''.
        After set_session_provider, the spec must be updated with the real base_url.
        """
        from unittest.mock import MagicMock

        from victor.framework.rl.coordinator import get_rl_coordinator

        coordinator = get_rl_coordinator()

        # Simulate GEPA having already initialized with empty base_url
        mock_learner = MagicMock()
        coordinator._learners["prompt_optimizer"] = mock_learner

        # Call set_session_provider with the real base_url
        coordinator.set_session_provider(
            "inferflux",
            "qwen3-coder-30b",
            base_url="https://aiserver1:18788/v1",
        )

        # The learner's set_main_model_spec should have been called with base_url
        mock_learner.set_main_model_spec.assert_called_once_with(
            provider="inferflux",
            model="qwen3-coder-30b",
            base_url="https://aiserver1:18788/v1",
        )
