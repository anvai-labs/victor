#!/usr/bin/env python3
# Copyright 2026 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Select unit-test targets for a set of changed files (fast develop gate).

Maps each changed file to the unit tests worth running on a develop PR, leveraging the repo's
mirrored layout (``tests/unit`` mirrors ``victor``):

- A changed **test** file (``tests/unit/**/test_*.py``) -> run it directly.
- A changed **source** file (``victor/<rel>/<name>.py``) -> run its mirror tests
  ``tests/unit/<rel>/test_<name>.py`` and ``tests/unit/<rel>/test_<name>_*.py`` (when they exist).

Prints existing pytest targets (one per line, deduped, sorted). Empty output is valid only when
no core Python source changed. A changed ``victor/**.py`` file without a mirror test is an error:
silently deferring it to the later develop-to-main promotion leaves develop untested.

Usage: ``select_changed_tests.py <changed_file> [<changed_file> ...]``
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]

# Bound the fast gate's wall-clock budget: broad changes must be split or
# validated by the explicitly sharded full-suite gate. Never silently drop
# selected tests or unmapped core sources to fit this cap.
MAX_SELECTED_TARGETS = 200

# Lifecycle contracts span the extracted transport and the older client layout.
# Keep these bounded suites in the fast gate even for transport-only changes.
MCP_LIFECYCLE_TESTS = (
    "tests/unit/agent/test_mcp_client.py",
    "tests/unit/integrations/mcp/test_client_response_correlation.py",
    "tests/unit/security/test_mcp_factory_lifecycle.py",
    "tests/unit/security/test_mcp_policy_boundary.py",
)
MCP_SCHEMA_TESTS = ("tests/unit/tools/test_mcp_schema_fidelity.py",)
DEPRECATION_NOTICE_TESTS = ("tests/unit/test_release_deprecation_targets.py",)
DEPRECATION_NOTICE_FILES = (
    "victor/runtime/context.py",
    "victor/framework/config.py",
    "victor/core/verticals/registry_manager.py",
    "victor/framework/agentic_graph/state.py",
    "victor/agent/session_context_linker.py",
    "victor/workflows/compute_registry.py",
    "victor/workflows/executor.py",
    "victor/agent/coordinators/__init__.py",
    "victor/agent/resilience.py",
    "victor/tools/metadata.py",
    "victor/workflows/unified_compiler.py",
    "victor/tools/base.py",
    "victor/agent/sqlite_session_persistence.py",
)
RELATED_TESTS = {
    "victor/processing/native/json_repair.py": (
        "tests/unit/native/test_text_pipeline_parity.py",
        "tests/unit/tools/test_argument_normalizer.py",
    ),
    "victor/providers/gateway_contract.py": (
        "tests/unit/providers/test_sandhi_gateway_peer.py",
        "tests/unit/providers/test_subscription_gateway.py",
        "tests/unit/config/test_gateway_resolution_boundary.py",
    ),
    "scripts/benchmark_scip_scope.py": ("tests/unit/scripts/test_benchmark_scip_scope.py",),
    **dict.fromkeys(
        (
            "victor/core/graph_rag/scip_documents.py",
            "victor/core/graph_rag/structural_clones.py",
            "victor/core/graph_rag/precise_index.py",
        ),
        (
            "tests/unit/core/graph_rag/test_scip_documents.py",
            "tests/unit/core/graph_rag/test_scip_documents_windows.py",
            "tests/unit/core/graph_rag/test_structural_clones.py",
            "tests/unit/core/graph_rag/test_polyglot_clones.py",
            "tests/unit/core/graph_rag/test_precise_index.py",
        ),
    ),
    "victor/core/indexing/ccg_builder.py": (
        "tests/unit/core/indexing/test_ccg_structural_cfg.py",
        "tests/unit/processing/native/test_ccg_extract.py",
    ),
    ".github/workflows/native-ccg-qualification.yml": (
        "tests/unit/scripts/test_native_ccg_qualification.py",
    ),
    "scripts/ci/check_native_ccg_wheel.py": (
        "tests/unit/scripts/test_native_ccg_wheel_check.py",
        "tests/unit/scripts/test_native_ccg_qualification.py",
    ),
    "scripts/benchmark_ccg_dependence.py": ("tests/unit/scripts/test_benchmark_ccg_dependence.py",),
    "victor/core/graph_rag/control_dependence.py": (
        "tests/unit/core/graph_rag/test_control_dependence.py",
        "tests/unit/core/indexing/test_ccg_builder_control_dependence.py",
    ),
    "victor/tools/sandbox/launch.py": (
        "tests/unit/tools/sandbox/test_launch_helper.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
        "tests/unit/tools/sandbox/test_backends_qualification.py",
        "tests/unit/integrations/api/test_git_routes.py",
        "tests/unit/integrations/api/test_search_routes.py",
        "tests/unit/integrations/api/test_terminal_routes.py",
    ),
    # Finding-8 residual wave: every converted wrap-then-spawn site is
    # pinned by the per-site launch seam regressions.
    "victor/tools/bash.py": (
        "tests/unit/tools/test_bash_tool.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/tools/filesystem.py": (
        "tests/unit/tools/test_filesystem_tool.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/tools/lsp_write_enhancer.py": (
        "tests/unit/tools/test_lsp_write_enhancer.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/tools/verification/temporal_analyzer.py": (
        "tests/unit/tools/verification/test_temporal_analyzer.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/workflows/sandbox_executor.py": (
        "tests/unit/workflows/test_sandbox_executor.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/processing/merge/manager.py": (
        "tests/unit/processing/merge/test_manager_policy.py",
        "tests/unit/tools/sandbox/test_launch_call_sites.py",
    ),
    "victor/tools/graph_query_tool.py": (
        "tests/unit/tools/test_graph_query_tool.py",
        "tests/unit/tools/test_graph_query_tool_intent.py",
        "tests/unit/core/graph_rag/test_intent_seeds.py",
        "tests/unit/ui/commands/test_graph_index_cli.py",
    ),
    "scripts/benchmark_body_model_failure.py": (
        "tests/unit/scripts/test_benchmark_body_model_failure.py",
    ),
    "scripts/benchmark_body_cache.py": ("tests/unit/scripts/test_benchmark_body_cache.py",),
    "scripts/qualify_body_incremental.py": (
        "tests/unit/scripts/test_benchmark_body_cache.py",
        "tests/unit/scripts/test_body_qualification_io.py",
    ),
    "scripts/body_qualification_io.py": (
        "tests/unit/scripts/test_body_qualification_io.py",
        "tests/unit/scripts/test_benchmark_body_cache.py",
    ),
    "scripts/body_qualification_metrics.py": ("tests/unit/scripts/test_benchmark_body_cache.py",),
    "scripts/benchmark_vector_families.py": (
        "tests/unit/scripts/test_benchmark_vector_families.py",
    ),
    "scripts/benchmark_graph_similarity_channels.py": (
        "tests/unit/scripts/test_benchmark_graph_similarity_channels.py",
    ),
    "victor/core/graph_rag/body_provenance.py": (
        "tests/unit/core/graph_rag/test_body_provenance.py",
        "tests/unit/core/graph_rag/test_body_clones.py",
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
        "tests/unit/core/graph_rag/test_similarity_channels.py",
        "tests/unit/scripts/test_evaluate_graph_similarity.py",
    ),
    "victor/core/graph_rag/bounded_process.py": (
        "tests/unit/core/graph_rag/test_bounded_process.py",
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_source_inventory.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
    ),
    "victor/core/graph_rag/source_inventory.py": (
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_source_inventory.py",
        "tests/unit/core/graph_rag/test_source_reader.py",
        "tests/unit/core/graph_rag/test_structural_clones.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
    ),
    "victor/core/graph_rag/source_reader.py": (
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_source_reader.py",
        "tests/unit/core/graph_rag/test_source_inventory.py",
        "tests/unit/core/graph_rag/test_structural_clones.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
    ),
    "victor/core/graph_rag/windows_source.py": (
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_source_reader.py",
    ),
    "victor/core/graph_rag/windows_process.py": (
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_bounded_process.py",
    ),
    "victor/core/graph_rag/windows_inventory.py": (
        "tests/unit/core/graph_rag/test_windows_source.py",
        "tests/unit/core/graph_rag/test_source_inventory.py",
    ),
    "victor/core/graph_rag/token_fingerprints.py": (
        "tests/unit/core/graph_rag/test_token_fingerprints.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/core/graph_rag/test_similarity_channels.py",
        "tests/unit/core/graph_rag/test_copy_baseline.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/token_clones.py": (
        "tests/unit/core/graph_rag/test_copy_baseline.py",
        "tests/unit/core/graph_rag/test_similarity_channels.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/token_coverage.py": (
        "tests/unit/core/graph_rag/test_token_coverage.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/core/graph_rag/test_copy_baseline.py",
    ),
    "victor/core/graph_rag/copy_baseline.py": (
        "tests/unit/core/graph_rag/test_copy_baseline.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/copy_artifacts.py": (
        "tests/unit/core/graph_rag/test_copy_baseline.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/similarity_sarif.py": (
        "tests/unit/core/graph_rag/test_similarity_sarif.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/core/graph_rag/test_semantic_clone_store.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/ui/commands/graph.py": (
        "tests/unit/core/graph_rag/test_copy_baseline.py",
        "tests/unit/core/graph_rag/test_token_clones.py",
        "tests/unit/core/graph_rag/test_semantic_clone_store.py",
    ),
    "victor/core/graph_rag/family_cohesion.py": (
        "tests/unit/core/graph_rag/test_family_cohesion.py",
        "tests/unit/core/graph_rag/test_semantic_clones.py",
        "tests/unit/core/graph_rag/test_body_clones.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/semantic_clones.py": (
        "tests/unit/core/graph_rag/test_semantic_clones.py",
        "tests/unit/core/graph_rag/test_semantic_clone_store.py",
        "tests/unit/core/graph_rag/test_family_cohesion.py",
        "tests/unit/core/graph_rag/test_body_clones.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/ui/rendering/clone_families.py": (
        "tests/unit/ui/rendering/test_clone_families.py",
        "tests/unit/ui/commands/test_graph_similar_cli.py",
    ),
    "victor/core/graph_rag/jni_contracts.py": (
        "tests/unit/core/graph_rag/test_jni_contracts.py",
        "tests/unit/core/graph_rag/test_polyglot_clones.py",
    ),
    "scripts/benchmark_graph_similarity_evaluation.py": (
        "tests/unit/scripts/test_benchmark_graph_similarity_evaluation.py",
    ),
    "victor/core/graph_rag/numeric_literals.py": (
        "tests/unit/core/graph_rag/test_numeric_literals.py",
        "tests/unit/core/graph_rag/test_portable_operations.py",
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
    ),
    "scripts/evaluate_graph_similarity.py": (
        "tests/unit/scripts/test_evaluate_graph_similarity.py",
    ),
    "victor/core/graph_rag/body_clones.py": (
        "tests/unit/core/graph_rag/test_body_clones.py",
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
        "tests/unit/core/graph_rag/test_similarity_channels.py",
    ),
    "victor/core/graph_rag/similarity_evaluation.py": (
        "tests/unit/core/graph_rag/test_similarity_evaluation.py",
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
        "tests/unit/scripts/test_evaluate_graph_similarity.py",
    ),
    "victor/core/graph_rag/similarity_pair_scoring.py": (
        "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
        "tests/unit/scripts/test_evaluate_graph_similarity.py",
    ),
    "victor/core/graph_rag/clone_bindings.py": (
        "tests/unit/core/graph_rag/test_similarity_frontends.py",
        "tests/unit/core/graph_rag/test_portable_operations.py",
    ),
    "victor/core/graph_rag/dedup.py": (
        "tests/integration/codegraph/test_deduplication.py",
        "tests/unit/ui/commands/test_graph_dedup_cli.py",
    ),
    "victor/core/graph_rag/ffi_bindings.py": ("tests/unit/core/graph_rag/test_polyglot_clones.py",),
    "victor/core/graph_rag/language_parsers.py": (
        "tests/unit/core/graph_rag/test_multilanguage_clones.py",
        "tests/unit/core/graph_rag/test_similarity_frontends.py",
        "tests/unit/core/graph_rag/test_indexing_codegraph_fallback.py",
    ),
    "victor/core/graph_rag/portable_clones.py": (
        "tests/unit/core/graph_rag/test_portable_operations.py",
        "tests/unit/core/graph_rag/test_polyglot_clones.py",
    ),
    "victor/core/graph_rag/similarity_analysis.py": (
        "tests/unit/core/graph_rag/test_similarity_channels.py",
    ),
    "victor/core/graph_rag/source_regions.py": (
        "tests/unit/core/graph_rag/test_embedded_clones.py",
    ),
    "victor/core/graph_rag/treesitter_clones.py": (
        "tests/unit/core/graph_rag/test_multilanguage_clones.py",
        "tests/unit/core/graph_rag/test_similarity_frontends.py",
        "tests/unit/core/graph_rag/test_polyglot_clones.py",
    ),
    "scripts/ci/gate_results.py": ("tests/unit/scripts/test_promotion_gates.py",),
    "scripts/ci/windows_source_required.py": (
        "tests/unit/scripts/test_windows_source_required.py",
        "tests/unit/scripts/test_promotion_gates.py",
    ),
    "scripts/ci/changed_test_base.py": ("tests/unit/scripts/test_promotion_gates.py",),
    "victor/agent/tool_pipeline.py": (
        "tests/unit/agent/services/test_chat_service_tool_result.py",
        "tests/unit/agent/services/test_orchestrator_service_delegation.py",
        "tests/unit/agent/services/test_service_runtime_parity.py",
        "tests/unit/agent/services/test_tool_execution_runtime.py",
        "tests/unit/agent/services/test_tool_retry.py",
        "tests/unit/agent/services/test_turn_execution_runtime.py",
        "tests/unit/agent/test_chat_protocols.py",
        "tests/unit/agent/test_continuation_loop_fix.py",
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/agent/test_orchestrator_core.py",
        "tests/unit/agent/test_orchestrator_repeat_failures.py",
        "tests/unit/agent/test_orchestrator_stream_tool_calls.py",
        "tests/unit/agent/test_streaming_tool_execution_handler.py",
        "tests/unit/agent/test_tool_optimization_integration.py",
        "tests/unit/agent/test_tool_pipeline.py",
        "tests/unit/agent/tool_execution/test_async_executor.py",
        "tests/unit/security/test_injection_hard_fail.py",
        "tests/unit/tools/test_search_router_pipeline.py",
        "tests/unit/tools/test_tool_pipeline_parallel.py",
    ),
    **dict.fromkeys(
        (
            "victor/framework/graph_checkpoint.py",
            "victor/framework/graph_execution.py",
        ),
        (
            "tests/unit/framework/test_graph_interrupt_resume.py",
            "tests/unit/framework/test_graph.py",
            "tests/unit/framework/test_graph_sequential_fanout.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/rl/coordinator_port.py",
            "victor/core/bootstrap.py",
            "victor/storage/cache/tool_cache.py",
            "victor/tools/hybrid_tool_selector.py",
        ),
        (
            "tests/unit/core/test_rl_coordinator_port.py",
            "tests/unit/tools/test_hybrid_tool_selector.py",
            "tests/unit/tools/test_tool_cache_unit.py",
            "tests/unit/tools/test_tool_cache_integration.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/task_complexity.py",
            "victor/framework/task/complexity.py",
        ),
        (
            "tests/unit/agent/test_task_complexity.py",
            "tests/unit/classification/test_task_classifier.py",
            "tests/unit/agent/test_query_classifier.py",
            "tests/unit/agent/test_task_analyzer.py",
            "tests/unit/agent/test_edge_model.py",
            "tests/unit/architecture/test_layering_facades.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/runtime_evaluation_policy.py",
            "victor/framework/runtime_evaluation_policy.py",
        ),
        (
            "tests/unit/core/test_runtime_evaluation_policy_core.py",
            "tests/unit/framework/test_runtime_evaluation_policy.py",
            "tests/unit/agent/services/test_runtime_intelligence_service.py",
            "tests/unit/agent/services/test_decision_service.py",
            "tests/unit/agent/services/test_tiered_decision_service.py",
            "tests/unit/evaluation/test_runtime_feedback.py",
            "tests/unit/architecture/test_layering_facades.py",
        ),
    ),
    "victor/core/protocol_support.py": (
        "tests/unit/core/test_protocol_support.py",
        "tests/unit/agent/test_capability_mixin.py",
    ),
    "victor/storage/memory/adapters.py": (
        "tests/unit/memory/test_memory_adapters.py",
        "tests/unit/memory/test_conversation_history_store_protocol.py",
        "tests/unit/storage/memory/test_preference_episodic.py",
        "tests/unit/storage/memory/test_preference_adapters_offloop.py",
    ),
    "victor/storage/memory/preference_episodic.py": (
        "tests/unit/storage/memory/test_preference_episodic.py",
        "tests/unit/commands/test_memory_command.py",
        "tests/unit/integrations/api/test_memory_routes.py",
        "tests/unit/storage/memory/test_preference_adapters_offloop.py",
    ),
    "victor/tools/memory_write.py": ("tests/unit/tools/test_memory_write.py",),
    "victor/tools/spawn_subagent.py": (
        "tests/unit/tools/test_spawn_subagent.py",
        "tests/unit/tools/test_spawn_subagent_background.py",
        "tests/unit/agent/test_spawn_subagent_wiring.py",
        "tests/unit/agent/test_spawn_subagent_background_wiring.py",
    ),
    "victor/agent/subagents/orchestrator.py": (
        "tests/unit/agent/subagents/test_orchestrator.py",
        "tests/unit/agent/subagents/test_orchestrator_workspace.py",
        "tests/unit/tools/test_spawn_subagent.py",
        "tests/unit/agent/test_spawn_subagent_wiring.py",
    ),
    "victor/agent/subagents/run_registry.py": (
        "tests/unit/tools/test_spawn_subagent_background.py",
        "tests/unit/agent/test_spawn_subagent_background_wiring.py",
    ),
    "victor/agent/subagents/base.py": (
        "tests/unit/agent/subagents/test_base_session_binding.py",
        "tests/unit/agent/subagents/test_base_usage.py",
        "tests/unit/agent/subagents/test_orchestrator.py",
        "tests/unit/tools/test_spawn_subagent.py",
    ),
    "victor/agent/factory/tool_builders.py": (
        "tests/unit/agent/test_spawn_subagent_wiring.py",
        "tests/unit/agent/test_spawn_subagent_background_wiring.py",
        "tests/unit/agent/runtime/test_component_assembler.py",
    ),
    # Session cost tracker: the attribution join (auth-bound subject/group
    # wins over config defaults) and the sandhi usage mirror are pinned by
    # the attribution suite; the tracker core by its cost-suite pin.
    "victor/agent/session_cost_tracker.py": (
        "tests/unit/agent/test_session_cost_tracker_attribution.py",
        "tests/unit/agent/test_session_cost_tracker.py",
    ),
    "victor/agent/runtime/component_assembler.py": (
        "tests/unit/agent/runtime/test_component_assembler.py",
        "tests/unit/agent/test_spawn_subagent_wiring.py",
        "tests/unit/agent/test_spawn_subagent_background_wiring.py",
    ),
    "victor/agent/orchestrator_properties.py": (
        "tests/unit/agent/test_spawn_subagent_wiring.py",
        "tests/unit/agent/test_orchestrator_properties.py",
    ),
    "victor/agent/services/memory_consolidation.py": (
        "tests/unit/agent/services/test_memory_consolidation.py",
        "tests/unit/agent/services/test_memory_consolidation_sessions.py",
        "tests/unit/commands/test_memory_command.py",
        "tests/unit/integrations/api/test_memory_routes.py",
    ),
    "victor/config/memory_settings.py": (
        "tests/unit/config/test_memory_settings.py",
        "tests/unit/agent/services/test_memory_consolidation.py",
        "tests/unit/agent/test_memory_injection.py",
        "tests/unit/agent/test_memory_ab.py",
    ),
    "victor/agent/memory_injection.py": (
        "tests/unit/agent/test_memory_injection.py",
        "tests/unit/agent/test_memory_injection_production_wiring.py",
        "tests/unit/agent/test_memory_delivery_provider_messages.py",
        "tests/unit/agent/test_memory_ab.py",
        "tests/unit/config/test_memory_settings.py",
    ),
    "victor/agent/conversation/context_assembly.py": (
        "tests/unit/agent/test_orchestrator_context.py",
        "tests/unit/agent/test_memory_delivery_provider_messages.py",
    ),
    "victor/agent/orchestrator_context.py": (
        "tests/unit/agent/test_orchestrator_context.py",
        "tests/unit/agent/test_memory_delivery_provider_messages.py",
    ),
    # The production wiring lives in the orchestrator composition root; the
    # glob mirrors (test_orchestrator*.py) don't cover the dormancy test.
    "victor/agent/orchestrator.py": (
        "tests/unit/agent/test_memory_injection_production_wiring.py",
    ),
    "victor/agent/budget_manager.py": (
        "tests/unit/agent/test_budget_manager.py",
        "tests/unit/agent/test_memory_injection.py",
    ),
    "victor/evaluation/memory_ab.py": ("tests/unit/agent/test_memory_ab.py",),
    # FOU-S3c/S3d: injection screen + its FP battery share the corpus-pinned
    # suites (screen tightenings keep benign counterparts in both); the
    # hard-fail wiring suite pins the flag-gated escalation contract.
    "victor/security/injection_screen.py": (
        "tests/unit/security/test_injection_screen.py",
        "tests/unit/security/test_injection_fp_battery.py",
        "tests/unit/security/test_injection_hard_fail.py",
        "tests/unit/security/test_tool_output_containment.py",
    ),
    # ADR-037 containment (Codex fix wave 1): the session-owned canary state
    # and its per-turn binding span security suites plus the ChatService turn
    # frame; the runtime-context mirror name does not match the selector
    # glob, so coverage is declared explicitly.
    "victor/security/containment.py": (
        "tests/unit/security/test_containment.py",
        "tests/unit/security/test_containment_session_binding.py",
        "tests/unit/security/test_canary_blocking.py",
        "tests/unit/security/test_tool_output_containment.py",
        "tests/unit/security/test_injection_hard_fail.py",
        "tests/unit/agent/services/test_chat_service_containment_binding.py",
        "tests/unit/agent/test_memory_delivery_provider_messages.py",
    ),
    "victor/agent/runtime/context.py": (
        "tests/unit/agent/runtime/test_agent_runtime_context.py",
        "tests/unit/security/test_containment_session_binding.py",
        "tests/unit/agent/services/test_chat_service.py",
        "tests/unit/agent/services/test_chat_service_containment_binding.py",
    ),
    "victor/agent/services/chat_service.py": (
        "tests/unit/agent/services/test_chat_service.py",
        "tests/unit/agent/services/test_chat_service_tool_result.py",
        "tests/unit/agent/services/test_chat_service_containment_binding.py",
        "tests/unit/agent/services/test_chat_stream_runtime.py",
        "tests/unit/agent/services/test_chat_stream_governance.py",
        "tests/unit/agent/services/test_chat_stream_helpers_lifecycle.py",
    ),
    "victor/evaluation/injection_fp_battery.py": (
        "tests/unit/security/test_injection_fp_battery.py",
    ),
    "victor/evaluation/injection_fp_corpus.py": (
        "tests/unit/security/test_injection_fp_battery.py",
        "tests/unit/security/test_injection_screen.py",
    ),
    "victor/security/permissions.py": (
        "tests/unit/security/test_permissions.py",
        "tests/unit/tools/test_memory_write.py",
        "tests/unit/tools/test_spawn_subagent.py",
        "tests/unit/tools/test_spawn_subagent_background.py",
    ),
    "victor/security/safety/secrets.py": (
        "tests/unit/security/test_secrets_scanner.py",
        "tests/unit/storage/memory/test_preference_episodic.py",
    ),
    "rust/crates/python-bindings/src/secrets.rs": (
        "tests/unit/security/test_secrets_scanner.py",
        "tests/unit/storage/memory/test_preference_episodic.py",
    ),
    "victor/config/classification_settings.py": (
        "tests/unit/agent/services/test_classification_backend.py",
        "tests/unit/architecture/test_layering_facades.py",
    ),
    # Sandbox settings model: policy field and resolver semantics are pinned
    # by the sandbox owners (no config-local mirror file).
    "victor/config/sandbox_settings.py": (
        "tests/unit/tools/sandbox/test_backends.py",
        "tests/unit/tools/sandbox/test_executor_integration.py",
    ),
    # Graph primitives: Send/edge dataclasses and the typed fan-out budget
    # error are pinned by the graph execution owners (no primitives mirror).
    "victor/framework/graph_static.py": ("tests/unit/framework/test_static_workflow_order.py",),
    "victor/framework/graph_primitives.py": (
        "tests/unit/framework/test_graph.py",
        "tests/unit/framework/test_graph_execution.py",
    ),
    "victor/storage/embeddings/intent_classifier.py": (
        "tests/unit/agent/test_continuation_loop_fix.py",
        "tests/unit/architecture/test_layering_facades.py",
    ),
    **dict.fromkeys(
        (
            "victor/config/classification_backend.py",
            "victor/agent/services/classification_backend.py",
            "victor/config/decision_backend.py",
            "victor/agent/services/decision_backend.py",
            "victor/core/mode_controller.py",
            "victor/agent/mode_controller.py",
        ),
        (
            "tests/unit/agent/services/test_classification_backend.py",
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/config/test_decision_settings_env.py",
            "tests/unit/rl/test_mode_transition_learner.py",
            "tests/unit/core/test_mode_controller.py",
            "tests/unit/tools/test_keyword_tool_selector.py",
            "tests/unit/agent/test_local_classifier_service.py",
            "tests/unit/agent/services/test_decision_service_flag_gate.py",
            "tests/unit/core/test_bootstrap_services.py",
            "tests/unit/tools/test_tool_access_controller.py",
            "tests/unit/tools/test_tool_selection_stage_readonly.py",
        ),
    ),
    "victor/agent/mode_controller.py": (
        "tests/unit/rl/test_mode_transition_learner.py",
        "tests/unit/tools/test_tool_access_controller.py",
        "tests/unit/architecture/test_layering_facades.py",
    ),
    "victor/agent/orchestrator_integration.py": (
        "tests/unit/agent/test_orchestrator_intelligent_hooks.py",
        "tests/unit/architecture/test_layering_facades.py",
    ),
    **dict.fromkeys(
        (
            "victor/core/rl/__init__.py",
            "victor/core/rl/hooks.py",
            "victor/framework/rl/hooks.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/storage/cache/test_tiered_cache.py",
            "tests/unit/teams/test_rl_mixin.py",
            "tests/unit/agent/test_tool_executor_rl_emit.py",
            "tests/unit/agent/test_runtime_intelligence_pipeline.py",
            "tests/unit/agent/services/test_e3tir_integration.py",
            "tests/unit/agent/services/test_prompt_optimization_reward.py",
            "tests/unit/core/test_wiring_integration.py",
            "tests/unit/framework/rl/test_prompt_optimizer.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/task/protocols.py",
            "victor/framework/task/protocols.py",
            "victor/core/task/direct_response.py",
            "victor/framework/task/direct_response.py",
            "victor/core/task_types.py",
            "victor/framework/task_types.py",
            "victor/agent/loop_guards.py",
            "victor/framework/loop/guards.py",
            "victor/agent/perception_integration.py",
            "victor/framework/perception_integration.py",
            "victor/core/task/__init__.py",
        ),
        (
            "tests/unit/agent/services/test_runtime_intelligence_service.py",
            "tests/unit/agent/test_continuation_strategy.py",
            "tests/unit/agent/test_query_classifier.py",
            "tests/unit/agent/test_task_intent_classifier.py",
            "tests/unit/agent/test_task_type_reaches_consumers.py",
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/task/test_direct_response.py",
            "tests/unit/framework/test_agentic_loop_spin_guard.py",
            "tests/unit/framework/test_client_close_guard.py",
            "tests/unit/framework/test_loop_guards.py",
            "tests/unit/framework/test_perception_integration.py",
            "tests/unit/framework/test_task_type_adapters.py",
            "tests/unit/framework/test_task_types.py",
            "tests/unit/agent/test_memory_injection.py",
            "tests/unit/storage/embeddings/test_task_classifier_extension.py",
        ),
    ),
    "victor/agent/member_approval_context.py": (
        "tests/unit/agent/subagents/test_member_approval.py",
        "tests/unit/agent/subagents/test_member_pause_trigger.py",
    ),
    "victor/config/groups/governance_settings.py": (
        "tests/unit/framework/test_durable_chat_pause.py",
    ),
    **dict.fromkeys(
        (
            "victor/core/action_recovery.py",
            "victor/framework/action_recovery.py",
            "victor/agent/approval_binding.py",
            "victor/framework/approval_binding.py",
            "victor/agent/approval_pause.py",
            "victor/framework/approval_pause.py",
            "victor/agent/execution_checkpoint.py",
            "victor/framework/execution_checkpoint.py",
            "victor/agent/hitl.py",
            "victor/framework/hitl.py",
            "victor/agent/policies/__init__.py",
            "victor/framework/policies/__init__.py",
            "victor/agent/policies/base.py",
            "victor/framework/policies/base.py",
            "victor/agent/policies/builtins.py",
            "victor/framework/policies/builtins.py",
            "victor/agent/policies/engine.py",
            "victor/framework/policies/engine.py",
            "victor/agent/policies/gate.py",
            "victor/framework/policies/gate.py",
            "victor/agent/policies/handlers.py",
            "victor/framework/policies/handlers.py",
            "victor/agent/policies/middleware.py",
            "victor/framework/policies/middleware.py",
            "victor/agent/policies/types.py",
            "victor/framework/policies/types.py",
        ),
        (
            "tests/unit/agent/services/test_chat_delivery.py",
            "tests/unit/agent/services/test_chat_runtime_services.py",
            "tests/unit/agent/services/test_chat_stream_governance.py",
            "tests/unit/agent/services/test_planning_runtime.py",
            "tests/unit/agent/services/test_tool_execution_runtime.py",
            "tests/unit/agent/services/test_turn_execution_runtime.py",
            "tests/unit/agent/subagents/test_member_approval.py",
            "tests/unit/agent/subagents/test_member_pause_trigger.py",
            "tests/unit/agent/test_durable_resume.py",
            "tests/unit/agent/test_paused_run_persistence.py",
            "tests/unit/agent/test_planning_coordinator_fixes.py",
            "tests/unit/agent/test_tool_pipeline.py",
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/agentic_graph/test_builder.py",
            "tests/unit/framework/policies/test_approval_handler_container_swap.py",
            "tests/unit/framework/policies/test_ask_context_arguments.py",
            "tests/unit/framework/policies/test_builder_wiring.py",
            "tests/unit/framework/policies/test_builtins.py",
            "tests/unit/framework/policies/test_engine.py",
            "tests/unit/framework/policies/test_handlers.py",
            "tests/unit/framework/policies/test_message_phases.py",
            "tests/unit/framework/policies/test_middleware.py",
            "tests/unit/framework/test_client_resume.py",
            "tests/unit/framework/test_durable_chat_pause.py",
            "tests/unit/framework/test_execution_checkpoint.py",
            "tests/unit/framework/test_graph.py",
            "tests/unit/framework/test_hitl_integration.py",
            "tests/unit/framework/test_hitl_protocol.py",
            "tests/unit/framework/test_streaming_pause.py",
            "tests/unit/runtime/test_container_singleton_guard.py",
            "tests/unit/scripts/test_select_changed_tests.py",
            "tests/unit/teams/test_member_pause_resume.py",
            "tests/unit/tools/test_search_router_pipeline.py",
            "tests/unit/ui/chat_app/test_app_settings.py",
            "tests/unit/ui/chat_app/test_approval.py",
            "tests/unit/ui/chat_app/test_chat_ui_trust.py",
            "tests/unit/ui/tui/test_app.py",
            "tests/unit/ui/tui/test_approval_modal.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/prompting/__init__.py",
            "victor/agent/prompting/document.py",
            "victor/agent/prompting/sections.py",
            "victor/agent/prompting/builder.py",
            "victor/agent/prompting/dictionary_compressor.py",
            "victor/framework/prompt_document.py",
            "victor/framework/prompt_sections.py",
            "victor/framework/prompt_builder.py",
            "victor/framework/prompt_dictionary_compressor.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_prompt_dictionary_compressor.py",
            "tests/unit/framework/test_prompt_document.py",
            "tests/unit/agent/prompting/test_workspace_context.py",
            "tests/unit/agent/services/test_prompt_compat_migration.py",
            "tests/unit/agent/test_prompt_coordinator.py",
            "tests/unit/agent/test_system_prompt_policy.py",
            "tests/unit/framework/test_framework_prompt_builder.py",
        ),
    ),
    "victor/integrations/api/change_tracker_ops.py": (
        "tests/unit/architecture/test_layering_facades.py",
        "tests/unit/agent/test_change_tracker.py",
    ),
    "victor/tools/plugin_registry.py": (
        "tests/unit/architecture/test_layering_facades.py",
        "tests/unit/agent/test_plugin_loader.py",
        "tests/unit/agent/test_plugin_manager.py",
    ),
    **dict.fromkeys(
        (
            "victor/core/entry_point_registry.py",
            "victor/framework/entry_point_registry.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_entry_point_registry.py",
            "tests/unit/framework/test_entry_point_caching.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/module_loader.py",
            "victor/framework/module_loader.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_module_loader.py",
            "tests/unit/core/test_vertical_registry_reset.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/trace_context.py",
            "victor/runtime/trace_context.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/runtime/test_trace_context.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/change_tracker.py",
            "victor/agent/change_tracker.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/agent/test_change_tracker.py",
            "tests/unit/tools/test_file_editor_tool.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/request_scope_heuristics.py",
            "victor/framework/request_scope_heuristics.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_request_scope_heuristics.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/search_novelty.py",
            "victor/framework/search_novelty.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_search_novelty.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/preload.py",
            "victor/framework/preload.py",
        ),
        ("tests/unit/architecture/test_layering_facades.py",),
    ),
    **dict.fromkeys(
        (
            "victor/core/tool_progress.py",
            "victor/framework/tool_progress.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_tool_progress.py",
            "tests/unit/ui/rendering/test_tool_progress_render.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/graph_algorithms.py",
            "victor/framework/graph_algorithms.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_graph.py",
            "tests/unit/core/test_graph_algorithms.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/tool_naming.py",
            "victor/framework/tool_naming.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_tool_naming.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/core/contextual_errors.py",
            "victor/framework/contextual_errors.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/framework/test_contextual_errors.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/tools/selection/sequence_tracker.py",
            "victor/agent/tool_sequence_tracker.py",
        ),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/tools/test_tool_sequence_tracker.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/tools/http_pool.py",
            "victor/core/verticals/defaults/tool_defaults.py",
        ),
        ("tests/unit/architecture/test_layering_facades.py",),
    ),
    **dict.fromkeys(
        ("victor/tools/unified/_search_helpers.py",),
        (
            "tests/unit/architecture/test_layering_facades.py",
            "tests/unit/tools/test_search_helpers_guards.py",
        ),
    ),
    "scripts/ci/layering_ratchet.py": ("tests/unit/architecture/test_layering_ratchet.py",),
    # Round-7 extractions: the shared install tail (per-language labels pinned
    # by the env_setup suite incl. java/timeout coverage) and the shared
    # frontier SELECT (both delegates exercised by the cross-store suite).
    **dict.fromkeys(
        (
            "victor/evaluation/env_setup.py",
            "victor/storage/graph/_frontier.py",
            "victor/storage/graph/duckdb_store.py",
            "victor/storage/graph/sqlite_store.py",
        ),
        (
            "tests/unit/core/test_env_setup.py",
            "tests/unit/storage/graph/test_frontier_shared.py",
        ),
    ),
    # jscpd round 4: the six re-exported RL wrappers resolve their coordinator
    # from victor.framework.rl's namespace now; the parity suite pins the
    # service surface -> global coordinator contract (with the seams at the
    # defining module), and the two LOCAL to_dict wrappers keep their seams.
    "victor/agent/services/rl_runtime.py": (
        "tests/unit/agent/services/test_service_runtime_parity.py",
    ),
    # The MiddlewareProtocol re-export consolidation: the whole verticals
    # protocol suite exercises the canonical class; the re-export identity is
    # pinned in the same suite.
    "victor/core/verticals/protocols/focused/tool_extensions.py": (
        "tests/unit/core/verticals/test_protocols_sdk_compat.py",
    ),
    # jscpd extraction: the accumulators live in three files now; their
    # behavior is pinned by the shared-module mirror suite plus the
    # proxima/victor suites that exercise both public classes end-to-end.
    **dict.fromkeys(
        (
            "victor/storage/vector_stores/_graph_accumulator.py",
            "victor/storage/vector_stores/change_impact.py",
            "victor/storage/vector_stores/issue_localization.py",
        ),
        (
            "tests/unit/storage/vector_stores/test_graph_accumulator.py",
            "tests/unit/providers/test_proximadb_multi.py",
        ),
    ),
    "victor/providers/azure_openai_provider.py": (
        "tests/unit/providers/test_openai_compat_coverage.py",
        "tests/unit/providers/test_openai_compat.py",
    ),
    # Shared context-window lookup tables: the singular-named mirror suite
    # owns the tables and lookup(); the provider ext suites pin each
    # provider's context_window() resolution against those tables.
    "victor/providers/context_windows.py": (
        "tests/unit/providers/test_context_window.py",
        "tests/unit/providers/test_zai_provider_ext.py",
        "tests/unit/providers/test_google_provider_ext.py",
    ),
    **dict.fromkeys(
        (
            "victor/core/graph_rag/viz_queries.py",
            "victor/integrations/api/viz_server.py",
            "victor/integrations/api/routes/viz_routes.py",
            "victor/core/graph_rag/indexing.py",
            "victor/core/graph_rag/codegraph_repository.py",
            "victor/core/graph_rag/retrieval.py",
            "victor/core/graph_rag/precise_index.py",
            "victor/core/graph_rag/precise_providers.py",
            "victor/core/graph_rag/precise_cache.py",
            "victor/config/search_settings.py",
            # Vendored protobuf bindings (generated): exercised through the
            # precise-index suite's real-schema parse test.
            "victor/core/graph_rag/_scip/__init__.py",
            "victor/core/graph_rag/_scip/scip_pb2.py",
        ),
        (
            "tests/unit/integrations/api/test_viz_server.py",
            "tests/unit/core/graph_rag/test_scope_binding_integration.py",
            "tests/unit/core/graph_rag/test_precise_index.py",
            "tests/unit/core/graph_rag/test_precise_providers.py",
            "tests/unit/core/graph_rag/test_precise_cache.py",
            "tests/unit/core/graph_rag/test_scip_documents.py",
            "tests/unit/core/graph_rag/test_scip_documents_windows.py",
        ),
    ),
    **dict.fromkeys(
        (
            "victor/agent/protocols/streaming_protocols.py",
            "victor/agent/protocols/provider_protocols.py",
            "victor/agent/protocols/tool_protocols.py",
            "victor/agent/protocols/__init__.py",
            "victor/agent/coordinators/__init__.py",
            "victor/agent/services/protocols/__init__.py",
            "victor/agent/services/protocols/recovery_service.py",
            "victor/agent/services/protocols/session_service.py",
            "victor/agent/services/protocols/provider_service.py",
            "victor/agent/services/protocols/context_service.py",
            "victor/agent/provider_tool_guidance.py",
        ),
        (
            "tests/unit/agent/services/test_protocols.py",
            "tests/unit/agent/test_orchestrator_di.py",
            "tests/unit/agent/test_chat_protocols.py",
            "tests/unit/agent/test_runtime_protocol_legacy_import_guard.py",
        ),
    ),
    **dict.fromkeys(
        ("victor/core/database.py", "victor/core/schema.py", "victor/core/migrations.py"),
        (
            "tests/unit/core/test_schema_version_migration.py",
            "tests/unit/core/test_project_database_wal.py",
            "tests/unit/core/test_decision_schema.py",
            "tests/unit/core/test_global_db_isolation.py",
            "tests/unit/core/test_sql_identifier_security.py",
        ),
    ),
    "victor/storage/graph/sqlite_publication.py": (
        "tests/unit/storage/graph/test_sqlite_store_cleanup.py",
        "tests/unit/storage/test_sqlite_graph_store_concurrency.py",
    ),
    "victor/storage/graph/sqlite_store.py": (
        "tests/unit/storage/graph/test_sqlite_store_cleanup.py",
        "tests/unit/storage/test_sqlite_graph_store.py",
        "tests/unit/storage/test_sqlite_graph_store_concurrency.py",
    ),
    "victor/storage/vector_stores/_lancedb_compat.py": (
        "tests/unit/storage/test_lancedb_compat.py",
        "tests/unit/providers/test_lancedb_provider.py",
        "tests/unit/storage/test_sqlite_lancedb.py",
    ),
    "victor/storage/vector_stores/lancedb_provider.py": (
        "tests/unit/providers/test_lancedb_provider.py",
    ),
    "victor/storage/unified/sqlite_lancedb.py": ("tests/unit/storage/test_sqlite_lancedb.py",),
    "victor/agent/conversation/session_model.py": (
        "tests/unit/agent/conversation/test_store_rich_metadata.py",
        "tests/unit/framework/test_client_conversation.py",
    ),
    "victor/agent/factory/runtime_builders.py": (
        "tests/unit/agent/services/test_chat_runtime_services.py",
        "tests/unit/agent/runtime/test_component_assembler.py",
        "tests/unit/agent/test_response_completer.py",
    ),
    "victor/agent/conversation/state_machine.py": (
        "tests/unit/agent/test_conversation_state.py",
        "tests/unit/agent/test_conversation_state_history.py",
    ),
    "victor/agent/conversation/controller.py": (
        "tests/unit/agent/test_conversation_controller.py",
        "tests/unit/agent/services/test_context_lifecycle_service.py",
    ),
    "victor/agent/conversation/store_session.py": (
        "tests/unit/agent/test_conversation_memory.py",
        "tests/unit/agent/test_conversation_memory_async.py",
        "tests/unit/agent/services/test_session_runtime.py",
    ),
    "victor/agent/conversation/store_messages.py": (
        "tests/unit/agent/conversation/test_store_messages.py",
        "tests/unit/agent/conversation/test_store_rich_metadata.py",
    ),
    "victor/ui/commands/utils.py": (
        "tests/unit/commands/test_cli.py",
        "tests/unit/config/test_logging_config.py",
        "tests/unit/ui/rendering/test_log_handler.py",
    ),
    "victor/ui/rendering/formatter_renderer.py": (
        "tests/unit/ui/rendering/test_renderer_conformance.py",
        "tests/unit/ui/rendering/test_handler.py",
    ),
    # Mechanical console-seam migrations: these command modules have no
    # dedicated suites; the seam suite pins the shared-console property they
    # depend on.
    **dict.fromkeys(
        (
            "victor/ui/commands/dashboard.py",
            "victor/ui/commands/db.py",
            "victor/ui/commands/examples.py",
            "victor/ui/commands/experiments.py",
            "victor/ui/commands/keys.py",
            "victor/ui/commands/serve.py",
            "victor/ui/commands/skills.py",
            "victor/ui/commands/test_provider.py",
            "victor/ui/dashboard/display.py",
            "victor/ui/json_utils.py",
        ),
        ("tests/unit/ui/test_console_seam.py",),
    ),
    "victor/ui/slash/commands/import_export.py": (
        "tests/unit/commands/test_slash_import_export.py",
        "tests/unit/agent/conversation/interop/",
    ),
    # Slash command suites are flattened into tests/unit/commands, so the
    # stem-mirror and rglob fallbacks cannot find them by source path.
    "victor/ui/slash/commands/resume.py": (
        "tests/unit/commands/test_slash_commands.py",
        "tests/unit/commands/test_slash_registry_collisions.py",
    ),
    "victor/ui/slash/commands/navigation.py": (
        "tests/unit/commands/test_slash_commands.py",
        "tests/unit/commands/test_slash_registry_collisions.py",
        "tests/unit/commands/test_commit_command_policy.py",
    ),
    "victor/ui/slash/commands/status.py": (
        "tests/unit/commands/test_slash_commands.py",
        "tests/unit/commands/test_slash_registry_collisions.py",
    ),
    "victor/ui/slash/commands/mode.py": (
        "tests/unit/commands/test_slash_commands.py",
        "tests/unit/commands/test_slash_registry_collisions.py",
    ),
    "victor/ui/slash/registry.py": (
        "tests/unit/commands/test_slash_commands.py",
        "tests/unit/commands/test_slash_registry_collisions.py",
    ),
    **dict.fromkeys(
        ("victor/config/agentic_loop_settings.py", "victor/framework/agentic_loop_executor.py"),
        (
            "tests/unit/framework/test_agentic_loop_executor.py",
            "tests/unit/framework/test_session_config.py",
            "tests/unit/framework/test_agentic_loop_config.py",
            "tests/unit/framework/test_agentic_loop_verification.py",
            "tests/unit/agent/services/test_turn_execution_runtime.py",
            "tests/unit/agent/services/test_chat_stream_governance.py",
        ),
    ),
    "victor/framework/agentic_graph/executor.py": (
        "tests/unit/framework/agentic_graph/test_builder.py",
        "tests/unit/framework/agentic_graph/test_streaming_act.py",
        "tests/unit/agent/services/test_turn_execution_runtime.py",
        "tests/unit/providers/test_gateway_policy_resilience.py",
    ),
    # Controller policy and its two loop consumers share stop precedence.
    "victor/framework/agentic_loop.py": (
        "tests/unit/agent/test_turn_evaluation_controller.py",
        "tests/unit/framework/test_loop_guards.py",
    ),
    "victor/framework/loop/guards.py": (
        "tests/unit/framework/test_loop_guards.py",
        "tests/unit/framework/test_agentic_loop_spin_guard.py",
        "tests/unit/framework/test_agentic_loop_run_streaming.py",
        "tests/unit/framework/test_agentic_loop_verification.py",
    ),
    "victor/agent/turn_policy.py": (
        "tests/unit/agent/test_turn_evaluation_controller.py",
        "tests/unit/framework/test_agentic_loop.py",
        "tests/unit/framework/test_agentic_loop_run_streaming.py",
        "tests/unit/framework/test_agentic_loop_verification.py",
    ),
    # Terminal rendering crosses the shared handler and CLI exit/REPL owners.
    **dict.fromkeys(
        (
            "victor/ui/commands/chat.py",
            "victor/ui/rendering/handler.py",
            "victor/ui/rendering/event_dispatcher.py",
        ),
        (
            "tests/unit/commands/test_cli.py",
            "tests/unit/core/test_stream_renderer.py",
            "tests/unit/ui/rendering/test_handler.py",
        ),
    ),
    # These descriptive owners predate the current source layout. Keep coverage
    # in those suites instead of adding duplicate source-named test files.
    "victor/agent/message_history.py": ("tests/unit/agent/test_agent_conversation.py",),
    "victor/agent/conversation/history_metadata.py": (
        "tests/unit/agent/test_agent_conversation.py",
        "tests/unit/agent/test_context_assembler.py",
        "tests/unit/agent/conversation/test_message_source.py",
    ),
    "victor/agent/services/task_runtime.py": ("tests/unit/agent/test_task_coordinator.py",),
    "victor/agent/provider_capabilities.py": (
        "tests/unit/agent/planning/test_readable_schema.py",
        "tests/unit/agent/services/test_chat_stream_helpers_cleanup.py",
        "tests/unit/agent/services/test_turn_execution_runtime.py",
        "tests/unit/providers/test_sandhi_thinking_capabilities.py",
    ),
    "victor/config/prompt_optimization_settings.py": (
        "tests/unit/evaluation/test_benchmark_ab_hygiene.py",
    ),
    "victor/storage/vector_stores/models.py": ("tests/unit/embeddings/test_embedding_models.py",),
    "victor/storage/embeddings/collections.py": (
        "tests/unit/embeddings/test_embedding_infrastructure.py",
        "tests/unit/core/test_data_cache_security.py",
        "tests/unit/framework/test_skill_matcher.py",
        "tests/unit/framework/test_skill_matcher_multi.py",
        "tests/unit/framework/test_skill_registry_wiring.py",
    ),
    "victor/storage/embeddings/service.py": (
        "tests/unit/embeddings/test_embedding_service.py",
        "tests/unit/embeddings/test_embedding_infrastructure.py",
        "tests/unit/embeddings/test_import_guards.py",
        "tests/unit/processing/test_graph_embeddings_batch.py",
    ),
    # Text policy and Python stream ownership are tested once across providers,
    # rather than copied into provider-named mirror suites.
    **dict.fromkeys(
        (
            "victor/providers/deepseek_provider.py",
            "victor/providers/cerebras_provider.py",
            "victor/providers/groq_provider.py",
            "victor/providers/sandhi_openai_compat_policy.py",
        ),
        (
            "tests/unit/providers/test_sandhi_openai_compat_policy.py",
            "tests/unit/providers/test_provider_stream_aclosing.py",
        ),
    ),
    "victor/providers/moonshot_provider.py": ("tests/unit/providers/test_moonshot_kimi_k3.py",),
    "victor/providers/sandhi_transport.py": (
        "tests/unit/providers/test_sandhi_pin_alignment.py",
        "tests/unit/providers/test_sandhi_consumed_contract_pin.py",
        "tests/unit/providers/test_sandhi_binding_construction.py",
        "tests/unit/providers/test_sandhi_openai_compat_policy.py",
        "tests/unit/providers/test_provider_stream_aclosing.py",
        "tests/unit/providers/test_sandhi_transport.py",
        "tests/unit/providers/test_sandhi_thinking_capabilities.py",
    ),
    "victor/providers/openai_compat_model_policy.py": (
        "tests/unit/providers/test_sandhi_pin_alignment.py",
        "tests/unit/providers/test_sandhi_openai_compat_policy.py",
        "tests/unit/providers/test_sandhi_descriptor_drift_guard.py",
    ),
    # The timeout-slot inventory is pinned in one place, not per-provider.
    "victor/providers/timeout_profile.py": (
        "tests/unit/providers/test_failure_taxonomy.py",
        "tests/unit/providers/test_stream_setup_config.py",
    ),
    # Chat routes: the wire-stream contract, the auth/attribution seam and
    # the enforced single-trusted-operator posture.
    "victor/integrations/api/routes/chat_routes.py": (
        "tests/unit/integrations/api/test_fastapi_chat_wire_stream.py",
        "tests/unit/integrations/api/test_fastapi_chat_attribution.py",
        "tests/unit/integrations/api/test_principal_attribution.py",
        "tests/unit/integrations/api/test_multi_principal_refusal.py",
    ),
    # Auth principal package (FOU-A4a/A4b): VerifiedPrincipal resolution,
    # the principals registry and the centralized attribution binding are
    # pinned by the principal attribution suite; the WS auth gate suite
    # pins the guards it extends.
    "victor/integrations/api/auth/principal.py": (
        "tests/unit/integrations/api/test_principal_attribution.py",
        "tests/unit/integrations/api/test_ws_auth_gate.py",
        "tests/unit/integrations/api/test_api_auth_boundary.py",
    ),
    # /v1/classify: the frozen FEP-0037 contract (incl. the attribution
    # binding now owned by the auth dependency) is pinned by its suite.
    "victor/integrations/api/routes/classify_routes.py": (
        "tests/unit/integrations/api/test_classify_routes.py",
        "tests/unit/integrations/api/test_principal_attribution.py",
    ),
    # Conversation routes: reset/export address the shared server-wide
    # conversation; the multi-principal refusal suite pins the enforced
    # single-trusted-operator posture over them (no per-route mirror file).
    "victor/integrations/api/routes/conversation_routes.py": (
        "tests/unit/integrations/api/test_multi_principal_refusal.py",
    ),
    # Operator posture: the enforced single-trusted-operator claim over the
    # shared-state surfaces (chat/export/reset/memory) is pinned by the
    # multi-principal refusal suite.
    "victor/integrations/api/operator_posture.py": (
        "tests/unit/integrations/api/test_multi_principal_refusal.py",
    ),
    # /ws route: connection registration, message-auth gate, bounded auth
    # handshake and broadcast recipient admission are pinned by the WS auth
    # gate suite (no per-route mirror file); bounded per-client delivery is
    # pinned by the WS delivery bounds suite (VAS-06/10, TD-03); owner
    # binding of /ws/events subscription records by the owner-binding suite.
    "victor/integrations/api/routes/websocket_routes.py": (
        "tests/unit/integrations/api/test_ws_auth_gate.py",
        "tests/unit/integrations/api/test_ws_delivery_bounds.py",
        "tests/unit/integrations/api/test_event_bridge_owner_binding.py",
    ),
    # fastapi_server: the broadcast seam owns bounded per-client delivery
    # (queues, sender deadlines, overflow policy) pinned by the WS delivery
    # bounds suite; the auth gate suite pins delivery admission/ordering;
    # the owner-binding suite pins the WS-principal stamping and the
    # effective-posture suite pins the startup posture surface (finding 22).
    "victor/integrations/api/fastapi_server.py": (
        "tests/unit/integrations/api/test_ws_delivery_bounds.py",
        "tests/unit/integrations/api/test_ws_auth_gate.py",
        "tests/unit/integrations/api/test_fastapi_server.py",
        "tests/unit/integrations/api/test_event_bridge_owner_binding.py",
        "tests/unit/integrations/api/test_server_effective_posture.py",
        "tests/unit/integrations/api/test_principal_attribution.py",
        "tests/unit/integrations/api/test_fastapi_chat_attribution.py",
        "tests/unit/architecture/test_api_chat_runtime_resolution.py",
    ),
    # Server settings group: WebSocket delivery knobs are validated positive
    # by the WS delivery bounds suite; the effective-posture suite pins the
    # enforced-vs-declared disposition of every advertised control.
    "victor/config/groups/server_config.py": (
        "tests/unit/integrations/api/test_ws_delivery_bounds.py",
        "tests/unit/integrations/api/test_server_effective_posture.py",
    ),
    # ADR-036 field-data harness: recorder + real-path wiring (placement tests
    # drive run_unified; the CLI renders the evidence table).
    "victor/evaluation/field_data.py": (
        "tests/unit/evaluation/test_field_data.py",
        "tests/unit/agent/services/test_field_data_wiring.py",
        "tests/unit/ui/commands/test_field_data.py",
    ),
    "victor/ui/commands/field_data.py": (
        "tests/unit/ui/commands/test_field_data.py",
        "tests/unit/evaluation/test_field_data.py",
    ),
    "victor/ui/cli.py": (
        "tests/unit/ui/commands/test_field_data.py",
        "tests/unit/ui/test_cli_verb_consolidation.py",
    ),
    # EventBridge: bounded queues (VAS-06/10) and owner-bound subscription
    # records / protected-event admission (Codex finding 9).
    "victor/integrations/api/event_bridge.py": (
        "tests/unit/integrations/api/test_event_bridge_queue_bounds.py",
        "tests/unit/integrations/api/test_fastapi_event_bridge.py",
        "tests/unit/integrations/api/test_event_bridge_owner_binding.py",
    ),
    # Deprecated aiohttp-era middleware shims (Codex finding 22): the shim
    # warning contract is pinned by the effective-posture suite.
    "victor/integrations/api/middleware.py": (
        "tests/unit/integrations/api/test_server_effective_posture.py",
    ),
    # Tool/team routes: approval/cancel wiring and owner-scoped broadcast
    # delivery are pinned by the consolidated-routes and WS auth gate suites
    # (no per-route mirror files).
    "victor/integrations/api/routes/tool_routes.py": (
        "tests/unit/api/test_consolidated_routes.py",
        "tests/unit/integrations/api/test_ws_auth_gate.py",
    ),
    "victor/integrations/api/routes/team_routes.py": (
        "tests/unit/integrations/api/test_ws_auth_gate.py",
    ),
    # /system routes: status contract incl. the ADR-035 sandbox_posture
    # reporting is pinned by the consolidated-routes suite (no per-route
    # mirror file); the effective-posture suite pins the /status posture
    # surface and /events/recent owner-scoped replay (Codex finding 22).
    "victor/integrations/api/routes/system_routes.py": (
        "tests/unit/api/test_consolidated_routes.py",
        "tests/unit/integrations/api/test_server_effective_posture.py",
        "tests/unit/integrations/api/test_fastapi_event_bridge.py",
    ),
    # /agents route: owner-scoped background-agent event delivery is pinned
    # by the background agent manager owner (no per-route mirror file).
    "victor/integrations/api/routes/agent_routes.py": (
        "tests/unit/agent/test_background_agent.py",
        "tests/unit/integrations/api/test_ws_auth_gate.py",
    ),
    # /memory + /memory/proposals routes (FEP-0048 FOU-A2d): list/set/forget,
    # structured refusals and the consolidation confirm/discard lifecycle are
    # pinned by the memory routes suite (no per-route mirror file); the
    # multi-principal refusal suite additionally pins the enforced
    # single-principal posture over /memory (Codex finding 4).
    "victor/integrations/api/routes/memory_routes.py": (
        "tests/unit/integrations/api/test_memory_routes.py",
        "tests/unit/integrations/api/test_multi_principal_refusal.py",
    ),
    # The router registry: the extension contract test walks
    # create_all_routers(), so an addition must keep that passing.
    "victor/integrations/api/routes/__init__.py": (
        "tests/unit/api/test_vscode_extension_contract.py",
        "tests/unit/integrations/api/test_memory_routes.py",
    ),
    # /memory slash command (FEP-0048 FOU-A2d): parsing, refusal output
    # (secret never echoed) and confirm/discard are pinned by the command
    # suite (slash commands live under tests/unit/commands, not a mirror).
    "victor/ui/slash/commands/memory.py": ("tests/unit/commands/test_memory_command.py",),
    # /memory alias release from /context is pinned by the command suite.
    "victor/ui/slash/commands/tools.py": ("tests/unit/commands/test_memory_command.py",),
    # Client-facing shared-memory seam: both confirm surfaces exercise it.
    "victor/framework/memory.py": (
        "tests/unit/commands/test_memory_command.py",
        "tests/unit/integrations/api/test_memory_routes.py",
    ),
    "victor/integrations/protocol/__init__.py": (
        "tests/unit/protocols/test_protocol_interface.py",
        "tests/unit/protocols/test_protocol_adapters.py",
    ),
    "victor/integrations/protocol/interface.py": (
        "tests/unit/protocols/test_protocol_interface.py",
    ),
    "victor/integrations/protocol/adapters.py": (
        "tests/unit/protocols/test_protocol_adapters.py",
        "tests/unit/api/test_vscode_extension_contract.py",
    ),
    "victor/agent/services/chat_stream_executor.py": (
        "tests/unit/agent/services/test_chat_stream_governance.py",
        "tests/unit/agent/services/test_chat_delivery.py",
        "tests/unit/agent/services/test_stream_turn_guards.py",
        "tests/unit/agent/services/test_streaming_act_port.py",
        "tests/unit/agent/services/test_streaming_act_adapter.py",
        "tests/unit/agent/test_memory_delivery_provider_messages.py",
        "tests/unit/agent/services/test_field_data_wiring.py",
        "tests/unit/agent/services/test_chat_stream_executor_lifetime.py",
    ),
    **dict.fromkeys(
        (
            "victor/agent/services/turn_execution_runtime.py",
            "victor/agent/services/streaming_act_adapter.py",
            "victor/agent/streaming/tool_execution.py",
        ),
        (
            "tests/unit/agent/services/test_turn_execution_runtime.py",
            "tests/unit/agent/services/test_streaming_act_adapter.py",
            "tests/unit/agent/services/test_streaming_act_port.py",
            "tests/unit/agent/test_streaming_tool_execution_handler.py",
            "tests/unit/framework/test_agentic_loop_run_streaming.py",
            "tests/unit/framework/test_agentic_loop_verification.py",
            "tests/unit/framework/test_agentic_loop_effect_gate.py",
            "tests/unit/evaluation/test_auditor_ab.py",
            "tests/unit/agent/test_memory_delivery_provider_messages.py",
        ),
    ),
    "victor/evaluation/auditor_ab.py": ("tests/unit/evaluation/test_auditor_ab.py",),
    "victor/framework/per_turn_auditor.py": (
        "tests/unit/framework/test_per_turn_auditor.py",
        "tests/unit/framework/test_per_turn_auditor_judge.py",
        "tests/unit/framework/test_agentic_loop_per_turn_auditor.py",
        "tests/unit/evaluation/test_auditor_ab.py",
        "tests/unit/agent/test_edge_turn_judge.py",
    ),
    "victor/agent/edge_turn_judge.py": (
        "tests/unit/agent/test_edge_turn_judge.py",
        "tests/unit/evaluation/test_auditor_ab.py",
    ),
    "victor/agent/services/chat_runtime_services.py": (
        "tests/unit/agent/services/test_chat_stream_governance.py",
        "tests/unit/agent/services/test_turn_execution_runtime.py",
    ),
    "victor/agent/services/chat_stream_helpers.py": (
        "tests/unit/agent/services/test_empty_response_recovery.py",
        "tests/unit/agent/services/test_chat_stream_governance.py",
        "tests/unit/agent/services/test_chat_runtime_services_boundary.py",
        "tests/unit/agent/services/test_stream_connection_retry.py",
        "tests/unit/agent/services/test_chat_stream_helpers_gateway_retry.py",
    ),
    "victor/framework/policies/types.py": (
        "tests/unit/framework/policies/test_engine.py",
        "tests/unit/framework/policies/test_middleware.py",
    ),
    "victor/agent/orchestrator_creation.py": ("tests/unit/agent/test_profile_reasoning.py",),
    "victor/core/model_parameters.py": ("tests/unit/framework/test_model_effort.py",),
    "victor/config/settings.py": (
        "tests/unit/config/test_gateway_resolution_boundary.py",
        "tests/unit/config/test_settings_cache.py",
        "tests/unit/config/test_settings_stratification.py",
        "tests/unit/config/test_intent_flag_migration.py",
        "tests/unit/config/groups/test_subprocess_config.py",
        "tests/unit/config/test_security_settings.py",
        "tests/unit/config/groups/test_evaluation_config.py",
        "tests/unit/evaluation/test_field_data.py",
    ),
    "victor/config/groups/subprocess_config.py": (
        "tests/unit/config/groups/test_subprocess_config.py",
        "tests/unit/tools/sandbox/test_container_sandbox.py",
        "tests/unit/agent/test_code_exec_bootstrap.py",
    ),
    "victor/config/security_settings.py": ("tests/unit/config/test_security_settings.py",),
    "victor/config/provider_config_registry.py": (
        "tests/unit/config/test_gateway_resolution_boundary.py",
        "tests/unit/providers/test_subscription_gateway.py",
        "tests/unit/providers/test_sandhi_transport.py",
    ),
    "victor/core/identity/gateway.py": ("tests/unit/providers/test_subscription_gateway.py",),
    "victor/framework/graph_runtime.py": (
        "tests/unit/framework/test_graph_interrupt_resume.py",
        "tests/unit/framework/test_graph.py",
        "tests/unit/framework/test_graph_sequential_fanout.py",
        "tests/unit/providers/test_gateway_policy_resilience.py",
    ),
    "victor/providers/gateway_boundary.py": (
        "tests/unit/providers/test_gateway_policy_resilience.py",
        "tests/unit/agent/services/test_stream_connection_retry.py",
    ),
    # Every usage event is written here, buffered or not, with its run kind and source.
    "victor/observability/analytics/enhanced_logger.py": (
        "tests/unit/config/test_usage_logger_buffering.py",
        "tests/unit/observability/test_run_kind.py",
        "tests/unit/observability/test_run_source.py",
    ),
    # Sandhi meter bridge (FEP-0020 Phase 2): the versioned metering-key
    # billing-group rule (finding 23) and attribution are pinned by the
    # meter suite plus the tracker attribution join.
    "victor/observability/sandhi_meter.py": (
        "tests/unit/observability/test_sandhi_meter.py",
        "tests/unit/agent/test_session_cost_tracker_attribution.py",
    ),
    # Descriptive suites own these modules; provider_settings is the retired
    # path whose replacement is the grouped ProviderSettings contract.
    "victor/agent/strategies/provider_strategies.py": (
        "tests/unit/providers/test_provider_components.py",
    ),
    "victor/agent/services/tool_service.py": ("tests/unit/core/test_budget_observability.py",),
    "victor/agent/tool_selection/selector.py": (
        "tests/unit/tools/test_tool_selection.py",
        "tests/unit/classification/test_goal_inference.py",
    ),
    "victor/agent/unified_task_tracker.py": (
        "tests/unit/classification/test_tracker_classifier_integration.py",
    ),
    "victor/config/api_keys.py": (
        "tests/unit/providers/test_provider_kinds.py",
        "tests/unit/config/test_account_scoped_credentials.py",
        "tests/unit/security/test_secure_paths.py",
        "tests/unit/tools/test_search_providers.py",
    ),
    "victor/tools/web_search_tool.py": (
        "tests/unit/tools/test_web_search_tool_unit.py",
        "tests/unit/tools/test_web_search_fallback_unit.py",
        "tests/unit/tools/test_web_search_provider_dispatch.py",
        "tests/unit/tools/test_web_fetch_page_read.py",
        "tests/unit/tools/test_web_fetch_destination_policy.py",
        "tests/unit/tools/test_web_tool.py",
    ),
    "victor/tools/browser_tool.py": (
        "tests/unit/tools/test_browser_tool.py",
        "tests/unit/tools/test_web_tool.py",
    ),
    "victor/tools/search_providers/__init__.py": (
        "tests/unit/tools/test_search_providers.py",
        "tests/unit/tools/test_web_search_provider_dispatch.py",
    ),
    "victor/tools/search_providers/base.py": (
        "tests/unit/tools/test_search_providers.py",
        "tests/unit/tools/test_web_search_provider_dispatch.py",
    ),
    "victor/tools/search_providers/tavily.py": ("tests/unit/tools/test_search_providers.py",),
    "victor/tools/search_providers/brave.py": ("tests/unit/tools/test_search_providers.py",),
    "victor/tools/search_providers/serper.py": ("tests/unit/tools/test_search_providers.py",),
    "victor/config/groups/provider_config.py": (
        "tests/unit/config/test_inferflux_default.py",
        "tests/unit/config/test_settings_stratification.py",
    ),
    "victor/config/provider_settings.py": (
        "tests/unit/config/test_inferflux_default.py",
        "tests/unit/config/test_settings_stratification.py",
    ),
    "victor/config/tool_settings.py": (
        "tests/unit/config/test_tool_selection_access.py",
        "tests/unit/config/test_settings_stratification.py",
        "tests/unit/security/test_injection_hard_fail.py",
        "tests/unit/agent/test_spawn_subagent_wiring.py",
        "tests/unit/tools/test_web_fetch_destination_policy.py",
    ),
    "victor/framework/agent_factory.py": (
        "tests/unit/framework/test_skill_registry_wiring.py",
        "tests/unit/agent/test_runtime_provider_hardcodes.py",
    ),
    "victor/framework/enhanced_completion_evaluation.py": (
        "tests/unit/framework/test_enhanced_completion_evaluator.py",
    ),
    "scripts/ci/release_contract.py": ("tests/unit/scripts/test_security_workflow_contract.py",),
    "scripts/check_version_sync.py": ("tests/unit/scripts/test_security_workflow_contract.py",),
    ".github/workflows/release.yml": ("tests/unit/scripts/test_security_workflow_contract.py",),
    "victor/agent/action_observation.py": (
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/agent/test_paused_run_persistence.py",
        "tests/unit/framework/test_client_resume.py",
    ),
    "victor/agent/paused_run_store.py": (
        "tests/unit/framework/test_durable_chat_pause.py",
        "tests/unit/framework/test_streaming_pause.py",
        "tests/unit/agent/test_paused_run_persistence.py",
        "tests/unit/agent/test_paused_run_expiry.py",
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/framework/test_client_resume.py",
    ),
    # The service delegation and parity suites own the extracted protocol adapter.
    "victor/agent/services/orchestrator_protocol_adapter.py": (
        "tests/unit/agent/services/test_orchestrator_service_delegation.py",
        "tests/unit/agent/services/test_protocol_adapter_kwarg_strip.py",
        "tests/unit/agent/services/test_service_runtime_parity.py",
    ),
    # Definition-only contracts share the runtime behavior and static fixtures;
    # do not add a duplicate mirror suite just to satisfy source-name matching.
    "victor/agent/services/tool_execution_contracts.py": (
        "tests/unit/agent/services/test_tool_execution_runtime.py",
        "tests/unit/agent/services/test_typed_contracts.py",
    ),
    "victor/agent/services/chat_persistence.py": (
        "tests/unit/agent/services/test_chat_service.py",
        "tests/unit/agent/test_orchestrator_core.py",
        "tests/unit/runtime/test_hotspot_size_guard.py",
    ),
    "victor/framework/approval_pause.py": (
        "tests/unit/agent/services/test_tool_execution_runtime.py",
        "tests/unit/tools/test_search_router_pipeline.py",
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/teams/test_member_pause_resume.py",
        "tests/unit/teams/test_durable_pause_gating.py",
    ),
    "victor/framework/action_recovery.py": (
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/agent/test_paused_run_persistence.py",
        "tests/unit/framework/test_client_resume.py",
    ),
    "victor/framework/approval_binding.py": (
        "tests/unit/teams/test_member_pause_resume.py",
        "tests/unit/agent/test_durable_resume.py",
        "tests/unit/agent/test_paused_run_persistence.py",
        "tests/unit/framework/test_client_resume.py",
        "tests/unit/framework/policies/test_middleware.py",
    ),
    "victor/agent/tool_retry_safety.py": (
        "tests/unit/tools/test_tool_executor_unit.py",
        "tests/unit/agent/test_tool_pipeline.py",
        "tests/unit/agent/services/test_tool_retry.py",
    ),
    "victor/agent/auto_commit.py": (
        "tests/unit/agent/test_auto_commit.py",
        "tests/unit/agent/test_auto_commit_policy.py",
    ),
    "victor/agent/snapshot_store.py": (
        "tests/unit/state/test_snapshots.py",
        "tests/unit/security/test_snapshot_policy.py",
    ),
    "victor/runtime/policy_snapshot.py": (
        "tests/unit/runtime/test_policy_snapshot.py",
        "tests/unit/agent/test_auto_commit_policy.py",
        "tests/unit/security/test_snapshot_policy.py",
    ),
    "victor/agent/factory/coordination_builders.py": (
        "tests/unit/framework/policies/test_builder_wiring.py",
    ),
    "victor/agent/middleware_chain.py": (
        "tests/unit/agent/test_continuation_loop_fix.py",
        "tests/unit/agent/test_tool_pipeline.py",
    ),
    "victor/framework/policies/gate.py": (
        "tests/unit/framework/policies/test_message_phases.py",
        "tests/unit/agent/services/test_chat_stream_governance.py",
        "tests/unit/agent/services/test_turn_execution_runtime.py",
    ),
    "scripts/ci/check_no_agent_attribution.py": (
        "tests/unit/scripts/test_check_no_agent_attribution.py",
    ),
    # Keep rename/deletion coverage explicit: the changed-file list contains
    # paths but no status, so the retired origin maps to its replacement suite.
    "victor/agent/services/chat_turn_lifecycle.py": (
        "tests/unit/agent/services/test_chat_turn_runtime.py",
    ),
    "victor/integrations/mcp/client.py": (*MCP_LIFECYCLE_TESTS, *MCP_SCHEMA_TESTS),
    "victor/integrations/mcp/registry.py": (
        "tests/unit/agent/test_mcp_registry.py",
        "tests/unit/agent/test_mcp_registry_discovery.py",
        "tests/unit/security/test_mcp_policy_boundary.py",
    ),
    "victor/workflows/data_pipeline.py": ("tests/unit/workflows/test_data_pipeline_breaker.py",),
    "victor/agent/services/session_service.py": (
        "tests/unit/agent/services/test_memory_consolidation.py",
        "tests/unit/agent/services/test_memory_consolidation_sessions.py",
        "tests/unit/agent/services/test_session_runtime.py",
    ),
    "victor/integrations/mcp/standalone_http.py": (
        "tests/unit/integrations/mcp/test_standalone_http.py",
        "tests/unit/integrations/mcp/test_http_transport.py",
    ),
    "victor/integrations/mcp/http_transport.py": (
        "tests/unit/integrations/mcp/test_http_transport.py",
        "tests/unit/integrations/mcp/test_standalone_http.py",
    ),
    "victor/agent/mcp_connector.py": (
        "tests/unit/agent/test_mcp_connector.py",
        "tests/unit/security/test_mcp_policy_boundary.py",
    ),
    "pyproject.toml": (
        "tests/unit/config/test_dependencies.py",
        "tests/unit/providers/test_sandhi_pin_alignment.py",
        "tests/unit/scripts/test_security_workflow_contract.py",
    ),
    ".pre-commit-config.yaml": ("tests/unit/scripts/test_security_workflow_contract.py",),
    "requirements.txt": (
        "tests/unit/config/test_dependencies.py",
        "tests/unit/providers/test_sandhi_pin_alignment.py",
    ),
    "requirements/api/requirements.txt": (
        "tests/unit/config/test_dependencies.py",
        "tests/unit/providers/test_sandhi_pin_alignment.py",
    ),
    "requirements/embeddings-cpu/requirements.txt": (
        "tests/unit/config/test_dependencies.py",
        "tests/unit/providers/test_sandhi_pin_alignment.py",
    ),
    **dict.fromkeys(
        (
            "docs/index.md",
            "docs/tech-stack.md",
            "docs/roadmap.md",
            "docs/architecture.md",
            "docs/architecture/sandhi-subscription-gateway.md",
            "docs/reviews/sandhi-published-0.20.0-consumer-2026-11-16.md",
        ),
        ("tests/unit/providers/test_sandhi_pin_alignment.py",),
    ),
    "victor/agent/tool_registrar.py": (
        "tests/unit/tools/test_tool_registrar.py",
        "tests/unit/security/test_mcp_policy_boundary.py",
    ),
    # MCP code-intel modules (FEP-0049 followup): unit suites live in
    # tests/unit/agent/ (server/discovery/context) per the MCP server tests.
    "victor/integrations/mcp/discovery.py": (
        "tests/unit/agent/test_mcp_discovery.py",
        "tests/unit/agent/test_mcp_server.py",
    ),
    "victor/integrations/mcp/context.py": (
        "tests/unit/agent/test_mcp_context.py",
        "tests/unit/agent/test_mcp_server.py",
    ),
    "victor/integrations/mcp/protocol.py": (
        "tests/unit/agent/test_mcp_protocol.py",
        *MCP_SCHEMA_TESTS,
    ),
    "victor/integrations/mcp/server.py": (
        "tests/unit/agent/test_mcp_server.py",
        *MCP_SCHEMA_TESTS,
    ),
    "victor/tools/mcp_adapter_tool.py": MCP_SCHEMA_TESTS,
    "victor/agent/tool_executor.py": (
        "tests/unit/tools/test_tool_executor_unit.py",
        *MCP_SCHEMA_TESTS,
    ),
    "victor/integrations/mcp/stdio_transport.py": MCP_LIFECYCLE_TESTS,
    "victor/ui/cli_group.py": ("tests/unit/ui/test_cli_command_resolution.py",),
    # SSO moved to victor.security.auth.sso; credentials re-exports it.
    "victor/workflows/services/credentials.py": (
        "tests/unit/security/auth/test_sso.py",
        "tests/unit/providers/test_oauth_manager.py",
    ),
    # Compute-node executor behaviour (incl. chain: handler resolution) is
    # pinned by the workflow-level suites rather than an executors/ mirror.
    "victor/workflows/executors/compute.py": (
        "tests/unit/workflows/test_chain_handler_resolution.py",
        "tests/unit/workflows/test_yaml_workflow_executor.py",
    ),
    "scripts/ci/select_changed_tests.py": ("tests/unit/scripts/test_select_changed_tests.py",),
    **dict.fromkeys(DEPRECATION_NOTICE_FILES, DEPRECATION_NOTICE_TESTS),
    "victor/tools/base.py": (
        *DEPRECATION_NOTICE_TESTS,
        "tests/unit/core/test_tool_base.py",
        "tests/unit/tools/test_web_fetch_destination_policy.py",
        *MCP_SCHEMA_TESTS,
    ),
    # Container sandbox lifecycle quality bar (FOU-S2, ADR-035 item 5): core
    # owns the bar; the coding vertical delegates (shim re-exports).
    "victor/tools/sandbox/container_sandbox.py": (
        "tests/unit/tools/sandbox/test_container_sandbox.py",
        "tests/unit/agent/test_code_exec_bootstrap.py",
        "tests/unit/agent/test_lifecycle_manager.py",
        "tests/unit/agent/protocols/test_infrastructure_protocols.py",
        # get_file/put_files typed-unavailable contract, via the vertical's
        # CodeSandbox alias (skips when victor_coding is not installed).
        "tests/integration/infra/test_docker_availability.py",
    ),
    # Codex finding 11: session shutdown prefers the owned-handle close
    # protocol for the container sandbox.
    "victor/agent/lifecycle_manager.py": (
        "tests/unit/agent/test_lifecycle_manager.py",
        "tests/unit/agent/test_code_exec_bootstrap.py",
    ),
    # Codex containment mediums (findings 18/20): the tri-state policy
    # resolution in backends and the executor's fail-closed launch gate have
    # no mirrored test file — pinned by the sandbox policy/lifecycle suites
    # plus the executor integration battery.
    "victor/tools/sandbox/backends.py": (
        "tests/unit/tools/sandbox/test_backends.py",
        "tests/unit/tools/sandbox/test_backends_hardening.py",
        "tests/unit/tools/sandbox/test_backends_qualification.py",
        "tests/unit/tools/sandbox/test_posture_flip.py",
        "tests/unit/tools/sandbox/test_launch_helper.py",
        "tests/unit/tools/sandbox/test_executor_integration.py",
    ),
    "victor/tools/subprocess_executor.py": (
        "tests/unit/tools/sandbox/test_executor_integration.py",
        "tests/unit/tools/test_shell_tool.py",
        "tests/unit/tools/test_shell_async_cache.py",
        "tests/unit/tools/test_subprocess_process_group.py",
    ),
    # 5x'd stamina-budget defaults (2026-10-31): sources without a mirrored
    # test file are pinned by the suites that consume their defaults.
    **dict.fromkeys(
        (
            "victor/config/orchestrator_constants.py",
            "victor/core/task_types.py",
        ),
        (
            "tests/unit/agent/test_task_complexity.py",
            "tests/unit/classification/test_task_classifier.py",
            "tests/unit/framework/test_task_types.py",
        ),
    ),
    "victor/agent/factory/infrastructure_builders.py": (
        "tests/unit/agent/test_orchestrator_factory.py",
        "tests/unit/agent/test_budget_manager.py",
    ),
    "victor/agent/hybrid_orchestrator.py": ("tests/unit/agent/test_hybrid_orchestrator.py",),
    "victor/agent/planning/autonomous.py": (
        "tests/unit/agent/test_planning.py",
        "tests/unit/agent/test_planning_delegation.py",
    ),
    "victor/config/code_correction_settings.py": (
        "tests/unit/config/test_phase4_config_groups.py",
    ),
    "victor/config/exploration_settings.py": (
        "tests/unit/agent/test_turn_evaluation_controller.py",
        "tests/unit/agent/test_turn_policy.py",
    ),
    "victor/config/groups/recovery_config.py": ("tests/unit/config/test_phase4_config_groups.py",),
    "victor/config/groups/codebase_config.py": (
        "tests/unit/config/test_phase5_config_groups.py",
        "tests/unit/config/test_settings_stratification.py",
    ),
    "victor/config/groups/embedding_config.py": (
        "tests/unit/config/test_phase5_config_groups.py",
        "tests/unit/config/test_settings_stratification.py",
    ),
    "victor/config/pipeline_settings.py": ("tests/unit/config/test_settings_stratification.py",),
    "victor/contrib/mode_config/mode_helpers.py": ("tests/unit/contrib/test_contrib_base.py",),
    "victor/core/vertical_types.py": (
        "tests/unit/agent/test_tool_optimization_integration.py",
        "tests/unit/agent/test_code_correction_middleware_protocol.py",
    ),
    "victor/framework/capabilities/task_hints.py": (
        "tests/unit/contracts/test_contracts_capability_contracts.py",
        "tests/unit/agent/services/test_ratchet_activation.py",
    ),
    "victor/framework/conversations/node.py": ("tests/unit/framework/conversations/test_node.py",),
}


class SelectionError(ValueError):
    """The changed core source cannot be covered safely by the fast gate."""


def _strip_imports(tree: ast.Module) -> str:
    """Dump ``tree`` with every import removed, plus the ``if TYPE_CHECKING:``
    and ``try: <imports> except ImportError: pass`` blocks that removal empties."""

    def clean(body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            for name in ("body", "orelse", "finalbody"):
                if isinstance(getattr(node, name, None), list):
                    setattr(node, name, clean(getattr(node, name)))
            for handler in getattr(node, "handlers", []):
                handler.body = clean(handler.body)
            if isinstance(node, ast.If) and not node.body and not node.orelse:
                continue
            if (
                isinstance(node, ast.Try)
                and not node.body
                and not node.orelse
                and not node.finalbody
                and all(not h.body for h in node.handlers)
            ):
                continue
            out.append(node)
        return out

    tree.body = clean(tree.body)
    return ast.dump(tree)


def _import_set(tree: ast.Module) -> set[tuple[str, str, str | None]]:
    found: set[tuple[str, str, str | None]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(("", a.name, a.asname) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            found.update((module, a.name, a.asname) for a in node.names)
    return found


def only_removes_imports(old_source: str | None, new_source: str | None) -> bool:
    """True when ``new_source`` differs from ``old_source`` only by removed imports.

    Formatting and comments are invisible to the AST, so they pass; adding or
    repointing an import, or any other code change, does not.
    """
    if old_source is None or new_source is None:
        return False
    try:
        old_tree, new_tree = ast.parse(old_source), ast.parse(new_source)
    except SyntaxError:
        return False
    if not _import_set(new_tree) <= _import_set(old_tree):
        return False
    return _strip_imports(old_tree) == _strip_imports(new_tree)


def partition_import_only(
    changed: list[str],
    read_base: Callable[[str], str | None] | None,
    read_current: Callable[[str], str | None] | None = None,
) -> tuple[list[str], list[str]]:
    """Split core sources whose diff only removes imports out of ``changed``.

    Removing an unused import cannot change behaviour a unit test observes,
    so those files need no mirror test and must not count toward the target
    cap. The workflow import-smokes them instead (a removed import that
    something still needed fails at import time).
    """
    if read_base is None:
        return list(changed), []
    if read_current is None:
        read_current = _read_working_tree
    rest: list[str] = []
    import_only: list[str] = []
    for raw in changed:
        path = raw.strip()
        if (
            path.startswith("victor/")
            and path.endswith(".py")
            and only_removes_imports(read_base(path), read_current(path))
        ):
            import_only.append(path)
        else:
            rest.append(raw)
    return rest, import_only


def only_drops_unused_test_imports(old_source: str | None, new_source: str | None) -> bool:
    """:func:`only_removes_imports`, tightened for test modules.

    In a test the import itself is sometimes the assertion, so two more
    removals disqualify: one that empties a block (``with pytest.warns(...):
    import x``, an import-probe ``try``, an importability test; ruff leaves a
    ``pass`` behind) and one whose name a test still requests as a fixture
    (a parameter or a ``usefixtures`` string), which fails at setup, not at
    collection.
    """
    if not only_removes_imports(old_source, new_source):
        return False
    old_tree, new_tree = ast.parse(old_source or ""), ast.parse(new_source or "")

    def passes(tree: ast.Module) -> int:
        return sum(isinstance(n, ast.Pass) for n in ast.walk(tree))

    if passes(new_tree) > passes(old_tree):
        return False
    removed = {
        (asname or name).split(".")[0]
        for _, name, asname in _import_set(old_tree) - _import_set(new_tree)
    }
    requested = set()
    for node in ast.walk(new_tree):
        if isinstance(node, ast.arg):
            requested.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            requested.add(node.value)
    return not removed & requested


def drop_import_only_tests(
    changed: list[str],
    read_base: Callable[[str], str | None] | None,
    read_current: Callable[[str], str | None] | None = None,
) -> tuple[list[str], list[str]]:
    """Split test modules whose diff only removes unused imports out of ``changed``.

    Such a change cannot alter what any test asserts (see
    :func:`only_drops_unused_test_imports`), so the module need not be run
    here; the required full-suite collection check still imports it, and the
    promotion battery runs it.
    """
    if read_base is None:
        return list(changed), []
    if read_current is None:
        read_current = _read_working_tree
    rest: list[str] = []
    dropped: list[str] = []
    for raw in changed:
        path = raw.strip()
        if (
            path.startswith("tests/")
            and path.endswith(".py")
            and only_drops_unused_test_imports(read_base(path), read_current(path))
        ):
            dropped.append(path)
        else:
            rest.append(raw)
    return rest, dropped


def _read_working_tree(path: str) -> str | None:
    file = ROOT / path
    return file.read_text() if file.is_file() else None


def _git_reader(ref: str) -> Callable[[str], str | None]:
    def read(path: str) -> str | None:
        result = subprocess.run(
            ["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True
        )
        return result.stdout if result.returncode == 0 else None

    return read


def select(changed: list[str]) -> list[str]:
    targets: set[str] = set()
    unmapped_sources: list[str] = []
    for raw in changed:
        p = raw.strip()
        if p.startswith("tests/fixtures/graph_context/") or p in {
            "scripts/benchmark_callee_context.py",
            "tests/unit/scripts/test_benchmark_callee_context.py",
        }:
            # The SCIP owner selects the declared protobuf runtime/mandatory
            # reader flag in ci-fast. Missing owners must fail, never skip.
            targets.update(
                {
                    "tests/unit/scripts/test_benchmark_callee_context.py",
                    "tests/unit/core/graph_rag/test_scip_documents.py",
                }
            )
            continue
        if p.startswith("tests/fixtures/graph_similarity/"):
            targets.update(
                target
                for target in (
                    "tests/unit/core/graph_rag/test_similarity_pair_scoring.py",
                    "tests/unit/scripts/test_evaluate_graph_similarity.py",
                )
                if (ROOT / target).exists()
            )
            continue
        existing_related = tuple(
            target for target in RELATED_TESTS.get(p, ()) if (ROOT / target).exists()
        )
        targets.update(existing_related)
        if not p.endswith(".py"):
            continue
        path = Path(p)
        name = path.name
        # Changed test file -> run it directly.
        if p.startswith("tests/") and name.startswith("test_"):
            if (ROOT / p).exists():
                targets.add(p)
            continue
        # Changed source file -> map to its mirror tests.
        if p.startswith("victor/"):
            rel = path.relative_to("victor")
            test_dir = ROOT / "tests" / "unit" / rel.parent
            candidates: list[Path] = []
            if test_dir.is_dir():
                candidates = list(test_dir.glob(f"test_{rel.stem}.py")) + list(
                    test_dir.glob(f"test_{rel.stem}_*.py")
                )
            # Some older suites flatten one source directory level (for
            # example benchmarks/deep_research.py is covered by
            # evaluation/test_deep_research_benchmark.py). Preserve those
            # explicit stem matches before declaring the source untested.
            if not candidates and not existing_related:
                unit_root = ROOT / "tests" / "unit"
                candidates = list(unit_root.rglob(f"test_{rel.stem}.py")) + list(
                    unit_root.rglob(f"test_{rel.stem}_*.py")
                )
            for cand in candidates:
                targets.add(str(cand.relative_to(ROOT)))
            # Fail-closed only when NOTHING covers the source: an explicit
            # RELATED_TESTS entry (e.g. the MCP lifecycle contracts for
            # transport-only changes) is coverage, even without a mirror file.
            # A deleted source has nothing left to test; its importers are
            # caught by the collect-only check, so it never blocks selection.
            deleted = not (ROOT / p).exists()
            if not candidates and not existing_related and not deleted:
                unmapped_sources.append(p)
    if unmapped_sources:
        joined = "\n  - ".join(unmapped_sources)
        raise SelectionError(
            "changed core source has no mirrored unit test; add a test target before merging:\n"
            f"  - {joined}"
        )
    result = sorted(targets)
    if len(result) > MAX_SELECTED_TARGETS:
        raise SelectionError(
            f"select_changed_tests: {len(result)} targets exceed the "
            f"{MAX_SELECTED_TARGETS} cap — treating as a sweeping/mechanical change; "
            "split the change or run it through an explicitly sharded full-suite gate."
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="read one changed path per line from stdin (safe for spaces and leading dashes)",
    )
    parser.add_argument(
        "--base",
        help="git ref the change is compared against; enables the import-only exemption",
    )
    parser.add_argument(
        "--import-only-out",
        help="write core sources whose diff only removes imports here (one per line)",
    )
    args = parser.parse_args()
    changed = [line.rstrip("\n") for line in sys.stdin] if args.stdin else args.files
    changed, import_only = partition_import_only(
        changed, _git_reader(args.base) if args.base else None
    )
    if args.import_only_out:
        Path(args.import_only_out).write_text("".join(f"{p}\n" for p in import_only))
    if import_only:
        print(
            f"select_changed_tests: {len(import_only)} import-only source change(s) "
            "exempt from mirror tests (import-smoked instead)",
            file=sys.stderr,
        )
    changed, import_only_tests = drop_import_only_tests(
        changed, _git_reader(args.base) if args.base else None
    )
    if import_only_tests:
        print(
            f"select_changed_tests: {len(import_only_tests)} test module(s) only drop "
            "unused imports; not run here (the collection check imports them)",
            file=sys.stderr,
        )
    try:
        for target in select(changed):
            print(target)
    except SelectionError as exc:
        print(f"select_changed_tests: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
