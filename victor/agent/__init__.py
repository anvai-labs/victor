# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Agent module - orchestrator and supporting components."""

import os
import sys as _sys
import types as _types
from importlib import import_module
from typing import TYPE_CHECKING, Any

_LIGHT_IMPORT = str(os.getenv("VICTOR_LIGHT_IMPORT", "")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Explicit re-exports keep the typed API visible under strict mypy.
if TYPE_CHECKING:
    from victor.agent.argument_normalizer import (
        ArgumentNormalizer as ArgumentNormalizer,
        NormalizationStrategy as NormalizationStrategy,
    )

    from victor.agent.config import (
        UnifiedAgentConfig as UnifiedAgentConfig,
        AgentLifecycleMode as AgentLifecycleMode,
    )
    from victor.agent.tool_selection import get_critical_tools as get_critical_tools
    from victor.agent.message_history import MessageHistory as MessageHistory

    from victor.agent.orchestrator import AgentOrchestrator as AgentOrchestrator
    from victor.agent.stream_handler import (
        StreamHandler as StreamHandler,
        StreamResult as StreamResult,
        StreamMetrics as StreamMetrics,
        StreamBuffer as StreamBuffer,
    )
    from victor.agent.tool_executor import (
        ToolExecutor as ToolExecutor,
        ToolExecutionResult as ToolExecutionResult,
    )

    from victor.agent.conversation.controller import (
        ConversationController as ConversationController,
        ConversationConfig as ConversationConfig,
        ContextMetrics as ContextMetrics,
    )
    from victor.agent.tool_pipeline import (
        ToolPipeline as ToolPipeline,
        ToolPipelineConfig as ToolPipelineConfig,
        ToolCallResult as ToolCallResult,
        PipelineExecutionResult as PipelineExecutionResult,
    )
    from victor.agent.streaming_controller import (
        StreamingController as StreamingController,
        StreamingControllerConfig as StreamingControllerConfig,
        StreamingSession as StreamingSession,
    )
    from victor.agent.task_analyzer import (
        TaskAnalyzer as TaskAnalyzer,
        TaskAnalysis as TaskAnalysis,
        get_task_analyzer as get_task_analyzer,
        reset_task_analyzer as reset_task_analyzer,
    )

    # Runtime-intelligence components (RL-based learning, quality scoring,
    # prompt optimization)
    from victor.agent.runtime_intelligence_pipeline import (
        RuntimeIntelligencePipeline as RuntimeIntelligencePipeline,
        RequestContext as RequestContext,
        ResponseResult as ResponseResult,
        PipelineStats as PipelineStats,
        get_runtime_intelligence_pipeline as get_runtime_intelligence_pipeline,
        clear_runtime_intelligence_pipeline_cache as clear_runtime_intelligence_pipeline_cache,
    )
    from victor.agent.orchestrator_integration import (
        OrchestratorIntegration as OrchestratorIntegration,
        IntegrationConfig as IntegrationConfig,
        IntegrationMetrics as IntegrationMetrics,
        enhance_orchestrator as enhance_orchestrator,
    )

    # Backward-compatible aliases while external imports migrate.
    IntelligentAgentPipeline = RuntimeIntelligencePipeline
    get_intelligent_agent = get_runtime_intelligence_pipeline
    clear_intelligent_agent_cache = clear_runtime_intelligence_pipeline_cache

# Graphs need loop guards and configuration. Importing those leaf modules
# must not initialize the orchestrator, which in turn discovers workflows.
_EXPORTS = {
    "AgentOrchestrator": "victor.agent.orchestrator",
    "ArgumentNormalizer": "victor.agent.argument_normalizer",
    "NormalizationStrategy": "victor.agent.argument_normalizer",
    "UnifiedAgentConfig": "victor.agent.config",
    "AgentLifecycleMode": "victor.agent.config",
    "get_critical_tools": "victor.agent.tool_selection",
    "MessageHistory": "victor.agent.message_history",
    "ConversationController": "victor.agent.conversation.controller",
    "ConversationConfig": "victor.agent.conversation.controller",
    "ContextMetrics": "victor.agent.conversation.controller",
    "StreamHandler": "victor.agent.stream_handler",
    "StreamResult": "victor.agent.stream_handler",
    "StreamMetrics": "victor.agent.stream_handler",
    "StreamBuffer": "victor.agent.stream_handler",
    "StreamingController": "victor.agent.streaming_controller",
    "StreamingControllerConfig": "victor.agent.streaming_controller",
    "StreamingSession": "victor.agent.streaming_controller",
    "ToolExecutor": "victor.agent.tool_executor",
    "ToolExecutionResult": "victor.agent.tool_executor",
    "ToolPipeline": "victor.agent.tool_pipeline",
    "ToolPipelineConfig": "victor.agent.tool_pipeline",
    "ToolCallResult": "victor.agent.tool_pipeline",
    "PipelineExecutionResult": "victor.agent.tool_pipeline",
    "TaskAnalyzer": "victor.agent.task_analyzer",
    "TaskAnalysis": "victor.agent.task_analyzer",
    "get_task_analyzer": "victor.agent.task_analyzer",
    "reset_task_analyzer": "victor.agent.task_analyzer",
    "RuntimeIntelligencePipeline": "victor.agent.runtime_intelligence_pipeline",
    "IntelligentAgentPipeline": "victor.agent.runtime_intelligence_pipeline",
    "RequestContext": "victor.agent.runtime_intelligence_pipeline",
    "ResponseResult": "victor.agent.runtime_intelligence_pipeline",
    "PipelineStats": "victor.agent.runtime_intelligence_pipeline",
    "get_runtime_intelligence_pipeline": "victor.agent.runtime_intelligence_pipeline",
    "clear_runtime_intelligence_pipeline_cache": "victor.agent.runtime_intelligence_pipeline",
    "get_intelligent_agent": "victor.agent.runtime_intelligence_pipeline",
    "clear_intelligent_agent_cache": "victor.agent.runtime_intelligence_pipeline",
    "OrchestratorIntegration": "victor.agent.orchestrator_integration",
    "IntegrationConfig": "victor.agent.orchestrator_integration",
    "IntegrationMetrics": "victor.agent.orchestrator_integration",
    "enhance_orchestrator": "victor.agent.orchestrator_integration",
}
_ALIASES = {
    "IntelligentAgentPipeline": "RuntimeIntelligencePipeline",
    "get_intelligent_agent": "get_runtime_intelligence_pipeline",
    "clear_intelligent_agent_cache": "clear_runtime_intelligence_pipeline_cache",
}

__all__ = [] if _LIGHT_IMPORT else list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve only the requested public object, preserving legacy aliases."""
    module = _EXPORTS.get(name)
    if _LIGHT_IMPORT or module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), _ALIASES.get(name, name))
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


class _CallableAgentModule(_types.ModuleType):
    """Make ``victor.agent`` callable so ``@victor.agent`` keeps working.

    ``victor.agent`` is both a real subpackage (mock.patch targets like
    ``victor.agent.orchestrator`` must resolve through it) and the public
    ``@victor.agent`` decorator. With the top-level lazy ``victor/__init__``
    (PEP 562), the import machinery binds this module object onto the
    ``victor`` package on first import — so the decorator has to live on the
    module itself rather than on a shadowing proxy object.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from victor.framework.decorators import agent as _agent_decorator

        return _agent_decorator(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableAgentModule
