"""Shared Execution Harness for controlled SAS vs. MAS experiments."""

from harness.budget import (
    BudgetExceededError,
    BudgetSnapshot,
    CostLimitError,
    ModelCallLimitError,
    ScopedBudget,
    SharedBudget,
    SubagentBudgetCap,
    TimeoutLimitError,
    ToolCallLimitError,
    allocate_subagent_cap,
)
from harness.clients import BaseLLMClient, LLMResponse, MockLLMClient, OllamaClient, ToolCallRequest
from harness.config import BudgetConfig, ModelConfig
from harness.runner import SharedExecutionHarness, TaskRunResult, TaskSession
from harness.telemetry import (
    CallEvent,
    ContextSummary,
    TaskTelemetry,
    TelemetryTracker,
    append_telemetry_jsonl,
    summarize_telemetry_jsonl,
)

__all__ = [
    "BudgetConfig",
    "BudgetExceededError",
    "BudgetSnapshot",
    "CallEvent",
    "ContextSummary",
    "CostLimitError",
    "BaseLLMClient",
    "LLMResponse",
    "MockLLMClient",
    "ModelCallLimitError",
    "ModelConfig",
    "OllamaClient",
    "ScopedBudget",
    "SharedBudget",
    "SharedExecutionHarness",
    "SubagentBudgetCap",
    "TaskRunResult",
    "TaskSession",
    "TaskTelemetry",
    "TelemetryTracker",
    "TimeoutLimitError",
    "ToolCallLimitError",
    "ToolCallRequest",
    "allocate_subagent_cap",
    "append_telemetry_jsonl",
    "summarize_telemetry_jsonl",
]
