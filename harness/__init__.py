"""Shared Execution Harness for controlled SAS vs. MAS experiments."""

from harness.budget import (
    BudgetExceededError,
    BudgetSnapshot,
    CostLimitError,
    ModelCallLimitError,
    SharedBudget,
    TimeoutLimitError,
    ToolCallLimitError,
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
    "SharedBudget",
    "SharedExecutionHarness",
    "TaskRunResult",
    "TaskSession",
    "TaskTelemetry",
    "TelemetryTracker",
    "TimeoutLimitError",
    "ToolCallLimitError",
    "ToolCallRequest",
    "append_telemetry_jsonl",
    "summarize_telemetry_jsonl",
]
