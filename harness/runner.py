"""
Shared Execution Harness for controlled SAS vs. MAS comparisons.

Wraps every LLM call and tool call in a single task run, enforcing identical
shared budgets (`max_model_calls`, `max_tool_calls`, `timeout_seconds`,
`max_cost_usd`) across all contexts of a SAS or MAS and recording complete
telemetry (tokens, cost, latency, and runtime SAS/MAS classification).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from harness.budget import (
    BudgetExceededError,
    BudgetSnapshot,
    ScopedBudget,
    SharedBudget,
    SubagentBudgetCap,
)
from harness.clients import BaseLLMClient, LLMResponse
from harness.config import BudgetConfig
from harness.telemetry import TaskTelemetry, TelemetryTracker, append_telemetry_jsonl


ToolExecutor = Callable[[str, dict[str, Any]], str]


@dataclass
class TaskRunResult:
    """Result returned by `SharedExecutionHarness.run_task`."""

    task_id: str
    answer: str | None
    telemetry: TaskTelemetry
    grade: dict[str, Any] | None = None
    error: str | None = None


class TaskSession:
    """
    Active execution session passed into any SAS or MAS agent function.

    Both SAS (using a single `context_id`, e.g. `"main"`) and MAS (using
    multiple `context_id`s, e.g. `"coordinator"`, `"researcher_1"`, `"researcher_2"`)
    must make all LLM and tool calls through this session so every call draws
    from the same `SharedBudget` and logs to the same `TelemetryTracker`.
    """

    def __init__(
        self,
        *,
        client: BaseLLMClient,
        budget: SharedBudget | ScopedBudget,
        telemetry: TelemetryTracker,
        default_tool_executor: ToolExecutor | None = None,
        pinned_context_id: str | None = None,
    ) -> None:
        self._client = client
        self._budget = budget
        self._telemetry = telemetry
        self._default_tool_executor = default_tool_executor
        self._pinned_context_id = pinned_context_id

    @property
    def budget(self) -> SharedBudget | ScopedBudget:
        return self._budget

    @property
    def root_budget(self) -> SharedBudget:
        """Return the underlying task-wide SharedBudget."""
        if isinstance(self._budget, ScopedBudget):
            return self._budget.parent
        return self._budget

    def spawn_subagent(
        self,
        context_id: str,
        *,
        cap: SubagentBudgetCap | None = None,
    ) -> TaskSession:
        """
        Create a scoped child `TaskSession` for a MAS subagent.

        All model calls, tool calls, and costs made through the child session
        deduct from the exact same task-wide `SharedBudget` and log to the same
        `TelemetryTracker` under `context_id`.
        """
        scoped_budget = ScopedBudget(self.root_budget, cap=cap)
        return TaskSession(
            client=self._client,
            budget=scoped_budget,
            telemetry=self._telemetry,
            default_tool_executor=self._default_tool_executor,
            pinned_context_id=context_id,
        )

    def budget_snapshot(self) -> BudgetSnapshot:
        """Return remaining calls, time, and cost for prompt injection or control flow."""
        return self._budget.snapshot()

    def chat_completion(
        self,
        *,
        context_id: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """
        Execute one LLM call under the shared budget and record telemetry.
        Raises `BudgetExceededError` if any limit is reached.
        """
        effective_ctx = self._pinned_context_id or context_id
        self._budget.reserve_model_call()
        remaining_s = self._budget.remaining_seconds
        start = time.monotonic()
        try:
            response = self._client.chat(
                messages,
                tools=tools,
                timeout_seconds=remaining_s,
            )
        except Exception as exc:
            latency = time.monotonic() - start
            self._telemetry.record_model_call(
                context_id=effective_ctx,
                latency_s=latency,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                error=f"{type(exc).__name__}: {exc}",
            )
            # Re-check timeout in case the underlying request timed out due to task deadline
            self._budget.check_timeout()
            raise

        latency = time.monotonic() - start
        call_cost = self._client.config.estimate_cost_usd(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_input_tokens=response.cached_input_tokens,
        )
        self._telemetry.record_model_call(
            context_id=effective_ctx,
            latency_s=latency,
            input_tokens=response.input_tokens,
            cached_input_tokens=response.cached_input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=call_cost,
        )
        # Enforce post-call cost and wall-clock limits
        self._budget.record_cost(call_cost)
        self._budget.check_timeout()
        return response

    def execute_tool(
        self,
        *,
        context_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        executor: ToolExecutor | None = None,
    ) -> str:
        """
        Execute one tool call under the shared budget and record telemetry.
        Raises `BudgetExceededError` if `max_tool_calls`, `timeout_seconds`, or
        `max_cost_usd` is exceeded.
        """
        fn = executor or self._default_tool_executor
        if fn is None:
            raise ValueError("No tool executor provided to TaskSession or execute_tool().")

        effective_ctx = self._pinned_context_id or context_id
        self._budget.reserve_tool_call()
        start = time.monotonic()
        try:
            result = fn(tool_name, arguments)
        except Exception as exc:
            latency = time.monotonic() - start
            self._telemetry.record_tool_call(
                context_id=effective_ctx,
                tool_name=tool_name,
                latency_s=latency,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

        latency = time.monotonic() - start
        self._telemetry.record_tool_call(
            context_id=effective_ctx,
            tool_name=tool_name,
            latency_s=latency,
        )
        self._budget.check_timeout()
        return result


class SharedExecutionHarness:
    """
    Top-level runner that executes SAS or MAS agents on tasks with identical
    shared budgets, error handling, grading, and JSONL telemetry logging.
    """

    def __init__(
        self,
        *,
        client: BaseLLMClient,
        budget_config: BudgetConfig,
        system_label: str,
        tool_executor: ToolExecutor | None = None,
        log_path: Path | str | None = None,
    ) -> None:
        self.client = client
        self.budget_config = budget_config
        self.system_label = system_label
        self.tool_executor = tool_executor
        self.log_path = Path(log_path) if log_path else None

    def run_task(
        self,
        *,
        task_id: str,
        agent_fn: Callable[[TaskSession], str],
        grader_fn: Callable[[str], dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TaskRunResult:
        """
        Run a single task through `agent_fn(session) -> answer`.

        Per Appendix B of the paper, any run stopped by a budget limit or
        unrecovered error receives status `"budget_exceeded"` / `"error"`
        and a zero grade if a grader is supplied.
        """
        budget = SharedBudget(self.budget_config)
        tracker = TelemetryTracker(
            task_id=task_id,
            system_label=self.system_label,
            model_id=self.client.config.model_id,
            metadata=metadata,
        )
        session = TaskSession(
            client=self.client,
            budget=budget,
            telemetry=tracker,
            default_tool_executor=self.tool_executor,
        )

        answer: str | None = None
        error_msg: str | None = None
        status = "completed"
        termination_reason: str | None = None

        try:
            answer = agent_fn(session)
        except BudgetExceededError as exc:
            status = "budget_exceeded"
            termination_reason = exc.limit_type
            error_msg = str(exc)
        except Exception as exc:
            status = "error"
            termination_reason = type(exc).__name__
            error_msg = f"{type(exc).__name__}: {exc}"

        telemetry = tracker.finalize(
            status=status,
            termination_reason=termination_reason,
        )

        grade: dict[str, Any] | None = None
        if grader_fn is not None:
            if status == "completed" and answer is not None:
                grade = grader_fn(answer)
            else:
                grade = {"em": 0.0, "f1": 0.0}

        if self.log_path is not None:
            append_telemetry_jsonl(
                telemetry,
                self.log_path,
                extra_fields={
                    "answer": answer,
                    "grade": grade,
                    "error": error_msg,
                },
            )

        return TaskRunResult(
            task_id=task_id,
            answer=answer,
            telemetry=telemetry,
            grade=grade,
            error=error_msg,
        )
