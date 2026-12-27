"""
Thread-safe shared budget enforcement for SAS and MAS task runs.

Every subagent context in a MAS shares the exact same `SharedBudget` instance
as a SAS, preventing MAS from silently spending extra compute (Section 2 & 4.2).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from harness.config import BudgetConfig


class BudgetExceededError(RuntimeError):
    """Base exception raised when a task hits any shared budget limit."""

    limit_type: str = "budget"


class ModelCallLimitError(BudgetExceededError):
    limit_type = "max_model_calls"


class ToolCallLimitError(BudgetExceededError):
    limit_type = "max_tool_calls"


class TimeoutLimitError(BudgetExceededError):
    limit_type = "timeout_seconds"


class CostLimitError(BudgetExceededError):
    limit_type = "max_cost_usd"


@dataclass(frozen=True)
class BudgetSnapshot:
    """Point-in-time view of shared budget consumption and remaining headroom."""

    model_calls_used: int
    model_calls_remaining: int
    tool_calls_used: int
    tool_calls_remaining: int
    elapsed_seconds: float
    remaining_seconds: float
    cost_usd_used: float
    cost_usd_remaining: float

    def to_prompt_note(self) -> str:
        """Compact budget status string that agents can inspect in-context."""
        return (
            f"[Budget remaining: {self.model_calls_remaining} model calls, "
            f"{self.tool_calls_remaining} tool calls, "
            f"{self.remaining_seconds:.1f}s, "
            f"${self.cost_usd_remaining:.4f}]"
        )


class SharedBudget:
    """
    Thread-safe budget enforcer shared across all contexts of a single task run.

    Uses a reentrant lock so concurrent subagents in a parallel MAS cannot
    overshoot `max_model_calls`, `max_tool_calls`, `timeout_seconds`, or `max_cost_usd`.
    """

    def __init__(self, config: BudgetConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._model_calls_used = 0
        self._tool_calls_used = 0
        self._cost_usd_used = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start_time

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.config.timeout_seconds - self.elapsed_seconds)

    def check_timeout(self) -> None:
        """Raise TimeoutLimitError if wall-clock task timeout has elapsed."""
        with self._lock:
            elapsed = self.elapsed_seconds
            if elapsed >= self.config.timeout_seconds:
                raise TimeoutLimitError(
                    f"Task timeout exceeded: {elapsed:.2f}s >= {self.config.timeout_seconds:.2f}s"
                )

    def check_cost(self) -> None:
        """Raise CostLimitError if cumulative USD spend has reached max_cost_usd."""
        with self._lock:
            if self._cost_usd_used >= self.config.max_cost_usd:
                raise CostLimitError(
                    f"Cost budget exceeded: ${self._cost_usd_used:.6f} >= ${self.config.max_cost_usd:.6f}"
                )

    def reserve_model_call(self) -> int:
        """
        Atomically validate timeout, cost, and model-call limits, then reserve 1 model call.
        Returns the 1-based call index.
        """
        with self._lock:
            self.check_timeout()
            self.check_cost()
            if self._model_calls_used >= self.config.max_model_calls:
                raise ModelCallLimitError(
                    f"Model call limit exceeded: {self._model_calls_used} >= {self.config.max_model_calls}"
                )
            self._model_calls_used += 1
            return self._model_calls_used

    def reserve_tool_call(self) -> int:
        """
        Atomically validate timeout, cost, and tool-call limits, then reserve 1 tool call.
        Returns the 1-based tool call index.
        """
        with self._lock:
            self.check_timeout()
            self.check_cost()
            if self._tool_calls_used >= self.config.max_tool_calls:
                raise ToolCallLimitError(
                    f"Tool call limit exceeded: {self._tool_calls_used} >= {self.config.max_tool_calls}"
                )
            self._tool_calls_used += 1
            return self._tool_calls_used

    def record_cost(self, cost_usd: float) -> float:
        """
        Record actual spend from a completed model call.
        Raises CostLimitError if total spend exceeds `max_cost_usd`.
        """
        if cost_usd < 0:
            raise ValueError("cost_usd cannot be negative")
        with self._lock:
            self._cost_usd_used += cost_usd
            if self._cost_usd_used > self.config.max_cost_usd:
                raise CostLimitError(
                    f"Cost budget exceeded after call: "
                    f"${self._cost_usd_used:.6f} > ${self.config.max_cost_usd:.6f}"
                )
            return self._cost_usd_used

    def snapshot(self) -> BudgetSnapshot:
        """Return a thread-safe snapshot of current budget usage."""
        with self._lock:
            elapsed = self.elapsed_seconds
            return BudgetSnapshot(
                model_calls_used=self._model_calls_used,
                model_calls_remaining=max(0, self.config.max_model_calls - self._model_calls_used),
                tool_calls_used=self._tool_calls_used,
                tool_calls_remaining=max(0, self.config.max_tool_calls - self._tool_calls_used),
                elapsed_seconds=round(elapsed, 4),
                remaining_seconds=round(max(0.0, self.config.timeout_seconds - elapsed), 4),
                cost_usd_used=round(self._cost_usd_used, 6),
                cost_usd_remaining=round(max(0.0, self.config.max_cost_usd - self._cost_usd_used), 6),
            )


@dataclass(frozen=True)
class SubagentBudgetCap:
    """
    Optional local cap for one MAS subagent context.

    Every call STILL deducts from the parent `SharedBudget`, so the union of
    all subagents + coordinator can never exceed the task's shared budget.
    Setting a local cap prevents one subagent from starving sibling subagents
    or the final coordinator/selector.
    """

    max_model_calls: int | None = None
    max_tool_calls: int | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_model_calls is not None and self.max_model_calls <= 0:
            raise ValueError("Subagent max_model_calls must be positive")
        if self.max_tool_calls is not None and self.max_tool_calls < 0:
            raise ValueError("Subagent max_tool_calls must be non-negative")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("Subagent timeout_seconds must be positive")


class ScopedBudget:
    """
    Budget view for a single MAS subagent backed by a parent `SharedBudget`.

    Enforces `min(local_cap, parent_shared_budget)` atomically so:
    - All subagent calls count against the parent task's shared pool.
    - A subagent stops cleanly when either its local cap OR the shared task
      budget is exhausted.
    """

    def __init__(self, parent: SharedBudget, cap: SubagentBudgetCap | None = None) -> None:
        self.parent = parent
        self.cap = cap or SubagentBudgetCap()
        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._local_model_calls = 0
        self._local_tool_calls = 0

    @property
    def config(self) -> BudgetConfig:
        """Effective BudgetConfig reflecting the tighter of local cap vs parent config."""
        return BudgetConfig(
            max_model_calls=(
                min(self.parent.config.max_model_calls, self.cap.max_model_calls)
                if self.cap.max_model_calls is not None
                else self.parent.config.max_model_calls
            ),
            max_tool_calls=(
                min(self.parent.config.max_tool_calls, self.cap.max_tool_calls)
                if self.cap.max_tool_calls is not None
                else self.parent.config.max_tool_calls
            ),
            timeout_seconds=(
                min(self.parent.config.timeout_seconds, self.cap.timeout_seconds)
                if self.cap.timeout_seconds is not None
                else self.parent.config.timeout_seconds
            ),
            max_cost_usd=self.parent.config.max_cost_usd,
        )

    @property
    def remaining_seconds(self) -> float:
        parent_rem = self.parent.remaining_seconds
        if self.cap.timeout_seconds is None:
            return parent_rem
        local_rem = max(0.0, self.cap.timeout_seconds - (time.monotonic() - self._start_time))
        return min(parent_rem, local_rem)

    def check_timeout(self) -> None:
        self.parent.check_timeout()
        if self.cap.timeout_seconds is not None:
            elapsed = time.monotonic() - self._start_time
            if elapsed >= self.cap.timeout_seconds:
                raise TimeoutLimitError(
                    f"Subagent timeout exceeded: {elapsed:.2f}s >= {self.cap.timeout_seconds:.2f}s"
                )

    def check_cost(self) -> None:
        self.parent.check_cost()

    def reserve_model_call(self) -> int:
        with self._lock:
            self.check_timeout()
            self.check_cost()
            if (
                self.cap.max_model_calls is not None
                and self._local_model_calls >= self.cap.max_model_calls
            ):
                raise ModelCallLimitError(
                    f"Subagent model call cap exceeded: {self._local_model_calls} >= {self.cap.max_model_calls}"
                )
            # Deduct from the shared parent pool
            parent_idx = self.parent.reserve_model_call()
            self._local_model_calls += 1
            return parent_idx

    def reserve_tool_call(self) -> int:
        with self._lock:
            self.check_timeout()
            self.check_cost()
            if (
                self.cap.max_tool_calls is not None
                and self._local_tool_calls >= self.cap.max_tool_calls
            ):
                raise ToolCallLimitError(
                    f"Subagent tool call cap exceeded: {self._local_tool_calls} >= {self.cap.max_tool_calls}"
                )
            parent_idx = self.parent.reserve_tool_call()
            self._local_tool_calls += 1
            return parent_idx

    def record_cost(self, cost_usd: float) -> float:
        return self.parent.record_cost(cost_usd)

    def snapshot(self) -> BudgetSnapshot:
        """Return effective remaining budget = min(local cap remaining, parent remaining)."""
        with self._lock:
            parent_snap = self.parent.snapshot()
            local_model_rem = (
                max(0, self.cap.max_model_calls - self._local_model_calls)
                if self.cap.max_model_calls is not None
                else parent_snap.model_calls_remaining
            )
            local_tool_rem = (
                max(0, self.cap.max_tool_calls - self._local_tool_calls)
                if self.cap.max_tool_calls is not None
                else parent_snap.tool_calls_remaining
            )
            local_elapsed = time.monotonic() - self._start_time
            local_time_rem = (
                max(0.0, self.cap.timeout_seconds - local_elapsed)
                if self.cap.timeout_seconds is not None
                else parent_snap.remaining_seconds
            )
            return BudgetSnapshot(
                model_calls_used=self._local_model_calls,
                model_calls_remaining=min(parent_snap.model_calls_remaining, local_model_rem),
                tool_calls_used=self._local_tool_calls,
                tool_calls_remaining=min(parent_snap.tool_calls_remaining, local_tool_rem),
                elapsed_seconds=round(local_elapsed, 4),
                remaining_seconds=round(min(parent_snap.remaining_seconds, local_time_rem), 4),
                cost_usd_used=parent_snap.cost_usd_used,
                cost_usd_remaining=parent_snap.cost_usd_remaining,
            )


def allocate_subagent_cap(
    shared_budget: SharedBudget,
    *,
    num_subagents: int,
    reserve_model_calls: int = 2,
    reserve_tool_calls: int = 0,
    reserve_seconds: float = 15.0,
) -> SubagentBudgetCap:
    """
    Partition remaining shared budget fairly across `num_subagents` while
    reserving calls/time for the parent coordinator or selector.
    """
    if num_subagents <= 0:
        raise ValueError("num_subagents must be positive")
    snap = shared_budget.snapshot()
    avail_models = max(1, snap.model_calls_remaining - reserve_model_calls)
    avail_tools = max(0, snap.tool_calls_remaining - reserve_tool_calls)
    avail_secs = max(5.0, snap.remaining_seconds - reserve_seconds)
    return SubagentBudgetCap(
        max_model_calls=max(1, avail_models // num_subagents),
        max_tool_calls=avail_tools // num_subagents,
        timeout_seconds=round(avail_secs, 2),
    )
