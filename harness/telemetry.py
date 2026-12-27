"""
Telemetry tracking, JSONL persistence, and run-level aggregation for SAS vs. MAS experiments.

Implements Task A4:
- Per-task input tokens, cached-read tokens (+ cache hit rate), output tokens,
  peak prompt tokens, calculated USD cost, total LLM calls, total tool calls,
  wall-clock latency, and `num_distinct_contexts` (verifying SAS vs. MAS at runtime).
- Per-context breakdown to inspect handoff overhead and context growth.
- JSONL logging + p50/p90 latency & cost summary utilities.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CallEvent:
    """Single model or tool invocation recorded during a task run."""

    event_type: str  # "model_call" | "tool_call"
    context_id: str
    timestamp_offset_s: float
    latency_s: float
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    tool_name: str | None = None
    error: str | None = None


@dataclass
class ContextSummary:
    """Aggregated usage stats for a single execution context."""

    context_id: str
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    peak_prompt_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class TaskTelemetry:
    """Complete per-task telemetry record."""

    task_id: str
    system_label: str
    model_id: str
    status: str  # "completed" | "budget_exceeded" | "error"
    termination_reason: str | None
    num_distinct_contexts: int
    distinct_contexts: list[str]
    runtime_classification: str  # "SAS" | "MAS" | "NONE"
    model_calls: int
    tool_calls: int
    input_tokens: int
    cached_input_tokens: int
    cache_hit_rate: float
    output_tokens: int
    peak_prompt_tokens: int
    total_cost_usd: float
    wall_clock_seconds: float
    context_summaries: dict[str, ContextSummary] = field(default_factory=dict)
    events: list[CallEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_events: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_events:
            data.pop("events", None)
        return data


class TelemetryTracker:
    """Thread-safe telemetry collector for a single task run."""

    def __init__(
        self,
        task_id: str,
        system_label: str,
        model_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.task_id = task_id
        self.system_label = system_label
        self.model_id = model_id
        self.metadata = dict(metadata or {})

        self._lock = threading.RLock()
        self._start_time = time.monotonic()
        self._contexts: list[str] = []
        self._context_summaries: dict[str, ContextSummary] = {}
        self._events: list[CallEvent] = []

        self._model_calls = 0
        self._tool_calls = 0
        self._input_tokens = 0
        self._cached_input_tokens = 0
        self._output_tokens = 0
        self._peak_prompt_tokens = 0
        self._total_cost_usd = 0.0

    def register_context(self, context_id: str) -> ContextSummary:
        """Record a context ID the first time it executes and return its summary."""
        with self._lock:
            summary = self._context_summaries.get(context_id)
            if summary is None:
                summary = ContextSummary(context_id=context_id)
                self._context_summaries[context_id] = summary
                self._contexts.append(context_id)
            return summary

    def record_model_call(
        self,
        *,
        context_id: str,
        latency_s: float,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
        cost_usd: float = 0.0,
        error: str | None = None,
    ) -> None:
        with self._lock:
            ctx = self.register_context(context_id)
            self._model_calls += 1
            self._input_tokens += input_tokens
            self._cached_input_tokens += cached_input_tokens
            self._output_tokens += output_tokens
            self._peak_prompt_tokens = max(self._peak_prompt_tokens, input_tokens)
            self._total_cost_usd += cost_usd

            ctx.model_calls += 1
            ctx.input_tokens += input_tokens
            ctx.cached_input_tokens += cached_input_tokens
            ctx.output_tokens += output_tokens
            ctx.peak_prompt_tokens = max(ctx.peak_prompt_tokens, input_tokens)
            ctx.cost_usd = round(ctx.cost_usd + cost_usd, 6)

            self._events.append(
                CallEvent(
                    event_type="model_call",
                    context_id=context_id,
                    timestamp_offset_s=round(time.monotonic() - self._start_time, 4),
                    latency_s=round(latency_s, 4),
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=round(cost_usd, 6),
                    error=error,
                )
            )

    def record_tool_call(
        self,
        *,
        context_id: str,
        tool_name: str,
        latency_s: float,
        error: str | None = None,
    ) -> None:
        with self._lock:
            ctx = self.register_context(context_id)
            self._tool_calls += 1
            ctx.tool_calls += 1
            self._events.append(
                CallEvent(
                    event_type="tool_call",
                    context_id=context_id,
                    timestamp_offset_s=round(time.monotonic() - self._start_time, 4),
                    latency_s=round(latency_s, 4),
                    tool_name=tool_name,
                    error=error,
                )
            )

    def finalize(
        self,
        *,
        status: str,
        termination_reason: str | None = None,
    ) -> TaskTelemetry:
        """Build the immutable TaskTelemetry summary at the end of a run."""
        with self._lock:
            wall_clock = round(time.monotonic() - self._start_time, 4)
            num_contexts = len(self._contexts)
            if num_contexts == 0:
                classification = "NONE"
            elif num_contexts == 1:
                classification = "SAS"
            else:
                classification = "MAS"

            cache_hit_rate = (
                round(self._cached_input_tokens / self._input_tokens, 4)
                if self._input_tokens > 0
                else 0.0
            )

            return TaskTelemetry(
                task_id=self.task_id,
                system_label=self.system_label,
                model_id=self.model_id,
                status=status,
                termination_reason=termination_reason,
                num_distinct_contexts=num_contexts,
                distinct_contexts=list(self._contexts),
                runtime_classification=classification,
                model_calls=self._model_calls,
                tool_calls=self._tool_calls,
                input_tokens=self._input_tokens,
                cached_input_tokens=self._cached_input_tokens,
                cache_hit_rate=cache_hit_rate,
                output_tokens=self._output_tokens,
                peak_prompt_tokens=self._peak_prompt_tokens,
                total_cost_usd=round(self._total_cost_usd, 6),
                wall_clock_seconds=wall_clock,
                context_summaries={
                    cid: ContextSummary(**asdict(summary))
                    for cid, summary in self._context_summaries.items()
                },
                events=list(self._events),
                metadata=dict(self.metadata),
            )


def append_telemetry_jsonl(
    telemetry: TaskTelemetry,
    output_path: Path | str,
    *,
    extra_fields: dict[str, Any] | None = None,
    include_events: bool = False,
) -> None:
    """Append a task telemetry record to a JSONL log file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = telemetry.to_dict(include_events=include_events)
    if extra_fields:
        record.update(extra_fields)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in [0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_telemetry_jsonl(log_path: Path | str) -> dict[str, Any]:
    """
    Aggregate a JSONL telemetry log file into experiment-level metrics matching
    Tables 4, 14, and 22 of the paper (accuracy, cost, calls, p50/p90 latency,
    cache hit rate, and SAS vs. MAS runtime classification counts).
    """
    path = Path(log_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return {"num_tasks": 0}

    n = len(records)
    latencies = [float(r.get("wall_clock_seconds", 0.0)) for r in records]
    costs = [float(r.get("total_cost_usd", 0.0)) for r in records]
    model_calls = [int(r.get("model_calls", 0)) for r in records]
    tool_calls = [int(r.get("tool_calls", 0)) for r in records]
    input_tokens = [int(r.get("input_tokens", 0)) for r in records]
    cached_tokens = [int(r.get("cached_input_tokens", 0)) for r in records]
    output_tokens = [int(r.get("output_tokens", 0)) for r in records]
    peak_prompts = [int(r.get("peak_prompt_tokens", 0)) for r in records]
    num_contexts = [int(r.get("num_distinct_contexts", 0)) for r in records]

    total_in = sum(input_tokens)
    total_cached = sum(cached_tokens)

    class_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    em_scores: list[float] = []
    f1_scores: list[float] = []

    for r in records:
        cls = str(r.get("runtime_classification", "UNKNOWN"))
        class_counts[cls] = class_counts.get(cls, 0) + 1
        st = str(r.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        grade = r.get("grade")
        if isinstance(grade, dict):
            if "em" in grade:
                em_scores.append(float(grade["em"]))
            if "f1" in grade:
                f1_scores.append(float(grade["f1"]))

    summary: dict[str, Any] = {
        "num_tasks": n,
        "status_counts": status_counts,
        "runtime_classification_counts": class_counts,
        "mean_distinct_contexts": round(sum(num_contexts) / n, 2),
        "mean_model_calls": round(sum(model_calls) / n, 2),
        "mean_tool_calls": round(sum(tool_calls) / n, 2),
        "mean_input_tokens": round(total_in / n, 1),
        "mean_cached_input_tokens": round(total_cached / n, 1),
        "overall_cache_hit_rate": round(total_cached / total_in, 4) if total_in > 0 else 0.0,
        "mean_output_tokens": round(sum(output_tokens) / n, 1),
        "median_peak_prompt_tokens": round(_percentile([float(x) for x in peak_prompts], 50.0), 1),
        "mean_cost_usd": round(sum(costs) / n, 6),
        "total_cost_usd": round(sum(costs), 6),
        "latency_p50_s": round(_percentile(latencies, 50.0), 3),
        "latency_p90_s": round(_percentile(latencies, 90.0), 3),
    }
    if em_scores:
        summary["mean_em"] = round(sum(em_scores) / len(em_scores), 4)
    if f1_scores:
        summary["mean_f1"] = round(sum(f1_scores) / len(f1_scores), 4)
    return summary
