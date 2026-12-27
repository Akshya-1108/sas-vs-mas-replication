"""
Unit tests for Task C1 — MAS Shared Budget Pool (`SubagentBudgetCap`,
`ScopedBudget`, `allocate_subagent_cap`, and `TaskSession.spawn_subagent`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from agents.sas_v4_final import run_sas_final_agent
from harness import (
    BudgetConfig,
    BudgetExceededError,
    LLMResponse,
    MockLLMClient,
    ModelConfig,
    SharedExecutionHarness,
    SubagentBudgetCap,
    TaskSession,
    allocate_subagent_cap,
)


def test_subagent_cap_prevents_starving_parent_coordinator() -> None:
    client = MockLLMClient(
        responses=[LLMResponse(content="ok", input_tokens=50, output_tokens=10)]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=6,
            max_tool_calls=6,
            timeout_seconds=30.0,
            max_cost_usd=1.0,
        ),
        system_label="mas_c1_cap",
        tool_executor=lambda n, a: "{}",
    )

    def mas_agent(session: TaskSession) -> str:
        # Allocate fairly for 2 workers while reserving 2 calls for coordinator
        cap = allocate_subagent_cap(session.root_budget, num_subagents=2, reserve_model_calls=2)
        assert cap.max_model_calls == 2

        w1 = session.spawn_subagent("worker_1", cap=cap)
        w2 = session.spawn_subagent("worker_2", cap=cap)

        # Worker 1 tries to burn 5 calls -> stops cleanly at its local cap of 2
        w1_calls = 0
        for _ in range(5):
            try:
                w1.chat_completion(context_id="ignored", messages=[{"role": "user", "content": "w1"}])
                w1_calls += 1
            except BudgetExceededError:
                break
        assert w1_calls == 2

        # Worker 2 also gets its fair share of 2 calls
        w2_calls = 0
        for _ in range(5):
            try:
                w2.chat_completion(context_id="ignored", messages=[{"role": "user", "content": "w2"}])
                w2_calls += 1
            except BudgetExceededError:
                break
        assert w2_calls == 2

        # Coordinator still has its 2 reserved calls left in the shared pool!
        assert session.budget_snapshot().model_calls_remaining == 2
        session.chat_completion(context_id="coordinator", messages=[{"role": "user", "content": "synth"}])
        return "synthesized"

    result = harness.run_task(task_id="c1_cap", agent_fn=mas_agent)
    assert result.telemetry.status == "completed"
    assert result.answer == "synthesized"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 3
    assert set(result.telemetry.distinct_contexts) == {"worker_1", "worker_2", "coordinator"}
    assert result.telemetry.model_calls == 5
    assert result.telemetry.context_summaries["worker_1"].model_calls == 2
    assert result.telemetry.context_summaries["worker_2"].model_calls == 2
    assert result.telemetry.context_summaries["coordinator"].model_calls == 1


def test_parallel_subagents_never_exceed_shared_parent_cost_or_calls() -> None:
    cfg = ModelConfig(
        model_id="mock-priced",
        input_cost_per_1m=1000.0,  # $0.01 per 10 tokens
        output_cost_per_1m=1000.0,
    )
    client = MockLLMClient(
        responses=[LLMResponse(content="r", input_tokens=5, output_tokens=5)],  # $0.01/call
        config=cfg,
        delay_seconds=0.005,
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=20,
            max_tool_calls=20,
            timeout_seconds=30.0,
            max_cost_usd=0.045,  # Allows at most 4 calls ($0.04 <= $0.045; 5th hits $0.05 > $0.045)
        ),
        system_label="mas_c1_cost",
    )

    def mas_cost_agent(session: TaskSession) -> str:
        def run_worker(idx: int) -> None:
            sub = session.spawn_subagent(
                f"researcher_{idx}",
                cap=SubagentBudgetCap(max_model_calls=10),
            )
            for _ in range(10):
                try:
                    sub.chat_completion(context_id="x", messages=[{"role": "user", "content": "go"}])
                except BudgetExceededError:
                    break

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(run_worker, i) for i in range(1, 4)]
            for f in futs:
                f.result()

        # Parent should now see cost exhausted
        session.chat_completion(context_id="coordinator", messages=[{"role": "user", "content": "done"}])
        return "unreachable"

    result = harness.run_task(task_id="c1_cost", agent_fn=mas_cost_agent)
    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "max_cost_usd"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts >= 2


def test_existing_sas_runs_inside_spawned_subagents_as_mas() -> None:
    """Verifies Track C2 readiness: two SAS copies inside `spawn_subagent` classify as MAS(2)."""
    client = MockLLMClient(
        responses=[
            # Attempt 1 (2 calls: draft + audit)
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Answer A", input_tokens=100, output_tokens=15),
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Answer A", input_tokens=150, output_tokens=15),
            # Attempt 2 (2 calls: draft + audit)
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Answer B", input_tokens=100, output_tokens=15),
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Answer B", input_tokens=150, output_tokens=15),
        ]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_c1_sas_reuse",
        tool_executor=lambda n, a: "[]",
    )

    def two_attempt_demo(session: TaskSession) -> str:
        cap = allocate_subagent_cap(session.root_budget, num_subagents=2, reserve_model_calls=2)
        s1 = session.spawn_subagent("attempt_1", cap=cap)
        s2 = session.spawn_subagent("attempt_2", cap=cap)
        a1 = run_sas_final_agent(s1, "Q?", max_audit_rounds=1)
        a2 = run_sas_final_agent(s2, "Q?", max_audit_rounds=1)
        return f"{a1} / {a2}"

    result = harness.run_task(task_id="c1_reuse", agent_fn=two_attempt_demo)
    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 2
    assert set(result.telemetry.distinct_contexts) == {"attempt_1", "attempt_2"}
    assert result.answer == "Answer A / Answer B"
