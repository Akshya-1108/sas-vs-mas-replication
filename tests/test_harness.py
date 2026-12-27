"""
Unit and integration tests for the Shared Execution Harness.

Verifies:
1. Enforcement of `max_model_calls`, `max_tool_calls`, `timeout_seconds`, and `max_cost_usd`.
2. Thread-safe shared budget enforcement across concurrent MAS subagents.
3. Accurate runtime SAS vs. MAS classification based on distinct contexts executed.
4. Telemetry JSONL logging and zero-grading on budget-stopped runs.
5. Integration with the existing `benchmark.tools.CorpusEnvironment` and `benchmark.grader`.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark.grader import grade_answer
from benchmark.tools import CorpusEnvironment
from harness import (
    BudgetConfig,
    BudgetExceededError,
    LLMResponse,
    MockLLMClient,
    ModelConfig,
    SharedExecutionHarness,
    TaskSession,
    ToolCallRequest,
    summarize_telemetry_jsonl,
)


def test_sas_happy_path_and_telemetry(tmp_path: Path) -> None:
    log_file = tmp_path / "runs.jsonl"
    client = MockLLMClient(
        responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_1",
                        name="search_corpus",
                        arguments={"query": "Ada Lovelace", "top_k": 2},
                    )
                ],
                input_tokens=100,
                output_tokens=20,
            ),
            LLMResponse(
                content="Ada Lovelace",
                input_tokens=250,
                cached_input_tokens=100,
                output_tokens=10,
            ),
        ],
        config=ModelConfig.ollama_qwen25_7b(shadow_pricing=True),
    )

    def dummy_tool(name: str, args: dict) -> str:
        return json.dumps({"tool": name, "args": args, "hits": ["doc_1"]})

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=5,
            max_tool_calls=5,
            timeout_seconds=30.0,
            max_cost_usd=1.0,
        ),
        system_label="sas_test",
        tool_executor=dummy_tool,
        log_path=log_file,
    )

    def sas_agent(session: TaskSession) -> str:
        messages = [{"role": "user", "content": "Who wrote the first algorithm?"}]
        resp1 = session.chat_completion(context_id="main", messages=messages)
        for tc in resp1.tool_calls:
            tool_out = session.execute_tool(
                context_id="main",
                tool_name=tc.name,
                arguments=tc.arguments,
            )
            messages.append(resp1.to_assistant_message())
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_out})
        resp2 = session.chat_completion(context_id="main", messages=messages)
        return resp2.content

    result = harness.run_task(
        task_id="q_001",
        agent_fn=sas_agent,
        grader_fn=lambda pred: grade_answer(pred, "Ada Lovelace"),
    )

    assert result.answer == "Ada Lovelace"
    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.distinct_contexts == ["main"]
    assert result.telemetry.model_calls == 2
    assert result.telemetry.tool_calls == 1
    assert result.telemetry.input_tokens == 350
    assert result.telemetry.cached_input_tokens == 100
    assert result.telemetry.cache_hit_rate == round(100 / 350, 4)
    assert result.telemetry.output_tokens == 30
    assert result.telemetry.peak_prompt_tokens == 250
    assert result.telemetry.context_summaries["main"].model_calls == 2
    assert result.telemetry.context_summaries["main"].tool_calls == 1
    assert result.telemetry.total_cost_usd > 0
    assert result.grade == {"em": 1.0, "f1": 1.0}

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["task_id"] == "q_001"
    assert logged["num_distinct_contexts"] == 1
    assert logged["runtime_classification"] == "SAS"

    summary = summarize_telemetry_jsonl(log_file)
    assert summary["num_tasks"] == 1
    assert summary["runtime_classification_counts"] == {"SAS": 1}
    assert summary["mean_distinct_contexts"] == 1.0
    assert summary["overall_cache_hit_rate"] == round(100 / 350, 4)
    assert summary["median_peak_prompt_tokens"] == 250.0
    assert summary["mean_em"] == 1.0
    assert summary["mean_f1"] == 1.0


def test_enforces_max_model_calls() -> None:
    client = MockLLMClient(
        responses=[LLMResponse(content="step", input_tokens=10, output_tokens=5)]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=2,
            max_tool_calls=5,
            timeout_seconds=30.0,
            max_cost_usd=1.0,
        ),
        system_label="sas_limit_calls",
    )

    def greedy_agent(session: TaskSession) -> str:
        for _ in range(5):
            session.chat_completion(context_id="main", messages=[{"role": "user", "content": "hi"}])
        return "done"

    result = harness.run_task(
        task_id="q_calls",
        agent_fn=greedy_agent,
        grader_fn=lambda pred: grade_answer(pred, "done"),
    )

    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "max_model_calls"
    assert result.telemetry.model_calls == 2
    assert result.grade == {"em": 0.0, "f1": 0.0}


def test_enforces_max_tool_calls() -> None:
    client = MockLLMClient(responses=[LLMResponse(content="ok")])
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=5,
            max_tool_calls=2,
            timeout_seconds=30.0,
            max_cost_usd=1.0,
        ),
        system_label="sas_limit_tools",
        tool_executor=lambda name, args: "{}",
    )

    def tool_heavy_agent(session: TaskSession) -> str:
        for i in range(4):
            session.execute_tool(context_id="main", tool_name="search_corpus", arguments={"query": str(i)})
        return "done"

    result = harness.run_task(task_id="q_tools", agent_fn=tool_heavy_agent)
    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "max_tool_calls"
    assert result.telemetry.tool_calls == 2


def test_enforces_timeout_seconds() -> None:
    client = MockLLMClient(
        responses=[LLMResponse(content="slow", input_tokens=10, output_tokens=5)],
        delay_seconds=0.15,
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=10,
            max_tool_calls=10,
            timeout_seconds=0.2,
            max_cost_usd=1.0,
        ),
        system_label="sas_timeout",
    )

    def slow_agent(session: TaskSession) -> str:
        for _ in range(5):
            session.chat_completion(context_id="main", messages=[{"role": "user", "content": "hi"}])
        return "done"

    result = harness.run_task(task_id="q_timeout", agent_fn=slow_agent)
    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "timeout_seconds"


def test_enforces_max_cost_usd() -> None:
    expensive_config = ModelConfig(
        model_id="expensive-mock",
        input_cost_per_1m=1000.0,  # $0.001 per token -> 100 tokens = $0.10
        output_cost_per_1m=1000.0,
    )
    client = MockLLMClient(
        responses=[LLMResponse(content="ok", input_tokens=100, output_tokens=100)],
        config=expensive_config,
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=10,
            max_tool_calls=10,
            timeout_seconds=30.0,
            max_cost_usd=0.15,  # First call costs $0.20 -> exceeds immediately
        ),
        system_label="sas_cost",
    )

    def agent(session: TaskSession) -> str:
        session.chat_completion(context_id="main", messages=[{"role": "user", "content": "hi"}])
        return "done"

    result = harness.run_task(task_id="q_cost", agent_fn=agent)
    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "max_cost_usd"


def test_parallel_mas_shares_single_budget_and_classifies_as_mas() -> None:
    client = MockLLMClient(
        responses=[LLMResponse(content="report", input_tokens=50, output_tokens=20)],
        delay_seconds=0.01,
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=5,
            max_tool_calls=10,
            timeout_seconds=30.0,
            max_cost_usd=1.0,
        ),
        system_label="mas_parallel",
    )

    def parallel_mas_agent(session: TaskSession) -> str:
        # Coordinator call (1)
        session.chat_completion(context_id="coordinator", messages=[{"role": "user", "content": "plan"}])

        # 3 parallel workers each trying to make 3 calls (would be 9 calls total > 5 limit)
        def worker(worker_id: str) -> None:
            for _ in range(3):
                try:
                    session.chat_completion(
                        context_id=worker_id,
                        messages=[{"role": "user", "content": "search"}],
                    )
                except BudgetExceededError:
                    break

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(worker, f"worker_{i}") for i in range(1, 4)]
            for f in futures:
                f.result()

        # Next call must fail because shared pool of 5 calls is exhausted
        session.chat_completion(context_id="coordinator", messages=[{"role": "user", "content": "synth"}])
        return "never_reached"

    result = harness.run_task(task_id="q_mas", agent_fn=parallel_mas_agent)
    assert result.telemetry.status == "budget_exceeded"
    assert result.telemetry.termination_reason == "max_model_calls"
    # Shared across all threads: never exceeds 5
    assert result.telemetry.model_calls == 5
    assert result.telemetry.runtime_classification == "MAS"
    assert len(result.telemetry.distinct_contexts) >= 2


def test_integration_with_benchmark_corpus_environment() -> None:
    env = CorpusEnvironment()
    client = MockLLMClient(
        responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="tc_1",
                        name="search_corpus",
                        arguments={"query": "United States", "top_k": 2},
                    )
                ],
                input_tokens=40,
                output_tokens=15,
            ),
            LLMResponse(content="final answer", input_tokens=90, output_tokens=5),
        ]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_1x(),
        system_label="sas_corpus_integration",
        tool_executor=env.execute_tool,
    )

    def agent(session: TaskSession) -> str:
        r1 = session.chat_completion(context_id="main", messages=[{"role": "user", "content": "search"}])
        tc = r1.tool_calls[0]
        raw_hits = session.execute_tool(context_id="main", tool_name=tc.name, arguments=tc.arguments)
        hits = json.loads(raw_hits)
        assert isinstance(hits, list) and len(hits) > 0 and "doc_id" in hits[0]
        r2 = session.chat_completion(context_id="main", messages=[{"role": "user", "content": raw_hits}])
        return r2.content

    result = harness.run_task(task_id="q_corpus", agent_fn=agent)
    assert result.telemetry.status == "completed"
    assert result.telemetry.tool_calls == 1
    assert result.telemetry.model_calls == 2
