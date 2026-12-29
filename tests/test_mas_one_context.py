"""Unit tests for Task C7 — Mechanical Single-Context Conversion (`mas_one_context`)."""

from __future__ import annotations

import json

from agents.mas_one_context import make_mas_one_context_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_mas_one_context_executes_full_round2_workflow_in_single_context() -> None:
    client = MockLLMClient(
        responses=[
            # 1. Plan
            LLMResponse(
                content='{"subtasks": [{"sub_question": "Find province", "sample_query": "Patrick Kennedy"}, {"sub_question": "Find region", "sample_query": "Ireland"}]}',
                input_tokens=100,
                output_tokens=30,
            ),
            # 2. Researcher 1 reads doc_0004 and reports
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="r1_c1", name="read_document", arguments={"doc_id": "doc_0004"})],
                input_tokens=200,
                output_tokens=15,
            ),
            LLMResponse(
                content="Found Leinster in doc_0004.",
                input_tokens=350,
                output_tokens=15,
            ),
            # 3. Researcher 2 finishes
            LLMResponse(
                content="No region yet.",
                input_tokens=420,
                output_tokens=10,
            ),
            # 4. Coordinator review -> triggers Round 2
            LLMResponse(
                content='{"done": false, "followup_sub_question": "Which part of Ireland is Leinster in?", "sample_query": "Leinster"}',
                input_tokens=500,
                output_tokens=25,
            ),
            # 5. Researcher Round 2 reads doc_0001 and reports
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="r2_c1", name="read_document", arguments={"doc_id": "doc_0001"})],
                input_tokens=600,
                output_tokens=15,
            ),
            LLMResponse(
                content="doc_0001 confirms east of Ireland.",
                input_tokens=720,
                output_tokens=15,
            ),
            # 6. Coordinator Final Synthesis
            LLMResponse(
                content="FINAL ANSWER: east of Ireland",
                input_tokens=800,
                output_tokens=12,
            ),
        ]
    )

    def tool_exec(name: str, args: dict) -> str:
        did = args.get("doc_id", "doc_x")
        return json.dumps({"doc_id": did, "title": "Ireland", "text": "Leinster is in the east of Ireland."})

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_one_context_test",
        tool_executor=tool_exec,
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="c7_r2",
        agent_fn=make_mas_one_context_agent("Province in which part of Ireland?", trace_out=trace),
    )

    assert result.telemetry.status == "completed"
    # Key invariant: mechanically converted MAS MUST classify as SAS(1)!
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.distinct_contexts == ["mas_one_context_main"]
    assert result.answer == "east of Ireland"

    user_msgs = [m["content"] for m in trace if m["role"] == "user"]
    assert any("COORDINATOR — PLAN" in m for m in user_msgs)
    assert any("RESEARCHER 1" in m for m in user_msgs)
    assert any("RESEARCHER 2" in m for m in user_msgs)
    assert any("COORDINATOR — REVIEW" in m for m in user_msgs)
    assert any("RESEARCHER ROUND 2" in m for m in user_msgs)
    assert any("COORDINATOR — FINAL SYNTHESIS" in m for m in user_msgs)


def test_mas_one_context_early_exit_when_review_done() -> None:
    client = MockLLMClient(
        responses=[
            LLMResponse(
                content='{"subtasks": [{"sub_question": "Sub 1", "sample_query": "q1"}, {"sub_question": "Sub 2", "sample_query": "q2"}]}',
                input_tokens=100,
                output_tokens=20,
            ),
            LLMResponse(content="Report 1: YG Entertainment", input_tokens=150, output_tokens=10),
            LLMResponse(content="Report 2: Confirmed YG Entertainment", input_tokens=200, output_tokens=10),
            LLMResponse(content='{"done": true, "final_answer": "YG Entertainment"}', input_tokens=260, output_tokens=15),
        ]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_one_context_done",
        tool_executor=lambda n, a: "[]",
    )
    result = harness.run_task(
        task_id="c7_done",
        agent_fn=make_mas_one_context_agent("Who formed Winner?"),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.model_calls == 4
    assert result.answer == "YG Entertainment"
