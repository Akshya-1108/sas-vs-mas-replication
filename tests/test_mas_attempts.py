"""Unit tests for Task C2 — Independent-Attempts MAS with Evidence-Based Selector."""

from __future__ import annotations

import json

from agents.mas_attempts import make_mas_attempts_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_mas_attempts_disagreement_invokes_evidence_selector() -> None:
    client = MockLLMClient(
        responses=[
            # Attempt 1: reads doc_1 and drafts wrong answer ("FNC Entertainment")
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a1_t1", name="read_document", arguments={"doc_id": "doc_0163"})],
                input_tokens=100,
                output_tokens=15,
            ),
            LLMResponse(
                content="Confidence: 90%\nFINAL ANSWER: FNC Entertainment",
                input_tokens=200,
                output_tokens=15,
            ),
            LLMResponse(
                content="Confidence: 90%\nFINAL ANSWER: FNC Entertainment",
                input_tokens=250,
                output_tokens=15,
            ),
            # Attempt 2: reads doc_2 and finds correct answer ("YG Entertainment")
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="a2_t1", name="read_document", arguments={"doc_id": "doc_0165"})],
                input_tokens=100,
                output_tokens=15,
            ),
            LLMResponse(
                content="Confidence: 95%\nFINAL ANSWER: YG Entertainment",
                input_tokens=200,
                output_tokens=15,
            ),
            LLMResponse(
                content="Confidence: 95%\nFINAL ANSWER: YG Entertainment",
                input_tokens=250,
                output_tokens=15,
            ),
            # Selector receives both answers + retrieved passages and selects YG Entertainment
            LLMResponse(
                content="doc_0165 proves Winner was formed by YG Entertainment.\nFINAL ANSWER: YG Entertainment",
                input_tokens=400,
                output_tokens=20,
            ),
        ]
    )

    def tool_exec(name: str, args: dict) -> str:
        did = args.get("doc_id", "doc_x")
        if did == "doc_0165":
            return json.dumps({"doc_id": did, "title": "Winner", "text": "Winner was formed by YG Entertainment."})
        return json.dumps({"doc_id": did, "title": "2014 S/S", "text": "2014 S/S is the debut album of Winner."})

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_attempts_test",
        tool_executor=tool_exec,
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="c2_select",
        agent_fn=make_mas_attempts_agent("2014 S/S group formed by who?", num_attempts=2, trace_out=trace),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 3
    assert set(result.telemetry.distinct_contexts) == {"attempt_1", "attempt_2", "selector"}
    assert result.answer == "YG Entertainment"
    # Verify actual retrieved passage text was passed to selector
    selector_user_msgs = [m["content"] for m in trace if m.get("role") == "user" and "Opened Passages:" in m.get("content", "")]
    assert len(selector_user_msgs) == 1
    assert "Winner was formed by YG Entertainment." in selector_user_msgs[0]


def test_mas_attempts_consensus_skips_selector() -> None:
    client = MockLLMClient(
        responses=[
            # Attempt 1 -> Charmed
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Charmed", input_tokens=100, output_tokens=10),
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Charmed", input_tokens=150, output_tokens=10),
            # Attempt 2 -> Charmed
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Charmed", input_tokens=100, output_tokens=10),
            LLMResponse(content="Confidence: 95%\nFINAL ANSWER: Charmed", input_tokens=150, output_tokens=10),
        ]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_attempts_consensus",
        tool_executor=lambda n, a: "[]",
    )
    result = harness.run_task(
        task_id="c2_consensus",
        agent_fn=make_mas_attempts_agent("Show name?", num_attempts=2),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 2
    assert set(result.telemetry.distinct_contexts) == {"attempt_1", "attempt_2"}
    assert result.answer == "Charmed"
