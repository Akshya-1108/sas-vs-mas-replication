"""Unit tests for Task B4 — Continuation / Multi-Round Audit SAS (`sas_b4`)."""

from __future__ import annotations

from agents.sas_v3_continuation import is_refusal_answer_b4, make_sas_b4_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_b4_rejects_literal_unverified_as_refusal() -> None:
    assert is_refusal_answer_b4("UNVERIFIED")
    assert is_refusal_answer_b4("unverified")
    assert not is_refusal_answer_b4("YG Entertainment")


def test_b4_multi_round_continuation_on_low_confidence() -> None:
    client = MockLLMClient(
        responses=[
            # Call 1: read doc 1
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="read_document", arguments={"doc_id": "doc_0001"})],
                input_tokens=100,
                output_tokens=15,
            ),
            # Call 2: Draft 1 with low confidence (45%) -> triggers Continuation Audit Round 1
            LLMResponse(
                content="Confidence: 45%\nFINAL ANSWER: First Guess",
                input_tokens=200,
                output_tokens=15,
            ),
            # Call 3: Still low confidence (55%) -> triggers Continuation Audit Round 2
            LLMResponse(
                content="Confidence: 55%\nFINAL ANSWER: Second Guess",
                input_tokens=300,
                output_tokens=15,
            ),
            # Call 4: Agent searches Hop 2 and reads doc 2
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c2", name="read_document", arguments={"doc_id": "doc_0002"})],
                input_tokens=400,
                output_tokens=15,
            ),
            # Call 5: High confidence (95%) with 2 opened docs -> accepted!
            LLMResponse(
                content="Confidence: 95%\nFINAL ANSWER: Verified Final Answer",
                input_tokens=500,
                output_tokens=15,
            ),
        ]
    )

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="sas_b4_cont",
        tool_executor=lambda n, a: '{"ok": true}',
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="b4_cont",
        agent_fn=make_sas_b4_agent("Multi-hop question?", max_audit_rounds=3, trace_out=trace),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.model_calls == 5
    assert result.telemetry.tool_calls == 2
    assert result.answer == "Verified Final Answer"

    audit_msgs = [m["content"] for m in trace if m["role"] == "user" and "Continuation Audit" in m["content"]]
    assert len(audit_msgs) == 2
    assert "Round 1/3" in audit_msgs[0]
    assert "Round 2/3" in audit_msgs[1]
