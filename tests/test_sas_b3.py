"""Unit tests for Task B3 — In-Context Verification & Confidence Scoring (`sas_b3`)."""

from __future__ import annotations

from agents.sas_v2_verify import extract_confidence, is_refusal_answer_b3, make_sas_b3_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_extract_confidence_and_refusal() -> None:
    assert extract_confidence("Confidence: 85%\nFINAL ANSWER: Essex") == 85
    assert extract_confidence("confidence: 40\nFINAL ANSWER: Leinster") == 40
    assert extract_confidence("No confidence line") is None
    assert is_refusal_answer_b3("Not provided")
    assert is_refusal_answer_b3("N/A")
    assert not is_refusal_answer_b3("the east of Ireland")


def test_b3_verification_check_triggers_hop2_recovery() -> None:
    client = MockLLMClient(
        responses=[
            # Hop 1 search + premature Hop-1 answer
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="read_document", arguments={"doc_id": "doc_0004"})],
                input_tokens=100,
                output_tokens=15,
            ),
            LLMResponse(
                content="Confidence: 70%\nFINAL ANSWER: Leinster",
                input_tokens=200,
                output_tokens=15,
            ),
            # After verification check, model realizes Leinster is a province, not a part of Ireland -> searches Hop 2!
            LLMResponse(
                content="Constraint 'which part of Ireland' is UNVERIFIED. Searching Leinster.",
                tool_calls=[ToolCallRequest(id="c2", name="search_corpus", arguments={"query": "Leinster province Ireland"})],
                input_tokens=320,
                output_tokens=25,
            ),
            LLMResponse(
                content="Verified against doc_0001.\nConfidence: 95%\nFINAL ANSWER: the east of Ireland",
                input_tokens=450,
                output_tokens=20,
            ),
        ]
    )

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_1x(),
        system_label="sas_b3_verify",
        tool_executor=lambda n, a: '{"doc_id": "doc_0001", "text": "Leinster is in the east of Ireland."}',
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="b3_hop2",
        agent_fn=make_sas_b3_agent("Province situated in which part of Ireland?", trace_out=trace),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.model_calls == 4
    assert result.telemetry.tool_calls == 2
    assert result.answer == "the east of Ireland"
    user_msgs = [m["content"] for m in trace if m["role"] == "user"]
    assert any("Before this answer is accepted, check it carefully" in m for m in user_msgs)
