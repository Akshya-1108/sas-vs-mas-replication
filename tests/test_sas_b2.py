"""Unit tests for Task B2 — SAS Deterministic Harness Guardrails (`sas_b2`)."""

from __future__ import annotations

from agents.sas_v1_guardrails import is_refusal_answer, make_sas_b2_agent, needs_format_repair
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_refusal_and_format_helpers() -> None:
    assert is_refusal_answer("The document corpus does not provide this information.")
    assert is_refusal_answer("Unknown")
    assert not is_refusal_answer("YG Entertainment")

    assert needs_format_repair(
        "FINAL ANSWER: Chris Menges and Aram Avakian share the occupation of film director.",
        "Chris Menges and Aram Avakian share the occupation of film director.",
    )
    assert needs_format_repair("Just Paris without tag", "Just Paris without tag")
    assert not needs_format_repair("FINAL ANSWER: YG Entertainment", "YG Entertainment")


def test_b2_blocks_duplicate_queries_and_reads_without_burning_tool_calls() -> None:
    tool_invocations: list[tuple[str, dict]] = []

    def tool_exec(name: str, args: dict) -> str:
        tool_invocations.append((name, args))
        return '{"ok": true}'

    client = MockLLMClient(
        responses=[
            # 1st search
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="search_corpus", arguments={"query": "Vermont Soccer"})],
                input_tokens=100,
                output_tokens=15,
            ),
            # Exact duplicate search (case/whitespace variant) -> should be blocked!
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c2", name="search_corpus", arguments={"query": "  vermont   soccer "})],
                input_tokens=150,
                output_tokens=15,
            ),
            # 1st read
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c3", name="read_document", arguments={"doc_id": "doc_0065"})],
                input_tokens=200,
                output_tokens=15,
            ),
            # Duplicate read -> should be blocked!
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c4", name="read_document", arguments={"doc_id": "doc_0065"})],
                input_tokens=250,
                output_tokens=15,
            ),
            LLMResponse(content="FINAL ANSWER: North Atlantic Conference", input_tokens=300, output_tokens=10),
        ]
    )

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_1x(),
        system_label="sas_b2_dedup",
        tool_executor=tool_exec,
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="b2_dedup",
        agent_fn=make_sas_b2_agent("Test question?", trace_out=trace),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    # Only 2 real tool executions happened (1 search + 1 read); 2 duplicates were blocked!
    assert result.telemetry.tool_calls == 2
    assert len(tool_invocations) == 2
    assert result.answer == "North Atlantic Conference"
    # Verify budget note was appended to real tool results
    tool_msgs = [m["content"] for m in trace if m["role"] == "tool"]
    assert any("[Budget remaining:" in m for m in tool_msgs)
    assert any("Duplicate query blocked" in m for m in tool_msgs)
    assert any("Duplicate read blocked" in m for m in tool_msgs)


def test_b2_rejects_refusal_and_repairs_verbose_answer() -> None:
    client = MockLLMClient(
        responses=[
            # Attempt 1: model tries to give up early
            LLMResponse(
                content="FINAL ANSWER: The document corpus does not provide this information.",
                input_tokens=100,
                output_tokens=20,
            ),
            # Attempt 2: after refusal rejection, model searches and gives a verbose answer
            LLMResponse(
                content="FINAL ANSWER: Gimme Shelter was not nominated, whereas LaLee's Kin: The Legacy of Cotton was Oscar nominated.",
                input_tokens=200,
                output_tokens=30,
            ),
            # Attempt 3: format-repair turn extracts concise entity
            LLMResponse(
                content="FINAL ANSWER: LaLee's Kin: The Legacy of Cotton",
                input_tokens=260,
                output_tokens=12,
            ),
        ]
    )

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_1x(),
        system_label="sas_b2_gates",
        tool_executor=lambda n, a: "[]",
    )
    result = harness.run_task(
        task_id="b2_gates",
        agent_fn=make_sas_b2_agent("Which film was Oscar nominated?"),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.model_calls == 3
    assert result.answer == "LaLee's Kin: The Legacy of Cotton"
