"""Unit and integration tests for the S0 baseline agent (Task A6)."""

from __future__ import annotations

from agents.s0_baseline import extract_final_answer, make_s0_agent
from benchmark.grader import grade_answer
from benchmark.tools import CorpusEnvironment
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_extract_final_answer_variants() -> None:
    assert extract_final_answer("Reasoning...\nFINAL ANSWER: YG Entertainment") == "YG Entertainment"
    assert extract_final_answer('final answer: "Gerard Adams"') == "Gerard Adams"
    assert extract_final_answer("FINAL ANSWER: **Paris**") == "Paris"
    assert extract_final_answer("Line one\nLondon") == "London"
    assert extract_final_answer("") == ""


def test_s0_baseline_multi_turn_search_and_read() -> None:
    env = CorpusEnvironment()
    client = MockLLMClient(
        responses=[
            LLMResponse(
                content="Searching for Hume-Adams Dialogue.",
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        name="search_corpus",
                        arguments={"query": "Hume-Adams Dialogue Sinn Fein", "top_k": 2},
                    )
                ],
                input_tokens=120,
                output_tokens=25,
            ),
            LLMResponse(
                content="Reading candidate document.",
                tool_calls=[
                    ToolCallRequest(
                        id="c2",
                        name="read_document",
                        arguments={"doc_id": "doc_0154"},
                    )
                ],
                input_tokens=300,
                cached_input_tokens=120,
                output_tokens=20,
            ),
            LLMResponse(
                content="Verified against doc_0154.\nFINAL ANSWER: Gerry Adams",
                input_tokens=600,
                cached_input_tokens=300,
                output_tokens=15,
            ),
        ]
    )

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=10,
            max_tool_calls=10,
            timeout_seconds=60.0,
            max_cost_usd=1.0,
        ),
        system_label="s0_test",
        tool_executor=env.execute_tool,
    )

    result = harness.run_task(
        task_id="val_001",
        agent_fn=make_s0_agent("Who was president of Sinn Fein during the Hume-Adams Dialogue?"),
        grader_fn=lambda pred: grade_answer(pred, "Gerry Adams"),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.telemetry.model_calls == 3
    assert result.telemetry.tool_calls == 2
    assert result.answer == "Gerry Adams"
    assert result.grade == {"em": 1.0, "f1": 1.0}


def test_s0_forces_tool_free_wrapup_when_budget_near_limit() -> None:
    seen_tools_per_call: list[bool] = []

    def responder(messages, tools):
        has_tools = tools is not None and len(tools) > 0
        seen_tools_per_call.append(has_tools)
        if has_tools:
            return LLMResponse(
                content="Need to search more.",
                tool_calls=[
                    ToolCallRequest(
                        id=f"tc_{len(seen_tools_per_call)}",
                        name="search_corpus",
                        arguments={"query": "test", "top_k": 1},
                    )
                ],
                input_tokens=100,
                output_tokens=20,
            )
        return LLMResponse(
            content="FINAL ANSWER: Wrapped Up Answer",
            input_tokens=150,
            output_tokens=10,
        )

    client = MockLLMClient(responses=responder)
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig(
            max_model_calls=4,  # 2 normal calls -> 2 remaining -> triggers tool-free wrapup on call 3
            max_tool_calls=10,
            timeout_seconds=60.0,
            max_cost_usd=1.0,
        ),
        system_label="s0_wrapup",
        tool_executor=lambda name, args: "[]",
    )

    result = harness.run_task(
        task_id="val_wrapup",
        agent_fn=make_s0_agent("Some hard question?"),
    )

    assert result.telemetry.status == "completed"
    assert result.answer == "Wrapped Up Answer"
    # First 2 calls had tools enabled; 3rd call forced tool-free wrap-up
    assert seen_tools_per_call == [True, True, False]
    assert result.telemetry.model_calls == 3
    assert result.telemetry.tool_calls == 2
