"""Unit tests for Task C3 — Communicating Coordinator–Worker MAS (`mas_coord`)."""

from __future__ import annotations

import json

from agents.mas_coordinator import _parse_plan_subtasks, make_mas_coord_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_parse_plan_subtasks_handles_malformed_json_gracefully() -> None:
    subtasks = _parse_plan_subtasks("not valid json at all", "Who formed Winner?", num_researchers=2)
    assert len(subtasks) == 2
    assert all("sub_question" in st and st["sub_question"] for st in subtasks)


def test_mas_coord_round1_done_and_classification() -> None:
    client = MockLLMClient(
        responses=[
            # 1. Coordinator plan
            LLMResponse(
                content=json.dumps(
                    {
                        "subtasks": [
                            {"sub_question": "Find boy group for 2014 S/S", "sample_query": "2014 S/S"},
                            {"sub_question": "Find agency that formed Winner", "sample_query": "Winner boy group"},
                        ]
                    }
                ),
                input_tokens=100,
                output_tokens=40,
            ),
            # 2. Researcher 1 report
            LLMResponse(
                content="doc_0163 says 2014 S/S is the debut album of Winner.",
                input_tokens=120,
                output_tokens=20,
            ),
            # 3. Researcher 2 report
            LLMResponse(
                content="doc_0165 says Winner was formed by YG Entertainment.",
                input_tokens=120,
                output_tokens=20,
            ),
            # 4. Coordinator review -> done!
            LLMResponse(
                content='{"done": true, "final_answer": "YG Entertainment"}',
                input_tokens=250,
                output_tokens=20,
            ),
        ]
    )
    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_coord_r1",
        tool_executor=lambda n, a: "[]",
    )
    result = harness.run_task(
        task_id="c3_r1",
        agent_fn=make_mas_coord_agent("2014 S/S group formed by who?", parallel=False),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 3
    assert set(result.telemetry.distinct_contexts) == {"coordinator", "researcher_1", "researcher_2"}
    assert result.answer == "YG Entertainment"


def test_mas_coord_triggers_round2_hop2_researcher_and_synthesizes() -> None:
    client = MockLLMClient(
        responses=[
            # 1. Coordinator plan
            LLMResponse(
                content='{"subtasks": [{"sub_question": "Find province", "sample_query": "Patrick Kennedy"}, {"sub_question": "Find Ireland regions", "sample_query": "Ireland provinces"}]}',
                input_tokens=100,
                output_tokens=30,
            ),
            # 2. Researcher 1 searches & reads doc_0004
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="r1_c1", name="read_document", arguments={"doc_id": "doc_0004"})],
                input_tokens=120,
                output_tokens=15,
            ),
            LLMResponse(
                content="Found province Leinster in doc_0004; need Hop 2 for which part of Ireland.",
                input_tokens=200,
                output_tokens=20,
            ),
            # 3. Researcher 2 finishes
            LLMResponse(
                content="No region info found yet.",
                input_tokens=120,
                output_tokens=15,
            ),
            # 4. Coordinator review -> NOT done, dispatches Round-2 Hop-2 researcher!
            LLMResponse(
                content='{"done": false, "followup_sub_question": "Which part of Ireland is Leinster in?", "sample_query": "Leinster Ireland"}',
                input_tokens=300,
                output_tokens=30,
            ),
            # 5. Round-2 researcher reads doc_0001 and reports
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="r2_c1", name="read_document", arguments={"doc_id": "doc_0001"})],
                input_tokens=150,
                output_tokens=15,
            ),
            LLMResponse(
                content="doc_0001 confirms Leinster is in the east of Ireland.",
                input_tokens=220,
                output_tokens=20,
            ),
            # 6. Coordinator final synthesis
            LLMResponse(
                content="FINAL ANSWER: east of Ireland",
                input_tokens=350,
                output_tokens=15,
            ),
        ]
    )

    def tool_exec(name: str, args: dict) -> str:
        did = args.get("doc_id", "doc_x")
        return json.dumps({"doc_id": did, "title": "Ireland", "text": "Leinster is in the east of Ireland."})

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="mas_coord_r2",
        tool_executor=tool_exec,
    )
    result = harness.run_task(
        task_id="c3_r2",
        agent_fn=make_mas_coord_agent("Province in which part of Ireland?", parallel=False),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "MAS"
    assert result.telemetry.num_distinct_contexts == 4
    assert set(result.telemetry.distinct_contexts) == {
        "coordinator",
        "researcher_1",
        "researcher_2",
        "researcher_round2",
    }
    assert result.answer == "east of Ireland"
