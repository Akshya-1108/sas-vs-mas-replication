"""Unit tests for Tasks B5 + B6 — Evidence Notebook & In-Place Context Compaction (`sas_final`)."""

from __future__ import annotations

import json

from agents.sas_v4_final import EvidenceNotebook, make_sas_final_agent
from harness import (
    BudgetConfig,
    LLMResponse,
    MockLLMClient,
    SharedExecutionHarness,
    ToolCallRequest,
)


def test_evidence_notebook_add_update_and_render() -> None:
    nb = EvidenceNotebook()
    nb.register_opened_doc("doc_0163", json.dumps({"doc_id": "doc_0163", "title": "2014 S/S"}))
    r1 = nb.add_note("group", "Winner", "doc_0163")
    r2 = nb.add_note("group", "Winner (South Korean boy group)", "doc_0163")
    assert r1["status"] == "saved"
    assert r2["status"] == "updated"
    assert len(nb.notes) == 1
    rendered = nb.render()
    assert "doc_0163 (2014 S/S)" in rendered
    assert "Winner (South Korean boy group)" in rendered


def test_sas_final_notebook_and_compaction_in_one_context() -> None:
    client = MockLLMClient(
        responses=[
            # Call 1: read doc 1
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c1", name="read_document", arguments={"doc_id": "doc_0163"})],
                input_tokens=300,
                output_tokens=20,
            ),
            # Call 2: save note to EvidenceNotebook
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="c2",
                        name="record_note",
                        arguments={"key": "group", "fact": "Winner", "doc_id": "doc_0163"},
                    )
                ],
                input_tokens=500,
                output_tokens=20,
            ),
            # Call 3: read doc 2 — reports high input_tokens (2000 >= threshold 1000) to trigger compaction!
            LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c3", name="read_document", arguments={"doc_id": "doc_0165"})],
                input_tokens=2000,
                output_tokens=20,
            ),
            # Call 4: Compaction summary call (tool-free)
            LLMResponse(
                content="Summary: doc_0163 says 2014 S/S is by Winner; doc_0165 says YG Entertainment formed Winner.",
                input_tokens=1800,
                output_tokens=30,
            ),
            # Call 5: Draft answer after compaction (triggers 1st audit)
            LLMResponse(
                content="Confidence: 95%\nFINAL ANSWER: YG Entertainment",
                input_tokens=450,
                output_tokens=15,
            ),
            # Call 6: Verified final answer after audit
            LLMResponse(
                content="Confidence: 98%\nFINAL ANSWER: YG Entertainment",
                input_tokens=550,
                output_tokens=15,
            ),
        ]
    )

    def tool_exec(name: str, args: dict) -> str:
        did = args.get("doc_id", "doc_x")
        return json.dumps({"doc_id": did, "title": f"Title {did}", "text": "x" * 100})

    harness = SharedExecutionHarness(
        client=client,
        budget_config=BudgetConfig.tier_2x(),
        system_label="sas_final_test",
        tool_executor=tool_exec,
    )
    trace: list[dict] = []
    result = harness.run_task(
        task_id="b5_b6_test",
        agent_fn=make_sas_final_agent(
            "2014 S/S is the debut album of a group formed by who?",
            compaction_token_threshold=1000,  # Low threshold to verify compaction triggers cleanly
            trace_out=trace,
        ),
    )

    assert result.telemetry.status == "completed"
    assert result.telemetry.runtime_classification == "SAS"
    assert result.telemetry.num_distinct_contexts == 1
    assert result.answer == "YG Entertainment"
    # Compaction fired and preserved the Evidence Notebook!
    user_msgs = [m["content"] for m in trace if m["role"] == "user"]
    assert any("[COMPACTED EARLIER TURNS (#1)]" in m for m in user_msgs)
    assert any("[EVIDENCE NOTEBOOK]" in m and "Winner" in m for m in user_msgs)
