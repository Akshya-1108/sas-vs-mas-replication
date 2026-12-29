"""
Task C7 — Mechanical Single-Context Conversion of `mas_coord` (`mas_one_context`).

Mirrors Section 4.1 & Appendix D of the paper (OneFlow mechanical conversion):
- Holds the EXACT workflow, prompts, tools, and per-phase call budgets of
  `mas_coord` fixed:
    1. Coordinator Plan (tool-free JSON decomposition)
    2. Researcher 1 (tools enabled, capped to Round-1 slice)
    3. Researcher 2 (tools enabled, capped to Round-1 slice)
    4. Coordinator Review (tool-free JSON done/followup decision)
    5. Optional Researcher Round-2 (tools enabled, capped to Round-2 slice)
    6. Coordinator Final Synthesis (tool-free FINAL ANSWER)
- Varies ONLY whether roles run in isolated contexts: every single phase
  executes sequentially inside ONE continuing context (`context_id="mas_one_context_main"`),
  separated by explicit role-transition headers.
- Classified as `SAS(1)` by `TelemetryTracker`, allowing a clean scientific test
  of *workflow* vs. *separate fresh contexts*.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

from agents.mas_coordinator import (
    COORDINATOR_PLAN_PROMPT,
    COORDINATOR_REVIEW_PROMPT,
    COORDINATOR_SYNTHESIS_PROMPT,
    RESEARCHER_SYSTEM_PROMPT,
    _parse_json_object,
    _parse_plan_subtasks,
)
from agents.s0_baseline import extract_final_answer
from agents.sas_v1_guardrails import _normalize_query
from agents.sas_v3_continuation import is_refusal_answer_b4
from benchmark.tools import TOOL_SCHEMAS
from harness.budget import BudgetExceededError, allocate_subagent_cap
from harness.runner import TaskSession

ONE_CONTEXT_SYSTEM_PROMPT = (
    "You are executing a structured multi-role research workflow inside one continuing context. "
    "Follow the active role instructions introduced by each `=== [ROLE TRANSITION: ...] ===` header "
    "strictly, while retaining full visibility of all documents and findings already discovered above."
)


def _run_researcher_phase_in_context(
    *,
    session: TaskSession,
    context_id: str,
    messages: list[dict[str, Any]],
    role_label: str,
    original_question: str,
    sub_question: str,
    sample_query: str,
    max_phase_calls: int,
    max_phase_tools: int,
    tools: Sequence[dict[str, Any]],
    seen_queries: set[str],
    opened_docs: set[str],
) -> None:
    """Run one Researcher phase inside the shared continuing `messages` list."""
    header_lines = [
        f"=== [ROLE TRANSITION: {role_label}] ===",
        RESEARCHER_SYSTEM_PROMPT,
        "",
        f"Original Question: {original_question}",
        f"Your Assigned Sub-Question: {sub_question}",
    ]
    if sample_query:
        header_lines.append(f"Suggested starting keyword query: {sample_query}")
    header_lines.append(session.budget_snapshot().to_prompt_note())

    messages.append({"role": "user", "content": "\n".join(header_lines)})

    phase_calls = 0
    phase_tools = 0

    try:
        while True:
            snap = session.budget_snapshot()
            phase_calls_left = max_phase_calls - phase_calls
            phase_tools_left = max_phase_tools - phase_tools

            if (
                phase_calls_left <= 1
                or phase_tools_left <= 0
                or snap.model_calls_remaining <= 3
                or snap.tool_calls_remaining <= 0
                or snap.remaining_seconds <= 12.0
            ):
                if phase_calls_left >= 1 and snap.model_calls_remaining >= 2:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[{role_label}] Your phase budget is almost spent. Do not call more tools. "
                                "Write your concise handoff report now with all findings and doc_ids."
                            ),
                        }
                    )
                    resp = session.chat_completion(
                        context_id=context_id,
                        messages=messages,
                        tools=None,
                    )
                    messages.append(resp.to_assistant_message())
                break

            resp = session.chat_completion(
                context_id=context_id,
                messages=messages,
                tools=tools,
            )
            phase_calls += 1
            messages.append(resp.to_assistant_message())

            if not resp.tool_calls:
                break

            for tc in resp.tool_calls:
                if tc.name == "search_corpus":
                    q_norm = _normalize_query(str(tc.arguments.get("query", "")))
                    if q_norm and q_norm in seen_queries:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": '{"notice": "Duplicate query blocked; already searched above. Try different keywords."}',
                            }
                        )
                        continue
                    if q_norm:
                        seen_queries.add(q_norm)
                elif tc.name == "read_document":
                    did = str(tc.arguments.get("doc_id", "")).strip()
                    if did and did in opened_docs:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": f'{{"notice": "Already read {did} earlier in this context; refer to its text above."}}',
                            }
                        )
                        continue

                if phase_tools >= max_phase_tools or session.budget_snapshot().tool_calls_remaining <= 0:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": '{"error": "Phase or task tool budget exhausted."}',
                        }
                    )
                    break

                tool_out = session.execute_tool(
                    context_id=context_id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                )
                phase_tools += 1
                if tc.name == "read_document":
                    did = str(tc.arguments.get("doc_id", "")).strip()
                    if did:
                        opened_docs.add(did)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"{tool_out}\n{session.budget_snapshot().to_prompt_note()}",
                    }
                )
    except BudgetExceededError:
        # Gracefully return control to the Coordinator synthesis phase if cap hit
        pass


def run_mas_one_context_agent(
    session: TaskSession,
    question: str,
    *,
    num_researchers: int = 2,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "mas_one_context_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """
    Execute the exact `mas_coord` workflow inside ONE continuing context (`SAS(1)`).
    """
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.append({"role": "system", "content": ONE_CONTEXT_SYSTEM_PROMPT})

    # Phase 1: Coordinator Plan (tool-free)
    messages.append(
        {
            "role": "user",
            "content": (
                "=== [ROLE TRANSITION: COORDINATOR — PLAN] ===\n"
                f"{COORDINATOR_PLAN_PROMPT}\n\n"
                f"Question: {question}"
            ),
        }
    )
    plan_resp = session.chat_completion(
        context_id=context_id,
        messages=messages,
        tools=None,
    )
    messages.append(plan_resp.to_assistant_message())
    subtasks = _parse_plan_subtasks(plan_resp.content, question, num_researchers=num_researchers)

    # Match `mas_coord`'s exact Round-1 per-researcher call/tool caps
    round1_cap = allocate_subagent_cap(
        session.root_budget,
        num_subagents=num_researchers,
        reserve_model_calls=min(8, max(3, session.root_budget.config.max_model_calls // 4)),
        reserve_tool_calls=min(8, max(2, session.root_budget.config.max_tool_calls // 5)),
        reserve_seconds=25.0,
    )
    max_r1_calls = round1_cap.max_model_calls or 6
    max_r1_tools = round1_cap.max_tool_calls or 10

    seen_queries: set[str] = set()
    opened_docs: set[str] = set()

    # Phase 2: Sequential Researcher phases inside the SAME context
    for idx, task_spec in enumerate(subtasks):
        _run_researcher_phase_in_context(
            session=session,
            context_id=context_id,
            messages=messages,
            role_label=f"RESEARCHER {idx + 1}",
            original_question=question,
            sub_question=task_spec["sub_question"],
            sample_query=task_spec.get("sample_query", ""),
            max_phase_calls=max_r1_calls,
            max_phase_tools=max_r1_tools,
            tools=tools,
            seen_queries=seen_queries,
            opened_docs=opened_docs,
        )

    # Phase 3: Coordinator Review (tool-free JSON decision)
    messages.append(
        {
            "role": "user",
            "content": (
                "=== [ROLE TRANSITION: COORDINATOR — REVIEW] ===\n"
                f"{COORDINATOR_REVIEW_PROMPT}\n\n"
                f"Original Question: {question}\n"
                "Review all researcher findings and opened documents above."
            ),
        }
    )
    review_resp = session.chat_completion(
        context_id=context_id,
        messages=messages,
        tools=None,
    )
    messages.append(review_resp.to_assistant_message())
    decision = _parse_json_object(review_resp.content) or {}

    if decision.get("done") is True:
        candidate = str(decision.get("final_answer") or "").strip()
        if candidate and not is_refusal_answer_b4(candidate):
            return extract_final_answer(f"FINAL ANSWER: {candidate}")

    # Phase 4 (optional): Round-2 follow-up Researcher in the SAME context
    snap = session.budget_snapshot()
    if snap.model_calls_remaining >= 3 and snap.tool_calls_remaining >= 1 and snap.remaining_seconds > 15.0:
        followup_q = str(
            decision.get("followup_sub_question")
            or f"Follow up on any unverified Hop-2 bridge entity to answer: {question}"
        ).strip()
        followup_query = str(decision.get("sample_query") or "").strip()

        r2_cap = allocate_subagent_cap(
            session.root_budget,
            num_subagents=1,
            reserve_model_calls=2,
            reserve_tool_calls=0,
            reserve_seconds=12.0,
        )
        _run_researcher_phase_in_context(
            session=session,
            context_id=context_id,
            messages=messages,
            role_label="RESEARCHER ROUND 2",
            original_question=question,
            sub_question=followup_q,
            sample_query=followup_query,
            max_phase_calls=r2_cap.max_model_calls or 6,
            max_phase_tools=r2_cap.max_tool_calls or 10,
            tools=tools,
            seen_queries=seen_queries,
            opened_docs=opened_docs,
        )

    # Phase 5: Coordinator Final Synthesis (tool-free)
    messages.append(
        {
            "role": "user",
            "content": (
                "=== [ROLE TRANSITION: COORDINATOR — FINAL SYNTHESIS] ===\n"
                f"{COORDINATOR_SYNTHESIS_PROMPT}\n\n"
                f"Original Question: {question}"
            ),
        }
    )
    synth_resp = session.chat_completion(
        context_id=context_id,
        messages=messages,
        tools=None,
    )
    messages.append(synth_resp.to_assistant_message())
    return extract_final_answer(synth_resp.content)


def make_mas_one_context_agent(
    question: str,
    *,
    num_researchers: int = 2,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "mas_one_context_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_mas_one_context_agent(
            session,
            question,
            num_researchers=num_researchers,
            tools=tools,
            context_id=context_id,
            trace_out=trace_out,
        )

    return _agent
