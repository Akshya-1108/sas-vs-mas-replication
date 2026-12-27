"""
Task B4 — Continuation / Multi-Round Audit-and-Search SAS (`sas_b4`).

Implements the paper's Continuation Agent (Section 4.2 & Appendix C.5 / E.1)
in ONE persistent context (`context_id="sas_b4_main"`):
- Extends `sas_b3` with an iterative multi-round audit-and-search loop so a SAS
  scales smoothly with 1x, 2x, and 4x compute budgets instead of stopping early.
- Intercepts draft answers and triggers follow-up search rounds (up to
  `max_audit_rounds`) whenever:
  1. It is the initial draft (first constraint audit), OR
  2. Reported `Confidence` is missing or <= `confidence_threshold` (default 70%), OR
  3. Fewer than 2 distinct documents have been opened while ample budget remains.
- Blocks `"UNVERIFIED"` / refusal answers from being submitted as final answers.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

from agents.s0_baseline import extract_final_answer
from agents.sas_v1_guardrails import (
    FORMAT_REPAIR_PROMPT,
    REFUSAL_REJECTION_PROMPT,
    _normalize_query,
    needs_format_repair,
)
from agents.sas_v2_verify import SAS_B3_SYSTEM_PROMPT, extract_confidence
from benchmark.tools import TOOL_SCHEMAS
from harness.runner import TaskSession

_B4_REFUSAL_PATTERNS = (
    "not mentioned",
    "does not provide",
    "do not provide",
    "does not contain",
    "not explicitly",
    "cannot determine",
    "unable to determine",
    "unknown",
    "no information",
    "not found in the",
    "insufficient information",
    "not provided",
    "not specified",
    "unverified",
    "n/a",
)

B4_WRAPUP_PROMPT = (
    "Your research budget is nearly exhausted. Do not call any more tools. "
    "Based on all evidence gathered so far, commit to your single BEST concrete answer "
    "(NEVER output 'UNVERIFIED', 'Unknown', or 'Not provided'). "
    "Output the final line in the exact format:\n"
    "FINAL ANSWER: <short exact answer (1-6 words)>"
)


def is_refusal_answer_b4(text: str) -> bool:
    """Return True if the candidate answer is empty, a refusal, or literal 'UNVERIFIED'."""
    lower = (text or "").strip().lower()
    if not lower:
        return True
    return any(pat in lower for pat in _B4_REFUSAL_PATTERNS)


def _build_continuation_audit_prompt(
    *,
    round_num: int,
    max_rounds: int,
    draft_answer: str,
    confidence: int | None,
    opened_docs: set[str],
    budget_note: str,
) -> str:
    conf_str = f"{confidence}%" if confidence is not None else "unspecified"
    opened_str = ", ".join(sorted(opened_docs)) if opened_docs else "NONE"
    return (
        f"Continuation Audit (Round {round_num}/{max_rounds}):\n"
        f"You drafted `{draft_answer}` (Confidence: {conf_str}). Opened docs so far: [{opened_str}].\n"
        "Before accepting this answer, audit EVERY constraint of the original question:\n"
        "1. Does an opened document directly prove EVERY constraint (including exact answer type and any 'other than' / 'aside from' exclusions)?\n"
        "2. Question your assumptions: could a clue point to a different entity, or is there a Hop-2 document you have not searched/opened yet?\n"
        "3. If ANY constraint is unverified, if your confidence is low, or if an alternative candidate is possible, "
        "call `search_corpus` (with NEW short keywords) and `read_document` now to investigate further.\n"
        "4. NEVER write 'UNVERIFIED' or 'Unknown' as your final answer. Only stop and output your concise verified answer once every constraint is proven:\n"
        "Confidence: <0-100>%\n"
        "FINAL ANSWER: <short exact answer (1-6 words, no explanation)>\n"
        f"{budget_note}"
    )


def run_sas_b4_agent(
    session: TaskSession,
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b4_main",
    max_audit_rounds: int = 3,
    confidence_threshold: int = 70,
    max_refusal_retries: int = 2,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """Execute the Task B4 Continuation SAS in one persistent context."""
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.extend(
        [
            {"role": "system", "content": SAS_B3_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )

    max_calls = session.budget.config.max_model_calls
    wrapup_time_threshold = min(30.0, session.budget.config.timeout_seconds * 0.15)
    seen_queries: set[str] = set()
    opened_docs: set[str] = set()
    refusal_retries = 0
    audit_rounds_used = 0
    format_repaired = False

    def _maybe_repair_format(raw_content: str, extracted: str) -> str:
        nonlocal format_repaired
        if format_repaired:
            return extracted
        snap_now = session.budget_snapshot()
        if (
            needs_format_repair(raw_content, extracted)
            and snap_now.model_calls_remaining >= 1
            and snap_now.remaining_seconds > 5.0
        ):
            format_repaired = True
            messages.append({"role": "user", "content": FORMAT_REPAIR_PROMPT})
            repair_resp = session.chat_completion(
                context_id=context_id,
                messages=messages,
                tools=None,
            )
            messages.append(repair_resp.to_assistant_message())
            repaired = extract_final_answer(repair_resp.content)
            return repaired or extracted
        return extracted

    while True:
        snap = session.budget_snapshot()

        near_limit = (
            snap.model_calls_remaining <= 2
            or snap.tool_calls_remaining <= 0
            or snap.remaining_seconds <= wrapup_time_threshold
        )

        if near_limit:
            messages.append({"role": "user", "content": B4_WRAPUP_PROMPT})
            resp = session.chat_completion(
                context_id=context_id,
                messages=messages,
                tools=None,
            )
            messages.append(resp.to_assistant_message())
            extracted = extract_final_answer(resp.content)
            return _maybe_repair_format(resp.content, extracted)

        resp = session.chat_completion(
            context_id=context_id,
            messages=messages,
            tools=tools,
        )
        messages.append(resp.to_assistant_message())

        if not resp.tool_calls:
            extracted = extract_final_answer(resp.content)
            confidence = extract_confidence(resp.content)
            snap_after = session.budget_snapshot()
            has_search_headroom = (
                snap_after.model_calls_remaining > 2
                and snap_after.tool_calls_remaining > 0
                and snap_after.remaining_seconds > wrapup_time_threshold
            )

            # Reject refusals & literal "UNVERIFIED" while budget remains
            if (
                is_refusal_answer_b4(extracted)
                and refusal_retries < max_refusal_retries
                and has_search_headroom
            ):
                refusal_retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": f"{REFUSAL_REJECTION_PROMPT}\n{snap_after.to_prompt_note()}",
                    }
                )
                continue

            # Task B4 Multi-Round Continuation / Audit Loop
            low_confidence = confidence is None or confidence <= confidence_threshold
            under_explored = (
                len(opened_docs) < 2
                and snap_after.model_calls_used < max(4, int(0.6 * max_calls))
            )
            should_audit = (
                audit_rounds_used == 0
                or low_confidence
                or under_explored
            )

            if should_audit and audit_rounds_used < max_audit_rounds and has_search_headroom:
                audit_rounds_used += 1
                audit_prompt = _build_continuation_audit_prompt(
                    round_num=audit_rounds_used,
                    max_rounds=max_audit_rounds,
                    draft_answer=extracted,
                    confidence=confidence,
                    opened_docs=opened_docs,
                    budget_note=snap_after.to_prompt_note(),
                )
                messages.append({"role": "user", "content": audit_prompt})
                continue

            return _maybe_repair_format(resp.content, extracted)

        for tc in resp.tool_calls:
            if tc.name == "search_corpus":
                q_norm = _normalize_query(str(tc.arguments.get("query", "")))
                if q_norm and q_norm in seen_queries:
                    note = session.budget_snapshot().to_prompt_note()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(
                                {
                                    "notice": (
                                        "Duplicate query blocked: you already searched this exact "
                                        "query. Use DIFFERENT short keywords or search for a "
                                        "specific intermediate entity from an opened document."
                                    ),
                                    "budget": note,
                                }
                            ),
                        }
                    )
                    continue
                if q_norm:
                    seen_queries.add(q_norm)

            elif tc.name == "read_document":
                doc_id = str(tc.arguments.get("doc_id", "")).strip()
                if doc_id and doc_id in opened_docs:
                    note = session.budget_snapshot().to_prompt_note()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(
                                {
                                    "notice": (
                                        f"Duplicate read blocked: you already read {doc_id} earlier "
                                        "in this conversation. Refer to its text above and search "
                                        "for the next clue or open a different doc_id."
                                    ),
                                    "budget": note,
                                }
                            ),
                        }
                    )
                    continue
                if doc_id:
                    opened_docs.add(doc_id)

            if session.budget_snapshot().tool_calls_remaining <= 0:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": '{"error": "Tool call budget exhausted."}',
                    }
                )
                break

            tool_output = session.execute_tool(
                context_id=context_id,
                tool_name=tc.name,
                arguments=tc.arguments,
            )
            note = session.budget_snapshot().to_prompt_note()
            enriched_output = f"{tool_output}\n{note} [Opened docs: {len(opened_docs)}]"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": enriched_output,
                }
            )


def make_sas_b4_agent(
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b4_main",
    max_audit_rounds: int = 3,
    confidence_threshold: int = 70,
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_sas_b4_agent(
            session,
            question,
            tools=tools,
            context_id=context_id,
            max_audit_rounds=max_audit_rounds,
            confidence_threshold=confidence_threshold,
            trace_out=trace_out,
        )

    return _agent
