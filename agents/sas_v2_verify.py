"""
Task B3 — SAS with In-Context Multi-Hop Constraint Verification & Confidence (`sas_b3`).

Builds on Task B2 (`sas_b2`) in ONE persistent context (`context_id="sas_b3_main"`),
mirroring the hand-designed BrowseComp-Plus SAS in Appendix C.5 of the paper:
1. Multi-hop research prompt emphasizing short keyword/named-entity queries,
   explicit Hop-1 -> Hop-2 bridge entity chaining, and checking exclusions
   (e.g., "other than X", "born where" != nationality, "which part" != province name).
2. Structured final output with `Confidence: 0-100%` and `FINAL ANSWER: <short exact answer>`.
3. Single pre-acceptance verification check (Appendix C.5): before accepting the
   agent's first answer, prompt it to list every constraint of the question and cite
   the opened `doc_id` supporting each one—and resume searching with tools if any
   constraint or hop is unverified.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from agents.s0_baseline import FINAL_WRAPUP_PROMPT, extract_final_answer
from agents.sas_v1_guardrails import (
    FORMAT_REPAIR_PROMPT,
    REFUSAL_REJECTION_PROMPT,
    _normalize_query,
    needs_format_repair,
)
from benchmark.tools import TOOL_SCHEMAS
from harness.runner import TaskSession

SAS_B3_SYSTEM_PROMPT = """You are a meticulous multi-hop research assistant answering a factual question using a document corpus.
You have two tools: `search_corpus` (BM25 keyword search) and `read_document` (read full text by doc_id).

Follow this multi-hop research workflow:
1. Decompose the question into EVERY constraint, including:
   - The exact target answer type (e.g., a person's name, birthplace, part of a country, former name, number, or occupation — NOT an intermediate entity or wrong type like nationality instead of birthplace).
   - Any exclusions or comparisons (e.g., "other than X", "aside from Y", "which of A or B").
2. Use SHORT, focused keyword or named-entity queries in `search_corpus` (2 to 6 words).
   - Always call `read_document` on promising doc_ids—never rely on snippets or memory alone.
   - Multi-hop questions require chaining: when Document 1 reveals a bridge entity (a ship, person, team, province, conference, or work), immediately run a NEW `search_corpus` query for that bridge entity and read Document 2!
3. Never answer "unknown" or "not mentioned" while you still have research budget—search from a different angle or entity name.
4. When every constraint is verified against opened documents, output the last two lines in this exact format:
Confidence: <0-100>%
FINAL ANSWER: <short exact answer (1-6 words, no explanation)>"""

VERIFICATION_CHECK_PROMPT = """Before this answer is accepted, check it carefully against the documents you actually opened.
1. List every constraint in the original question (including target answer type and any "other than" / "aside from" exclusions).
2. For EACH constraint, state the `doc_id` you opened that directly proves your candidate satisfies it, OR mark it UNVERIFIED.
3. Check whether your answer is just a Hop-1 bridge entity instead of the final target asked for.
- If ANY constraint is UNVERIFIED, contradicted, or only supported by a snippet/memory, DO NOT finalize yet: call `search_corpus` (with short entity keywords) or `read_document` right now to verify it.
- If EVERY constraint is directly proven by opened documents, output the concise verified answer on the last two lines:
Confidence: <0-100>%
FINAL ANSWER: <short exact answer (1-6 words, no explanation)>"""

_EXTRA_REFUSAL_PATTERNS = (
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
    "n/a",
)

_CONFIDENCE_RE = re.compile(r"Confidence:\s*(\d{1,3})\s*%?", re.IGNORECASE)


def extract_confidence(text: str) -> int | None:
    """Extract integer confidence (0-100) from `Confidence: NN%`, or None if absent."""
    if not text:
        return None
    matches = _CONFIDENCE_RE.findall(text)
    if not matches:
        return None
    val = int(matches[-1])
    return max(0, min(100, val))


def is_refusal_answer_b3(text: str) -> bool:
    lower = (text or "").strip().lower()
    if not lower:
        return True
    return any(pat in lower for pat in _EXTRA_REFUSAL_PATTERNS)


def run_sas_b3_agent(
    session: TaskSession,
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b3_main",
    max_refusal_retries: int = 2,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """Execute the Task B3 verification-enabled SAS in one persistent context."""
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.extend(
        [
            {"role": "system", "content": SAS_B3_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )

    wrapup_time_threshold = min(30.0, session.budget.config.timeout_seconds * 0.15)
    seen_queries: set[str] = set()
    opened_docs: set[str] = set()
    refusal_retries = 0
    verified_once = False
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
            messages.append({"role": "user", "content": FINAL_WRAPUP_PROMPT})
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
            snap_after = session.budget_snapshot()
            has_search_headroom = (
                snap_after.model_calls_remaining > 2
                and snap_after.tool_calls_remaining > 0
                and snap_after.remaining_seconds > wrapup_time_threshold
            )

            # Reject refusals while budget remains
            if is_refusal_answer_b3(extracted) and refusal_retries < max_refusal_retries and has_search_headroom:
                refusal_retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": f"{REFUSAL_REJECTION_PROMPT}\n{snap_after.to_prompt_note()}",
                    }
                )
                continue

            # Task B3 Pre-Acceptance Constraint Verification Check (once per task)
            if not verified_once and has_search_headroom:
                verified_once = True
                opened_list = ", ".join(sorted(opened_docs)) if opened_docs else "NONE"
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{VERIFICATION_CHECK_PROMPT}\n"
                            f"[Opened docs so far: {opened_list}] {snap_after.to_prompt_note()}"
                        ),
                    }
                )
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


def make_sas_b3_agent(
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b3_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_sas_b3_agent(
            session,
            question,
            tools=tools,
            context_id=context_id,
            trace_out=trace_out,
        )

    return _agent
