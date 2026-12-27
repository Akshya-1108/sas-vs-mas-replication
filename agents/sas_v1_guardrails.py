"""
Task B2 — SAS with Deterministic Harness Guardrails (`sas_b2`).

Builds directly on `S0` in ONE persistent context (`context_id="sas_b2_main"`)
and fixes the mechanical failure modes identified in Task B1 without changing
the core multi-hop research architecture yet:
1. Budget-remaining visibility after every tool result (Appendix C.5).
2. Duplicate `search_corpus` query & `read_document` doc_id interception
   (prevents wasted tool calls and nudges Hop-2 entity queries).
3. Refusal / "not mentioned" rejection gate while search budget remains.
4. Deterministic 1-turn format-repair gate when `FINAL ANSWER:` is missing
   or overly verbose (> 8 words / multi-sentence) (Appendix C.4).
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence

from agents.s0_baseline import FINAL_WRAPUP_PROMPT, S0_SYSTEM_PROMPT, extract_final_answer
from benchmark.tools import TOOL_SCHEMAS
from harness.runner import TaskSession

_REFUSAL_PATTERNS = (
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
)

_FINAL_ANSWER_TAG_RE = re.compile(r"FINAL ANSWER:\s*(.+)", re.IGNORECASE)

REFUSAL_REJECTION_PROMPT = (
    "Do not give up or answer that the information is not mentioned while you still have "
    "research budget. The answer IS in the corpus—usually in a second document linked to an "
    "intermediate entity (person, team, conference, work, or place) from the document you "
    "already opened. Run a new `search_corpus` query with short keywords for that intermediate "
    "entity and open its document with `read_document`."
)

FORMAT_REPAIR_PROMPT = (
    "Your previous answer was too verbose or missing the exact format. "
    "Output ONLY the concise exact answer phrase (typically 1 to 6 words: a name, place, "
    "date, number, or short noun phrase — NO full sentence or explanation) on a single line:\n"
    "FINAL ANSWER: <short exact answer>"
)


def is_refusal_answer(text: str) -> bool:
    """Return True if the candidate answer looks like a refusal / giving up."""
    lower = (text or "").strip().lower()
    if not lower:
        return True
    return any(pat in lower for pat in _REFUSAL_PATTERNS)


def needs_format_repair(raw_response: str, extracted: str) -> bool:
    """
    Return True if the response lacked `FINAL ANSWER:` or extracted a verbose
    multi-sentence/long explanation (> 8 words) that hurts Exact Match / F1.
    """
    if not extracted:
        return True
    has_tag = bool(_FINAL_ANSWER_TAG_RE.search(raw_response or ""))
    words = extracted.split()
    looks_like_sentence = len(words) > 8 or (". " in extracted and len(words) > 4)
    return (not has_tag) or looks_like_sentence


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def run_sas_b2_agent(
    session: TaskSession,
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b2_main",
    max_refusal_retries: int = 2,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """Execute the Task B2 guarded SAS in one persistent context."""
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.extend(
        [
            {"role": "system", "content": S0_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )

    wrapup_time_threshold = min(30.0, session.budget.config.timeout_seconds * 0.15)
    seen_queries: set[str] = set()
    opened_docs: set[str] = set()
    refusal_retries = 0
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

        # Graceful tool-free wrap-up when budget is nearly exhausted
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

            # Guardrail 3: Reject refusals / "not mentioned" while budget remains
            snap_after = session.budget_snapshot()
            if (
                is_refusal_answer(extracted)
                and refusal_retries < max_refusal_retries
                and snap_after.model_calls_remaining > 2
                and snap_after.tool_calls_remaining > 0
                and snap_after.remaining_seconds > wrapup_time_threshold
            ):
                refusal_retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": f"{REFUSAL_REJECTION_PROMPT}\n{snap_after.to_prompt_note()}",
                    }
                )
                continue

            # Guardrail 4: Format-repair verbose or untagged answers
            return _maybe_repair_format(resp.content, extracted)

        for tc in resp.tool_calls:
            # Guardrail 2: Intercept duplicate search queries / doc reads without burning a tool call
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

            # Guardrail 1: Append live budget & opened-doc count after every tool result
            note = session.budget_snapshot().to_prompt_note()
            enriched_output = f"{tool_output}\n{note} [Opened docs: {len(opened_docs)}]"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": enriched_output,
                }
            )


def make_sas_b2_agent(
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "sas_b2_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_sas_b2_agent(
            session,
            question,
            tools=tools,
            context_id=context_id,
            trace_out=trace_out,
        )

    return _agent
