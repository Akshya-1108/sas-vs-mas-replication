"""
Task C2 — Independent-Attempts MAS with Evidence-Based Selector (`mas_attempts`).

Mirrors Section 4.2 & Appendix E.1 of the paper:
- Spawns `num_attempts` (2 at 2x, 4 at 4x) independent copies of our optimized
  SAS (`run_sas_final_agent`) in separate fresh contexts (`attempt_1`, `attempt_2`, ...),
  all drawing from the exact same task-wide `SharedBudget` via `spawn_subagent()`.
- Uses slight search-angle hints per attempt so separate contexts explore
  different retrieval paths even at temperature=0.0.
- When attempts disagree, invokes an Evidence-Based Selector (`context_id="selector"`)
  that receives each attempt's candidate answer, reasoning, AND retrieved document
  passages (not just final strings — Appendix E.1 Table 15 showed this is critical).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from agents.s0_baseline import extract_final_answer
from agents.sas_v3_continuation import is_refusal_answer_b4
from agents.sas_v4_final import SAS_FINAL_TOOLS, run_sas_final_agent
from benchmark.grader import normalize_answer
from harness.budget import BudgetExceededError, allocate_subagent_cap
from harness.runner import TaskSession

_ATTEMPT_ANGLE_HINTS = (
    "Search angle: Start from the most specific named entity or proper noun in the question.",
    "Search angle: Start from a DIFFERENT clue, secondary entity, event, or date in the question to cross-verify independently.",
    "Search angle: Focus on the comparison or exclusion constraint first and search for each candidate explicitly.",
    "Search angle: Use broader 2-3 word entity queries and inspect alternative documents you might otherwise miss.",
)

SELECTOR_SYSTEM_PROMPT = """You are an Evidence-Based Selector judging multiple independent research attempts on a factual multi-hop question.
You are given the original question, each attempt's proposed answer, and the actual document passages each attempt opened.

Rules:
1. Check EVERY constraint of the original question (exact answer type, multi-hop chain, and any "other than" / "aside from" exclusions) directly against the provided document passages.
2. Prefer the candidate directly proven by the opened passages—do NOT guess from memory if passages prove the answer.
3. If neither candidate's formatting is concise, extract ONLY the exact concise answer (1 to 6 words; entity name only for comparison questions, Yes/No for yes/no questions).
4. Output your final decision on the last line in the exact format:
FINAL ANSWER: <short exact answer>"""


@dataclass
class AttemptArtifact:
    """Output and retrieved evidence collected from one independent attempt."""

    attempt_id: str
    answer: str
    status: str  # "completed" | "budget_exceeded" | "error"
    opened_passages: list[dict[str, str]]
    final_reasoning: str


def _extract_attempt_evidence(
    attempt_id: str,
    answer: str,
    status: str,
    trace: list[dict[str, Any]],
    *,
    max_passages: int = 4,
    max_chars_per_passage: int = 900,
) -> AttemptArtifact:
    """Extract opened document passages and final reasoning from an attempt's trace."""
    passages: list[dict[str, str]] = []
    seen_doc_ids: set[str] = set()

    for msg in trace:
        if msg.get("role") != "tool":
            continue
        raw_content = str(msg.get("content") or "")
        # Strip trailing `[Budget remaining: ...]` line before JSON parsing
        json_part = raw_content.split("\n[Budget remaining:", 1)[0].strip()
        try:
            parsed = json.loads(json_part)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "doc_id" in parsed and "text" in parsed:
            did = str(parsed["doc_id"])
            if did in seen_doc_ids:
                continue
            seen_doc_ids.add(did)
            text = str(parsed["text"]).strip()
            if len(text) > max_chars_per_passage:
                text = text[:max_chars_per_passage] + "..."
            passages.append(
                {
                    "doc_id": did,
                    "title": str(parsed.get("title", "")).strip(),
                    "text": text,
                }
            )
            if len(passages) >= max_passages:
                break

    assistant_msgs = [m for m in trace if m.get("role") == "assistant" and m.get("content")]
    final_reasoning = str(assistant_msgs[-1]["content"]).strip() if assistant_msgs else ""
    if len(final_reasoning) > 500:
        final_reasoning = final_reasoning[-500:]

    return AttemptArtifact(
        attempt_id=attempt_id,
        answer=answer,
        status=status,
        opened_passages=passages,
        final_reasoning=final_reasoning,
    )


def _format_selector_prompt(question: str, attempts: Sequence[AttemptArtifact]) -> str:
    lines = [f"Question: {question}", ""]
    for idx, att in enumerate(attempts, start=1):
        lines.append(f"=== Attempt {idx} ({att.attempt_id}, status={att.status}) ===")
        lines.append(f"Proposed Answer: {att.answer!r}")
        if att.final_reasoning:
            lines.append(f"Reasoning: {att.final_reasoning}")
        if att.opened_passages:
            lines.append("Opened Passages:")
            for p in att.opened_passages:
                header = f"[{p['doc_id']} - {p['title']}]" if p["title"] else f"[{p['doc_id']}]"
                lines.append(f"  {header}: {p['text']}")
        else:
            lines.append("Opened Passages: (none)")
        lines.append("")
    lines.append(
        "Compare the attempts against the opened passages and output ONLY:\n"
        "FINAL ANSWER: <short exact answer>"
    )
    return "\n".join(lines)


def run_mas_attempts_agent(
    session: TaskSession,
    question: str,
    *,
    num_attempts: int = 2,
    tools: Sequence[dict[str, Any]] = SAS_FINAL_TOOLS,
    max_audit_rounds_per_attempt: int = 1,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """
    Execute Independent-Attempts MAS under the task's shared `SharedBudget`.

    Each attempt runs in a fresh isolated context (`attempt_1`, `attempt_2`, ...)
    with a fair slice of the shared budget while reserving calls for `selector`.
    """
    if num_attempts < 2:
        raise ValueError("Independent-Attempts MAS requires num_attempts >= 2")

    # Reserve 2 model calls for the Evidence-Based Selector
    cap = allocate_subagent_cap(
        session.root_budget,
        num_subagents=num_attempts,
        reserve_model_calls=2,
        reserve_tool_calls=0,
        reserve_seconds=20.0,
    )

    attempts: list[AttemptArtifact] = []
    all_traces: list[dict[str, Any]] = []

    for i in range(num_attempts):
        attempt_id = f"attempt_{i + 1}"
        angle_hint = _ATTEMPT_ANGLE_HINTS[i % len(_ATTEMPT_ANGLE_HINTS)]
        attempt_question = f"{question}\n\n({angle_hint})"

        sub_session = session.spawn_subagent(attempt_id, cap=cap)
        attempt_trace: list[dict[str, Any]] = []
        status = "completed"
        answer = ""
        try:
            answer = run_sas_final_agent(
                sub_session,
                attempt_question,
                tools=tools,
                context_id=attempt_id,
                max_audit_rounds=max_audit_rounds_per_attempt,
                trace_out=attempt_trace,
            )
        except BudgetExceededError:
            status = "budget_exceeded"
            # Recover last assistant answer if any before cap was hit
            assistant_msgs = [m for m in attempt_trace if m.get("role") == "assistant" and m.get("content")]
            if assistant_msgs:
                answer = extract_final_answer(str(assistant_msgs[-1]["content"]))

        artifact = _extract_attempt_evidence(attempt_id, answer, status, attempt_trace)
        attempts.append(artifact)
        all_traces.append(
            {
                "role": "system",
                "content": f"[{attempt_id}] status={status} answer={answer!r} docs={[p['doc_id'] for p in artifact.opened_passages]}",
            }
        )

    # Check if all attempts produced the exact same valid non-refusal answer
    valid_answers = [a.answer for a in attempts if a.answer and not is_refusal_answer_b4(a.answer)]
    normalized_valid = [normalize_answer(a) for a in valid_answers]

    if len(valid_answers) == num_attempts and len(set(normalized_valid)) == 1:
        chosen = valid_answers[0]
        if trace_out is not None:
            trace_out.clear()
            trace_out.extend(all_traces)
            trace_out.append({"role": "assistant", "content": f"[consensus] FINAL ANSWER: {chosen}"})
        return chosen

    # Otherwise, run the Evidence-Based Selector in its own fresh context
    snap = session.budget_snapshot()
    if snap.model_calls_remaining >= 1 and snap.remaining_seconds > 5.0:
        selector_session = session.spawn_subagent("selector")
        selector_messages = [
            {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": _format_selector_prompt(question, attempts)},
        ]
        sel_resp = selector_session.chat_completion(
            context_id="selector",
            messages=selector_messages,
            tools=None,
        )
        chosen = extract_final_answer(sel_resp.content)
        if trace_out is not None:
            trace_out.clear()
            trace_out.extend(all_traces)
            trace_out.extend(selector_messages)
            trace_out.append(sel_resp.to_assistant_message())
        if chosen and not is_refusal_answer_b4(chosen):
            return chosen

    # Fallback if selector had no budget or returned empty
    fallback = valid_answers[0] if valid_answers else (attempts[0].answer if attempts else "")
    if trace_out is not None:
        trace_out.clear()
        trace_out.extend(all_traces)
    return fallback


def make_mas_attempts_agent(
    question: str,
    *,
    num_attempts: int = 2,
    tools: Sequence[dict[str, Any]] = SAS_FINAL_TOOLS,
    max_audit_rounds_per_attempt: int = 1,
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_mas_attempts_agent(
            session,
            question,
            num_attempts=num_attempts,
            tools=tools,
            max_audit_rounds_per_attempt=max_audit_rounds_per_attempt,
            trace_out=trace_out,
        )

    return _agent
