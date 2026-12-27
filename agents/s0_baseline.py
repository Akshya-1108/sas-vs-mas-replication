"""
Starting Single-Agent System (S0) baseline.

Mirrors the BrowseComp-Plus S0 baseline in Appendix A.4 of the paper:
- Runs in one persistent context (`context_id="s0_main"`) with `search_corpus`
  and `read_document`.
- Uses the paper's 3-step research instruction.
- Once <= 2 model calls, 0 tool calls, or little time remains, runs a final
  tool-free model call requesting the final answer.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from benchmark.tools import TOOL_SCHEMAS
from harness.runner import TaskSession

S0_SYSTEM_PROMPT = """You are a research assistant answering a factual question using a document corpus.
You have two tools: `search_corpus` (keyword/BM25 search) and `read_document` (read full text by doc_id).

Follow this procedure:
1. Break the question into its constraints. Start from the most distinctive one to find candidates.
2. For each candidate, verify the remaining constraints against the documents themselves. Do not rely on memory for facts you can check.
3. Keep going until one candidate satisfies every constraint, or until the budget is nearly spent.

When you are ready to answer, output your concise final answer on the last line in the exact format:
FINAL ANSWER: <short exact answer>"""

FINAL_WRAPUP_PROMPT = (
    "Your research budget is nearly exhausted. Do not call any more tools. "
    "Based on the evidence you have gathered so far, provide your best concise answer "
    "in the exact format:\nFINAL ANSWER: <short exact answer>"
)

_FINAL_ANSWER_RE = re.compile(r"FINAL ANSWER:\s*(.+)", re.IGNORECASE)


def extract_final_answer(text: str) -> str:
    """Extract the concise answer following `FINAL ANSWER:`, falling back to last non-empty line."""
    if not text:
        return ""
    matches = _FINAL_ANSWER_RE.findall(text)
    if matches:
        answer = matches[-1].strip()
    else:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        answer = lines[-1] if lines else ""
    # Strip surrounding markdown bold/quotes/trailing period that hurt EM
    answer = answer.strip().strip("*`")
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in ('"', "'"):
        answer = answer[1:-1].strip()
    return answer


def run_s0_agent(
    session: TaskSession,
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "s0_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """
    Execute the S0 baseline agent on `question` inside one persistent context.
    If `trace_out` is provided, it is populated in-place with the conversation messages.
    """
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.extend(
        [
            {"role": "system", "content": S0_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )

    # Wrap-up time threshold: 15% of task timeout capped at 30s
    wrapup_time_threshold = min(30.0, session.budget.config.timeout_seconds * 0.15)

    while True:
        snap = session.budget_snapshot()

        # Appendix A.4 wrap-up rule: force a tool-free final answer when budget is nearly spent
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
            return extract_final_answer(resp.content)

        resp = session.chat_completion(
            context_id=context_id,
            messages=messages,
            tools=tools,
        )
        messages.append(resp.to_assistant_message())

        if not resp.tool_calls:
            return extract_final_answer(resp.content)

        for tc in resp.tool_calls:
            # Stop executing further tools if tool budget is exhausted mid-turn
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
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )


def make_s0_agent(
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    context_id: str = "s0_main",
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_s0_agent(
            session,
            question,
            tools=tools,
            context_id=context_id,
            trace_out=trace_out,
        )

    return _agent
