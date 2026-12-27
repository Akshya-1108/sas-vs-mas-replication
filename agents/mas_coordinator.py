"""
Task C3 — Communicating Coordinator–Worker MAS (`mas_coord`).

Mirrors the Parallel-Research / Communicating MAS in Section 4.2 & Appendix C.5:
1. Coordinator (`context_id="coordinator"`, tool-free) decomposes the multi-hop
   question into 2 distinct sub-questions with short keyword search hints.
2. Parallel Researcher subagents (`researcher_1`, `researcher_2`) investigate
   their assigned sub-questions in fresh isolated contexts under fair slices of
   the shared task budget (`spawn_subagent` + `allocate_subagent_cap`), returning
   concise evidence-backed handoff reports.
3. Coordinator reviews the digest of all reports:
   - If every constraint of the question is verified, outputs the concise final answer.
   - Otherwise, dispatches a Round-2 follow-up researcher (`researcher_round2`)
     in a fresh context to verify a Hop-2 bridge entity or resolve disagreement,
     then synthesizes the final answer.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from agents.s0_baseline import extract_final_answer
from agents.sas_v1_guardrails import _normalize_query
from agents.sas_v3_continuation import is_refusal_answer_b4
from benchmark.tools import TOOL_SCHEMAS
from harness.budget import BudgetExceededError, allocate_subagent_cap
from harness.runner import TaskSession

COORDINATOR_PLAN_PROMPT = """You are a research Coordinator planning a multi-hop investigation for 2 parallel Researcher subagents.
You do NOT have search tools yourself; your job is to decompose the question into 2 complementary, non-overlapping sub-tasks.

Output ONLY a valid JSON object in this exact schema (no markdown fences, no extra prose):
{
  "subtasks": [
    {"sub_question": "<first distinct angle, entity, or hop to investigate>", "sample_query": "<2-5 short keywords>"},
    {"sub_question": "<second distinct angle, comparison entity, or supporting constraint>", "sample_query": "<2-5 short keywords>"}
  ]
}"""

RESEARCHER_SYSTEM_PROMPT = """You are a focused Researcher subagent working on ONE assigned sub-question for a Coordinator.
You have `search_corpus` (short 2-6 word BM25 queries) and `read_document` (read full text by doc_id).

Rules:
1. Search with short keyword or named-entity queries, then ALWAYS call `read_document` on promising doc_ids.
2. Extract exact facts, bridge entities (people, ships, teams, places, dates, titles), and cite every `doc_id` you opened.
3. Do NOT repeat identical queries or re-read the same doc_id.
4. When you have gathered the relevant facts (or budget is nearly spent), write a concise handoff report (<= 150 words) listing:
   - Key findings with `doc_id` citations
   - Any bridge entity that needs a Hop-2 lookup
   - Proposed answer to your sub-question."""

COORDINATOR_REVIEW_PROMPT = """You are the Coordinator reviewing Researcher handoff reports for the original question.
Check EVERY constraint of the original question (exact target answer type, multi-hop chain, and any "other than" / "aside from" exclusions) against the reported findings and opened passages.

Respond ONLY with a valid JSON object (no markdown fences):
- If a candidate answer is directly verified on ALL constraints by opened documents:
  {"done": true, "final_answer": "<concise exact answer, 1-6 words, entity name only>"}
- If a Hop-2 bridge entity still needs to be searched, or a constraint is unverified/contradicted:
  {"done": false, "followup_sub_question": "<exact Hop-2 lookup or verification task>", "sample_query": "<2-5 short keywords>"}"""

COORDINATOR_SYNTHESIS_PROMPT = """You are the Coordinator writing the final verified answer based on ALL Round-1 and Round-2 researcher reports and opened passages.
Rules:
1. Verify every constraint of the original question against the evidence.
2. Output ONLY a concise exact answer (1 to 6 words — entity name only for comparison questions, Yes/No for yes/no questions; NEVER output 'Unknown' or 'UNVERIFIED').
3. End with the exact line:
FINAL ANSWER: <short exact answer>"""

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class ResearcherReport:
    """Handoff artifact returned by a Researcher subagent to the Coordinator."""

    researcher_id: str
    sub_question: str
    report_text: str
    opened_passages: list[dict[str, str]]
    status: str


def _parse_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object from model output, or return None."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _parse_plan_subtasks(plan_text: str, question: str, num_researchers: int = 2) -> list[dict[str, str]]:
    """Parse Coordinator JSON plan with a deterministic fallback if malformed."""
    parsed = _parse_json_object(plan_text)
    subtasks: list[dict[str, str]] = []
    if parsed and isinstance(parsed.get("subtasks"), list):
        for item in parsed["subtasks"]:
            if isinstance(item, dict) and item.get("sub_question"):
                subtasks.append(
                    {
                        "sub_question": str(item["sub_question"]).strip(),
                        "sample_query": str(item.get("sample_query", "")).strip(),
                    }
                )
    if len(subtasks) >= num_researchers:
        return subtasks[:num_researchers]

    # Deterministic fallback so malformed coordinator JSON never crashes the run (Task C5)
    fallback = [
        {
            "sub_question": f"Identify the main bridge entity and primary facts for: {question}",
            "sample_query": "",
        },
        {
            "sub_question": f"Verify all secondary constraints, comparisons, or dates for: {question}",
            "sample_query": "",
        },
    ]
    while len(subtasks) < num_researchers:
        subtasks.append(fallback[len(subtasks) % len(fallback)])
    return subtasks[:num_researchers]


def _run_researcher(
    *,
    session: TaskSession,
    researcher_id: str,
    original_question: str,
    sub_question: str,
    sample_query: str,
    tools: Sequence[dict[str, Any]],
    prior_digest: str = "",
) -> ResearcherReport:
    """Run one Researcher subagent inside its own isolated context."""
    user_prompt_parts = [
        f"Original Question: {original_question}",
        f"Your Assigned Sub-Question: {sub_question}",
    ]
    if sample_query:
        user_prompt_parts.append(f"Suggested starting keyword query: {sample_query}")
    if prior_digest:
        user_prompt_parts.append(f"\nDigest of Round-1 Findings:\n{prior_digest}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_prompt_parts)},
    ]

    seen_queries: set[str] = set()
    opened_docs: set[str] = set()
    opened_passages: list[dict[str, str]] = []
    status = "completed"
    report_text = ""

    try:
        while True:
            snap = session.budget_snapshot()
            if (
                snap.model_calls_remaining <= 1
                or snap.tool_calls_remaining <= 0
                or snap.remaining_seconds <= 8.0
            ):
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your subagent budget is almost spent. Do not call more tools. "
                            "Write your concise handoff report now with all findings and doc_ids."
                        ),
                    }
                )
                resp = session.chat_completion(
                    context_id=researcher_id,
                    messages=messages,
                    tools=None,
                )
                report_text = (resp.content or "").strip()
                break

            resp = session.chat_completion(
                context_id=researcher_id,
                messages=messages,
                tools=tools,
            )
            messages.append(resp.to_assistant_message())

            if not resp.tool_calls:
                report_text = (resp.content or "").strip()
                break

            for tc in resp.tool_calls:
                if tc.name == "search_corpus":
                    q_norm = _normalize_query(str(tc.arguments.get("query", "")))
                    if q_norm and q_norm in seen_queries:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": '{"notice": "Duplicate query blocked; try different keywords."}',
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
                                "content": f'{{"notice": "Already read {did}."}}',
                            }
                        )
                        continue

                if session.budget_snapshot().tool_calls_remaining <= 0:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": '{"error": "Tool budget exhausted."}',
                        }
                    )
                    break

                tool_out = session.execute_tool(
                    context_id=researcher_id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                )
                if tc.name == "read_document":
                    did = str(tc.arguments.get("doc_id", "")).strip()
                    if did:
                        opened_docs.add(did)
                    try:
                        parsed = json.loads(tool_out)
                        if isinstance(parsed, dict) and "text" in parsed:
                            txt = str(parsed["text"]).strip()
                            if len(txt) > 700:
                                txt = txt[:700] + "..."
                            opened_passages.append(
                                {
                                    "doc_id": str(parsed.get("doc_id", did)),
                                    "title": str(parsed.get("title", "")).strip(),
                                    "text": txt,
                                }
                            )
                    except json.JSONDecodeError:
                        pass

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"{tool_out}\n{session.budget_snapshot().to_prompt_note()}",
                    }
                )
    except BudgetExceededError:
        status = "budget_exceeded"
        assistant_msgs = [m for m in messages if m.get("role") == "assistant" and m.get("content")]
        if assistant_msgs:
            report_text = str(assistant_msgs[-1]["content"]).strip()

    return ResearcherReport(
        researcher_id=researcher_id,
        sub_question=sub_question,
        report_text=report_text or "(no report produced)",
        opened_passages=opened_passages[:3],
        status=status,
    )


def _format_reports_digest(reports: Sequence[ResearcherReport]) -> str:
    lines: list[str] = []
    for rep in reports:
        lines.append(f"=== {rep.researcher_id} (status={rep.status}) ===")
        lines.append(f"Sub-question: {rep.sub_question}")
        lines.append(f"Report: {rep.report_text}")
        if rep.opened_passages:
            lines.append("Opened Passages:")
            for p in rep.opened_passages:
                hdr = f"[{p['doc_id']} - {p['title']}]" if p["title"] else f"[{p['doc_id']}]"
                lines.append(f"  {hdr}: {p['text']}")
        lines.append("")
    return "\n".join(lines)


def run_mas_coord_agent(
    session: TaskSession,
    question: str,
    *,
    num_researchers: int = 2,
    parallel: bool = True,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """Execute the Communicating Coordinator–Worker MAS under the shared task budget."""
    coord_session = session.spawn_subagent("coordinator")
    coord_messages: list[dict[str, Any]] = [
        {"role": "system", "content": COORDINATOR_PLAN_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]

    # Phase 1: Coordinator decomposes the question
    plan_resp = coord_session.chat_completion(
        context_id="coordinator",
        messages=coord_messages,
        tools=None,
    )
    subtasks = _parse_plan_subtasks(plan_resp.content, question, num_researchers=num_researchers)

    # Phase 2: Dispatch parallel (or sequential) researchers under fair shared-budget slices
    # Reserve 8 model calls for Round-2 follow-up + Coordinator review/synthesis
    round1_cap = allocate_subagent_cap(
        session.root_budget,
        num_subagents=num_researchers,
        reserve_model_calls=min(8, max(3, session.root_budget.config.max_model_calls // 4)),
        reserve_tool_calls=min(8, max(2, session.root_budget.config.max_tool_calls // 5)),
        reserve_seconds=25.0,
    )

    def _dispatch_one(idx: int, task_spec: dict[str, str]) -> ResearcherReport:
        rid = f"researcher_{idx + 1}"
        sub_sess = session.spawn_subagent(rid, cap=round1_cap)
        return _run_researcher(
            session=sub_sess,
            researcher_id=rid,
            original_question=question,
            sub_question=task_spec["sub_question"],
            sample_query=task_spec.get("sample_query", ""),
            tools=tools,
        )

    reports: list[ResearcherReport]
    if parallel and num_researchers > 1:
        with ThreadPoolExecutor(max_workers=num_researchers) as pool:
            futs = [pool.submit(_dispatch_one, i, st) for i, st in enumerate(subtasks)]
            reports = [f.result() for f in futs]
    else:
        reports = [_dispatch_one(i, st) for i, st in enumerate(subtasks)]

    digest = _format_reports_digest(reports)

    # Phase 3: Coordinator reviews reports & decides whether to finalize or run Round-2 Hop-2
    review_messages = [
        {"role": "system", "content": COORDINATOR_REVIEW_PROMPT},
        {"role": "user", "content": f"Original Question: {question}\n\n{digest}"},
    ]
    review_resp = coord_session.chat_completion(
        context_id="coordinator",
        messages=review_messages,
        tools=None,
    )
    decision = _parse_json_object(review_resp.content) or {}

    if trace_out is not None:
        trace_out.clear()
        trace_out.append({"role": "system", "content": f"[plan] {json.dumps(subtasks)}"})
        trace_out.append({"role": "system", "content": f"[round1_digest]\n{digest}"})
        trace_out.append({"role": "assistant", "content": f"[coord_review] {review_resp.content}"})

    if decision.get("done") is True:
        candidate = str(decision.get("final_answer") or "").strip()
        if candidate and not is_refusal_answer_b4(candidate):
            return extract_final_answer(f"FINAL ANSWER: {candidate}")

    # Phase 4 (optional): Round-2 follow-up researcher in a fresh context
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
        r2_sess = session.spawn_subagent("researcher_round2", cap=r2_cap)
        r2_report = _run_researcher(
            session=r2_sess,
            researcher_id="researcher_round2",
            original_question=question,
            sub_question=followup_q,
            sample_query=followup_query,
            tools=tools,
            prior_digest=digest,
        )
        reports.append(r2_report)
        digest = _format_reports_digest(reports)
        if trace_out is not None:
            trace_out.append({"role": "system", "content": f"[round2_report]\n{r2_report.report_text}"})

    # Phase 5: Coordinator final synthesis
    synth_messages = [
        {"role": "system", "content": COORDINATOR_SYNTHESIS_PROMPT},
        {"role": "user", "content": f"Original Question: {question}\n\n{digest}"},
    ]
    synth_resp = coord_session.chat_completion(
        context_id="coordinator",
        messages=synth_messages,
        tools=None,
    )
    if trace_out is not None:
        trace_out.append(synth_resp.to_assistant_message())
    return extract_final_answer(synth_resp.content)


def make_mas_coord_agent(
    question: str,
    *,
    num_researchers: int = 2,
    parallel: bool = True,
    tools: Sequence[dict[str, Any]] = TOOL_SCHEMAS,
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_mas_coord_agent(
            session,
            question,
            num_researchers=num_researchers,
            parallel=parallel,
            tools=tools,
            trace_out=trace_out,
        )

    return _agent
