"""
Tasks B5 + B6 — Final Optimized SAS with External Evidence Notebook & In-Place
Context Compaction (`sas_final`).

Combines every SAS optimization technique from the paper into ONE persistent
context (`context_id="sas_final_main"`):
- Task B2: Budget visibility, query/doc deduplication, refusal gate, format repair.
- Task B3: Multi-hop constraint decomposition, target-type & exclusion checks,
  `Confidence: 0-100%` scoring, concise entity-only comparison answers.
- Task B4: Multi-round Continuation Audit loop (scales cleanly across 1x/2x/4x).
- Task B5: Host-rendered `EvidenceNotebook` (`record_note` tool + opened-doc index)
  persisted outside raw chat turns (Section 5.2, WideSearch Notebook SAS).
- Task B6: In-place context compaction (Section 4.2 & Appendix A.3) that
  summarizes older tool turns once prompt tokens cross `compaction_token_threshold`
  while preserving the system prompt, original question, `EvidenceNotebook`, and
  most recent turns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from agents.s0_baseline import extract_final_answer
from agents.sas_v1_guardrails import (
    FORMAT_REPAIR_PROMPT,
    REFUSAL_REJECTION_PROMPT,
    _normalize_query,
    needs_format_repair,
)
from agents.sas_v2_verify import extract_confidence
from agents.sas_v3_continuation import (
    B4_WRAPUP_PROMPT,
    _build_continuation_audit_prompt,
    is_refusal_answer_b4,
)
from benchmark.tools import TOOL_SCHEMAS
from harness.runner import TaskSession

RECORD_NOTE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "record_note",
        "description": (
            "Save a verified fact, bridge entity, or constraint check into your persistent "
            "Evidence Notebook so it is never lost if earlier turns are compacted."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Short label for the fact (e.g., 'hop1_bridge_entity', 'birthplace').",
                },
                "fact": {
                    "type": "string",
                    "description": "Concise verified fact extracted from an opened document.",
                },
                "doc_id": {
                    "type": "string",
                    "description": "The doc_id that proves this fact (e.g., 'doc_0163').",
                },
            },
            "required": ["key", "fact", "doc_id"],
        },
    },
}

SAS_FINAL_TOOLS: list[dict[str, Any]] = [*TOOL_SCHEMAS, RECORD_NOTE_TOOL_SCHEMA]

SAS_FINAL_SYSTEM_PROMPT = """You are a meticulous multi-hop research assistant answering a factual question using a document corpus.
You have three tools:
- `search_corpus`: BM25 keyword search (use SHORT 2-6 word keyword or named-entity queries).
- `read_document`: Read the full text of a document by `doc_id`.
- `record_note`: Save verified facts and bridge entities to your persistent Evidence Notebook.

Follow this workflow:
1. Decompose the question into EVERY constraint, including exact target answer type (person, birthplace, part of country, former name, number, yes/no, etc.) and any exclusions ("other than X", "aside from Y").
2. Chain multi-hop lookups: when Document 1 reveals a bridge entity (person, ship, group, province, conference, work), save it with `record_note` if helpful and immediately run a NEW `search_corpus` query for that bridge entity and call `read_document` on Document 2.
3. Never rely on snippets or memory alone, and NEVER answer "unknown", "not mentioned", or "UNVERIFIED" while research budget remains.
4. Keep final answers strictly concise (1 to 6 words — ONLY the exact entity/value):
   - For "Which X ..." comparison questions, output ONLY the winning entity name (e.g. `Gulangyu`, NOT `Gulangyu is larger.`).
   - For yes/no questions, output ONLY `Yes` or `No`.
5. When every constraint is directly verified against opened documents, end with the exact two lines:
Confidence: <0-100>%
FINAL ANSWER: <short exact answer>"""

COMPACTION_SUMMARY_PROMPT = (
    "Your conversation context is growing long. Write a compact, factual working summary "
    "(at most 180 words) covering:\n"
    "1. Key bridge entities and facts already verified (with doc_ids).\n"
    "2. Dead-end searches not to repeat.\n"
    "3. What exact constraint or hop still needs to be verified next.\n"
    "Do not call any tools."
)


@dataclass
class EvidenceNotebook:
    """Host-rendered external memory that survives context compaction (Task B5)."""

    opened_docs: dict[str, str] = field(default_factory=dict)  # doc_id -> title
    notes: list[dict[str, str]] = field(default_factory=list)
    compaction_count: int = 0

    def register_opened_doc(self, doc_id: str, raw_tool_output: str) -> None:
        title = ""
        try:
            parsed = json.loads(raw_tool_output)
            if isinstance(parsed, dict):
                title = str(parsed.get("title", "")).strip()
        except json.JSONDecodeError:
            pass
        self.opened_docs[doc_id] = title or self.opened_docs.get(doc_id, "")

    def add_note(self, key: str, fact: str, doc_id: str) -> dict[str, Any]:
        entry = {
            "key": key.strip(),
            "fact": fact.strip(),
            "doc_id": doc_id.strip(),
        }
        # Update existing key in-place to keep notebook compact
        for existing in self.notes:
            if existing["key"].lower() == entry["key"].lower():
                existing["fact"] = entry["fact"]
                existing["doc_id"] = entry["doc_id"]
                return {"status": "updated", "total_notes": len(self.notes)}
        self.notes.append(entry)
        return {"status": "saved", "total_notes": len(self.notes)}

    def render(self) -> str:
        lines = ["[EVIDENCE NOTEBOOK]"]
        if self.opened_docs:
            doc_items = [
                f"{did} ({title})" if title else did
                for did, title in sorted(self.opened_docs.items())
            ]
            lines.append("Opened docs: " + ", ".join(doc_items))
        else:
            lines.append("Opened docs: NONE")

        if self.notes:
            lines.append("Saved notes:")
            for n in self.notes:
                lines.append(f"- {n['key']}: {n['fact']} [source: {n['doc_id']}]")
        else:
            lines.append("Saved notes: (none yet)")
        return "\n".join(lines)


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Fast heuristic token estimator (~4 chars/token) used alongside reported input_tokens."""
    total_chars = 0
    for m in messages:
        total_chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            total_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total_chars // 4


def compact_context_in_place(
    *,
    session: TaskSession,
    context_id: str,
    messages: list[dict[str, Any]],
    notebook: EvidenceNotebook,
    keep_recent: int = 4,
) -> bool:
    """
    Task B6 — In-place context compaction.

    Preserves `messages[:2]` (system prompt + original user question) and the
    most recent `keep_recent` messages, replacing older middle turns with a
    concise LLM summary + the full host-rendered `EvidenceNotebook`.
    Returns True if compaction was performed.
    """
    if len(messages) <= 2 + keep_recent:
        return False

    snap = session.budget_snapshot()
    if snap.model_calls_remaining <= 3 or snap.remaining_seconds <= 15.0:
        return False

    # Build a safe split point so we never orphan a `tool` message without its preceding `assistant`
    split_idx = len(messages) - keep_recent
    while split_idx > 2 and messages[split_idx].get("role") == "tool":
        split_idx -= 1
    if split_idx <= 2:
        return False

    prefix = messages[:2]
    middle = messages[2:split_idx]
    recent = messages[split_idx:]

    summary_messages = [*prefix, *middle, {"role": "user", "content": COMPACTION_SUMMARY_PROMPT}]
    summary_resp = session.chat_completion(
        context_id=context_id,
        messages=summary_messages,
        tools=None,
    )
    summary_text = (summary_resp.content or "").strip()
    notebook.compaction_count += 1

    compacted_block = (
        f"[COMPACTED EARLIER TURNS (#{notebook.compaction_count})]\n"
        f"{summary_text}\n\n"
        f"{notebook.render()}"
    )

    messages[:] = [
        *prefix,
        {"role": "user", "content": compacted_block},
        *recent,
    ]
    return True


def run_sas_final_agent(
    session: TaskSession,
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = SAS_FINAL_TOOLS,
    context_id: str = "sas_final_main",
    max_audit_rounds: int = 3,
    confidence_threshold: int = 70,
    max_refusal_retries: int = 2,
    compaction_token_threshold: int = 6000,
    trace_out: list[dict[str, Any]] | None = None,
) -> str:
    """Execute the full B2+B3+B4+B5+B6 SAS in ONE persistent context."""
    messages: list[dict[str, Any]] = trace_out if trace_out is not None else []
    messages.clear()
    messages.extend(
        [
            {"role": "system", "content": SAS_FINAL_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    )

    notebook = EvidenceNotebook()
    max_calls = session.budget.config.max_model_calls
    wrapup_time_threshold = min(30.0, session.budget.config.timeout_seconds * 0.15)
    seen_queries: set[str] = set()
    refusal_retries = 0
    audit_rounds_used = 0
    format_repaired = False
    last_input_tokens = 0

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

        # Task B6: Trigger in-place compaction if prompt size crosses threshold
        est_tokens = max(last_input_tokens, estimate_messages_tokens(messages))
        if est_tokens >= compaction_token_threshold:
            if compact_context_in_place(
                session=session,
                context_id=context_id,
                messages=messages,
                notebook=notebook,
            ):
                last_input_tokens = estimate_messages_tokens(messages)
                snap = session.budget_snapshot()

        near_limit = (
            snap.model_calls_remaining <= 2
            or snap.tool_calls_remaining <= 0
            or snap.remaining_seconds <= wrapup_time_threshold
        )

        if near_limit:
            messages.append(
                {
                    "role": "user",
                    "content": f"{notebook.render()}\n\n{B4_WRAPUP_PROMPT}",
                }
            )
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
        last_input_tokens = resp.input_tokens or estimate_messages_tokens(messages)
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

            if (
                is_refusal_answer_b4(extracted)
                and refusal_retries < max_refusal_retries
                and has_search_headroom
            ):
                refusal_retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{notebook.render()}\n\n"
                            f"{REFUSAL_REJECTION_PROMPT}\n{snap_after.to_prompt_note()}"
                        ),
                    }
                )
                continue

            opened_set = set(notebook.opened_docs.keys())
            low_confidence = confidence is None or confidence <= confidence_threshold
            under_explored = (
                len(opened_set) < 2
                and snap_after.model_calls_used < max(4, int(0.6 * max_calls))
            )
            should_audit = audit_rounds_used == 0 or low_confidence or under_explored

            if should_audit and audit_rounds_used < max_audit_rounds and has_search_headroom:
                audit_rounds_used += 1
                audit_prompt = _build_continuation_audit_prompt(
                    round_num=audit_rounds_used,
                    max_rounds=max_audit_rounds,
                    draft_answer=extracted,
                    confidence=confidence,
                    opened_docs=opened_set,
                    budget_note=snap_after.to_prompt_note(),
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"{notebook.render()}\n\n{audit_prompt}",
                    }
                )
                continue

            return _maybe_repair_format(resp.content, extracted)

        for tc in resp.tool_calls:
            # Task B5: Host-handled `record_note` tool (external notebook, zero corpus cost)
            if tc.name == "record_note":
                res = notebook.add_note(
                    key=str(tc.arguments.get("key", "note")),
                    fact=str(tc.arguments.get("fact", "")),
                    doc_id=str(tc.arguments.get("doc_id", "")),
                )
                note = session.budget_snapshot().to_prompt_note()
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": f"{json.dumps(res)}\n{note}",
                    }
                )
                continue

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
                if doc_id and doc_id in notebook.opened_docs:
                    note = session.budget_snapshot().to_prompt_note()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(
                                {
                                    "notice": (
                                        f"Duplicate read blocked: you already read {doc_id} earlier. "
                                        "Check your Evidence Notebook or search for the next hop."
                                    ),
                                    "budget": note,
                                }
                            ),
                        }
                    )
                    continue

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
            if tc.name == "read_document":
                doc_id = str(tc.arguments.get("doc_id", "")).strip()
                if doc_id:
                    notebook.register_opened_doc(doc_id, tool_output)

            note = session.budget_snapshot().to_prompt_note()
            enriched_output = f"{tool_output}\n{note} [Opened docs: {len(notebook.opened_docs)}]"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": enriched_output,
                }
            )


def make_sas_final_agent(
    question: str,
    *,
    tools: Sequence[dict[str, Any]] = SAS_FINAL_TOOLS,
    context_id: str = "sas_final_main",
    max_audit_rounds: int = 3,
    confidence_threshold: int = 70,
    compaction_token_threshold: int = 6000,
    trace_out: list[dict[str, Any]] | None = None,
) -> Callable[[TaskSession], str]:
    """Factory returning an `agent_fn(session) -> answer` for `SharedExecutionHarness.run_task`."""

    def _agent(session: TaskSession) -> str:
        return run_sas_final_agent(
            session,
            question,
            tools=tools,
            context_id=context_id,
            max_audit_rounds=max_audit_rounds,
            confidence_threshold=confidence_threshold,
            compaction_token_threshold=compaction_token_threshold,
            trace_out=trace_out,
        )

    return _agent
