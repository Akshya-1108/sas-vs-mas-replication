"""
Inspect and categorize failure traces from a `*_traces.jsonl` run (Task B1).

Usage:
    .\.venv\Scripts\python.exe scripts\inspect_failures.py logs\s0_train_1x_traces.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def classify_trace(record: dict[str, Any]) -> list[str]:
    """Heuristically tag failure modes observed in a trace."""
    grade = record.get("grade") or {}
    em = float(grade.get("em", 0.0))
    f1 = float(grade.get("f1", 0.0))
    if em >= 1.0:
        return ["correct"]

    tags: list[str] = []
    status = record.get("status", "")
    pred = str(record.get("prediction") or "").strip()
    gold = str(record.get("gold_answer") or "").strip()
    messages = record.get("messages") or []
    supporting = set(record.get("supporting_doc_ids") or [])

    if status == "budget_exceeded":
        tags.append(f"budget_exceeded:{record.get('termination_reason')}")
    elif status == "error":
        tags.append(f"runtime_error:{record.get('termination_reason')}")

    if not pred:
        tags.append("empty_answer")
    elif any(
        phrase in pred.lower()
        for phrase in ("unknown", "not found", "cannot determine", "not mentioned", "unable to")
    ):
        tags.append("refusal_or_unknown")

    # Inspect assistant messages for format & tool usage
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    last_assistant = assistant_msgs[-1].get("content", "") if assistant_msgs else ""
    if last_assistant and not re.search(r"FINAL ANSWER:", last_assistant, re.IGNORECASE):
        tags.append("missing_final_answer_format")

    # Check if prediction is verbose (contains gold or high overlap, formatting/verbosity issue)
    if f1 >= 0.5 and em == 0.0:
        if len(pred.split()) > len(gold.split()) + 2:
            tags.append("verbose_answer_format")
        else:
            tags.append("near_miss_or_alias")

    # Check which documents were searched vs actually opened via read_document
    opened_docs: set[str] = set()
    search_queries: list[str] = []
    for m in assistant_msgs:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {}
            if name == "read_document" and "doc_id" in args:
                opened_docs.add(str(args["doc_id"]).strip())
            elif name == "search_corpus" and "query" in args:
                search_queries.append(str(args["query"]))

    missing_support = supporting - opened_docs
    if supporting and not opened_docs:
        tags.append("never_opened_document")
    elif missing_support:
        if int(record.get("model_calls", 0)) <= 6 and status == "completed":
            tags.append("early_stopping_missing_evidence")
        else:
            tags.append("retrieval_miss_missing_support_doc")
    elif supporting and not missing_support and em == 0.0 and f1 < 0.5:
        tags.append("reasoning_or_verification_error_with_evidence")

    return tags or ["other_wrong_answer"]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_failures.py <path_to_traces.jsonl>")
        sys.exit(1)

    path = Path(sys.argv[1])
    records = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    if not records:
        print("No records found.")
        return

    tag_counts: Counter[str] = Counter()
    failures: list[tuple[dict[str, Any], list[str]]] = []

    for r in records:
        tags = classify_trace(r)
        for tag in tags:
            tag_counts[tag] += 1
        if tags != ["correct"]:
            failures.append((r, tags))

    n = len(records)
    n_correct = tag_counts.get("correct", 0)
    mean_f1 = sum(float((r.get("grade") or {}).get("f1", 0.0)) for r in records) / n

    print(f"=== Trace Failure Analysis: {path.name} ===")
    print(f"Total tasks: {n} | Exact Match: {n_correct}/{n} ({100*n_correct/n:.1f}%) | Mean F1: {mean_f1:.3f}")
    print("\nFailure Mode Counts:")
    for tag, count in tag_counts.most_common():
        if tag != "correct":
            print(f"  - {tag}: {count}")

    print("\nDetailed Non-EM Cases:")
    for idx, (r, tags) in enumerate(failures, start=1):
        # Collect queries and opened docs for quick diagnosis
        queries: list[str] = []
        opened: list[str] = []
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments", "{}"))
                    except json.JSONDecodeError:
                        args = {}
                    if fn.get("name") == "search_corpus":
                        queries.append(str(args.get("query", "")))
                    elif fn.get("name") == "read_document":
                        opened.append(str(args.get("doc_id", "")))

        grade = r.get("grade") or {}
        print(f"\n[{idx}] id={r['task_id'][:8]} | type={r.get('type')} | EM={grade.get('em', 0):.0f} F1={grade.get('f1', 0):.2f} | calls={r.get('model_calls')} tools={r.get('tool_calls')} | tags={tags}")
        print(f"    Q: {r['question']}")
        print(f"    Gold: {r['gold_answer']!r} | Pred: {r.get('prediction')!r}")
        print(f"    Supporting docs: {r.get('supporting_doc_ids')} | Opened docs: {opened}")
        print(f"    Queries: {queries}")


if __name__ == "__main__":
    main()
