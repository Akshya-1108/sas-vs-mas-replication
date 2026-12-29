"""
Run an agent (starting with S0 baseline) on a dataset split via SharedExecutionHarness.

Usage examples:
    .\.venv\Scripts\python.exe scripts\run_eval.py --agent s0 --split val
    .\.venv\Scripts\python.exe scripts\run_eval.py --agent s0 --split val --limit 3 --shadow-pricing
    .\.venv\Scripts\python.exe scripts\run_eval.py --agent s0 --split test --budget 1x --output logs\s0_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.mas_attempts import make_mas_attempts_agent
from agents.mas_coordinator import make_mas_coord_agent
from agents.mas_one_context import make_mas_one_context_agent
from agents.s0_baseline import make_s0_agent
from agents.sas_v1_guardrails import make_sas_b2_agent
from agents.sas_v2_verify import make_sas_b3_agent
from agents.sas_v3_continuation import make_sas_b4_agent
from agents.sas_v4_final import make_sas_final_agent
from benchmark.grader import grade_answer
from benchmark.tools import DATA_DIR, CorpusEnvironment
from harness import (
    BudgetConfig,
    ModelConfig,
    OllamaClient,
    SharedExecutionHarness,
    summarize_telemetry_jsonl,
)


def load_split(split: str) -> list[dict]:
    path = DATA_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_budget(tier: str) -> BudgetConfig:
    if tier == "1x":
        return BudgetConfig.tier_1x()
    if tier == "2x":
        return BudgetConfig.tier_2x()
    if tier == "4x":
        return BudgetConfig.tier_4x()
    raise ValueError(f"Unknown budget tier: {tier}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAS/MAS agents through SharedExecutionHarness.")
    parser.add_argument(
        "--agent",
        default="s0",
        choices=[
            "s0",
            "sas_b2",
            "sas_b3",
            "sas_b4",
            "sas_final",
            "mas_attempts",
            "mas_coord",
            "mas_one_context",
        ],
        help="Agent to evaluate.",
    )
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--budget", default="1x", choices=["1x", "2x", "4x"], help="Shared budget tier.")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama model ID.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument(
        "--shadow-pricing",
        action="store_true",
        help="Apply Qwen3-style shadow USD rates ($0.22/$0.88 per 1M) to measure cost economics locally.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks to run.")
    parser.add_argument("--output", type=str, default=None, help="JSONL log output path.")
    parser.add_argument(
        "--save-traces",
        action="store_true",
        help="Save full conversation traces + gold answers to a companion *_traces.jsonl file.",
    )
    args = parser.parse_args()

    tasks = load_split(args.split)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    log_path = Path(args.output) if args.output else ROOT / "logs" / f"{args.agent}_{args.split}_{args.budget}.jsonl"
    trace_path = log_path.with_name(f"{log_path.stem}_traces.jsonl")
    # Start fresh if re-running to the same log path
    if log_path.exists():
        log_path.unlink()
    if args.save_traces and trace_path.exists():
        trace_path.unlink()

    env = CorpusEnvironment()
    model_cfg = ModelConfig.ollama_qwen25_7b(
        temperature=args.temperature,
        shadow_pricing=args.shadow_pricing,
    )
    if args.model != model_cfg.model_id:
        model_cfg = ModelConfig(
            model_id=args.model,
            temperature=args.temperature,
            input_cost_per_1m=model_cfg.input_cost_per_1m,
            cached_input_cost_per_1m=model_cfg.cached_input_cost_per_1m,
            output_cost_per_1m=model_cfg.output_cost_per_1m,
        )

    client = OllamaClient(model_cfg)
    budget_cfg = build_budget(args.budget)
    harness = SharedExecutionHarness(
        client=client,
        budget_config=budget_cfg,
        system_label=f"{args.agent}_{args.budget}",
        tool_executor=env.execute_tool,
        log_path=log_path,
    )

    print(
        f"Running agent={args.agent} on split={args.split} ({len(tasks)} tasks) | "
        f"model={model_cfg.model_id} | budget={args.budget} | log={log_path}"
    )

    for idx, task in enumerate(tasks, start=1):
        trace_messages: list[dict] = []
        trace_arg = trace_messages if args.save_traces else None
        if args.agent == "s0":
            agent_fn = make_s0_agent(task["question"], trace_out=trace_arg)
        elif args.agent == "sas_b2":
            agent_fn = make_sas_b2_agent(task["question"], trace_out=trace_arg)
        elif args.agent == "sas_b3":
            agent_fn = make_sas_b3_agent(task["question"], trace_out=trace_arg)
        elif args.agent == "sas_b4":
            max_rounds = 6 if args.budget == "4x" else 3
            agent_fn = make_sas_b4_agent(
                task["question"],
                max_audit_rounds=max_rounds,
                trace_out=trace_arg,
            )
        elif args.agent == "sas_final":
            max_rounds = 6 if args.budget == "4x" else 3
            agent_fn = make_sas_final_agent(
                task["question"],
                max_audit_rounds=max_rounds,
                trace_out=trace_arg,
            )
        elif args.agent == "mas_attempts":
            num_attempts = 4 if args.budget == "4x" else 2
            agent_fn = make_mas_attempts_agent(
                task["question"],
                num_attempts=num_attempts,
                trace_out=trace_arg,
            )
        elif args.agent == "mas_coord":
            num_researchers = 3 if args.budget == "4x" else 2
            agent_fn = make_mas_coord_agent(
                task["question"],
                num_researchers=num_researchers,
                parallel=True,
                trace_out=trace_arg,
            )
        elif args.agent == "mas_one_context":
            num_researchers = 3 if args.budget == "4x" else 2
            agent_fn = make_mas_one_context_agent(
                task["question"],
                num_researchers=num_researchers,
                trace_out=trace_arg,
            )
        else:
            raise ValueError(f"Unknown agent: {args.agent}")
        result = harness.run_task(
            task_id=task["id"],
            agent_fn=agent_fn,
            grader_fn=lambda pred, gold=task["answer"]: grade_answer(pred, gold),
            metadata={"split": args.split, "type": task.get("type"), "level": task.get("level")},
        )
        t = result.telemetry
        em = result.grade["em"] if result.grade else 0.0
        f1 = result.grade["f1"] if result.grade else 0.0
        print(
            f"[{idx:02d}/{len(tasks):02d}] {task['id'][:8]} | status={t.status:<15} | "
            f"cls={t.runtime_classification}({t.num_distinct_contexts}) | "
            f"EM={em:.0f} F1={f1:.2f} | calls={t.model_calls} tools={t.tool_calls} | "
            f"{t.wall_clock_seconds:.1f}s | pred={str(result.answer)[:45]!r}"
        )

        if args.save_traces:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_record = {
                "task_id": task["id"],
                "question": task["question"],
                "gold_answer": task["answer"],
                "supporting_doc_ids": task.get("supporting_doc_ids", []),
                "type": task.get("type"),
                "prediction": result.answer,
                "grade": result.grade,
                "status": t.status,
                "termination_reason": t.termination_reason,
                "model_calls": t.model_calls,
                "tool_calls": t.tool_calls,
                "peak_prompt_tokens": t.peak_prompt_tokens,
                "wall_clock_seconds": t.wall_clock_seconds,
                "messages": trace_messages,
            }
            with trace_path.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps(trace_record, ensure_ascii=False) + "\n")

    print("\n=== Summary ===")
    print(json.dumps(summarize_telemetry_jsonl(log_path), indent=2))


if __name__ == "__main__":
    main()
