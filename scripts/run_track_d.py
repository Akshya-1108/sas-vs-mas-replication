"""
Task D2 — Interleaved Frozen Evaluation Runner on the 30 Locked `test` Tasks.

Runs all 5 frozen systems interleaved task-by-task (`s0`, `sas_final`,
`mas_attempts`, `mas_coord`, `mas_one_context`) so any system/thermal latency
drift affects every arm equally (Appendix B). Automatically resumes if
interrupted by skipping any `(agent, task_id)` already logged.

Usage:
    .\.venv\Scripts\python.exe scripts\run_track_d.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.mas_attempts import make_mas_attempts_agent
from agents.mas_coordinator import make_mas_coord_agent
from agents.mas_one_context import make_mas_one_context_agent
from agents.s0_baseline import make_s0_agent
from agents.sas_v4_final import make_sas_final_agent
from benchmark.grader import grade_answer
from benchmark.tools import DATA_DIR, CorpusEnvironment
from harness import BudgetConfig, ModelConfig, OllamaClient, SharedExecutionHarness
from scripts.analyze_track_d import generate_track_d_report


FROZEN_ARMS: list[tuple[str, str, BudgetConfig]] = [
    ("s0", "1x", BudgetConfig.tier_1x()),
    ("sas_final", "2x", BudgetConfig.tier_2x()),
    ("mas_attempts", "2x", BudgetConfig.tier_2x()),
    ("mas_coord", "2x", BudgetConfig.tier_2x()),
    ("mas_one_context", "2x", BudgetConfig.tier_2x()),
]


def load_completed_task_ids(log_path: Path) -> set[str]:
    if not log_path.exists():
        return set()
    done: set[str] = set()
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(str(json.loads(line)["task_id"]))
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def build_agent_fn(agent_name: str, question: str) -> Any:
    if agent_name == "s0":
        return make_s0_agent(question)
    if agent_name == "sas_final":
        return make_sas_final_agent(question, max_audit_rounds=3)
    if agent_name == "mas_attempts":
        return make_mas_attempts_agent(question, num_attempts=2)
    if agent_name == "mas_coord":
        return make_mas_coord_agent(question, num_researchers=2, parallel=True)
    if agent_name == "mas_one_context":
        return make_mas_one_context_agent(question, num_researchers=2)
    raise ValueError(f"Unknown frozen agent: {agent_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interleaved Track D evaluation on locked test split.")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Split to evaluate (default: test).")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks.")
    parser.add_argument("--fresh", action="store_true", help="Delete existing Track D logs before starting.")
    args = parser.parse_args()

    split_path = DATA_DIR / f"{args.split}.jsonl"
    tasks = [json.loads(line) for line in split_path.open("r", encoding="utf-8") if line.strip()]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    env = CorpusEnvironment()
    client = OllamaClient(ModelConfig.ollama_qwen25_7b(temperature=0.0, shadow_pricing=True))

    harnesses: dict[str, SharedExecutionHarness] = {}
    completed_by_arm: dict[str, set[str]] = {}

    for agent_name, tier, budget_cfg in FROZEN_ARMS:
        log_path = logs_dir / f"{args.split}_{agent_name}_{tier}.jsonl"
        if args.fresh and log_path.exists():
            log_path.unlink()
        completed_by_arm[agent_name] = load_completed_task_ids(log_path)
        harnesses[agent_name] = SharedExecutionHarness(
            client=client,
            budget_config=budget_cfg,
            system_label=f"{agent_name}_{tier}",
            tool_executor=env.execute_tool,
            log_path=log_path,
        )

    print(
        f"=== Track D Interleaved Frozen Evaluation ===\n"
        f"Split: {args.split} ({len(tasks)} tasks) | Arms: {[a[0] for a in FROZEN_ARMS]} | Model: qwen2.5:7b",
        flush=True,
    )

    for idx, task in enumerate(tasks, start=1):
        tid = task["id"]
        print(f"\n--- Task [{idx:02d}/{len(tasks):02d}] {tid[:8]} ({task.get('type')}) ---", flush=True)
        for agent_name, tier, _ in FROZEN_ARMS:
            if tid in completed_by_arm[agent_name]:
                print(f"  [{agent_name:<15}] skipped (already logged)", flush=True)
                continue
            agent_fn = build_agent_fn(agent_name, task["question"])
            result = harnesses[agent_name].run_task(
                task_id=tid,
                agent_fn=agent_fn,
                grader_fn=lambda pred, gold=task["answer"]: grade_answer(pred, gold),
                metadata={"split": args.split, "type": task.get("type"), "level": task.get("level")},
            )
            t = result.telemetry
            em = result.grade["em"] if result.grade else 0.0
            f1 = result.grade["f1"] if result.grade else 0.0
            print(
                f"  [{agent_name:<15}] {t.runtime_classification}({t.num_distinct_contexts}) | "
                f"EM={em:.0f} F1={f1:.2f} | calls={t.model_calls:2d} tools={t.tool_calls:2d} | "
                f"cache={100*t.cache_hit_rate:4.1f}% | {t.wall_clock_seconds:5.1f}s | pred={str(result.answer)[:35]!r}",
                flush=True,
            )

    print("\n" + "=" * 72, flush=True)
    report = generate_track_d_report(logs_dir)
    report_path = logs_dir / "track_d_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
