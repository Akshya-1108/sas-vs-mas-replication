"""
Task D3 & D4 — Paired Bootstrap Statistical Analysis & Cost/Latency Pareto Report.

Implements Appendix B of the paper:
- Paired differences (System B - System A) in percentage points on identical test tasks
- 95% paired bootstrap confidence intervals (10,000 resamples, deterministic seed)
- Two-sided paired sign-flip permutation p-values
- Holm-Bonferroni correction across a family of contrasts
- Validation-overfitting check against S0 + Cost/Latency/Cache Pareto table

Usage:
    .\.venv\Scripts\python.exe scripts\analyze_track_d.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.telemetry import summarize_telemetry_jsonl


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute (mean_diff, ci_low, ci_high) via paired bootstrap over per-task differences.
    """
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    vals = [float(x) for x in diffs]
    mean_val = sum(vals) / n
    if n == 1:
        return (mean_val, mean_val, mean_val)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()
    lo_idx = int((alpha / 2.0) * (n_resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (n_resamples - 1))
    return (mean_val, boot_means[lo_idx], boot_means[hi_idx])


def paired_sign_flip_pvalue(
    diffs: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test p-value (Appendix B)."""
    n = len(diffs)
    if n == 0:
        return 1.0
    vals = [float(x) for x in diffs]
    obs = abs(sum(vals) / n)
    if obs == 0.0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        total = 0.0
        for v in vals:
            total += v if rng.getrandbits(1) else -v
        if abs(total / n) >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_permutations + 1)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (Holm, 1979; Appendix B)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(running_max, p * factor))
        running_max = val
        adjusted[orig_idx] = val
    return adjusted


def load_task_scores(log_path: Path) -> dict[str, dict[str, float]]:
    """Map task_id -> {'em': float, 'f1': float} from a JSONL telemetry file."""
    scores: dict[str, dict[str, float]] = {}
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            tid = str(rec["task_id"])
            grade = rec.get("grade") or {}
            scores[tid] = {
                "em": float(grade.get("em", 0.0)),
                "f1": float(grade.get("f1", 0.0)),
            }
    return scores


def compare_pair(
    name_b: str,
    scores_b: dict[str, dict[str, float]],
    name_a: str,
    scores_a: dict[str, dict[str, float]],
    metric: str,
) -> dict[str, Any]:
    """Compute paired (B - A) in percentage points, 95% bootstrap CI, and sign-flip p."""
    common_ids = sorted(set(scores_b.keys()) & set(scores_a.keys()))
    diffs_pts = [(scores_b[tid][metric] - scores_a[tid][metric]) * 100.0 for tid in common_ids]
    mean_d, lo, hi = paired_bootstrap_ci(diffs_pts)
    p_raw = paired_sign_flip_pvalue(diffs_pts)
    return {
        "contrast": f"{name_b} - {name_a}",
        "metric": metric.upper(),
        "n": len(common_ids),
        "diff_pts": round(mean_d, 2),
        "ci_low": round(lo, 2),
        "ci_high": round(hi, 2),
        "p_raw": p_raw,
    }


def generate_track_d_report(logs_dir: Path = ROOT / "logs") -> str:
    """Build the complete Track D Markdown report from test JSONL logs."""
    arms = [
        ("s0 (1x)", logs_dir / "test_s0_1x.jsonl"),
        ("sas_final (2x)", logs_dir / "test_sas_final_2x.jsonl"),
        ("mas_attempts (2x)", logs_dir / "test_mas_attempts_2x.jsonl"),
        ("mas_coord (2x)", logs_dir / "test_mas_coord_2x.jsonl"),
        ("mas_one_context (2x)", logs_dir / "test_mas_one_context_2x.jsonl"),
    ]

    available: list[tuple[str, Path, dict[str, Any], dict[str, dict[str, float]]]] = []
    for label, path in arms:
        if path.exists():
            summary = summarize_telemetry_jsonl(path)
            scores = load_task_scores(path)
            available.append((label, path, summary, scores))

    if not available:
        return "No Track D test logs found in logs/test_*.jsonl."

    by_label = {label: (summary, scores) for label, _, summary, scores in available}
    sas_summary = by_label.get("sas_final (2x)", (None, None))[0]
    base_cost = sas_summary["mean_cost_usd"] if sas_summary and sas_summary["mean_cost_usd"] > 0 else None
    base_p50 = sas_summary["latency_p50_s"] if sas_summary and sas_summary["latency_p50_s"] > 0 else None

    lines: list[str] = [
        "# Track D — Final Frozen Test Evaluation Report (30 Locked Test Tasks)",
        "",
        "## 1. Accuracy, Cost, Caching & Latency Pareto Table",
        "",
        "| System | Class (Ctx) | EM (%) | Mean F1 | Calls / Tools | Peak Prompt | Cache Hit | Shadow Cost (vs SAS) | p50 / p90 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for label, _, s, _ in available:
        cls_counts = s.get("runtime_classification_counts", {})
        cls_str = "/".join(f"{k}" for k in cls_counts.keys()) or "NONE"
        ctx_str = f"{cls_str}({s['mean_distinct_contexts']:.1f})"
        em_pct = 100.0 * s.get("mean_em", 0.0)
        f1_val = s.get("mean_f1", 0.0)
        cost = s["mean_cost_usd"]
        cost_ratio = f" ({cost / base_cost:.2f}x)" if base_cost else ""
        p50 = s["latency_p50_s"]
        p90 = s["latency_p90_s"]
        p50_ratio = f" [{p50 / base_p50:.2f}x]" if base_p50 else ""
        lines.append(
            f"| **{label}** | `{ctx_str}` | `{em_pct:.1f}%` | `{f1_val:.3f}` | "
            f"`{s['mean_model_calls']:.1f}` / `{s['mean_tool_calls']:.1f}` | "
            f"`{int(s['median_peak_prompt_tokens'])}` | `{100.0 * s['overall_cache_hit_rate']:.1f}%` | "
            f"`${cost:.6f}`{cost_ratio} | `{p50:.1f}s`{p50_ratio} / `{p90:.1f}s` |"
        )

    # Family of key contrasts (matching Sections 3–4 of the paper)
    contrast_pairs = [
        ("sas_final (2x)", "s0 (1x)"),
        ("mas_attempts (2x)", "sas_final (2x)"),
        ("mas_coord (2x)", "sas_final (2x)"),
        ("mas_coord (2x)", "mas_one_context (2x)"),
        ("mas_one_context (2x)", "sas_final (2x)"),
    ]

    for metric in ("em", "f1"):
        results: list[dict[str, Any]] = []
        for b_name, a_name in contrast_pairs:
            if b_name in by_label and a_name in by_label:
                results.append(
                    compare_pair(
                        b_name,
                        by_label[b_name][1],
                        a_name,
                        by_label[a_name][1],
                        metric,
                    )
                )
        if not results:
            continue

        adj_ps = holm_adjust([r["p_raw"] for r in results])
        lines.extend(
            [
                "",
                f"## 2. Paired Differences — {metric.upper()} (Percentage Points, 95% Bootstrap CI, Holm-Adjusted p)",
                "",
                "| Contrast (B − A) | N | Diff (pts) | 95% Bootstrap CI | Raw p | Holm p | Significant? |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r, p_adj in zip(results, adj_ps):
            ci_excl_zero = (r["ci_low"] > 0.0) or (r["ci_high"] < 0.0)
            sig = "YES (p<0.05)" if (p_adj < 0.05 and ci_excl_zero) else "no"
            sign = "+" if r["diff_pts"] >= 0 else ""
            lines.append(
                f"| `{r['contrast']}` | {r['n']} | `{sign}{r['diff_pts']:.2f}` | "
                f"`[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]` | `{r['p_raw']:.4f}` | `{p_adj:.4f}` | **{sig}** |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    report = generate_track_d_report()
    out_path = ROOT / "logs" / "track_d_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
