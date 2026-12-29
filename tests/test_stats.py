"""Unit tests for Track D statistical analysis (paired bootstrap, sign-flip, Holm correction)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_track_d import (
    compare_pair,
    generate_track_d_report,
    holm_adjust,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)


def test_paired_bootstrap_and_sign_flip_detect_clear_gain() -> None:
    # Clear +20 pt gain across 20 tasks
    diffs = [20.0] * 15 + [0.0] * 5
    mean_d, lo, hi = paired_bootstrap_ci(diffs, n_resamples=2000, seed=42)
    assert abs(mean_d - 15.0) < 1e-6
    assert lo > 0.0
    assert hi >= mean_d

    p_val = paired_sign_flip_pvalue(diffs, n_permutations=2000, seed=42)
    assert p_val < 0.005


def test_paired_sign_flip_returns_high_p_for_zero_mean_noise() -> None:
    diffs = [10.0, -10.0, 5.0, -5.0, 10.0, -10.0]
    p_val = paired_sign_flip_pvalue(diffs, n_permutations=2000, seed=42)
    assert p_val == 1.0


def test_holm_adjust_monotonic_and_bounded() -> None:
    raw = [0.01, 0.04, 0.03, 0.20]
    adj = holm_adjust(raw)
    # Sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08->max(0.09,0.08)=0.09, 0.20*1=0.20
    assert abs(adj[0] - 0.04) < 1e-9
    assert abs(adj[2] - 0.09) < 1e-9
    assert abs(adj[1] - 0.09) < 1e-9
    assert abs(adj[3] - 0.20) < 1e-9


def test_generate_track_d_report_from_synthetic_logs(tmp_path: Path) -> None:
    def write_arm(fname: str, cls: str, ctx: int, ems: list[float], cost: float) -> None:
        p = tmp_path / fname
        with p.open("w", encoding="utf-8") as f:
            for i, em in enumerate(ems):
                rec = {
                    "task_id": f"t_{i}",
                    "status": "completed",
                    "runtime_classification": cls,
                    "num_distinct_contexts": ctx,
                    "model_calls": 5,
                    "tool_calls": 3,
                    "input_tokens": 1000,
                    "cached_input_tokens": 800,
                    "output_tokens": 100,
                    "peak_prompt_tokens": 500,
                    "total_cost_usd": cost,
                    "wall_clock_seconds": 10.0,
                    "grade": {"em": em, "f1": em},
                }
                f.write(json.dumps(rec) + "\n")

    write_arm("test_s0_1x.jsonl", "SAS", 1, [0.0, 0.0, 1.0, 0.0], 0.001)
    write_arm("test_sas_final_2x.jsonl", "SAS", 1, [1.0, 1.0, 1.0, 0.0], 0.002)
    write_arm("test_mas_coord_2x.jsonl", "MAS", 3, [1.0, 1.0, 1.0, 1.0], 0.004)

    report = generate_track_d_report(tmp_path)
    assert "s0 (1x)" in report
    assert "sas_final (2x)" in report
    assert "mas_coord (2x)" in report
    assert "mas_coord (2x) - sas_final (2x)" in report
    assert "95% Bootstrap CI" in report
