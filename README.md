# SAS vs. MAS Controlled Replication

A local, \$0-budget controlled replication and learning study of:

> **What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems**  
> Max Ruiz Luyten, Rahul Duggal, Tomas Pfister, Mihaela van der Schaar, and Jinsung Yoon (University of Cambridge & Google Cloud AI Research, Dec 2026 — `arXiv:2612.28759v1`)

This repository implements a rigorous, budget-matched testbed on a local **Multi-Hop Document Search** benchmark (**HotpotQA + BM25S**, running locally on **Ollama** `qwen2.5:7b`) to compare **optimized Single-Agent Systems (SAS)** against **Multi-Agent Systems (MAS)** under identical per-task budgets, tools, and disjoint splits.

---

## Repository Structure

```text
├── agents/                     # SAS and MAS agent implementations
│   ├── s0_baseline.py          # S0: Plain baseline single-context agent
│   ├── sas_v1_guardrails.py    # Task B2: Deterministic harness guardrails
│   ├── sas_v2_verify.py        # Task B3: In-context multi-hop verification + confidence
│   ├── sas_v3_continuation.py  # Task B4: Multi-round continuation / audit loop (2x/4x)
│   ├── sas_v4_final.py         # Tasks B5–B6: Evidence notebook + in-place compaction
│   ├── mas_attempts.py         # Task C2: Independent-Attempts MAS + Evidence Selector
│   ├── mas_coordinator.py      # Task C3: Communicating Coordinator–Worker MAS (Round 1 + Round 2)
│   └── mas_one_context.py      # Task C7: Mechanical single-context conversion of mas_coord (SAS(1))
├── benchmark/                  # Offline HotpotQA slice, BM25S search tools, & grader
│   ├── setup_dataset.py        # Streams HotpotQA, builds corpus + disjoint splits + BM25S index
│   ├── tools.py                # Shared tools: search_corpus & read_document
│   ├── grader.py               # Programmatic normalized Exact Match (EM) & Token F1
│   ├── verify_setup.py         # End-to-end benchmark & Ollama verification
│   └── data/                   # corpus.jsonl (591 docs) + train(15) / val(15) / test(30)
├── harness/                    # Shared execution referee & telemetry logger
│   ├── config.py               # Shared 1x / 2x / 4x budget tiers & shadow pricing
│   ├── budget.py               # Shared per-task model-call, tool-call, timeout, & cost limits
│   ├── clients.py              # OpenAI-compatible Ollama client wrapper
│   ├── runner.py               # TaskSession enforcing shared limits across all contexts
│   └── telemetry.py            # Logs tokens, KV-cache hit rate, latency, & num_contexts
├── scripts/                    # Evaluation, inspection, & summary CLIs
│   ├── run_eval.py             # Run any agent on train/val/test at 1x/2x/4x
│   ├── run_track_d.py          # Interleaved frozen Track D runner (30 locked test tasks)
│   ├── analyze_track_d.py      # Paired bootstrap CIs, sign-flip p, Holm correction, & Pareto table
│   ├── inspect_failures.py     # Inspect failure traces on train
│   ├── summarize_logs.py       # Aggregate JSONL experiment logs
│   └── check_ollama.py         # Verify local Ollama server & model availability
├── tests/                      # Unit tests for harness & all agent variants
├── logs/                       # Per-run JSONL evaluation logs & traces
└── run.ps1                     # PowerShell helper for tests & evaluations
```

---

## Quick Start

1. **Install dependencies & start Ollama:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ollama pull qwen2.5:7b
   ```
2. **Build the local BM25S search index (one-time):**
   ```powershell
   .\.venv\Scripts\python benchmark\setup_dataset.py
   ```
3. **Run unit tests:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run.ps1 test
   ```
4. **Evaluate an agent:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run.ps1 eval -Agent sas_b3 -Split val -Budget 1x -SaveTraces
   ```

---

## Validation Results on Unseen `val` (15 tasks, Ollama `qwen2.5:7b`)

| System | Budget | EM (%) | Mean F1 | Calls / Tools | Cache Hit | Shadow Cost | p50 / p90 Latency | Contexts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$S_0$ Baseline** | `1x` | `13.3%` | `0.315` | `3.7` / `2.7` | `74.1%` | `$0.000368` | `9.1s` / `14.3s` | `SAS(1)` |
| **`sas_b3` (Verify)** | `1x` | `33.3%` | `0.488` | `7.5` / `4.5` | `70.6%` | `$0.001810` | `25.2s` / `79.6s` | `SAS(1)` |
| **`sas_b4` (Cont.)** | `1x` | `26.7%` | `0.499` | `8.9` / `4.3` | `67.9%` | `$0.002163` | `18.5s` / `96.2s` | `SAS(1)` |
| **`sas_b4` (Cont.)** | `2x` | `26.7%` | `0.511` | `8.5` / `4.3` | `73.1%` | `$0.001779` | `23.5s` / `67.9s` | `SAS(1)` |
| **`sas_final` (B5+B6)** | `1x` | **`40.0%`** | `0.511` | `7.2` / `3.7` | `76.4%` | `$0.001245` | `15.4s` / `31.4s` | `SAS(1)` |
| **`sas_final` (B5+B6)** | `2x` | `40.0%` | `0.511` | **`6.7` / `2.9`** | **`84.8%`** | **`$0.000871`** | **`14.6s` / `22.9s`** | `SAS(1)` |
| **`mas_attempts` (C2)** | `2x` | `40.0%` | `0.533` | `10.9` / `6.3` | `76.5%` | `$0.001625` | `20.9s` / `38.9s` | `MAS(2.2)` |
| **`mas_coord` (C3)** | `2x` | **`46.7%`** | **`0.644`** | `13.8` / `7.7` | `75.5%` | `$0.001855` | `41.8s` / `64.1s` | `MAS(3.6)` |
| **`mas_one_context` (C7)** | `2x` | `40.0%` | `0.577` | `11.7` / `5.9` | `65.0%` | `$0.003037` | `39.7s` / `66.4s` | `SAS(1)` |

---

## Track D — Final Frozen Test Results (30 Locked `test` Tasks, Interleaved)

| System | Class (Ctx) | EM (%) | Mean F1 | Calls / Tools | Peak Prompt | Cache Hit | Shadow Cost (vs SAS) | p50 / p90 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$S_0$ Baseline (`1x`)** | `SAS(1.0)` | `26.7%` | `0.449` | `3.5` / `2.5` | `1,188` | `72.2%` | `$0.000339` (0.41×) | `5.5s` / `9.5s` |
| **`sas_final` (`2x`)** | `SAS(1.0)` | **`46.7%`** | `0.621` | **`6.4` / `2.8`** | `2,605` | **`83.2%`** | **`$0.000833` (1.00×)** | **`12.5s` / `20.0s`** |
| **`mas_attempts` (`2x`)** | `MAS(2.5)` | **`46.7%`** | **`0.706`** | `10.9` / `6.2` | `2,495` | `79.6%` | `$0.001474` (1.77×) | `21.7s` / `32.1s` |
| **`mas_coord` (`2x`)** | `MAS(3.5)` | **`46.7%`** | `0.657` | `13.3` / `7.7` | `2,009` | `72.9%` | `$0.001859` (2.23×) | `42.9s` / `67.4s` |
| **`mas_one_context` (`2x`)** | `SAS(1.0)` | `43.3%` | `0.609` | `11.3` / `5.5` | `3,143` | `66.7%` | `$0.002733` (3.28×) | `36.9s` / `59.9s` |

### Key Paired Bootstrap Findings (Full report in `logs/track_d_report.md`)
- **`sas_final (2x) − s0 (1x)`:** **+20.00 pts EM** (`95% CI [+6.67, +36.67]`), **+17.26 pts F1** (`95% CI [+2.32, +32.85]`) — huge out-of-sample SAS optimization gain with zero overfitting.
- **`mas_attempts (2x) − sas_final (2x)`:** **+0.00 pts EM** (`p = 1.00`), **+8.44 pts F1** (`95% CI [+0.04, +18.92]`, Holm `p = 0.49`, not significant) at **1.77× cost** and **1.74× median latency**.
- **`mas_coord (2x) − sas_final (2x)`:** **+0.00 pts EM** (`p = 1.00`), **+3.61 pts F1** (`95% CI [-5.70, +14.19]`, Holm `p = 1.00`, not significant) at **2.23× cost** and **3.43× median latency**.
- **Architecture Decision (Task D5):** Default to **`sas_final`** — it ties every MAS on Exact Match (`46.7%`), achieves **`83.2%` KV cache reuse**, and is **1.8×–2.2× cheaper** and **1.7×–3.4× faster**.

---

## Roadmap & Progress

- [x] **Track A — Shared Foundation & Evaluation Harness:** Disjoint HotpotQA splits (`15 train / 15 val / 30 test`), BM25S tools, shared budget referee, telemetry (`SAS(1)` vs `MAS(2+)` classification), programmatic grader, and $S_0$ baseline.
- [x] **Track B — Optimizing Single-Agent Systems (SAS):** Failure trace analysis → Guardrails (`sas_b2`) → In-context constraint verification (`sas_b3`) → Continuation loop (`sas_b4`) → Evidence notebook & compaction (`sas_final`: **3× EM** on unseen `val` at `84.8%` KV-cache hit rate).
- [x] **Track C — Multi-Agent Systems (MAS):** Shared MAS budget pool (`SubagentBudgetCap`), Independent-Attempts MAS + Evidence Selector (`mas_attempts`), Communicating Coordinator–Worker MAS (`mas_coord`), and mechanical Single-Context Conversion (`mas_one_context`).
- [x] **Track D — Controlled Final Evaluation:** Frozen interleaved evaluation on all 30 locked `test` tasks (150 runs), paired bootstrap 95% CIs, Holm-adjusted sign-flip tests, and cost/latency Pareto analysis.
