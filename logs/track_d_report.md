# Track D — Final Frozen Test Evaluation Report (30 Locked Test Tasks)

## 1. Accuracy, Cost, Caching & Latency Pareto Table

| System | Class (Ctx) | EM (%) | Mean F1 | Calls / Tools | Peak Prompt | Cache Hit | Shadow Cost (vs SAS) | p50 / p90 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **s0 (1x)** | `SAS(1.0)` | `26.7%` | `0.449` | `3.5` / `2.5` | `1188` | `72.2%` | `$0.000339` (0.41x) | `5.5s` [0.44x] / `9.5s` |
| **sas_final (2x)** | `SAS(1.0)` | `46.7%` | `0.621` | `6.4` / `2.8` | `2605` | `83.2%` | `$0.000833` (1.00x) | `12.5s` [1.00x] / `20.0s` |
| **mas_attempts (2x)** | `MAS(2.5)` | `46.7%` | `0.706` | `10.9` / `6.2` | `2495` | `79.6%` | `$0.001474` (1.77x) | `21.7s` [1.74x] / `32.1s` |
| **mas_coord (2x)** | `MAS(3.5)` | `46.7%` | `0.657` | `13.3` / `7.7` | `2009` | `72.9%` | `$0.001859` (2.23x) | `42.9s` [3.43x] / `67.4s` |
| **mas_one_context (2x)** | `SAS(1.0)` | `43.3%` | `0.609` | `11.3` / `5.5` | `3143` | `66.7%` | `$0.002733` (3.28x) | `36.9s` [2.95x] / `59.9s` |

## 2. Paired Differences — EM (Percentage Points, 95% Bootstrap CI, Holm-Adjusted p)

| Contrast (B − A) | N | Diff (pts) | 95% Bootstrap CI | Raw p | Holm p | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sas_final (2x) - s0 (1x)` | 30 | `+20.00` | `[+6.67, +36.67]` | `0.0325` | `0.1625` | **no** |
| `mas_attempts (2x) - sas_final (2x)` | 30 | `+0.00` | `[-10.00, +10.00]` | `1.0000` | `1.0000` | **no** |
| `mas_coord (2x) - sas_final (2x)` | 30 | `+0.00` | `[-10.00, +10.00]` | `1.0000` | `1.0000` | **no** |
| `mas_coord (2x) - mas_one_context (2x)` | 30 | `+3.33` | `[-10.00, +16.67]` | `1.0000` | `1.0000` | **no** |
| `mas_one_context (2x) - sas_final (2x)` | 30 | `-3.33` | `[-16.67, +10.00]` | `1.0000` | `1.0000` | **no** |

## 2. Paired Differences — F1 (Percentage Points, 95% Bootstrap CI, Holm-Adjusted p)

| Contrast (B − A) | N | Diff (pts) | 95% Bootstrap CI | Raw p | Holm p | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sas_final (2x) - s0 (1x)` | 30 | `+17.26` | `[+2.32, +32.85]` | `0.0361` | `0.1805` | **no** |
| `mas_attempts (2x) - sas_final (2x)` | 30 | `+8.44` | `[+0.04, +18.92]` | `0.1233` | `0.4932` | **no** |
| `mas_coord (2x) - sas_final (2x)` | 30 | `+3.61` | `[-5.70, +14.19]` | `0.5295` | `1.0000` | **no** |
| `mas_coord (2x) - mas_one_context (2x)` | 30 | `+4.87` | `[-9.79, +19.54]` | `0.5311` | `1.0000` | **no** |
| `mas_one_context (2x) - sas_final (2x)` | 30 | `-1.26` | `[-14.82, +11.85]` | `0.8844` | `1.0000` | **no** |
