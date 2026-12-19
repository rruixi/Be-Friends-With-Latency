# Be Friends With Latency

**Deterministic Buffering vs. Stochastic Jitter in 200Hz Real-Time Closed-Loop Control**  
Author: `Wang Zuozhi`

[![DOI](https://zenodo.org/badge/github/1502049051.svg)](https://doi.org/10.5281/zenodo.25419487)
[![English Report](https://img.shields.io/badge/Report-English%20PDF-1B365D)](./Be_Friends_With_Latency_Technical_Report.pdf)
[![Chinese Report](https://img.shields.io/badge/Report-中文技术报告%20PDF-2563EB)](./Be_Friends_With_Latency_Technical_Report_ZH.pdf)

---

## Overview

In high-frequency (200Hz, `dt = 5 ms`) closed-loop neural control, **stochastic latency jitter** degrades performance far more severely than a comparable or moderately larger **deterministic static delay**. This repository contains the full two-stage empirical codebase, figures, evaluation logs, and bilingual technical reports (English & Chinese) investigating when receiver-side deterministic playout buffering outperforms unbuffered jitter and jitter-randomized RL (`Jitter-DR PPO`).

### Key Findings

1. **Stage 1 — 200Hz Flappy Bird (`FlappyTransformer_Archive/`)**:
   - A 0.95M-parameter 4-layer Pre-LN Causal Transformer with AdaLN-Zero latency conditioning reaches the `200.0 / 200` pipe cap across all 15 static delay levels (`0–70 ms`), yet degrades sharply once delay fluctuation amplitude exceeds `~12 ms`.
   - Without oracle delay knowledge, lagged-RTT (`Lag 50ms`) and `EMA` estimators drop to `~17` pipes, and `55M`-step jitter-randomized PPO remains far below ceiling (`4.8–14.5` pipes at `25 ms–1.0 s` intervals).
   - A blind `60 ms` playout buffer (`Buf60`, zero online delay estimation) maintains **`200.0 ± 0.0`** across all tested intervals.

2. **Stage 2 — 200Hz Wind Pendulum (`WindPendulum_Stage2/`)**:
   - Continuous unstable inverted pendulum with superlinear sprint reward and unpredictable Poisson wind gusts (`1.5/s`, `50 ms`, `±15 rad/s²`), where extra latency carries a real physical penalty.
   - **Conservative Policy Shift**: Unified Multi-Latency PPO smoothly reduces steady-state tilt from `24.79° → 21.04°` across `0–80 ms` static delay, expanding safety margin `4.8×` (`0.99° → 4.74°`).
   - **3-Seed Paired Evaluation across 3 Jitter Families** (Sinusoidal, AR(1), heavy-tailed Log-Normal):
     - Sinusoidal (`30 ± 15 ms`): `Static-PPO + Buf 45 ms` lifts survival from `21.0% → 93.4%` (`+1348.5` return), matching `Deterministic 45 ms` identically (`2683.7`).
     - AR(1) (`μ ≈ 30 ms`): `Static-PPO + Buf 45 ms` lifts survival from `36.3% → 92.2%` (`2660.0` return).
     - Heavy-tailed Log-Normal (`p95 ≈ 55 ms`): deepening `B` from `45 → 60 ms` raises survival by `+12.8 pp` (`58.3% → 71.1%`) while changing return by only `+5.2`, exposing a return-vs-survival objective trade-off.
   - **Packet-Level Event Queue Audit, 2×2 Factorial (`DR + Buffer`), & Burstiness Diagnostic**:
     - Exact per-packet event-driven queue (`r_k = max(k + D_k, k + B)`, latest-released-packet hold) matches Observation-Age identically under full coverage (`max diff = 0`) and improves heavy-tailed Log-Normal `Buf 45 ms` return (`2257.7` vs. `2076.3`).
     - Adding a buffer to `Jitter-DR PPO` at test time does not close the gap (`1163–1180` vs. `2257–2683`).
     - **Equal-Quantile Burstiness Diagnostic**: Permuting the exact same Log-Normal delay multiset (identical mean `29.83 ms`, `p95 = 55.0 ms`, late rate `7.79%`) separates shuffled i.i.d. delays (`2637.0 ± 90.1`) from bursty/clustered delays (`2257.3 ± 91.1`) by **`379.7` points**, demonstrating that marginal quantiles alone cannot predict buffering performance.

---

## Repository Structure

```text
BeFriendsWithLatency/
├── Be_Friends_With_Latency_Technical_Report.pdf      # English Technical Report (PDF)
├── Be_Friends_With_Latency_Technical_Report_ZH.pdf   # 中文技术报告 (PDF)
├── generate_report_pdf.py                            # English PDF generator (ReportLab)
├── generate_report_pdf_zh.py                         # Chinese PDF generator (ReportLab)
├── FlappyTransformer_Archive/                        # Stage 1: 200Hz Flappy Bird (code, figures, data)
└── WindPendulum_Stage2/                              # Stage 2: 200Hz Wind Pendulum (code, results, figures)
    ├── env_wind_pendulum.py
    ├── train_unified_smooth.py
    ├── run_reviewer_rebuttal.py                      # 3-seed paired evaluation (Sinusoidal, AR(1), Log-Normal)
    ├── run_packet_queue_audit.py                     # Packet-level queue audit, 2x2 DR+Buffer, burstiness test
    └── results/                                      # JSON logs & publication figures
```

---

## Reproducing Stage 2 Audits

```bash
# 3-seed paired evaluation across Sinusoidal, AR(1), and Log-Normal jitter
python WindPendulum_Stage2/run_reviewer_rebuttal.py

# Packet-level event queue audit, 2x2 factorial (DR + Buffer), and burstiness diagnostic
python WindPendulum_Stage2/run_packet_queue_audit.py
```
