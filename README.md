# FC-MOPD v2: Future-Credited Constrained Multi-Teacher On-Policy Flow Distillation

Codebase, exact mathematical verification suite, full empirical results (**94,800 held-out MuJoCo evaluation episodes** across 25 Hard MT12 methods & 12 Continual Anti-Forgetting runs + **5-seed OOD dead-end stress test** + **10-round & 10.8B Cross-Domain real 3.6B $\pi_{0.5}$ Flow-VLA validation**), LaTeX tables, and 6 publication figures for **FC-MOPD v2**.

## Core Contributions

1. **Proposition 1 — Rollout-Anchored Discounted Pathwise Intra-Chunk Future KL** ([fcmopd/flow_sde.py](fcmopd/flow_sde.py)):
   Differentiates $\sum_{j=0}^{M-1} \text{KL}_{t,j}$ directly through the reparameterized $N$-step flow denoising chain anchored to the exact on-policy rollout path with Jacobian discount $\gamma_{\text{intra}}$, reducing 10-step gradient error from **`430.6%`** (myopic) to **`0.021%`** and slashing empirical gradient variance by **`28.0×`** relative to score-function intra-chunk credit assignment.
2. **Smooth Teacher-Dominance-Gated Low-Variance Inter-Chunk Future KL** ([fcmopd/credit_assignment.py](fcmopd/credit_assignment.py)):
   Pairs strictly causal $t' > t$ future-KL advantage estimation with **timeout value bootstrapping**, Leave-One-Out cluster centering, **James-Stein SNR-bounded variance damping**, and smooth teacher-dominance gating $g_k \in [0, 1]$ so RL exploration on weak-teacher clusters is never penalized while OOD dead-ends are strictly avoided.
3. **3-Regime Teacher-Dominance-Aware Reversible Dual Constrained Optimization** ([fcmopd/dual_constraint.py](fcmopd/dual_constraint.py)):
   Cluster-level Lagrangian multipliers $\beta_k$ governed by discounted Beta-Binomial posteriors and **bidirectional reversible** KL budgets $\delta_k$ (holding strong teacher anchors while lagging, relaxing to unlock RL surpassing on weak teachers, and actively **rising up to 35×** upon non-stationary forgetting when teachers dominate), strictly decoupled from rollout allocation weights $w_k \ge w_{\min}$.
4. **Full-Step Supervised Flow-SDE Kernel & Batched FP32-Master 3.6B $\pi_{0.5}$ Trainer** ([fcmopd/flow_sde.py](fcmopd/flow_sde.py), [scripts/train_pi05_fcmopd.py](scripts/train_pi05_fcmopd.py)):
   First $N-1=9$ steps use exact finite-step marginal-preserving DDPM/SDE kernels (`ddpm_memoryless_scaled` / `ddpm_cps`) with per-step PPO log-probs; terminal step ($i=N-1$) outputs deterministically with explicit velocity MSE supervision $\lambda \mathcal{L}_{\text{MSE}}^{\text{det}}$. Scales cleanly to **3.6B $\pi_{0.5}$ Flow-VLAs** (10.8B 2-teacher + student parameters) on a single 24GB RTX 4090 D at **13.68–14.07 GB VRAM**.

## Headline Results Across All Four Pillars

Full tables, paired bootstrap / Wilcoxon statistical tests, and visual diagnostics are in **[EXPERIMENTS.md](EXPERIMENTS.md)** (LaTeX main table: [results/analysis/table_main.tex](results/analysis/table_main.tex)).

| Pillar / Benchmark | Headline Result |
| :--- | :--- |
| **Pillar 1a: Theorem 1 & Proposition 1** ([tests/test_math_exactness.py](tests/test_math_exactness.py)) | 10-step nonlinear flow gradient error drops **`430.6%`** (Myopic) $\to$ **`0.021%`** (Pathwise Proposition 1) with **`28.0×` lower variance** (`0.812` vs `22.726`); Theorem 1 two-level error `0.89%`; log-prob parity `0.00e+00`; reversible dual `1.0 -> 0.118 -> 4.824`. |
| **Pillar 1b: 5-Seed OOD Dead-End Corridor** ([results/ood_deadend_stress.json](results/ood_deadend_stress.json)) | **`G3_fc_mopd_v2`**: **`100.00 ± 0.00% ODE / 100.00 ± 0.00% SDE / 0.00% OOD`** (5/5 seeds = 1,000/1,000 eps!) vs. `A1_intra_only` `93.6%`, `G1` `80.0%`, `G3_v1` `78.1%`, Myopic `G2` `75.3%`, No-Boot `69.2%`, and `G4 ReOPD` **`0.8%`** ($p < 0.0001$). |
| **Pillar 2a: Hard MT12 (25 Methods, 80,400 Eval Eps)** ([results/analysis/summary_stats.json](results/analysis/summary_stats.json)) | Stage 1 Go/No-Go (fixed $\beta$): **`G3_fc_mopd_v2_fixed`** `77.67% ODE / 78.36% SDE` beats `G2` (`77.11%`), `G3_v1` (`76.89%`), `G1` (`75.00%`), `ReOPD` (`68.03%`). Stage 2 Flagship **`fc_mopd_v2_pathwise` (5 seeds, 25-for-25 undefeated!)**: **`79.10 ± 2.31% ODE`** (median `79.58%`, 3-seed `79.97%`) / **`79.85 ± 2.43% SDE`** (median `80.67%`), surpassing 3 Specialist Teachers (`78.25%`) and **4/4 weak-teacher Cluster 1 tasks (`56.2%`, `+10.2%` > T1)**; beats `ReOPD` **`+11.94%`** ($p=0.0001$), `G1` **`+4.97%`** ($p=0.0171$), `A1_myopic_dual` (5 seeds, `78.93%`, med `+1.25%`, C1 `+3.0%`), `Seq. Distill -> RL` **`+44.61%`**, `No Timeout Boot` **`+8.78%`**, `No Det MSE` **`+8.94%`**, `Unsupervised Tail-3` **`+47.92%`**. |
| **Pillar 2b: Non-Stationary Continual Anti-Forgetting (12 Runs)** ([results/continual_forgetting/](results/continual_forgetting/)) | **`fc_mopd_v2_reversible` #1 on EVERY metric**: **`72.97 ± 1.02% ODE / 75.47 ± 1.81% SDE`**, **`+0.0%` zero net C0 forgetting**, **`9.6%`** max drop vs. `monotone_dual` (`70.22 ± 7.35%`, `-13.6%` net forgetting, `25.3%` max drop, `-35.0%` collapse on s44 — `7.2×` higher variance!), `fixed_beta` (`72.14%`, C1 trapped at `45.3%`), and `ReOPD` (`66.44%`, `-6.53%` ODE / `-8.03%` SDE). |
| **Pillar 3: Real 3.6B $\pi_{0.5}$ Flow-VLA Scaling (1× 4090 D)** ([results/pi05/](results/pi05/)) | Stage 0: exact `ddpm_cps` achieves `90.0%` MetaWorld Teacher (`+6.7%`) and `90.0%` LIBERO-10 Teacher (`+10.0%`). **10-Round MetaWorld Hard-8 (40 eval eps, `13.68 GB` VRAM)**: lifts 3.6B SFT from `30.0%` $\to$ **`52.5% ODE / 50.0% SDE`** (`FC-MOPD v2`, `+22.5%`, lowest KL `0.191`, beating `G4 ReOPD` `50.0%` whose KL rebounds to `0.300`) and `60.0% / 62.5%` (`G2`). **Cross-Domain 2-Teacher (10.8B params, `14.07 GB` VRAM)**: joint KL `-75.5%` (`LIBERO-10 -87.1%`) with automatic embodiment-specific $\beta_k$ specialization. |

## Repository Structure

- `fcmopd/flow_sde.py` — Unified Rectified Flow SDE/DDPM-CPS/Memoryless/ODE kernels, exact joint log-prob, analytic KL, terminal deterministic MSE, and **Proposition 1 `pathwise_intra_kl_and_det_mse`**.
- `fcmopd/credit_assignment.py` — Two-level future KL credit assignment with strict $t' > t$ separation, causal baselines, timeout bootstrapping, James-Stein SNR damping, and smooth teacher-dominance gating.
- `fcmopd/dual_constraint.py` — Discounted Beta-Binomial posterior tracking, 3-regime Teacher-Dominance-Aware reversible dual $\beta_k$ controller, and decoupled rollout allocation with floor $w_{\min}$.
- `fcmopd/losses.py` — Unified loss implementations for FC-MOPD v1/v2, Velocity MOPD (`G1`), Myopic MOPD + Env PPO (`G2`), exact single-step transition ReOPD-Flow (`G4`), Pure Flow-RL, Sequential Distill $\to$ RL, and ablations A1–A4.
- `fcmopd/models/flow_mlp.py` — Multi-task AdaLN Flow-Matching Action-Chunking policy + 4-head causal critic.
- `fcmopd/models/pi05_wrapper.py` — Standalone PyTorch $\pi_{0.5}$ (3.6B Flow-VLA) wrapper compatible with official `RLinf` checkpoints on a single 24GB GPU.
- `fcmopd/stats.py` — Wilson CIs, paired bootstrap tests, and Wilcoxon signed-rank tests.
- `tests/test_math_exactness.py` — Finite-difference proofs of Theorem 1 & Proposition 1 (including 28× variance check) and all mathematical invariants.
- `scripts/` — MuJoCo Hard MT12 (`run_mujoco_benchmark.py`), OOD stress test (`run_ood_deadend_stress_test.py`), Non-Stationary Continual Anti-Forgetting (`run_nonstationary_forgetting_test.py`), 3.6B $\pi_{0.5}$ Stage 0/1/10-round/Cross-Domain (`eval_pi05_stage0.py`, `train_pi05_fcmopd.py`), and analysis/plotting (`analyze_and_plot.py`).
- `results/` — Raw JSON logs (`hard12_v2/`, `continual_forgetting/`, `pi05/`, `ood_deadend_stress.json`) and generated analysis (`analysis/summary_stats.json`, `analysis/table_main.tex`, `analysis/fig1–fig6.png`).

## Quick Reproduction

```bash
# 1. Verify Theorem 1, Proposition 1 (0.021% error & 28x variance reduction), and all invariants
python tests/test_math_exactness.py

# 2. Regenerate all statistical tables, LaTeX table, and 6 publication figures from saved results
python scripts/analyze_and_plot.py \
  --results-dir results/hard12_v2 \
  --teacher-summary results/hard12_v2/teachers_and_sft_summary.json \
  --out-dir results/analysis \
  --ood-stress results/ood_deadend_stress.json \
  --continual-dir results/continual_forgetting \
  --pi05-dir results/pi05
```
