# FC-MOPD: Future-Credited Constrained Multi-Teacher On-Policy Flow Distillation

Codebase, mathematical verification suite, full empirical results (**79,200 MuJoCo evaluation episodes** + **5-seed OOD stress test** + **real 3.6B $\pi_{0.5}$ Flow-VLA validation on MetaWorld & LIBERO-10**), LaTeX tables, and publication figures for **FC-MOPD**.

## Core Contributions & Validated Algorithmic Improvements

1. **Two-Level Future KL Credit Assignment + James-Stein SNR Variance Damping** ([fcmopd/credit_assignment.py](fcmopd/credit_assignment.py)):
   Exact product-rule decomposition of the trajectory path-KL gradient into local analytic KL plus **intra-chunk** ($j > i$) and **inter-chunk** ($t' > t$) future KL policy gradients, paired with strictly causal variance-reduction baselines, **timeout value bootstrapping**, Leave-One-Out cluster centering, and **James-Stein SNR-Bounded Variance Damping** (which eliminates the 43× finite-sample inter-chunk score-variance blowup, recovering `+10.22%` ODE SR, $p < 0.0001$).
2. **Teacher-Dominance-Aware Reversible Dual Constrained Optimization** ([fcmopd/dual_constraint.py](fcmopd/dual_constraint.py)):
   Cluster-level Lagrangian multipliers $\beta_k \in [0.10, 1.25]$ governed by discounted Beta-Binomial posteriors and **bidirectional reversible** KL budgets $\delta_k$ (relaxing when matching/surpassing weak teachers to unlock RL surpassing, and actively **rising** upon regression when teachers dominate), strictly decoupled from rollout allocation weights $w_k \ge w_{\min}=0.22$ (never multiplied into PPO). Also introduces **Teacher-Dominance-Gated Future KL (`fc_mopd_tdg`)** for lowest cross-seed variance.
3. **Full-Step Supervised Flow-SDE Kernel & FP32-Master 3.6B $\pi_{0.5}$ Trainer** ([fcmopd/flow_sde.py](fcmopd/flow_sde.py), [scripts/train_pi05_fcmopd.py](scripts/train_pi05_fcmopd.py)):
   First $N-1=9$ steps use exact finite-step marginal-preserving DDPM/SDE Gaussian transitions (`ddpm_memoryless_scaled` / `ddpm_cps`) with exact per-step joint PPO log-probabilities; the terminal step ($i=N-1$) outputs deterministically with explicit boundary velocity MSE supervision $\lambda \mathcal{L}_{\text{MSE}}^{\text{det}}$. Scales cleanly to **3.6B $\pi_{0.5}$ Flow-VLAs** (10.8B total 2-teacher + student parameters) on a single 24GB RTX 4090 D at **13.7–14.1 GB peak VRAM**.

## Headline Results Summary

See the full analysis, tables, statistical tests, and figures in **[EXPERIMENTS.md](EXPERIMENTS.md)** (and LaTeX main table in [results/analysis/table_main.tex](results/analysis/table_main.tex)).

| Pillar / Benchmark | Key Finding |
| :--- | :--- |
| **Pillar 1a: Theorem 1 Finite-Diff Proof** ([tests/test_math_exactness.py](tests/test_math_exactness.py)) | Relative gradient error drops from **82.62%** (Myopic) $\to$ **61.95%** (+Intra) $\to$ **0.89%** (Full Two-Level FC-MOPD); log-prob parity `0.00e+00`; reversible dual $\beta_k$: `1.0 -> 0.118 -> 0.664`. |
| **Pillar 1b: 5-Seed OOD Dead-End Corridor** ([results/ood_deadend_stress.json](results/ood_deadend_stress.json)) | **Intra-Chunk Future KL**: **`93.6% ODE / 95.0% SDE`** (0/5 collapses) vs. Myopic `G2` `75.3%`, No-Timeout-Boot `69.2%`, and `G4 ReOPD` **`0.8%`** ($p < 0.0001$). |
| **Pillar 2: Hard MT12 (22 Methods × 3 Seeds = 79,200 Eval Eps)** ([results/analysis/summary_stats.json](results/analysis/summary_stats.json)) | **`FC-MOPD (Full, Dual)`**: **`79.14 ± 2.49% ODE / 79.03% SDE`** (surpasses 3 Specialist Teachers' `78.25%`; weak-teacher C1 `+7.0%`, `bin-picking +17.3%`) and **`FC-MOPD+ (TDG)`**: **`78.17 ± 1.01% ODE / 79.47% SDE`**; crushes `ReOPD` `68.03%` (**`+11.11%`**, $p=0.0001$), `Seq. Distill -> RL` `35.36%` (**`+43.78%`**, $p<0.0001$), `Pure RL` `24.42%` (**`+54.72%`**), `Undamped Future KL` `68.92%` (**`+10.22%`**), `No Timeout Boot` `71.19%` (**`+7.94%`**), `No Det MSE` `71.03%` (**`+8.11%`**), `Unsupervised Tail-3` `32.06%` (**`+47.08%`**), and `Global Anneal` `73.36%` (**`+5.78%`**). |
| **Pillar 3a: Real 3.6B $\pi_{0.5}$ Stage 0 (3 Models)** ([results/pi05/](results/pi05/)) | Exact `ddpm_cps` preserves/improves zero-training SR (**`90.0%` MetaWorld RL Teacher [+6.7%]**, **`90.0%` LIBERO-10 PPO Teacher [+10.0%]**) at `0.32s/chunk`, whereas Euler-Maruyama `flow_sde(0.50)` drops `-10.0%` to `-19.5%`. |
| **Pillar 3b: Real 3.6B $\pi_{0.5}$ Stage 1 & Cross-Domain 2-Teacher** ([results/pi05/](results/pi05/)) | On MetaWorld Hard-8 (4 rds, 13.7 GB VRAM): `fc_mopd_full` & `G3` achieve **`33.3% ODE / 37.5% SDE`** (`+12.5%` ODE over Myopic `G2` `20.8%`, `+8.3%` over `G1` `25.0%`, lower KL `1.334` than `G2`/`ReOPD`). On Cross-Domain 2-Teacher (MetaWorld 4-DoF + LIBERO-10 7-DoF, 10.8B params, 14.07 GB VRAM): joint KL plunges **`-75.5%`** (`36.83 -> 9.02`, LIBERO `-87.1%`) with automatic per-embodiment dual $\beta_k$ specialization (`[1.162, 1.162, 0.642]`). |

## Repository Structure

- `fcmopd/flow_sde.py` — Unified Rectified Flow SDE/DDPM-CPS/Memoryless/ODE kernels, exact joint log-prob, analytic KL, and terminal deterministic MSE.
- `fcmopd/credit_assignment.py` — Two-level future KL credit assignment with strict $t' > t$ separation, causal baselines, timeout bootstrapping, and James-Stein SNR damping.
- `fcmopd/dual_constraint.py` — Discounted Beta-Binomial posterior tracking, Teacher-Dominance-Aware bidirectional reversible dual $\beta_k$ updates, and decoupled rollout allocation with floor $w_{\min}$.
- `fcmopd/losses.py` — Unified loss implementations for FC-MOPD (`G3`, `fc_mopd_full`, `fc_mopd_tdg`), Velocity MOPD (`G1`), Myopic MOPD + Env PPO (`G2`), exact single-step transition ReOPD-Flow (`G4`), Pure Flow-RL, Sequential Distill $\to$ RL, and ablations A1–A4.
- `fcmopd/models/flow_mlp.py` — Multi-task AdaLN Flow-Matching Action-Chunking policy + 4-head causal critic.
- `fcmopd/models/pi05_wrapper.py` — Standalone PyTorch $\pi_{0.5}$ (3.6B Flow-VLA) wrapper compatible with official `RLinf` checkpoints on a single 24GB GPU.
- `fcmopd/stats.py` — Wilson CIs, paired bootstrap tests, and Wilcoxon signed-rank tests.
- `tests/test_math_exactness.py` — Finite-difference gradient proof of Theorem 1 and all mathematical invariants.
- `scripts/` — End-to-end MuJoCo (`run_mujoco_benchmark.py`), OOD stress test (`run_ood_deadend_stress_test.py`), 3.6B $\pi_{0.5}$ Stage 0/1/Cross-Domain (`eval_pi05_stage0.py`, `train_pi05_fcmopd.py`), and analysis/plotting (`analyze_and_plot.py`).
- `results/` — All raw JSON logs (`hard12_v2/`, `pi05/`, `ood_deadend_stress.json`) and generated analysis (`analysis/summary_stats.json`, `analysis/table_main.tex`, `analysis/fig1–fig5.png`).

## Quick Reproduction

```bash
# 1. Verify Theorem 1 exact finite-difference gradient & all invariants
python tests/test_math_exactness.py

# 2. Regenerate all statistical tables, LaTeX table, and 5 publication figures from saved results
python scripts/analyze_and_plot.py \
  --results-dir results/hard12_v2 \
  --teacher-summary results/hard12_v2/teachers_and_sft_summary.json \
  --out-dir results/analysis \
  --ood-stress results/ood_deadend_stress.json \
  --pi05-dir results/pi05
```
