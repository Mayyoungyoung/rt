# FC-MOPD: Gap-Guided Reversible Dual Constrained Multi-Teacher On-Policy Flow Distillation

Clean, zero-patch codebase, exact mathematical verification suite, **8-unseen-seed frozen formal robotics benchmarks (`115,200` held-out real MuJoCo evaluation episodes across Hard MT12 & Zero-Fake-Threshold Continual Multi-Domain Expansion)**, real **3.6B-parameter $\pi_{0.5}$ Flow-VLA validation**, LaTeX tables, and 300-DPI publication figures.

## Core Method (Minimal, Zero-Patch Formulation)

Rather than heuristic gating or stateful finite-state machines, **FC-MOPD** consolidates multiple heterogeneous Flow-Matching specialist teachers (strong experts + suboptimal weak teachers + hard precision teachers) into a single generalist student via **three minimal, mathematically grounded mechanisms**:

1. **2-Line Continuous Gap-Guided Reversible Dual Control** ([fcmopd/dual_constraint.py](fcmopd/dual_constraint.py)):
   Tracks each cluster's empirical success rate via a discounted Beta-Binomial lower confidence bound $\hat{p}_k^{\text{LCB}}$ and maps the normalized teacher-student dominance gap continuously to a reversible KL budget $\delta_k$:
   $$g_k = \text{clip}\!\left(\frac{SR_T^k - \hat{p}_k^{\text{LCB}}}{\Delta_{\text{gap}}},\; 0,\; 1\right), \qquad \delta_k = (\delta_k^{\text{tight}})^{g_k}\,(\delta_k^{\text{free}})^{1 - g_k}$$
   followed by a single textbook projected dual ascent/descent step on $\log \beta_k$:
   $$\log \beta_k \leftarrow \text{clip}\!\left(\log \beta_k + \alpha_\beta \cdot \text{clip}\!\left(\frac{\widehat{\text{KL}}_k - \delta_k}{\delta_k},\; -2,\; 2\right),\; \log \beta_{\min},\; \log \beta_{\max}\right)$$
   - **Automatic weak-teacher surpassing**: once $\hat{p}_k^{\text{LCB}} \ge SR_T^k$, $g_k \to 0 \implies \delta_k \to \delta_k^{\text{free}} \implies \beta_k \downarrow \beta_{\min}$, freeing online PPO to surpass suboptimal teachers.
   - **Automatic continual anti-forgetting (reversibility)**: when new domains trigger cross-domain forgetting and $\hat{p}_k^{\text{LCB}}$ drops below $SR_T^k$, $g_k \uparrow 1 \implies \delta_k \downarrow \delta_k^{\text{tight}} \implies \beta_k$ **rebounds upward automatically** — with zero fake thresholds and zero heuristic clamps.
   - **Strict rollout-loss decoupling**: teacher-student gap weights $w_k \ge w_{\min}$ allocate online rollout episodes ONLY and are **never** multiplied into PPO loss.

2. **Full-Step Supervised Marginal-Preserving DDPM-SDE Flow-RL** ([fcmopd/flow_sde.py](fcmopd/flow_sde.py), [fcmopd/losses.py](fcmopd/losses.py)):
   First $N-1$ denoising steps use exact finite-step marginal-preserving Gaussian transition kernels (`ddpm_memoryless_scaled` / `ddpm_cps`) with un-normalized per-step joint PPO log-probs and closed-form analytic step KL; the terminal step ($i=N-1$) outputs deterministically with explicit boundary velocity MSE supervision $\lambda \mathcal{L}_{\text{MSE}}^{\text{det}}$ (preventing the `-51.1%` unsupervised-tail collapse).

3. **Exact Multi-Step Flow Credit Assignment Analysis** ([fcmopd/credit_assignment.py](fcmopd/credit_assignment.py), [tests/test_math_exactness.py](tests/test_math_exactness.py)):
   Derives and proves the exact two-level future-KL product rule (Theorem 1, `0.89%` error vs. `82.6%` myopic) and pathwise intra-chunk equivalence (Proposition 1, `0.021%` error & `28.0×` variance reduction vs. score-function REINFORCE), AND transparently documents the practical bias-vs.-variance/BPTT-curvature trade-off on continuous robotics control (explaining why clean myopic analytic KL + timeout-bootstrapped PPO outperforms unrolled ODE BPTT and score-function future KL on real MuJoCo & 3.6B $\pi_{0.5}$).

## Headline Formal Robotics Results (Frozen Code, 8 Fresh Unseen Seeds `100..107`)

Full tables, exact paired Bootstrap / paired $t$-test / Wilcoxon $p$-values, honest negative findings, and figures are in **[EXPERIMENTS.md](EXPERIMENTS.md)** (LaTeX tables: [results/analysis_frozen/table_frozen_8seed.tex](results/analysis_frozen/table_frozen_8seed.tex)).

| Formal Benchmark (100% Frozen Zero-Patch Code) | Headline Verified Result |
| :--- | :--- |
| **Continual Multi-Domain Expansion** (`C2[93%]+C1[46%] -> +C0[95.8%]`, **100% real teacher SRs, zero fake thresholds**, `n=8` unseen seeds, `9,600` eps/method) | **`reversible_dual` (`70.45 ± 3.51%` ODE / `71.12 ± 4.33%` SDE, `StgB AUC=68.21%`, `C2 AUC=81.0%`)** significantly beats **`monotone_dual` by `+13.54%`** ($p_{\text{boot}}=0.0001$, $p_{\text{Wil}}=0.0156$, **`4.6×` tighter variance**; `C2` retention `+20.66%`), **`fixed_beta` by `+8.64%`** ($p_t=0.0085$, $p_{\text{Wil}}=0.0391$), and **`ReOPD-Flow` by `+33.15%`** ($p_{\text{Wil}}=0.0078$, 8/8 seeds). |
| **Static Hard MT12 Heterogeneous Consolidation** (`n=8` unseen seeds `100..107`, `9,600` eps/method) | **`fc_mopd_clean` (`76.94 ± 2.69%` ODE / `77.95 ± 2.68%` SDE)** ranks **#1 overall** (`C0=89.0%`, **`C1=51.8%` [`+5.8%` > weak teacher]**, `C2=90.0%`), crushing **`ReOPD-Flow` (`+18.06%`, $p_t=0.0002$)**, **`Seq. Distill -> RL` (`+40.00%`, $p_t=0.0085$)**, **`Pure Flow-RL` (`+53.23%`, $p_t=0.0039$)**, and **`Unsup. Tail-3` (`+51.12%`, $p_t<0.0001$)**; significantly surpasses weak-teacher `C1` vs. **`G2 Fixed-β` (`+3.09%`, $p_{\text{boot}}=0.0030$)** and **`G1 Flow-OPD` (`+3.31%`, $p_{\text{boot}}=0.0398$)** and protects `C2` vs. **`Monotone Dual` (`+5.59%`, $p_{\text{boot}}=0.0442$)**. |
| **Real 3.6B $\pi_{0.5}$ Flow-VLA Scaling** (1× RTX 4090 D, `13.68–14.07 GB` VRAM) | **Stage 0 exact `ddpm_cps`** preserves/boosts zero-training precision (`90.0%` MetaWorld & LIBERO-10 Teachers) vs. `-10%` to `-19.5%` drop for Euler-Maruyama `flow_sde`; **Few-step LIBERO-10 audit** holds `80.0%` ODE / `83.3%` SDE down to `N=4` (`2.5×` fewer denoising steps) before a `-50%` cliff at `N=3` (`36.7% / 23.3%`); **10-round MetaWorld Hard-8** lifts 3.6B SFT `30.0% -> 52.5%–60.0%` (`>92%` path-KL reduction). |
| **Mathematical Invariants** ([tests/test_math_exactness.py](tests/test_math_exactness.py)) | All 6/6 tests pass on frozen code: Theorem 1 error `0.89%`, Proposition 1 error `0.021%` & `28.0×` variance reduction, log-prob parity `0.00e+00`, timeout bootstrapping exactness, and 2-line reversible dual recovery (`1.0 -> 0.070 -> 5.000`). |

## Quick Reproduction

```bash
# 1. Verify all 6 mathematical exactness invariants
python tests/test_math_exactness.py

# 2. Regenerate all frozen 8-seed statistical tables, LaTeX tables, and 300-DPI figures
python scripts/analyze_frozen_formal.py

# 3. Run Hard MT12 or Zero-Fake-Threshold Continual Expansion on any seed
python scripts/run_mujoco_benchmark.py --stage run --exp fc_mopd_clean --seeds 100 101 102 103 104 105 106 107
python scripts/run_nonstationary_forgetting_test.py --methods reversible_dual monotone_dual fixed_beta global_anneal_reopd --seeds 100 101 102 103 104 105 106 107
```
