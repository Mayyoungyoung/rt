# FC-MOPD: Future-Credited Constrained Multi-Teacher On-Policy Flow Distillation

Codebase and experimental suite for **FC-MOPD**, addressing two structural gaps in consolidating multiple specialist Flow-Matching Vision-Language-Action (VLA) teachers into a single generalist student that can surpass sub-optimal teachers via online reinforcement learning:

1. **Two-Level Future KL Credit Assignment** (`fcmopd/credit_assignment.py`):
   Exact product-rule decomposition of the trajectory path-KL gradient into local analytic KL plus **intra-chunk** ($j > i$) and **inter-chunk** ($t' > t$) future KL policy gradients, paired with strictly causal variance-reduction baselines and **timeout value bootstrapping** to prevent early-termination reward hacking.
2. **Cluster-Level Bidirectional Dual Constrained Optimization** (`fcmopd/dual_constraint.py`):
   Per-domain/cluster Lagrangian multipliers $\beta_k$ governed by discounted Beta-Binomial posteriors and **reversible** KL budgets $\delta_k$ (relaxing when matching the teacher to enable RL surpassing, and actively **rising** to prevent catastrophic forgetting upon regression), fully decoupled from rollout sampling weights $w_k \ge w_{\min}$.
3. **Full-Step Supervised Flow-SDE Kernel** (`fcmopd/flow_sde.py`):
   First $N-1=9$ steps use exact finite-step marginal-preserving DDPM/SDE Gaussian transitions with analytic per-step KL and exact per-step joint PPO log-probabilities; the final step ($i=N-1$) outputs deterministically with explicit boundary velocity MSE supervision $\lambda \mathcal{L}_{\text{MSE}}^{\text{det}}$.

## Repository Structure

- `fcmopd/flow_sde.py` — Unified Rectified Flow SDE/DDPM-CPS/Memoryless/ODE kernels, exact joint log-prob, analytic KL, and terminal deterministic MSE.
- `fcmopd/credit_assignment.py` — Two-level future KL credit assignment with strict $t' > t$ separation, causal baselines, and timeout bootstrapping.
- `fcmopd/dual_constraint.py` — Discounted Beta-Binomial posterior tracking, bidirectional reversible dual $\beta_k$ updates, and decoupled rollout allocation with floor $w_{\min}$.
- `fcmopd/losses.py` — Unified loss implementations for FC-MOPD (G3), Velocity MOPD (G1), Myopic MOPD + Env PPO (G2), ReOPD-Flow (G4), Pure Flow-RL, Sequential Distill -> RL, and ablations A1–A4.
- `fcmopd/models/flow_mlp.py` — Multi-task AdaLN Flow-Matching Action-Chunking policy + 4-head causal critic.
- `fcmopd/models/pi05_wrapper.py` — Standalone PyTorch $\pi_{0.5}$ (3.6B Flow-VLA) wrapper compatible with official `RLinf` checkpoints on a single 24GB GPU.
- `fcmopd/stats.py` — Wilson CIs, paired bootstrap tests, and Wilcoxon signed-rank tests.
- `tests/test_math_exactness.py` — Finite-difference gradient proof of the Two-Level Future KL product rule, marginal preservation, timeout bootstrapping, and bidirectional dual recovery.
- `scripts/` — End-to-end training, Stage 0/1/2 benchmark runners, and plotting scripts.

## Quick Verification

```bash
python tests/test_math_exactness.py
```

Verified Theorem 1 finite-difference check on a multi-step stochastic Flow MDP:
- Myopic analytic KL only (Velocity MOPD / G2 / ReOPD): **82.62%** relative gradient error (wrong sign on causal drift parameter)
- + Intra-chunk future KL only: **61.95%** relative gradient error
- **Full Two-Level FC-MOPD (Analytic + Intra + Inter)**: **0.89%** relative gradient error

*(Experimental results tables and figures are updated continuously as staged evaluations complete.)*
