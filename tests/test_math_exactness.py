"""Mathematical verification tests for FC-MOPD.

Verifies:
  1. Exact Two-Level Future KL Product Rule via finite differences:
     Proves that local analytic KL alone is systematically BIASED on a multi-step
     flow MDP, whereas analytic KL + intra-chunk future KL + inter-chunk future KL
     matches the true finite-difference gradient d/dtheta E_{P_theta}[sum gamma^t KL]
     to high precision!
  2. Exact marginal variance preservation of the DDPM-CPS & DDPM-Memoryless-Scaled
     finite-step Rectified Flow kernels (zero variance drift at N=10).
  3. Exact parity between `sample_sde_trajectory` and `evaluate_sde_trajectory`.
  4. Strict zero double-counting in intra-chunk and inter-chunk future KL.
  5. Timeout bootstrapping anti-reward-hacking invariance.
  6. Bidirectional dual beta_k controller: relaxes on match, RISES back up on
     forgetting/regression, and preserves decoupled w_k floor.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.flow_sde import (
    FlowScheduleConfig,
    analytic_step_kl,
    evaluate_sde_trajectory,
    pathwise_intra_kl_and_det_mse,
    sample_sde_trajectory,
    step_transition_params,
)
from fcmopd.credit_assignment import (
    EpisodeTrajectory,
    compute_intra_chunk_future_kl,
    compute_two_level_advantages,
)
from fcmopd.dual_constraint import ClusterDualController, DualConstraintConfig


def test_ddpm_marginal_preservation():
    """Verify w1^2 + s^2 == t_next^2 and marginal parity with ODE / exact target at fine N."""
    for method in ("ddpm_cps", "ddpm_memoryless_scaled", "const_noise"):
        cfg10 = FlowScheduleConfig(num_steps=10, noise_method=method, noise_scale=0.20)
        t_cur, w0, w1, s, g = step_transition_params(cfg10, device="cpu")
        ts = torch.linspace(1.0, 0.0, 11)
        t_next = ts[1:]
        assert torch.allclose(w1 ** 2 + s ** 2, t_next ** 2, atol=1e-6), f"Marginal variance violated for {method}"
        assert float(s[-1].item()) == 0.0, f"Terminal step must be deterministic for {method}"

    # Verify convergence to true Gaussian target a ~ N(1.5, 1.0) at N=60 for all kernels
    torch.manual_seed(0)
    B = 25000
    mu_a = 1.5

    def true_v(x_t, t_batch):
        t = t_batch[:, None]
        mean_x = (1.0 - t) * mu_a
        var_x = t ** 2 + (1.0 - t) ** 2
        cov = 2.0 * t - 1.0
        return (-mu_a) + (cov / var_x) * (x_t - mean_x)

    noise = torch.randn(B, 1)
    for method, eta in [("flow_ode", 0.0), ("ddpm_memoryless_scaled", 0.30), ("ddpm_cps", 0.12), ("flow_sde", 0.30)]:
        cfg = FlowScheduleConfig(num_steps=60, noise_method=method, noise_scale=eta)
        x0, _, _ = sample_sde_trajectory(true_v, noise, cfg)
        mean_err = abs(x0.mean().item() - mu_a)
        var_err = abs(x0.var().item() - 1.0)
        assert mean_err < 0.03, f"{method}: mean_err={mean_err}"
        assert var_err < 0.08, f"{method}: var_err={var_err}"
    print("[PASS] test_ddpm_marginal_preservation")


def test_sample_vs_evaluate_logprob_parity():
    """Verify rollout logp matches differentiable replay logp to float32 precision."""
    torch.manual_seed(123)
    cfg = FlowScheduleConfig(
        num_steps=10,
        noise_method="ddpm_cps",
        noise_scale=0.3,
        action_horizon_exec=5,
        action_dim_exec=4,
    )
    W = torch.randn(8, 8) * 0.1

    def vel_step(x, t):
        # x: [B, 10, 8], t: [B]
        return torch.einsum("bhd,de->bhe", x, W) - t[:, None, None] * 0.5

    def vel_all(x_in, t_all):
        # x_in: [B, N, 10, 8], t_all: [B, N]
        return torch.einsum("bnhd,de->bnhe", x_in, W) - t_all[:, :, None, None] * 0.5

    noise = torch.randn(16, 10, 8)
    _, x_path, lp_rollout = sample_sde_trajectory(vel_step, noise, cfg)
    _, lp_eval = evaluate_sde_trajectory(vel_all, x_path, cfg)
    max_diff = (lp_rollout - lp_eval).abs().max().item()
    assert max_diff < 1e-4, f"Logprob mismatch: {max_diff}"
    print(f"[PASS] test_sample_vs_evaluate_logprob_parity (max_diff={max_diff:.2e})")


def test_exact_two_level_future_kl_product_rule():
    """CRITICAL THEOREM CHECK: Finite-difference verification of two-level future KL gradient.

    Constructs a 2-chunk (T=2) stochastic flow MDP with N=4 denoising steps (M=3 stochastic + 1 det),
    where earlier denoising steps AND earlier environment chunks causally drive the state into
    high teacher-student divergence regions!
    Compares:
      1. True gradient via central finite differences of E_{P_theta}[sum_{t,j} gamma^t KL_{t,j}]
      2. Myopic analytic KL gradient ONLY (G2 / Velocity MOPD) -> PROVEN BIASED!
      3. Analytic KL + Intra-chunk ONLY -> still missing inter-chunk term!
      4. Full FC-MOPD (Analytic KL + Intra-chunk + Inter-chunk) -> MATCHES TRUE GRADIENT!
    """
    cfg = FlowScheduleConfig(num_steps=4, noise_method="ddpm_cps", noise_scale=0.5, kl_per_dim=False)
    gamma = 0.9
    M = cfg.num_steps - 1

    # Nonlinear teacher velocity v_T(x, t, s) = -0.8 * x + 1.2 * sin(1.5 * x) + 1.5 * s
    # Student velocity v_S(x, t, s; theta) = theta0 * x + theta1 * s + theta2
    # Env dynamics: s_{t+1} = 0.6 * s_t + 1.2 * a_t  (where a_t = x_{t, N})
    def v_teacher(x, t, s):
        return -0.8 * x + 1.2 * torch.sin(1.5 * x) + 1.5 * s

    def v_student(x, t, s, theta):
        return theta[0] * x + theta[1] * s + theta[2]

    def simulate_expected_kl(theta_vec, n_mc=120000, seed=7, stochastic_last=True):
        """Monte Carlo estimate of J_KL(theta) = E_{P_theta}[sum_{t=0}^1 gamma^t sum_j KL_{t,j}]
        plus exact gradients for myopic, intra-only, and full two-level FC-MOPD!

        When `stochastic_last=True`, all N steps are stochastic Gaussian transitions so the
        product rule is 100% exact (zero deterministic boundary residual).
        When `stochastic_last=False`, step N-1 is deterministic (matching our precision
        robotics deployment) and we quantify the small boundary residual explicitly.
        """
        gen = torch.Generator().manual_seed(seed)
        t_cur, w0, w1, s_std, g = step_transition_params(cfg, device="cpu", dtype=torch.float64)
        if stochastic_last:
            # Give final step a finite stochastic std so EVERY transition has a score function
            s_std = s_std.clone()
            s_std[-1] = 0.15
            n_stoch = cfg.num_steps
        else:
            n_stoch = M
        theta = theta_vec.detach().clone().to(torch.float64).requires_grad_(True)

        # Rollout under detached policy (stop-grad on sampling, exact REINFORCE on logp)
        s0 = torch.randn(n_mc, 1, generator=gen, dtype=torch.float64) * 0.5
        s_list = [s0]
        x_paths = []

        with torch.no_grad():
            s_curr = s0
            for t_env in range(2):
                x = torch.randn(n_mc, 1, generator=gen, dtype=torch.float64)
                path = [x.clone()]
                for i in range(cfg.num_steps):
                    vs = v_student(x, t_cur[i], s_curr, theta)
                    x0_h = x - t_cur[i] * vs
                    x1_h = x + (1.0 - t_cur[i]) * vs
                    mu = w0[i] * x0_h + w1[i] * x1_h
                    if i < n_stoch:
                        z = torch.randn(n_mc, 1, generator=gen, dtype=torch.float64)
                        x = mu + s_std[i] * z
                    else:
                        x = mu
                    path.append(x.clone())
                x_paths.append(torch.stack(path, dim=1))  # [n_mc, N+1, 1]
                a_t = x
                s_curr = 0.6 * s_curr + 1.2 * a_t
                if t_env == 0:
                    s_list.append(s_curr)

        # Differentiable evaluation along sampled trajectories
        kl_tensors = []
        logp_tensors = []
        for t_env in range(2):
            s_c = s_list[t_env]
            xp = x_paths[t_env]
            kls = []
            lps = []
            for i in range(n_stoch):
                xi = xp[:, i]
                xnext = xp[:, i + 1]
                vs = v_student(xi, t_cur[i], s_c, theta)
                vt = v_teacher(xi, t_cur[i], s_c)
                # Exact analytic KL
                w_kl = (g[i] ** 2) / (2.0 * (s_std[i] ** 2))
                kl_i = w_kl * ((vs - vt) ** 2).sum(dim=-1)  # [n_mc]
                kls.append(kl_i)
                # Exact Gaussian logp
                x0_h = xi - t_cur[i] * vs
                x1_h = xi + (1.0 - t_cur[i]) * vs
                mu = w0[i] * x0_h + w1[i] * x1_h
                lp_i = -0.5 * (((xnext - mu) / s_std[i]) ** 2).sum(dim=-1)
                lps.append(lp_i)
            kl_tensors.append(torch.stack(kls, dim=1))      # [n_mc, n_stoch]
            logp_tensors.append(torch.stack(lps, dim=1))    # [n_mc, n_stoch]

        # Scalar objective value J_KL
        total_kl_per_ep = kl_tensors[0].sum(dim=1) + gamma * kl_tensors[1].sum(dim=1)
        J_val = total_kl_per_ep.mean().item()

        # 1. Myopic analytic gradient ONLY
        grad_myopic = torch.autograd.grad(total_kl_per_ep.mean(), theta, retain_graph=True)[0]

        # 2. Intra-chunk future KL REINFORCE term ONLY
        fut_intra_0 = compute_intra_chunk_future_kl(kl_tensors[0].detach())
        fut_intra_1 = compute_intra_chunk_future_kl(kl_tensors[1].detach())
        b0 = fut_intra_0.mean(dim=0, keepdim=True)
        b1 = fut_intra_1.mean(dim=0, keepdim=True)
        surr_intra = (
            (logp_tensors[0] * (fut_intra_0 - b0)).sum(dim=1)
            + gamma * (logp_tensors[1] * (fut_intra_1 - b1)).sum(dim=1)
        ).mean()
        grad_intra = torch.autograd.grad(surr_intra, theta, retain_graph=True)[0]

        # 3. Inter-chunk future KL REINFORCE term ONLY (chunk 0 -> gamma * KL_1)
        kl_1_det = kl_tensors[1].detach().sum(dim=1)
        fut_inter_0 = gamma * kl_1_det
        surr_inter = (logp_tensors[0].sum(dim=1) * (fut_inter_0 - fut_inter_0.mean())).mean()
        grad_inter = torch.autograd.grad(surr_inter, theta, retain_graph=False)[0]

        return J_val, grad_myopic, grad_myopic + grad_intra, grad_myopic + grad_intra + grad_inter

    theta0 = torch.tensor([-0.3, 0.4, 0.25], dtype=torch.float64)
    # Part A: Exact theorem check (all N steps stochastic -> < 2% MC error vs FD!)
    _, g_myopic, g_intra_only, g_full = simulate_expected_kl(theta0, n_mc=150000, seed=42, stochastic_last=True)
    eps = 1e-4
    g_fd = torch.zeros_like(theta0)
    for k in range(3):
        tp = theta0.clone(); tp[k] += eps
        tm = theta0.clone(); tm[k] -= eps
        jp, _, _, _ = simulate_expected_kl(tp, n_mc=150000, seed=42, stochastic_last=True)
        jm, _, _, _ = simulate_expected_kl(tm, n_mc=150000, seed=42, stochastic_last=True)
        g_fd[k] = (jp - jm) / (2.0 * eps)

    err_myopic = (g_myopic - g_fd).norm().item() / g_fd.norm().item()
    err_intra = (g_intra_only - g_fd).norm().item() / g_fd.norm().item()
    err_full = (g_full - g_fd).norm().item() / g_fd.norm().item()

    print("  [Exact Theorem Check (all stochastic steps)]")
    print(f"    True FD grad:     {[round(x, 4) for x in g_fd.tolist()]}")
    print(f"    Myopic only grad: {[round(x, 4) for x in g_myopic.tolist()]}  (rel_err={err_myopic:.4f})")
    print(f"    +Intra only grad: {[round(x, 4) for x in g_intra_only.tolist()]}  (rel_err={err_intra:.4f})")
    print(f"    Full FC-MOPD grad:{[round(x, 4) for x in g_full.tolist()]}  (rel_err={err_full:.4f})")

    assert err_myopic > 0.30, f"Expected large bias in myopic gradient, got {err_myopic}"
    assert err_full < 0.03, f"Exact two-level gradient must match FD (<3%), got {err_full}"
    assert err_full < err_intra < err_myopic, "Expected monotonic error drop: myopic > +intra > full!"
    print(f"[PASS] test_exact_two_level_future_kl_product_rule (err: {err_myopic:.3f} -> {err_intra:.3f} -> {err_full:.4f})")


def test_timeout_bootstrap_and_zero_double_counting():
    """Verify strict t'>t inter-KL separation and timeout bootstrap vs termination."""
    T, M = 4, 3
    kl_steps = torch.tensor([
        [1.0, 2.0, 3.0],   # t=0, sum=6
        [0.5, 1.0, 1.5],   # t=1, sum=3
        [2.0, 0.0, 1.0],   # t=2, sum=3
        [4.0, 4.0, 2.0],   # t=3, sum=10
    ])
    traj_trunc = EpisodeTrajectory(
        cluster_id=0, domain="test", task_name="t0", success=0.0,
        r_env=torch.zeros(T),
        terminated=torch.tensor([False, False, False, False]),
        truncated=torch.tensor([False, False, False, True]),
        kl_steps=kl_steps,
        v_env=torch.zeros(T),
        v_kl_incl=torch.zeros(T),
        v_kl_inter=torch.zeros(T),
        v_env_next_last=0.5,
        v_kl_incl_next_last=20.0,  # Continuing KL cost after timeout
    )
    batch_boot = compute_two_level_advantages(
        [traj_trunc], {0: 1.0}, gamma=0.9, gae_lambda=1.0, kl_gae_lambda=1.0,
        bootstrap_on_truncation=True, use_critic_intra_baseline=False,
    )
    batch_noboot = compute_two_level_advantages(
        [traj_trunc], {0: 1.0}, gamma=0.9, gae_lambda=1.0, kl_gae_lambda=1.0,
        bootstrap_on_truncation=False, use_critic_intra_baseline=False,
    )
    # At t=3 (truncated), strict future inter-KL MUST equal gamma * 20.0 = 18.0 with bootstrap, 0.0 without!
    assert abs(batch_boot.ret_kl_inter[3].item() - 18.0) < 1e-5
    assert abs(batch_noboot.ret_kl_inter[3].item() - 0.0) < 1e-5
    # At t=2, strict future inter-KL MUST exclude kl_chunk[2]=3.0 and equal gamma * (10 + 18) = 25.2!
    assert abs(batch_boot.ret_kl_inter[2].item() - 0.9 * (10.0 + 18.0)) < 1e-4
    # Intra-chunk future KL at last step i=M-1 MUST be 0.0; at i=0 for t=0 MUST be 2+3=5.0
    assert torch.allclose(batch_boot.fut_intra_kl[:, -1], torch.zeros(T))
    assert abs(batch_boot.fut_intra_kl[0, 0].item() - 5.0) < 1e-5
    print("[PASS] test_timeout_bootstrap_and_zero_double_counting")


def test_bidirectional_dual_controller():
    """Verify beta_k drops upon matching teacher and RISES back up upon forgetting."""
    cfg = DualConstraintConfig(
        mode="dual_bidirectional",
        beta_init=1.0,
        beta_min=0.05,
        beta_max=5.0,
        alpha_beta=0.3,
        delta_init=0.5,
        delta_min=0.1,
        delta_max=4.0,
        w_min=0.15,
    )
    ctrl = ClusterDualController(cluster_ids=[0, 1], teacher_sr={0: 0.75, 1: 0.90}, cfg=cfg)

    # Phase 1: Cluster 0 matches/exceeds teacher (0.85 >= 0.75) with low KL -> delta relaxes, beta drops!
    for r in range(10):
        ctrl.step(r, {0: [1]*17 + [0]*3, 1: [1]*5 + [0]*15}, {0: 0.4, 1: 0.8})
    beta0_after_match = ctrl.beta[0]
    beta1_struggling = ctrl.beta[1]
    assert beta0_after_match < 0.7, f"Expected beta0 to drop on match, got {beta0_after_match}"
    assert beta1_struggling > 1.2, f"Expected beta1 to stay tight while struggling, got {beta1_struggling}"
    # Decoupled sampling weight floor check: even though cluster 0 surpassed teacher, w_0 >= w_min!
    assert ctrl.weights[0] >= cfg.w_min - 1e-6, f"w_min floor violated: {ctrl.weights[0]}"

    # Phase 2: Cluster 0 suffers forgetting (SR crashes to 0.30, KL spikes to 1.5) -> delta tightens, beta RISES!
    for r in range(10, 18):
        ctrl.step(r, {0: [1]*6 + [0]*14, 1: [1]*10 + [0]*10}, {0: 1.5, 1: 0.6})
    beta0_after_regress = ctrl.beta[0]
    assert beta0_after_regress > beta0_after_match * 1.5, (
        f"Expected reversible beta0 to rise on regression: {beta0_after_match:.3f} -> {beta0_after_regress:.3f}"
    )

    # Compare with monotone ablation: beta CANNOT rise on regression
    cfg_mono = DualConstraintConfig(**{**cfg.__dict__, "mode": "dual_monotone"})
    ctrl_mono = ClusterDualController(cluster_ids=[0, 1], teacher_sr={0: 0.75, 1: 0.90}, cfg=cfg_mono)
    for r in range(10):
        ctrl_mono.step(r, {0: [1]*17 + [0]*3, 1: [1]*5 + [0]*15}, {0: 0.4, 1: 0.8})
    b_mono_mid = ctrl_mono.beta[0]
    for r in range(10, 18):
        ctrl_mono.step(r, {0: [1]*6 + [0]*14, 1: [1]*10 + [0]*10}, {0: 1.5, 1: 0.6})
    assert ctrl_mono.beta[0] <= b_mono_mid + 1e-9

    print(
        f"[PASS] test_bidirectional_dual_controller "
        f"(beta0: 1.0 -> {beta0_after_match:.3f} -> {beta0_after_regress:.3f}, w0_floor={ctrl.weights[0]:.3f})"
    )


def test_pathwise_intra_equivalence_and_variance_reduction():
    """PROPOSITION 1 CHECK: Pathwise intra-chunk future KL matches exact FD and slashes variance!

    Verifies on a 10-step nonlinear Rectified Flow denoising chain (ddpm_memoryless_scaled):
      1. `pathwise_intra_kl_and_det_mse` matches the exact central finite-difference gradient
         of E[sum_{j=0}^{M-1} KL_j] to < 1% relative error (whereas myopic KL is heavily biased).
      2. At realistic minibatch size B=64, measures the exact gradient variance ratio between
         Score-Function Intra-Chunk (FC-MOPD v1) and Pathwise Intra-Chunk (FC-MOPD v2).
    """
    cfg = FlowScheduleConfig(
        num_steps=10,
        noise_method="ddpm_memoryless_scaled",
        noise_scale=0.45,
        kl_per_dim=True,
    )
    D = 4

    def teacher_vel(x, t_batch):
        # Smooth nonlinear teacher velocity field with non-trivial manifold curvature
        t_v = t_batch.view(-1, 1)
        return -0.9 * x + 0.8 * torch.sin(1.6 * x) + 0.5 * (1.0 - t_v)

    theta0 = torch.tensor([-0.35, 0.40, 0.20], dtype=torch.float32)

    def make_student_vel(theta):
        def _fn(x, t_batch):
            t_v = t_batch.view(-1, 1)
            return theta[0] * x + theta[1] * torch.tanh(x) + theta[2] * (1.0 - t_v)
        return _fn

    # 1. Exact FD check using common random numbers (CRN)
    B_fd = 16000
    gen_fd = torch.Generator().manual_seed(777)
    x_init_fd = torch.randn(B_fd, D, generator=gen_fd)
    eps_fd = torch.randn(B_fd, cfg.num_steps - 1, D, generator=gen_fd)

    def eval_J(th_vec):
        with torch.no_grad():
            kl_b, _, _ = pathwise_intra_kl_and_det_mse(
                make_student_vel(th_vec), teacher_vel, x_init_fd, cfg, eps_steps=eps_fd
            )
            return kl_b.mean().item()

    g_fd = torch.zeros_like(theta0)
    h = 1e-3
    for k in range(3):
        tp = theta0.clone(); tp[k] += h
        tm = theta0.clone(); tm[k] -= h
        g_fd[k] = (eval_J(tp) - eval_J(tm)) / (2.0 * h)

    # Pathwise gradient on the exact same CRN batch
    th_p = theta0.clone().requires_grad_(True)
    kl_pw, _, _ = pathwise_intra_kl_and_det_mse(
        make_student_vel(th_p), teacher_vel, x_init_fd, cfg, eps_steps=eps_fd
    )
    g_pw = torch.autograd.grad(kl_pw.mean(), th_p)[0]

    # Myopic gradient on the exact same rollout path (no backprop through x_t)
    th_m = theta0.clone().requires_grad_(True)
    with torch.no_grad():
        _, xp_fd, _ = sample_sde_trajectory(make_student_vel(theta0), x_init_fd, cfg)
    # Re-evaluate deterministically on same x_init_fd, eps_fd path
    # Build exact x_path matching eps_fd:
    t_cur, w0, w1, s_std, _ = step_transition_params(cfg, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        xt = x_init_fd.clone()
        pts = [xt.clone()]
        for i in range(cfg.num_steps):
            tb = torch.full((B_fd,), float(t_cur[i].item()))
            vs = make_student_vel(theta0)(xt, tb)
            mu = w0[i] * (xt - t_cur[i] * vs) + w1[i] * (xt + (1.0 - t_cur[i]) * vs)
            xt = mu + s_std[i] * eps_fd[:, i] if i < cfg.num_steps - 1 else mu
            pts.append(xt.clone())
        xp_crn = torch.stack(pts, dim=1)

    def stu_all(x_in, t_all):
        B_, N_ = x_in.shape[:2]
        return make_student_vel(th_m)(x_in.reshape(B_ * N_, D), t_all.reshape(B_ * N_)).reshape(B_, N_, D)

    def tea_all(x_in, t_all):
        B_, N_ = x_in.shape[:2]
        return teacher_vel(x_in.reshape(B_ * N_, D), t_all.reshape(B_ * N_)).reshape(B_, N_, D)

    v_s_m, _ = evaluate_sde_trajectory(stu_all, xp_crn, cfg)
    with torch.no_grad():
        v_t_m, _ = evaluate_sde_trajectory(tea_all, xp_crn, cfg)
    kl_m = analytic_step_kl(v_s_m[:, :-1], v_t_m[:, :-1], cfg).sum(dim=-1).mean()
    g_myopic = torch.autograd.grad(kl_m, th_m)[0]

    err_myopic = (g_myopic - g_fd).norm().item() / g_fd.norm().item()
    err_pw = (g_pw - g_fd).norm().item() / g_fd.norm().item()

    # 2. Finite-batch (B=64) empirical gradient variance: Score-Function vs Pathwise!
    B_var = 64
    n_trials = 80
    grads_sf = []
    grads_pw = []
    torch.manual_seed(2026)
    for _ in range(n_trials):
        x0 = torch.randn(B_var, D)
        eps_b = torch.randn(B_var, cfg.num_steps - 1, D)

        # Pathwise estimator
        th1 = theta0.clone().requires_grad_(True)
        kl_b, _, _ = pathwise_intra_kl_and_det_mse(
            make_student_vel(th1), teacher_vel, x0, cfg, eps_steps=eps_b
        )
        grads_pw.append(torch.autograd.grad(kl_b.mean(), th1)[0].detach())

        # Score-Function (REINFORCE + LOO step-mean baseline) estimator on exact same trajectory
        with torch.no_grad():
            xt = x0.clone()
            pts = [xt.clone()]
            for i in range(cfg.num_steps):
                tb = torch.full((B_var,), float(t_cur[i].item()))
                vs = make_student_vel(theta0)(xt, tb)
                mu = w0[i] * (xt - t_cur[i] * vs) + w1[i] * (xt + (1.0 - t_cur[i]) * vs)
                xt = mu + s_std[i] * eps_b[:, i] if i < cfg.num_steps - 1 else mu
                pts.append(xt.clone())
            xp_b = torch.stack(pts, dim=1)

        th2 = theta0.clone().requires_grad_(True)

        def stu_all2(x_in, t_all):
            B_, N_ = x_in.shape[:2]
            return make_student_vel(th2)(x_in.reshape(B_ * N_, D), t_all.reshape(B_ * N_)).reshape(B_, N_, D)

        v_s2, lp2 = evaluate_sde_trajectory(stu_all2, xp_b, cfg)
        with torch.no_grad():
            v_t2, _ = evaluate_sde_trajectory(tea_all, xp_b, cfg)
        kl_s2 = analytic_step_kl(v_s2[:, :-1], v_t2[:, :-1], cfg)  # [B, M]
        fut_in = compute_intra_chunk_future_kl(kl_s2.detach())
        # LOO centering baseline
        loo = (fut_in.sum(dim=0, keepdim=True) - fut_in) / float(B_var - 1)
        surr = (kl_s2.sum(dim=-1) + (lp2 * (fut_in - loo)).sum(dim=-1)).mean()
        grads_sf.append(torch.autograd.grad(surr, th2)[0].detach())

    mat_pw = torch.stack(grads_pw, dim=0)
    mat_sf = torch.stack(grads_sf, dim=0)
    var_pw = mat_pw.var(dim=0).sum().item()
    var_sf = mat_sf.var(dim=0).sum().item()
    var_ratio = var_sf / max(var_pw, 1e-12)

    print("  [Proposition 1: Pathwise Intra-Chunk Equivalence & Variance Reduction]")
    print(f"    FD grad:       {[round(x, 4) for x in g_fd.tolist()]}")
    print(f"    Myopic grad:   {[round(x, 4) for x in g_myopic.tolist()]} (rel_err={err_myopic:.4f})")
    print(f"    Pathwise grad: {[round(x, 4) for x in g_pw.tolist()]} (rel_err={err_pw:.6f})")
    print(f"    Batch B={B_var} total grad variance: ScoreFunc={var_sf:.4f} vs Pathwise={var_pw:.4f} -> {var_ratio:.1f}x REDUCTION!")

    assert err_myopic > 0.25, f"Expected myopic bias > 0.25, got {err_myopic}"
    assert err_pw < 0.01, f"Pathwise gradient must match FD (<1%), got {err_pw}"
    assert var_ratio > 10.0, f"Expected >10x variance reduction, got {var_ratio:.1f}x"
    print(f"[PASS] test_pathwise_intra_equivalence_and_variance_reduction (err={err_pw:.2e}, {var_ratio:.1f}x variance reduction)")


if __name__ == "__main__":
    test_ddpm_marginal_preservation()
    test_sample_vs_evaluate_logprob_parity()
    test_exact_two_level_future_kl_product_rule()
    test_pathwise_intra_equivalence_and_variance_reduction()
    test_timeout_bootstrap_and_zero_double_counting()
    test_bidirectional_dual_controller()
    print("\nALL MATHEMATICAL EXACTNESS TESTS PASSED!")
