"""Stochastic flow-matching transition kernels, log-probabilities, and exact analytic KL.

Supports Rectified Flow in OpenPI / Pi0.5 convention:
    t = 1.0  -> pure Gaussian noise x_1 ~ N(0, I)
    t = 0.0  -> clean action chunk x_0 = a
    x_t = t * eps + (1 - t) * a
    v_theta(x_t, t, c) predicts v = eps - a = (x_t - a) / t

With N total denoising steps:
    - Steps i = 0, ..., N-2 (M = N-1 steps) are stochastic Gaussian SDE transitions
      from t_i to t_{i+1} = t_i - Delta, where t_0 = 1.0 and t_{N-1} = 1/N.
    - Step i = N-1 (final step from t_{N-1} = 1/N to t_N = 0.0) is strictly
      deterministic: x_0 = x_{t_{N-1}} - t_{N-1} * v_theta(x_{t_{N-1}}, t_{N-1}, c).
      This avoids terminal jitter on precision grasping while receiving explicit
      deterministic velocity MSE boundary supervision (lambda * L_MSE^det).

Supported stochastic kernels for steps i = 0, ..., N-2:
    1. "ddpm_cps" (default / recommended): Exact marginal-preserving finite-step
       Rectified Flow DDPM / Cosine-Sine kernel:
           x_{t'} = (1 - t') * x0_hat + t' * cos(pi*eta/2) * x1_hat + t' * sin(pi*eta/2) * z
       where s_i = t' * sin(pi*eta/2) in (0, t'], so (c_i)^2 + (s_i)^2 = (t')^2
       strictly preserves the linear-interpolant marginal variance at finite Delta
       and never diverges near t -> 0 or t -> 1.
    2. "ddpm_memoryless_scaled": Scaled discrete memoryless-inspired schedule
       s_i = eta * t' * sqrt(1 - (t'/t)^2), c_i = sqrt((t')^2 - s_i^2).
       Strictly satisfies 0 < s_i < t' for all eta in (0, 1].
    3. "flow_sde": Continuous-time Euler-Maruyama Flow-SDE (RLinf / pi_RL):
           sigma_i = eta * sqrt(t_i / (1 - denom_t_i))
           x_{t'} = (1 - t') * x0_hat + (t' - sigma_i^2 * Delta / (2*t_i)) * x1_hat
                    + sqrt(Delta) * sigma_i * z
    4. "const_noise": Constant step noise s_i = min(eta * sqrt(Delta), 0.99 * t'),
       with exact marginal-preserving c_i = sqrt((t')^2 - s_i^2) (Ablation A4).
    5. "flow_ode": Deterministic ODE (s_i = 0 for all steps, used for eval).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

import torch

NoiseMethod = Literal[
    "ddpm_cps",
    "ddpm_memoryless_scaled",
    "flow_sde",
    "const_noise",
    "flow_ode",
]


@dataclass(frozen=True)
class FlowScheduleConfig:
    num_steps: int = 10
    noise_method: NoiseMethod = "ddpm_cps"
    noise_scale: float = 0.25  # eta
    # Optional tail noise taper for the last stochastic steps (e.g., 1.0 = no taper)
    tail_taper: float = 1.0
    # Active dimensions mask: if set, only [:action_horizon_exec, :action_dim_exec]
    # contribute to SDE log-prob and analytic KL.
    action_horizon_exec: Optional[int] = None
    action_dim_exec: Optional[int] = None
    # Whether to normalize the KL cost per active dimension (d_k).
    # Note: log_prob is NEVER divided by d_k (required by the exact product rule!).
    kl_per_dim: bool = True
    # Optional clip on KL weight (only for ablation A4 "clipped_weight" comparison)
    max_kl_weight: Optional[float] = None


def get_timesteps(num_steps: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return timesteps [1.0, (N-1)/N, ..., 1/N, 0.0] of shape [N + 1]."""
    ts = torch.linspace(1.0, 1.0 / num_steps, num_steps, device=device, dtype=dtype)
    return torch.cat([ts, torch.zeros(1, device=device, dtype=dtype)], dim=0)


def step_transition_params(
    cfg: FlowScheduleConfig,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute linear-Gaussian transition parameters for all N steps.

    At step i (t = t_i -> t' = t_{i+1}):
        x0_hat = x_t - t * v
        x1_hat = x_t + (1 - t) * v
        mu     = w0_i * x0_hat + w1_i * x1_hat
               = (w0_i + w1_i) * x_t + ((1 - t) * w1_i - t * w0_i) * v
               = alpha_i * x_t + g_i * v
        x_{t'} = mu + s_i * z,   z ~ N(0, I)

    Returns:
        t_cur:  [N] current timestep t_i
        w0:     [N] weight on x0_hat
        w1:     [N] weight on x1_hat
        s:      [N] Gaussian transition std (s[N-1] == 0.0 strictly!)
        g:      [N] exact multiplier on velocity v_theta in mu = alpha*x_t + g*v
    """
    N = cfg.num_steps
    ts = get_timesteps(N, device=device, dtype=dtype)
    t_cur = ts[:-1]     # [N]: 1.0, ..., 1/N
    t_next = ts[1:]     # [N]: (N-1)/N, ..., 0.0
    delta = t_cur - t_next

    w0 = 1.0 - t_next
    eta = float(cfg.noise_scale)

    # Optional linear taper over the stochastic steps 0..N-2 (1.0 -> tail_taper)
    if N > 1 and cfg.tail_taper != 1.0:
        taper = torch.ones(N, device=device, dtype=dtype)
        taper[:-1] = torch.linspace(1.0, float(cfg.tail_taper), N - 1, device=device, dtype=dtype)
    else:
        taper = torch.ones(N, device=device, dtype=dtype)

    if cfg.noise_method == "flow_ode" or eta <= 0.0:
        w1 = t_next.clone()
        s = torch.zeros_like(t_next)
    elif cfg.noise_method == "ddpm_cps":
        # Exact marginal-preserving Cosine-Sine DDPM kernel:
        # w1^2 + s^2 = t_next^2, and s[N-1] = 0 automatically since t_next[N-1] = 0.
        eta_eff = (eta * taper).clamp(0.0, 0.999)
        angle = (math.pi * 0.5) * eta_eff
        w1 = t_next * torch.cos(angle)
        s = t_next * torch.sin(angle)
    elif cfg.noise_method == "ddpm_memoryless_scaled":
        # Exact marginal-preserving kernel with s_i = eta * t_next * sqrt(1 - (t_next/t_cur)^2)
        eta_eff = (eta * taper).clamp(0.0, 0.999)
        ratio_sq = (t_next / t_cur.clamp(min=1e-6)) ** 2
        s = eta_eff * t_next * torch.sqrt((1.0 - ratio_sq).clamp(min=0.0))
        w1 = torch.sqrt((t_next ** 2 - s ** 2).clamp(min=0.0))
    elif cfg.noise_method == "const_noise":
        # Constant noise magnitude capped below t_next for exact marginal preservation
        raw_s = (eta * taper) * torch.sqrt(delta)
        s = torch.minimum(raw_s, 0.98 * t_next)
        w1 = torch.sqrt((t_next ** 2 - s ** 2).clamp(min=0.0))
    elif cfg.noise_method == "flow_sde":
        # Continuous-time Euler-Maruyama Flow-SDE (RLinf / pi_RL convention)
        denom = torch.where(t_cur >= 1.0 - 1e-6, t_cur[1] if N > 1 else t_cur * 0.5, t_cur)
        sigma_ratio = t_cur / (1.0 - denom).clamp(min=1e-6)
        sigma = (eta * taper) * torch.sqrt(sigma_ratio)
        w1 = t_next - (sigma ** 2) * delta / (2.0 * t_cur.clamp(min=1e-6))
        s = torch.sqrt(delta) * sigma
    else:
        raise ValueError(f"Unsupported noise_method: {cfg.noise_method!r}")

    # Enforce strictly deterministic terminal step i = N-1 (t_{N-1} -> 0)
    w0[-1] = 1.0
    w1[-1] = 0.0
    s[-1] = 0.0

    # Velocity coefficient g_i in mu_i = (w0_i + w1_i)*x_t + g_i*v_theta
    g = (1.0 - t_cur) * w1 - t_cur * w0
    return t_cur, w0, w1, s, g


def slice_active_action(x: torch.Tensor, cfg: FlowScheduleConfig) -> torch.Tensor:
    """Slice tensor [..., H, D] or [..., D] to active executed action dimensions."""
    if x.ndim >= 2:
        h_lim = cfg.action_horizon_exec
        d_lim = cfg.action_dim_exec
        if x.ndim == 2:
            # [B, D]
            return x[:, :d_lim] if d_lim is not None else x
        else:
            # [..., H, D]
            h_slice = slice(None, h_lim) if h_lim is not None else slice(None)
            d_slice = slice(None, d_lim) if d_lim is not None else slice(None)
            return x[..., h_slice, d_slice]
    return x


def active_dim_count(action_shape: Tuple[int, ...], cfg: FlowScheduleConfig) -> int:
    """Number of active scalar action dimensions d_k for KL normalization."""
    if len(action_shape) == 1:
        d = cfg.action_dim_exec if cfg.action_dim_exec is not None else action_shape[0]
        return int(d)
    elif len(action_shape) == 2:
        h = cfg.action_horizon_exec if cfg.action_horizon_exec is not None else action_shape[0]
        d = cfg.action_dim_exec if cfg.action_dim_exec is not None else action_shape[1]
        return int(h) * int(d)
    else:
        raise ValueError(f"Unexpected per-sample action shape: {action_shape}")


def gaussian_step_logprob(
    x_next: torch.Tensor,
    mu: torch.Tensor,
    std: torch.Tensor,
    cfg: FlowScheduleConfig,
) -> torch.Tensor:
    """Exact joint Gaussian log-probability summed over all active action dimensions.

    CRITICAL: Never averages over active dims d_k! The exact two-level product rule
    requires the true joint score function grad log p(x_{i+1} | x_i, c_t).

    Args:
        x_next: [B, ...] next latent state
        mu:     [B, ...] Gaussian mean
        std:    scalar or broadcastable [B, ...] std (> 0 for stochastic steps)
    Returns:
        logp:   [B] joint log-prob per batch item (0 where std == 0)
    """
    x_act = slice_active_action(x_next, cfg).float()
    mu_act = slice_active_action(mu, cfg).float()
    std_f = torch.as_tensor(std, device=x_act.device, dtype=torch.float32)
    while std_f.ndim < x_act.ndim:
        std_f = std_f.unsqueeze(-1)
    zero_mask = std_f <= 0.0
    std_safe = torch.where(zero_mask, torch.ones_like(std_f), std_f)
    elem_lp = (
        -torch.log(std_safe)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((x_act - mu_act) / std_safe) ** 2
    )
    elem_lp = torch.where(zero_mask, torch.zeros_like(elem_lp), elem_lp)
    reduce_dims = tuple(range(1, elem_lp.ndim))
    return elem_lp.sum(dim=reduce_dims)


def analytic_step_kl(
    v_student: torch.Tensor,
    v_teacher: torch.Tensor,
    cfg: FlowScheduleConfig,
    step_indices: Optional[torch.Tensor] = None,
    detach_teacher: bool = True,
) -> torch.Tensor:
    """Exact closed-form Gaussian transition KL for stochastic steps i in 0..N-2.

    KL(N(mu_S, s_i^2 I) || N(mu_T, s_i^2 I)) = (g_i^2 / (2 s_i^2)) * ||v_S - v_T||_2^2

    Args:
        v_student: [B, M, ...] student velocities on stochastic steps (M = N-1)
        v_teacher: [B, M, ...] teacher velocities on stochastic steps (detached)
        cfg:       FlowScheduleConfig
        step_indices: optional [M] step indices (defaults to 0..M-1)
    Returns:
        kl_steps: [B, M] exact per-step KL (normalized by d_k if cfg.kl_per_dim=True)
    """
    device = v_student.device
    t_cur, w0, w1, s, g = step_transition_params(cfg, device=device, dtype=torch.float32)
    M = cfg.num_steps - 1
    if step_indices is None:
        idx = torch.arange(M, device=device, dtype=torch.long)
    else:
        idx = step_indices.to(device=device, dtype=torch.long)

    s_sel = s[idx]  # [M]
    g_sel = g[idx]  # [M]
    valid = s_sel > 0.0
    weights = torch.where(
        valid,
        (g_sel ** 2) / (2.0 * (s_sel.clamp(min=1e-8) ** 2)),
        torch.zeros_like(g_sel),
    )
    if cfg.max_kl_weight is not None:
        weights = weights.clamp(max=float(cfg.max_kl_weight))

    # Slice active action dimensions (keep leading [B, M] dims intact)
    v_s = slice_active_action(v_student, cfg).float()
    v_t_raw = v_teacher.detach() if detach_teacher else v_teacher
    v_t = slice_active_action(v_t_raw, cfg).float()
    sq_diff = (v_s - v_t) ** 2
    reduce_dims = tuple(range(2, sq_diff.ndim))
    sq_norm = sq_diff.sum(dim=reduce_dims)  # [B, M]

    if cfg.kl_per_dim:
        d_k = 1
        for dim_sz in v_s.shape[2:]:
            d_k *= int(dim_sz)
        sq_norm = sq_norm / float(max(d_k, 1))

    # Broadcast weights [M] -> [1, M]
    return sq_norm * weights.unsqueeze(0)


def terminal_det_mse(
    v_student_last: torch.Tensor,
    v_teacher_last: torch.Tensor,
    cfg: FlowScheduleConfig,
    detach_teacher: bool = True,
) -> torch.Tensor:
    """Deterministic boundary velocity MSE on the final step i = N-1.

    Returns:
        mse_per_sample: [B] mean squared velocity error over active action dims.
    """
    v_s = slice_active_action(v_student_last, cfg).float()
    v_t_raw = v_teacher_last.detach() if detach_teacher else v_teacher_last
    v_t = slice_active_action(v_t_raw, cfg).float()
    reduce_dims = tuple(range(1, v_s.ndim))
    return ((v_s - v_t) ** 2).mean(dim=reduce_dims)


def pathwise_intra_kl_and_det_mse(
    student_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    teacher_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_init: torch.Tensor,
    cfg: FlowScheduleConfig,
    *,
    eps_steps: Optional[torch.Tensor] = None,
    x_path_rollout: Optional[torch.Tensor] = None,
    intra_discount: float = 1.0,
    detach_teacher_input: bool = False,
    unsupervised_tail_steps: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact (optionally discounted & rollout-anchored) pathwise intra-chunk KL + terminal MSE.

    Differentiates sum_{j=0}^{M-1} KL(p_theta(.|x_j(theta)) || p_T(.|x_j(theta)))
    and L_MSE^det(x_{N-1}(theta)) directly through the differentiable N-step flow
    denoising chain x_0 -> x_1(theta) -> ... -> x_N(theta).

    Key features:
      - When `x_path_rollout` ([B, N+1, ...]) is provided, anchors forward states
        strictly to the exact on-policy rollout path via x_{i+1} = mu_i + (x_{i+1}^old - mu_i.detach()),
        preserving exact pathwise Jacobians d x_{i+1} / d theta with zero re-sampling mismatch.
      - `intra_discount` (gamma_intra in [0, 1]) exponentially discounts k-step-ahead
        pathwise Jacobians by gamma_intra^k (exact intra-chunk analogue of RL gamma),
        preventing multi-step neural-teacher Jacobian exploitation while keeping exact
        zero-score-variance short-horizon intra-chunk lookahead!

    Returns:
        loss_kl_per_sample:  [B] pathwise differentiable intra-chunk path KL
        loss_det_per_sample: [B] pathwise differentiable terminal boundary MSE
        kl_steps_detached:   [B, M] per-step analytic KL values (for logging/diagnostics)
    """
    B = x_init.shape[0]
    device = x_init.device
    dtype = x_init.dtype
    N = cfg.num_steps
    M = N - 1
    t_cur, w0, w1, s, _ = step_transition_params(cfg, device=device, dtype=torch.float32)

    x_t = x_path_rollout[:, 0].detach() if x_path_rollout is not None else x_init.detach()
    v_s_list = []
    v_t_list = []

    for i in range(N):
        t_batch = torch.full((B,), float(t_cur[i].item()), device=device, dtype=dtype)
        v_s = student_velocity_fn(x_t, t_batch)
        x_for_t = x_t.detach() if detach_teacher_input else x_t
        v_t = teacher_velocity_fn(x_for_t, t_batch)
        v_s_list.append(v_s)
        v_t_list.append(v_t)

        if i < N - 1:
            x_f = x_t.float()
            v_f = v_s.float()
            ti = t_cur[i]
            x0_hat = x_f - ti * v_f
            x1_hat = x_f + (1.0 - ti) * v_f
            mu = w0[i] * x0_hat + w1[i] * x1_hat
            if x_path_rollout is not None:
                # Exact on-policy rollout-anchored reparameterization (exact forward + exact Jacobian!)
                x_next_f = mu + (x_path_rollout[:, i + 1].float().detach() - mu.detach())
            else:
                si = s[i]
                if float(si.item()) > 0.0:
                    eps_i = eps_steps[:, i].float().detach() if eps_steps is not None else torch.randn_like(x_f)
                    x_next_f = mu + si * eps_i
                else:
                    x_next_f = mu
            if float(intra_discount) < 1.0:
                gd = float(intra_discount)
                x_next_f = gd * x_next_f + (1.0 - gd) * x_next_f.detach()
            x_t = x_next_f.to(dtype=dtype)

    v_s_all = torch.stack(v_s_list, dim=1)  # [B, N, ...]
    v_t_all = torch.stack(v_t_list, dim=1)  # [B, N, ...]

    kl_steps = analytic_step_kl(
        v_s_all[:, :M], v_t_all[:, :M], cfg, detach_teacher=detach_teacher_input
    )  # [B, M]
    if unsupervised_tail_steps > 0:
        keep = max(0, M - unsupervised_tail_steps)
        kl_steps_eff = kl_steps[:, :keep]
        loss_det = torch.zeros(B, device=device, dtype=torch.float32)
    else:
        kl_steps_eff = kl_steps
        loss_det = terminal_det_mse(
            v_s_all[:, -1], v_t_all[:, -1], cfg, detach_teacher=detach_teacher_input
        )
    loss_kl = kl_steps_eff.sum(dim=-1)
    return loss_kl, loss_det, kl_steps.detach()


@torch.no_grad()
def sample_sde_trajectory(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: torch.Tensor,
    cfg: FlowScheduleConfig,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run N-step flow denoising: first N-1 steps stochastic SDE, last step deterministic.

    Args:
        velocity_fn: callable(x_t: [B, ...], t_scalar_batch: [B]) -> v_t: [B, ...]
        noise:       [B, ...] initial Gaussian noise x_1 ~ N(0, I)
        cfg:         FlowScheduleConfig
    Returns:
        x_0:         [B, ...] final clean action chunk
        x_path:      [B, N+1, ...] full latent trajectory [x_{t_0}, x_{t_1}, ..., x_{t_N}=x_0]
        logp_steps:  [B, N-1] exact joint log-probs for stochastic steps i = 0..N-2
    """
    B = noise.shape[0]
    device = noise.device
    dtype = noise.dtype
    N = cfg.num_steps
    t_cur, w0, w1, s, _ = step_transition_params(cfg, device=device, dtype=torch.float32)

    x_t = noise.clone()
    path = [x_t.clone()]
    logps = []

    for i in range(N):
        t_batch = torch.full((B,), float(t_cur[i].item()), device=device, dtype=dtype)
        v_t = velocity_fn(x_t, t_batch)
        x_f = x_t.float()
        v_f = v_t.float()
        ti = t_cur[i]
        x0_hat = x_f - ti * v_f
        x1_hat = x_f + (1.0 - ti) * v_f
        mu = w0[i] * x0_hat + w1[i] * x1_hat
        si = s[i]

        if i < N - 1:
            if float(si.item()) > 0.0:
                if generator is not None:
                    eps = torch.randn(x_f.shape, device=device, dtype=torch.float32, generator=generator)
                else:
                    eps = torch.randn_like(x_f)
                x_next_f = mu + si * eps
                lp = gaussian_step_logprob(x_next_f, mu, si, cfg)
            else:
                x_next_f = mu
                lp = torch.zeros(B, device=device, dtype=torch.float32)
            logps.append(lp)
            x_t = x_next_f.to(dtype=dtype)
        else:
            # Final step i = N-1 is strictly deterministic
            x_t = mu.to(dtype=dtype)
        path.append(x_t.clone())

    x_path = torch.stack(path, dim=1)  # [B, N+1, ...]
    if logps:
        logp_steps = torch.stack(logps, dim=1)  # [B, N-1]
    else:
        logp_steps = torch.zeros((B, 0), device=device, dtype=torch.float32)
    return x_t, x_path, logp_steps


def sde_logprobs_from_velocities(
    v_all: torch.Tensor,
    x_path: torch.Tensor,
    cfg: FlowScheduleConfig,
) -> torch.Tensor:
    """Compute exact per-step joint Gaussian log-probs [B, N-1] from velocities and x_path."""
    B = x_path.shape[0]
    N = cfg.num_steps
    M = N - 1
    device = x_path.device
    if M == 0:
        return torch.zeros((B, 0), device=device, dtype=torch.float32)

    t_cur, w0, w1, s, _ = step_transition_params(cfg, device=device, dtype=torch.float32)
    x_s = x_path[:, :M].float()
    x_next_s = x_path[:, 1 : M + 1].float()
    v_s = v_all[:, :M].float()

    extra_dims = (1,) * (x_s.ndim - 2)
    t_b = t_cur[:M].view(1, M, *extra_dims)
    w0_b = w0[:M].view(1, M, *extra_dims)
    w1_b = w1[:M].view(1, M, *extra_dims)
    s_b = s[:M].view(1, M, *extra_dims)

    x0_hat = x_s - t_b * v_s
    x1_hat = x_s + (1.0 - t_b) * v_s
    mu = w0_b * x0_hat + w1_b * x1_hat

    x_act = slice_active_action(x_next_s, cfg)
    mu_act = slice_active_action(mu, cfg)
    zero_mask = s_b <= 0.0
    s_safe = torch.where(zero_mask, torch.ones_like(s_b), s_b)
    elem_lp = (
        -torch.log(s_safe)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((x_act - mu_act) / s_safe) ** 2
    )
    elem_lp = torch.where(zero_mask, torch.zeros_like(elem_lp), elem_lp)
    reduce_dims = tuple(range(2, elem_lp.ndim))
    return elem_lp.sum(dim=reduce_dims)  # [B, M]


def evaluate_sde_trajectory(
    velocity_all_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_path: torch.Tensor,
    cfg: FlowScheduleConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiably evaluate velocities and per-step SDE log-probs along a stored x_path.

    Args:
        velocity_all_fn: callable(x_inputs: [B, N, ...], t_steps: [B, N]) -> v_all: [B, N, ...]
        x_path:          [B, N+1, ...] stored denoising path from rollout
        cfg:             FlowScheduleConfig
    Returns:
        v_all:           [B, N, ...] predicted velocity at each step i = 0..N-1
        logp_steps:      [B, N-1] differentiable joint log-probs for stochastic steps i = 0..N-2
    """
    B = x_path.shape[0]
    N = cfg.num_steps
    device = x_path.device
    t_cur, _, _, _, _ = step_transition_params(cfg, device=device, dtype=torch.float32)

    x_inputs = x_path[:, :-1]  # [B, N, ...]
    t_batch = t_cur.unsqueeze(0).expand(B, N).to(dtype=x_path.dtype)
    v_all = velocity_all_fn(x_inputs, t_batch)  # [B, N, ...]
    logp_steps = sde_logprobs_from_velocities(v_all, x_path, cfg)
    return v_all, logp_steps
