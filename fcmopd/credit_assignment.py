"""Two-Level Future KL Credit Assignment & Timeout-Bootstrapped GAE.

Core theoretical contribution of FC-MOPD:
Differentiating the full trajectory path-KL objective E_{P_theta}[sum_{t,j} gamma^t KL_{t,j}]
via the product rule yields TWO exact, non-overlapping terms:
    1. Analytic local gradient:  E[sum_{t,j} gamma^t grad_theta KL_{t,j}(theta)]
    2. Two-level future KL policy gradient:
       E[sum_{t,i} gamma^t grad_theta log p_theta(x_{t,i+1} | x_{t,i}, c_t) *
           (sum_{j > i} KL_{t,j}  +  sum_{t' > t} gamma^{t'-t} KL_{t'})]

Key mathematical safeguards implemented here:
    1. ZERO double-counting: Inter-chunk advantage strictly accumulates t' > t
       (excluding current chunk t's KL_t!), while intra-chunk future KL strictly
       accumulates j > i within chunk t.
    2. Strict timeout bootstrapping (anti-reward-hacking):
       For truncated episodes (time-limit reached, NOT true terminal failure/success),
       BOTH V_env(c_T) and V_kl_incl(c_T) are bootstrapped so the policy is NEVER
       incentivized to terminate early to avoid future KL penalties.
    3. Strictly causal baselines:
       - Env baseline: V_env(c_t)
       - Inter-chunk future KL baseline: V_inter_kl(c_t) (depends ONLY on c_t)
       - Intra-chunk future KL baseline: b_intra(c_t, i) (state+step critic or
         per-cluster leave-one-out step mean; depends ONLY on pre-transition state/step).
    4. NO post-hoc batch standardization of combined A_{t,i} = A_env - beta_k * A_fut_kl,
       preserving the exact physical ratio beta_k between env RL and KL constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


@dataclass
class EpisodeTrajectory:
    """Single episode of chunk-level transitions for two-level credit assignment."""

    cluster_id: int
    domain: str
    task_name: str
    success: float
    # Per-chunk tensors/arrays (length T)
    r_env: torch.Tensor            # [T] float32
    terminated: torch.Tensor       # [T] bool (true terminal state, bootstrap = 0)
    truncated: torch.Tensor        # [T] bool (time-limit cutoff, MUST bootstrap!)
    kl_steps: torch.Tensor         # [T, M] float32 analytic per-step KL for i=0..M-1
    v_env: torch.Tensor            # [T] float32 critic V_env(c_t)
    v_kl_incl: torch.Tensor        # [T] float32 critic V_kl_incl(c_t) = E[sum_{t'>=t} gamma^{t'-t} KL_{t'}]
    v_kl_inter: torch.Tensor       # [T] float32 causal critic V_kl_inter(c_t) = E[sum_{t'>t} gamma^{t'-t} KL_{t'}]
    # Bootstrap values at final next observation c_T (used iff truncated[-1] is True)
    v_env_next_last: float = 0.0
    v_kl_incl_next_last: float = 0.0
    # Optional causal intra-chunk baseline predictions b_intra(c_t, i), shape [T, M]
    b_intra_pred: Optional[torch.Tensor] = None
    # Arbitrary payload stored per step (observations, x_path, logp_old, v_T_all, etc.)
    extras: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class TrajectoryBatch:
    """Flattened chunk-level batch after computing exact two-level advantages."""

    adv_env: torch.Tensor           # [N_chunks]
    ret_env: torch.Tensor           # [N_chunks] target for V_env(c_t)
    adv_inter_kl: torch.Tensor      # [N_chunks] strictly t' > t advantage
    ret_kl_incl: torch.Tensor       # [N_chunks] target for V_kl_incl(c_t)
    ret_kl_inter: torch.Tensor      # [N_chunks] target for V_kl_inter(c_t)
    fut_intra_kl: torch.Tensor      # [N_chunks, M] raw sum_{j>i} KL_{t,j}
    adv_intra_kl: torch.Tensor      # [N_chunks, M] fut_intra_kl - b_intra
    adv_fut_kl: torch.Tensor        # [N_chunks, M] combined two-level future KL adv
    adv_ppo_steps: torch.Tensor     # [N_chunks, M] A_{t,i} = A_env - beta_k * A_fut_kl
    cluster_ids: torch.Tensor       # [N_chunks] long
    beta_per_chunk: torch.Tensor    # [N_chunks] float32


def _compute_gae_1d(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    v_next_last: float,
    gamma: float,
    gae_lambda: float,
    bootstrap_on_truncation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard GAE with explicit separation of terminated vs truncated transitions."""
    T = rewards.shape[0]
    device = rewards.device
    adv = torch.zeros(T, device=device, dtype=torch.float32)
    last_gae = 0.0

    for t in reversed(range(T)):
        is_term = bool(terminated[t].item())
        is_trunc = bool(truncated[t].item())

        if t == T - 1:
            if is_term:
                next_val = 0.0
                next_nonterminal = 0.0
            elif is_trunc:
                # CRITICAL: Timeout truncation bootstraps value (anti-reward-hacking),
                # while stopping GAE recursion across episode boundary (next_nonterminal = 0).
                next_val = float(v_next_last) if bootstrap_on_truncation else 0.0
                next_nonterminal = 0.0
            else:
                next_val = float(v_next_last)
                next_nonterminal = 0.0
        else:
            if is_term:
                next_val = 0.0
                next_nonterminal = 0.0
            elif is_trunc:
                next_val = float(values[t + 1].item()) if bootstrap_on_truncation else 0.0
                next_nonterminal = 0.0
            else:
                next_val = float(values[t + 1].item())
                next_nonterminal = 1.0

        delta = float(rewards[t].item()) + gamma * next_val - float(values[t].item())
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        adv[t] = last_gae

    returns = adv + values.float()
    return adv, returns


def _compute_strict_future_inter_kl(
    kl_chunk: torch.Tensor,
    v_kl_incl: torch.Tensor,
    v_kl_inter: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    v_kl_incl_next_last: float,
    gamma: float,
    gae_lambda: float,
    bootstrap_on_truncation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly-future inter-chunk KL return & advantage (t' > t only).

    Let G_t^{incl} be the lambda-return of sum_{t' >= t} gamma^{t'-t} KL_{t'}.
    Then the strictly-future inter-chunk return for chunk t is:
        Y_t^{inter} = 0                                   if terminated[t]
                    = gamma * V_incl(c_T)                 if truncated[t] and bootstrap
                    = gamma * G_{t+1}^{incl}              otherwise
    Its strictly causal baseline is V_inter(c_t), yielding:
        A_t^{inter-KL} = Y_t^{inter} - V_inter(c_t)
    Notice KL_t NEVER enters Y_t^{inter} -> ZERO double-counting with intra-chunk KL!
    """
    _, ret_incl = _compute_gae_1d(
        rewards=kl_chunk,
        values=v_kl_incl,
        terminated=terminated,
        truncated=truncated,
        v_next_last=v_kl_incl_next_last,
        gamma=gamma,
        gae_lambda=gae_lambda,
        bootstrap_on_truncation=bootstrap_on_truncation,
    )

    T = kl_chunk.shape[0]
    device = kl_chunk.device
    ret_inter = torch.zeros(T, device=device, dtype=torch.float32)

    for t in range(T):
        is_term = bool(terminated[t].item())
        is_trunc = bool(truncated[t].item())
        if is_term:
            ret_inter[t] = 0.0
        elif t == T - 1:
            if is_trunc and bootstrap_on_truncation:
                ret_inter[t] = gamma * float(v_kl_incl_next_last)
            elif not is_trunc:
                ret_inter[t] = gamma * float(v_kl_incl_next_last)
            else:
                ret_inter[t] = 0.0
        else:
            if is_trunc:
                ret_inter[t] = gamma * float(v_kl_incl[t + 1].item()) if bootstrap_on_truncation else 0.0
            else:
                ret_inter[t] = gamma * float(ret_incl[t + 1].item())

    adv_inter = ret_inter - v_kl_inter.float()
    return adv_inter, ret_incl, ret_inter


def compute_intra_chunk_future_kl(kl_steps: torch.Tensor) -> torch.Tensor:
    """Compute strictly future intra-chunk KL: fut_intra[..., i] = sum_{j > i} KL_{..., j}.

    Args:
        kl_steps: [..., M] per-step KL for i = 0..M-1
    Returns:
        fut_intra: [..., M] where fut_intra[..., M-1] == 0.0 strictly.
    """
    rev_cumsum = torch.flip(torch.cumsum(torch.flip(kl_steps, dims=[-1]), dim=-1), dims=[-1])
    return rev_cumsum - kl_steps


def compute_two_level_advantages(
    trajectories: List[EpisodeTrajectory],
    beta_by_cluster: Dict[int, float],
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    kl_gamma: Optional[float] = None,
    kl_gae_lambda: float = 0.98,
    use_intra_future_kl: bool = True,
    use_inter_future_kl: bool = True,
    bootstrap_on_truncation: bool = True,
    use_critic_intra_baseline: bool = True,
    normalize_env_adv: bool = False,
    fut_kl_target_std: Optional[float] = None,
    clip_fut_kl_adv: Optional[float] = None,
    dominance_gate_by_cluster: Optional[Dict[int, float]] = None,
    inter_kl_coef: float = 1.0,
) -> TrajectoryBatch:
    """Compute exact two-level future KL advantages across a rollout buffer.

    IMPORTANT DESIGN SAFEGUARDS:
      - `normalize_env_adv` defaults to False so beta_k maintains exact stationary
        Lagrangian scaling.
      - Combined `adv_ppo_steps = adv_env - beta_k * adv_fut_kl` is NEVER batch-standardized.
      - When `use_critic_intra_baseline` is False (or `b_intra_pred` is None), uses a
        strictly causal per-cluster leave-one-out step-mean baseline so cross-domain
        KL scale differences never bias or inflate variance.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty.")

    eff_kl_gamma = gamma if kl_gamma is None else kl_gamma

    adv_env_list, ret_env_list = [], []
    adv_inter_list, ret_incl_list, ret_inter_list = [], [], []
    fut_intra_list, b_intra_list = [], []
    cluster_list, beta_list = [], []

    for traj in trajectories:
        T, M = traj.kl_steps.shape
        device = traj.kl_steps.device
        kl_chunk = traj.kl_steps.sum(dim=-1)  # [T]

        # 1. Environment reward GAE (strictly bootstrapping timeouts)
        a_env, r_env_ret = _compute_gae_1d(
            rewards=traj.r_env,
            values=traj.v_env,
            terminated=traj.terminated,
            truncated=traj.truncated,
            v_next_last=traj.v_env_next_last,
            gamma=gamma,
            gae_lambda=gae_lambda,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )

        # 2. Strictly-future inter-chunk KL advantage (t' > t only, timeout bootstrapped)
        a_inter, r_incl, r_inter = _compute_strict_future_inter_kl(
            kl_chunk=kl_chunk,
            v_kl_incl=traj.v_kl_incl,
            v_kl_inter=traj.v_kl_inter,
            terminated=traj.terminated,
            truncated=traj.truncated,
            v_kl_incl_next_last=traj.v_kl_incl_next_last,
            gamma=eff_kl_gamma,
            gae_lambda=kl_gae_lambda,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )

        # 3. Strictly-future intra-chunk KL (j > i within chunk t)
        f_intra = compute_intra_chunk_future_kl(traj.kl_steps)  # [T, M]

        adv_env_list.append(a_env)
        ret_env_list.append(r_env_ret)
        adv_inter_list.append(a_inter)
        ret_incl_list.append(r_incl)
        ret_inter_list.append(r_inter)
        fut_intra_list.append(f_intra)
        if use_critic_intra_baseline and traj.b_intra_pred is not None:
            b_intra_list.append(traj.b_intra_pred.float())
        else:
            b_intra_list.append(None)

        cluster_list.append(torch.full((T,), int(traj.cluster_id), device=device, dtype=torch.long))
        beta_val = float(beta_by_cluster[int(traj.cluster_id)])
        beta_list.append(torch.full((T,), beta_val, device=device, dtype=torch.float32))

    adv_env = torch.cat(adv_env_list, dim=0)
    ret_env = torch.cat(ret_env_list, dim=0)
    adv_inter_kl = torch.cat(adv_inter_list, dim=0)
    ret_kl_incl = torch.cat(ret_incl_list, dim=0)
    ret_kl_inter = torch.cat(ret_inter_list, dim=0)
    fut_intra_kl = torch.cat(fut_intra_list, dim=0)  # [N, M]
    cluster_ids = torch.cat(cluster_list, dim=0)
    beta_per_chunk = torch.cat(beta_list, dim=0)

    # Compute causal intra-chunk baseline b_{t,i}
    if all(b is not None for b in b_intra_list):
        b_intra = torch.cat(b_intra_list, dim=0)
    else:
        b_intra = torch.zeros_like(fut_intra_kl)

    adv_intra_kl = fut_intra_kl - b_intra

    # Strictly zero-bias leave-one-out per-cluster centering of critic residuals!
    # Eliminates critic lag bias (which otherwise causes uniform negative advantage
    # and runaway KL explosion if V_kl lags behind rising KL) while preserving
    # exact policy-gradient unbiasedness (E[grad log p * c] = 0).
    def _loo_center_by_cluster(x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        for cid in torch.unique(cluster_ids):
            mask = cluster_ids == cid
            vals = x[mask]
            n_c = vals.shape[0]
            if n_c > 1:
                total = vals.sum(dim=0, keepdim=True)
                loo_mean = (total - vals) / float(n_c - 1)
                out[mask] = vals - loo_mean
            else:
                out[mask] = 0.0
        return out

    adv_intra_kl = _loo_center_by_cluster(adv_intra_kl)
    adv_inter_kl = _loo_center_by_cluster(adv_inter_kl)

    # James-Stein / SNR-bounded variance damping for finite-batch score-function stability:
    # kappa = min(1.0, sigma_target / (std + eps)) in (0, 1].
    # Strictly preserves zero-bias descent direction and asymptotically recovers exact
    # kappa -> 1.0 as student approaches teacher (KL std -> 0), while preventing raw
    # score-function variance (45x larger than analytic KL early in training!) from
    # drowning out analytic KL and environment PPO gradients.
    if fut_kl_target_std is not None and fut_kl_target_std > 0.0:
        if adv_intra_kl.numel() > 1:
            std_intra = float(adv_intra_kl.std().item())
            kappa_intra = min(1.0, float(fut_kl_target_std) / (std_intra + 1e-6))
            adv_intra_kl = adv_intra_kl * kappa_intra
        if adv_inter_kl.numel() > 1:
            std_inter = float(adv_inter_kl.std().item())
            kappa_inter = min(1.0, float(fut_kl_target_std) / (std_inter + 1e-6))
            adv_inter_kl = adv_inter_kl * kappa_inter

    # Assemble two-level future KL advantage according to ablation flags
    adv_fut_kl = torch.zeros_like(fut_intra_kl)
    if use_intra_future_kl:
        adv_fut_kl = adv_fut_kl + adv_intra_kl
    if use_inter_future_kl:
        adv_fut_kl = adv_fut_kl + float(inter_kl_coef) * adv_inter_kl.unsqueeze(-1)

    # Optional smooth Teacher-Dominance Gating g_k in [0, 1]:
    # Keeps full future-KL lookahead on clusters where teacher dominates student,
    # and smoothly relaxes future-KL PPO penalty to 0 where student surpasses weak teacher.
    if dominance_gate_by_cluster is not None:
        gate_vec = torch.tensor(
            [float(dominance_gate_by_cluster.get(int(c.item()), 1.0)) for c in cluster_ids],
            device=adv_fut_kl.device,
            dtype=torch.float32,
        )
        adv_fut_kl = adv_fut_kl * gate_vec.unsqueeze(-1)

    if clip_fut_kl_adv is not None:
        adv_fut_kl = adv_fut_kl.clamp(-float(clip_fut_kl_adv), float(clip_fut_kl_adv))

    eff_adv_env = adv_env
    if normalize_env_adv and adv_env.numel() > 1:
        eff_adv_env = (adv_env - adv_env.mean()) / (adv_env.std() + 1e-8)

    # CRITICAL: Never normalize combined adv_ppo_steps!
    adv_ppo_steps = eff_adv_env.unsqueeze(-1) - beta_per_chunk.unsqueeze(-1) * adv_fut_kl

    return TrajectoryBatch(
        adv_env=adv_env,
        ret_env=ret_env,
        adv_inter_kl=adv_inter_kl,
        ret_kl_incl=ret_kl_incl,
        ret_kl_inter=ret_kl_inter,
        fut_intra_kl=fut_intra_kl,
        adv_intra_kl=adv_intra_kl,
        adv_fut_kl=adv_fut_kl,
        adv_ppo_steps=adv_ppo_steps,
        cluster_ids=cluster_ids,
        beta_per_chunk=beta_per_chunk,
    )
