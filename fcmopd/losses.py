"""Unified loss computation for FC-MOPD and all controlled baselines.

Methods supported via `method`:
  - "velocity_mopd" (G1): Pure distillation = beta * L_KL^SDE + lambda * L_MSE^det
  - "mopd_env_ppo"  (G2): Env PPO + myopic analytic KL + det MSE (NO future KL)
  - "fc_mopd"       (G3): Full FC-MOPD = Per-step SDE-PPO(A_env - beta*A_fut_kl)
                          + beta * L_KL^SDE + lambda * L_MSE^det
  - "reopd"         (G4): ReOPD-Flow baseline (current-step teacher signal + env GAE
                          with global annealing and leader-follower directional gating)
  - "pure_rl"           : Pure SDE-PPO (no teacher KL or det MSE)

CRITICAL ENGINEERING SAFEGUARDS:
  1. Per-denoising-step PPO surrogate loss summed over i=0..M-1 (NEVER averaged over
     M*H*D dims, which would silently shrink PPO gradient by ~500x relative to L_KL!).
  2. Never multiplies PPO loss by sampling weights w_k (unless explicitly running
     the broken ablation `ablate_multiply_wk_into_ppo=True` for Ablation A3!).
  3. Returns exact per-step approximate PPO KL for early stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional

import torch
import torch.nn.functional as F

from .flow_sde import FlowScheduleConfig, analytic_step_kl, sde_logprobs_from_velocities, terminal_det_mse

MethodType = Literal[
    "velocity_mopd",
    "mopd_env_ppo",
    "fc_mopd",
    "reopd",
    "pure_rl",
]


@dataclass
class FCMOPDLossConfig:
    method: MethodType = "fc_mopd"
    ppo_clip_eps: float = 0.2
    log_ratio_clip: float = 10.0
    lambda_det: float = 1.0           # Weight on terminal deterministic step MSE
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.0
    reopd_alpha: float = 0.5          # Current ReOPD teacher dominance weight in [0, 1]
    reopd_directional_gate: bool = True
    # Only for Ablation A3: intentionally broken coupling w_k * L_PPO
    ablate_multiply_wk_into_ppo: bool = False
    # Only for Ablation A2: disable terminal MSE or leave tail steps unsupervised
    unsupervised_tail_steps: int = 0
    # Unified Lagrangian scaling: scale terminal det MSE proportionally to beta_k / det_beta_ref
    # so weak-teacher clusters smoothly unlock their final action when beta_k -> beta_min!
    scale_det_with_beta: bool = False
    det_beta_ref: float = 0.50


def compute_fcmopd_loss(
    *,
    v_student_all: torch.Tensor,      # [B, N, ...]
    v_teacher_all: torch.Tensor,      # [B, N, ...] (detached)
    logp_new_steps: torch.Tensor,     # [B, M] (M = N-1)
    logp_old_steps: torch.Tensor,     # [B, M] (detached)
    adv_ppo_steps: torch.Tensor,      # [B, M] A_{t,i} (for G3/G2/pure_rl)
    adv_env: torch.Tensor,            # [B] env GAE advantage (for G4 ReOPD)
    beta_batch: torch.Tensor,         # [B] cluster dual multiplier beta_k
    v_env_pred: torch.Tensor,         # [B]
    ret_env: torch.Tensor,            # [B]
    v_kl_incl_pred: torch.Tensor,     # [B]
    ret_kl_incl: torch.Tensor,        # [B]
    v_kl_inter_pred: torch.Tensor,    # [B]
    ret_kl_inter: torch.Tensor,       # [B]
    b_intra_pred: Optional[torch.Tensor],   # [B, M] or None
    fut_intra_kl: torch.Tensor,       # [B, M]
    flow_cfg: FlowScheduleConfig,
    loss_cfg: FCMOPDLossConfig,
    ppo_active: bool = True,
    sample_weights_batch: Optional[torch.Tensor] = None,
    x_path: Optional[torch.Tensor] = None,
    loss_kl_override: Optional[torch.Tensor] = None,
    loss_det_override: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute unified actor + distillation + dual-head critic loss."""
    B, N = v_student_all.shape[:2]
    M = N - 1
    device = v_student_all.device

    # 1. Analytic (or Pathwise Reparameterized) SDE path KL on stochastic steps i = 0..M-1
    if loss_kl_override is not None:
        loss_kl_per_sample = loss_kl_override.float()
    else:
        kl_steps = analytic_step_kl(v_student_all[:, :M], v_teacher_all[:, :M], flow_cfg)  # [B, M]
        if loss_cfg.unsupervised_tail_steps > 0:
            # Ablation A2: zero out last K stochastic steps to reproduce terminal drift bug
            keep = max(0, M - loss_cfg.unsupervised_tail_steps)
            kl_steps = kl_steps[:, :keep]
        loss_kl_per_sample = kl_steps.sum(dim=-1)  # [B]

    # 2. Terminal deterministic velocity MSE on final step i = N-1
    if loss_det_override is not None:
        loss_det_per_sample = loss_det_override.float() if (loss_cfg.lambda_det > 0.0 and loss_cfg.unsupervised_tail_steps == 0) else torch.zeros(B, device=device, dtype=torch.float32)
    elif loss_cfg.lambda_det > 0.0 and loss_cfg.unsupervised_tail_steps == 0:
        loss_det_per_sample = terminal_det_mse(v_student_all[:, -1], v_teacher_all[:, -1], flow_cfg)
    else:
        loss_det_per_sample = torch.zeros(B, device=device, dtype=torch.float32)

    # 3. Per-denoising-step PPO surrogate loss
    log_ratio = (logp_new_steps - logp_old_steps.detach()).clamp(
        -loss_cfg.log_ratio_clip, loss_cfg.log_ratio_clip
    )  # [B, M]
    ratio = torch.exp(log_ratio)
    # Non-negative Schulman k3 KL estimator: E[(r - 1) - log r] >= 0 strictly!
    approx_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_frac = ((ratio - 1.0).abs() > loss_cfg.ppo_clip_eps).float().mean()

    if loss_cfg.method == "velocity_mopd" or not ppo_active:
        loss_ppo_per_sample = torch.zeros(B, device=device, dtype=torch.float32)
    elif loss_cfg.method == "reopd":
        # ReOPD-Flow baseline (Yan et al., Dec 2026):
        # Exact current-step myopic teacher transition log-likelihood ratio:
        #   A^T_{t,i} = log p_T(x_{t,i+1} | x_{t,i}, c_t) - log p_S(x_{t,i+1} | x_{t,i}, c_t)
        # combined with env GAE via stage-adaptive leader-follower directional gating
        # and global linear annealing alpha -> 0 (NO future KL credit assignment!).
        alpha = float(loss_cfg.reopd_alpha)
        if x_path is not None:
            with torch.no_grad():
                lp_teacher = sde_logprobs_from_velocities(v_teacher_all.detach(), x_path, flow_cfg)
            raw_t = (lp_teacher - logp_old_steps.detach()).float()  # [B, M]
            teacher_sig = raw_t - raw_t.mean(dim=0, keepdim=True)
            t_std = teacher_sig.std(unbiased=False).clamp(min=1e-6)
            teacher_sig = (teacher_sig * min(1.0, 0.25 / float(t_std.item()))).clamp(-5.0, 5.0)
        else:
            teacher_sig = torch.zeros_like(logp_new_steps)
        env_sig = adv_env.detach().unsqueeze(-1).expand_as(teacher_sig)  # [B, M]

        if loss_cfg.reopd_directional_gate:
            if alpha >= 0.5:
                # Teacher leads; keep env credit only when aligned with teacher direction
                agree = (teacher_sig * env_sig) > 0.0
                comb_adv = alpha * teacher_sig + (1.0 - alpha) * torch.where(
                    agree, env_sig, torch.zeros_like(env_sig)
                )
            else:
                # Env leads; keep teacher credit only when aligned with env direction
                agree = (teacher_sig * env_sig) > 0.0
                comb_adv = (1.0 - alpha) * env_sig + alpha * torch.where(
                    agree, teacher_sig, torch.zeros_like(teacher_sig)
                )
        else:
            comb_adv = alpha * teacher_sig + (1.0 - alpha) * env_sig

        surr1 = ratio * comb_adv
        surr2 = torch.clamp(ratio, 1.0 - loss_cfg.ppo_clip_eps, 1.0 + loss_cfg.ppo_clip_eps) * comb_adv
        loss_ppo_per_sample = -torch.minimum(surr1, surr2).sum(dim=-1)
    else:
        # G2 (mopd_env_ppo), G3 (fc_mopd), and pure_rl:
        # adv_ppo_steps ALREADY contains A_env (G2/pure_rl) or A_env - beta_k*A_fut_kl (G3).
        adv = adv_ppo_steps.detach()
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - loss_cfg.ppo_clip_eps, 1.0 + loss_cfg.ppo_clip_eps) * adv
        # Sum over denoising steps i = 0..M-1 (exact match to sum_i KL_{t,i}!)
        loss_ppo_per_sample = -torch.minimum(surr1, surr2).sum(dim=-1)

    # Optional broken ablation (Ablation A3: multiplying w_k into PPO loss)
    if loss_cfg.ablate_multiply_wk_into_ppo and sample_weights_batch is not None:
        loss_ppo_per_sample = loss_ppo_per_sample * sample_weights_batch.to(device=device, dtype=torch.float32)

    # 4. Combine policy + distillation objectives cleanly
    if loss_cfg.method == "pure_rl":
        policy_obj = loss_ppo_per_sample.mean()
    elif loss_cfg.method == "velocity_mopd":
        policy_obj = (beta_batch * loss_kl_per_sample + loss_cfg.lambda_det * loss_det_per_sample).mean()
    elif loss_cfg.method == "reopd":
        # Global annealed analytic KL (beta_batch is ALREADY globally annealed by dual_mode="global_anneal")
        # + annealed terminal det MSE alongside ReOPD directional PPO surrogate.
        alpha = float(loss_cfg.reopd_alpha)
        policy_obj = (
            loss_ppo_per_sample
            + beta_batch * loss_kl_per_sample
            + (alpha * loss_cfg.lambda_det) * loss_det_per_sample
        ).mean()
    else:
        # G2 (mopd_env_ppo) and G3/v2 (fc_mopd):
        # Unified Lagrangian: L_PPO(theta; A_{t,i}) + beta_k * L_KL + det_w * L_MSE^det
        det_w = (
            (beta_batch / max(float(loss_cfg.det_beta_ref), 1e-4)) * loss_cfg.lambda_det
            if loss_cfg.scale_det_with_beta
            else loss_cfg.lambda_det
        )
        policy_obj = (
            loss_ppo_per_sample
            + beta_batch * loss_kl_per_sample
            + det_w * loss_det_per_sample
        ).mean()

    # 5. Multi-head critic losses (Huber/MSE)
    loss_v_env = F.mse_loss(v_env_pred.float(), ret_env.detach().float())
    loss_v_kl_incl = F.mse_loss(v_kl_incl_pred.float(), ret_kl_incl.detach().float())
    loss_v_kl_inter = F.mse_loss(v_kl_inter_pred.float(), ret_kl_inter.detach().float())
    if b_intra_pred is not None:
        loss_b_intra = F.mse_loss(b_intra_pred.float(), fut_intra_kl.detach().float())
    else:
        loss_b_intra = torch.tensor(0.0, device=device, dtype=torch.float32)

    loss_critic = loss_v_env + loss_v_kl_incl + loss_v_kl_inter + loss_b_intra
    total_loss = policy_obj + loss_cfg.value_loss_coef * loss_critic

    return {
        "total_loss": total_loss,
        "policy_obj": policy_obj.detach(),
        "loss_ppo": loss_ppo_per_sample.mean().detach(),
        "loss_kl": loss_kl_per_sample.mean().detach(),
        "loss_det": loss_det_per_sample.mean().detach(),
        "loss_critic": loss_critic.detach(),
        "loss_v_env": loss_v_env.detach(),
        "loss_v_kl_incl": loss_v_kl_incl.detach(),
        "loss_v_kl_inter": loss_v_kl_inter.detach(),
        "loss_b_intra": loss_b_intra.detach(),
        "approx_kl": approx_kl.detach(),
        "clip_frac": clip_frac.detach(),
    }
