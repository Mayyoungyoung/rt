"""Flow-Matching Action-Chunking Policy + Multi-Head Causal Critic for Robotics.

Used for fast, statistically rigorous multi-seed verification on real MuJoCo
MetaWorld (MT12 / MT50) and as a clean architectural reference mirroring Pi0.5:
  - Observation + Task-ID encoder -> context embedding c_t (analogous to VLM prefix)
  - Sinusoidal flow time embedding + AdaLN / FiLM conditioning (analogous to Pi0.5 adaRMS Action Expert)
  - Predicts velocity v_theta(x_t, t, c_t) over action chunk [B, H, D]
  - Lightweight Multi-Head Critic attached to c_t:
      * v_env(c_t):       environment return value function
      * v_kl_incl(c_t):   inclusive discounted path-KL value function (for timeout bootstrap!)
      * v_kl_inter(c_t):  strictly-future inter-chunk KL causal baseline (t' > t only!)
      * b_intra(c_t, i):  strictly-causal per-denoising-step intra-chunk future KL baseline
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [...] -> [..., dim]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs * 10.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLNResBlock(nn.Module):
    """Residual MLP block with AdaLN modulation from (context + time) like Pi0.5 adaRMS."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 3),
        )
        # Zero-init gate for stable residual start
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        x = self.norm(h) * (1.0 + scale) + shift
        x = self.fc2(F.silu(self.fc1(x)))
        return h + (1.0 + gate) * x


class FlowActionChunkPolicy(nn.Module):
    """Multi-task Flow-Matching Action-Chunking Policy with Pi0.5-style AdaLN conditioning."""

    def __init__(
        self,
        obs_dim: int,
        num_tasks: int,
        action_horizon: int = 5,
        action_dim: int = 4,
        hidden_dim: int = 256,
        context_dim: int = 256,
        num_blocks: int = 4,
        task_emb_dim: int = 32,
        num_sde_steps: int = 9,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_tasks = num_tasks
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.chunk_flat_dim = action_horizon * action_dim
        self.context_dim = context_dim
        self.num_sde_steps = num_sde_steps

        # Observation normalization buffers (set from dataset stats)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

        # Context encoder (analogous to VLM prefix)
        self.task_emb = nn.Embedding(num_tasks, task_emb_dim)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim + task_emb_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )

        # Flow Action Expert (analogous to Pi0.5 300M Gemma Expert)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(64),
            nn.Linear(64, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
        )
        self.x_in = nn.Linear(self.chunk_flat_dim, hidden_dim)
        self.blocks = nn.ModuleList([AdaLNResBlock(hidden_dim, context_dim) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.v_out = nn.Linear(hidden_dim, self.chunk_flat_dim)

        # Multi-Head Causal Critic attached to detached/shared context c_t
        self.critic_trunk = nn.Sequential(
            nn.Linear(context_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
        )
        self.v_env_head = nn.Linear(128, 1)
        self.v_kl_incl_head = nn.Linear(128, 1)
        self.v_kl_inter_head = nn.Linear(128, 1)
        # Causal intra-chunk baseline predicts E[sum_{j>i} KL_{t,j} | c_t, i] for all M steps at once!
        self.b_intra_head = nn.Linear(128, num_sde_steps)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean.to(self.obs_mean.device, dtype=torch.float32))
        self.obs_std.copy_(std.clamp(min=1e-4).to(self.obs_std.device, dtype=torch.float32))

    def encode_context(self, obs: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        """Encode (obs, task_id) -> context embedding c_t of shape [B, context_dim]."""
        obs_norm = (obs.float() - self.obs_mean) / self.obs_std
        t_emb = self.task_emb(task_id.long())
        return self.obs_encoder(torch.cat([obs_norm, t_emb], dim=-1))

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t_scalar: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity v_theta(x_t, t, ctx) for single step.

        Args:
            x_t:      [B, H, D]
            t_scalar: [B]
            ctx:      [B, context_dim]
        Returns:
            v_t:      [B, H, D]
        """
        B = x_t.shape[0]
        x_flat = x_t.reshape(B, self.chunk_flat_dim).float()
        cond = ctx + self.time_emb(t_scalar)
        h = self.x_in(x_flat)
        for blk in self.blocks:
            h = blk(h, cond)
        v_flat = self.v_out(self.out_norm(h))
        return v_flat.reshape(B, self.action_horizon, self.action_dim)

    def predict_velocity_all_steps(
        self,
        x_inputs: torch.Tensor,
        t_steps: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized velocity prediction across all N flow steps in one parallel forward pass.

        Args:
            x_inputs: [B, N, H, D]
            t_steps:  [B, N]
            ctx:      [B, context_dim]
        Returns:
            v_all:    [B, N, H, D]
        """
        B, N = x_inputs.shape[:2]
        x_flat = x_inputs.reshape(B * N, self.chunk_flat_dim).float()
        t_flat = t_steps.reshape(B * N)
        ctx_exp = ctx.unsqueeze(1).expand(B, N, -1).reshape(B * N, self.context_dim)
        cond = ctx_exp + self.time_emb(t_flat)
        h = self.x_in(x_flat)
        for blk in self.blocks:
            h = blk(h, cond)
        v_flat = self.v_out(self.out_norm(h))
        return v_flat.reshape(B, N, self.action_horizon, self.action_dim)

    def predict_values(
        self,
        ctx: torch.Tensor,
        detach_context: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (v_env, v_kl_incl, v_kl_inter, b_intra_steps) from context c_t."""
        c = ctx.detach() if detach_context else ctx
        h = self.critic_trunk(c)
        v_env = self.v_env_head(h).squeeze(-1)
        v_kl_incl = self.v_kl_incl_head(h).squeeze(-1)
        v_kl_inter = self.v_kl_inter_head(h).squeeze(-1)
        b_intra = self.b_intra_head(h)  # [B, M]
        return v_env, v_kl_incl, v_kl_inter, b_intra

    def flow_matching_bc_loss(
        self,
        obs: torch.Tensor,
        task_id: torch.Tensor,
        clean_action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """Standard Rectified Flow behavioral cloning loss (t=1 noise, t=0 clean)."""
        B = obs.shape[0]
        device = obs.device
        ctx = self.encode_context(obs, task_id)
        eps = torch.randn_like(clean_action_chunk)
        # Beta(1.5, 1.0) or uniform t in (0, 1] matching OpenPI convention
        t = torch.rand(B, device=device) * 0.999 + 0.001
        t_exp = t[:, None, None]
        x_t = t_exp * eps + (1.0 - t_exp) * clean_action_chunk
        v_target = eps - clean_action_chunk
        v_pred = self.predict_velocity(x_t, t, ctx)
        return F.mse_loss(v_pred, v_target)
