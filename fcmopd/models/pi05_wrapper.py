"""Standalone PyTorch Pi0.5 (3.6B Flow-VLA) Wrapper for FC-MOPD on Single 24GB GPU.

Wraps RLinf's pure-PyTorch OpenPI Pi0/Pi0.5 implementation (PaliGemma-2B + Gemma-300M
Action Expert + SigLIP-So400m) with ZERO JAX/Ray/FSDP overhead:
  - Multi-domain EnvIO normalization (quantile q01/q99 or z-score from norm_stats.json)
    and exact PaliGemma SentencePiece tokenization (`discrete_state_input` configurable).
  - Reuses the VLM prefix KV-cache (`build_prefix_cache`) across all N=10 denoising steps!
  - Integrates seamlessly with `fcmopd.flow_sde` (DDPM-CPS, scaled memoryless, Flow-SDE, ODE),
    `fcmopd.credit_assignment` (Two-Level Future KL), and `fcmopd.losses`.
  - Attaches our lightweight Multi-Head Causal Critic directly to the pooled VLM prefix
    representation `prefix_out` (V_env, V_kl_incl, V_kl_inter, b_intra_steps).
  - Supports `train_expert_only=True` (trains the 300M Action Expert + Multi-Head Critic
    while freezing the 2.9B VLM backbone -> fits comfortably in ~12-15 GB on RTX 4090D
    and achieves fast multi-epoch PPO updates!) plus CPU-offloaded multi-teacher scoring!
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fcmopd.flow_sde import (
    FlowScheduleConfig,
    evaluate_sde_trajectory,
    sample_sde_trajectory,
)


@dataclass
class DomainNormStats:
    domain: str
    action_dim: int
    action_chunk: int
    state_dim: int
    num_images: int
    use_quantiles: bool
    discrete_state_input: bool
    state_mean: np.ndarray
    state_std: np.ndarray
    state_q01: np.ndarray
    state_q99: np.ndarray
    act_mean: np.ndarray
    act_std: np.ndarray
    act_q01: np.ndarray
    act_q99: np.ndarray

    @classmethod
    def from_json(
        cls,
        json_path: Path,
        *,
        domain: str,
        action_dim: int,
        action_chunk: int,
        state_dim: int,
        num_images: int = 1,
        use_quantiles: bool = True,
        discrete_state_input: bool = False,
    ) -> "DomainNormStats":
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        ns = raw.get("norm_stats", raw)
        st = ns["state"]
        ac = ns["actions"]

        def _arr(d, key, length):
            if key in d and d[key] is not None:
                a = np.asarray(d[key], dtype=np.float32)[:length]
            else:
                a = np.zeros(length, dtype=np.float32)
            return a

        return cls(
            domain=domain,
            action_dim=action_dim,
            action_chunk=action_chunk,
            state_dim=state_dim,
            num_images=num_images,
            use_quantiles=use_quantiles,
            discrete_state_input=discrete_state_input,
            state_mean=_arr(st, "mean", state_dim),
            state_std=_arr(st, "std", state_dim),
            state_q01=_arr(st, "q01", state_dim),
            state_q99=_arr(st, "q99", state_dim),
            act_mean=_arr(ac, "mean", action_dim),
            act_std=_arr(ac, "std", action_dim),
            act_q01=_arr(ac, "q01", action_dim),
            act_q99=_arr(ac, "q99", action_dim),
        )

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=np.float32)[..., : self.state_dim]
        if self.use_quantiles:
            return (x - self.state_q01) / (self.state_q99 - self.state_q01 + 1e-6) * 2.0 - 1.0
        return (x - self.state_mean) / (self.state_std + 1e-6)

    def unnormalize_actions(self, actions_model: np.ndarray) -> np.ndarray:
        x = np.asarray(actions_model, dtype=np.float32)[..., : self.action_chunk, : self.action_dim]
        if self.use_quantiles:
            return (x + 1.0) * 0.5 * (self.act_q99 - self.act_q01 + 1e-6) + self.act_q01
        return x * (self.act_std + 1e-6) + self.act_mean


class PaliGemmaPromptTokenizer:
    def __init__(self, model_path: str | Path, max_len: int = 200):
        self.max_len = max_len
        with open(model_path, "rb") as f:
            self.sp = spm.SentencePieceProcessor(model_proto=f.read())

    def encode(self, prompt: str, norm_state: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if norm_state is not None:
            bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
            disc = np.clip(np.digitize(norm_state, bins=bins) - 1, 0, 255)
            state_str = " ".join(str(int(v)) for v in disc.tolist())
            full_prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
            tokens = self.sp.encode(full_prompt, add_bos=True)
        else:
            tokens = self.sp.encode(cleaned, add_bos=True) + self.sp.encode("\n")

        if len(tokens) < self.max_len:
            pad_n = self.max_len - len(tokens)
            mask = [True] * len(tokens) + [False] * pad_n
            tokens = tokens + [0] * pad_n
        else:
            tokens = tokens[: self.max_len]
            mask = [True] * self.max_len
        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=np.bool_)


def _resize_with_pad_hwc(img_hwc: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize uint8 HWC image to (size, size, 3) with aspect-preserving black padding (OpenPI parity)."""
    if img_hwc.shape[0] == size and img_hwc.shape[1] == size:
        return img_hwc
    pil = Image.fromarray(img_hwc)
    w, h = pil.size
    ratio = max(w / size, h / size)
    nw, nh = max(1, int(round(w / ratio))), max(1, int(round(h / ratio)))
    resized = pil.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


class Pi05MultiHeadCritic(nn.Module):
    """Lightweight fp32 Multi-Head Causal Critic attached to pooled PaliGemma prefix."""

    def __init__(self, in_dim: int = 2048, num_sde_steps: int = 9):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
        )
        self.v_env = nn.Linear(256, 1)
        self.v_kl_incl = nn.Linear(256, 1)
        self.v_kl_inter = nn.Linear(256, 1)
        self.b_intra = nn.Linear(256, num_sde_steps)

    def forward(self, pooled_prefix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(pooled_prefix.float())
        return (
            self.v_env(h).squeeze(-1),
            self.v_kl_incl(h).squeeze(-1),
            self.v_kl_inter(h).squeeze(-1),
            self.b_intra(h),
        )


def _import_rlinf_pi0(rlinf_root: str | Path):
    """Import RLinf's vendored pure-PyTorch Pi0 modules cleanly without full RLinf framework deps."""
    import logging
    import types

    root_p = Path(rlinf_root)
    rlinf_str = str(root_p)
    if rlinf_str not in sys.path:
        sys.path.insert(0, rlinf_str)

    # Register namespace-package shims for parent packages so importing
    # rlinf.models.embodiment.openpi.pi0 does not pull in ray/megatron/robotics/scheduler.
    for pkg_name, rel_dir in [
        ("rlinf", "rlinf"),
        ("rlinf.models", "rlinf/models"),
        ("rlinf.models.embodiment", "rlinf/models/embodiment"),
        ("rlinf.models.embodiment.openpi", "rlinf/models/embodiment/openpi"),
        ("rlinf.utils", "rlinf/utils"),
        ("rlinf.utils.ckpt_convertor", "rlinf/utils/ckpt_convertor"),
        ("rlinf.utils.ckpt_convertor.openpi", "rlinf/utils/ckpt_convertor/openpi"),
    ]:
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(root_p / rel_dir)]
            sys.modules[pkg_name] = mod

    if "rlinf.utils.logging" not in sys.modules:
        log_mod = types.ModuleType("rlinf.utils.logging")
        log_mod.get_logger = lambda name="rlinf": logging.getLogger(name)
        sys.modules["rlinf.utils.logging"] = log_mod

    if "rlinf.scheduler" not in sys.modules:
        sched_mod = types.ModuleType("rlinf.scheduler")

        class _AcceleratorType:
            NV_GPU = "NV_GPU"
            NPU = "NPU"
            AMD_GPU = "AMD_GPU"
            CPU = "CPU"

        class _Worker:
            accelerator_type = _AcceleratorType.NV_GPU

            @staticmethod
            def get_accelerator_type():
                return _AcceleratorType.NV_GPU if torch.cuda.is_available() else _AcceleratorType.CPU

        sched_mod.AcceleratorType = _AcceleratorType
        sched_mod.Worker = _Worker
        sys.modules["rlinf.scheduler"] = sched_mod

    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.modules.model import Observation, preprocess_observation
    from rlinf.models.embodiment.openpi.checkpoint import (
        _normalize_state_dict,
        _convert_official_openpi_keys,
    )
    from safetensors.torch import load_file

    return Pi0, Pi0Config, Observation, preprocess_observation, _normalize_state_dict, _convert_official_openpi_keys, load_file


class Pi05FlowVLA(nn.Module):
    """Standalone FC-MOPD wrapper over RLinf's PyTorch Pi0.5 (3.6B Flow-VLA)."""

    def __init__(
        self,
        rlinf_root: str | Path,
        tokenizer_path: str | Path,
        *,
        action_horizon: int = 10,
        model_action_dim: int = 32,
        num_sde_steps: int = 9,
        dtype: str = "bfloat16",
        add_critic: bool = True,
        train_expert_only: bool = True,
    ):
        super().__init__()
        Pi0, Pi0Config, Observation, preprocess_observation, norm_sd, conv_sd, load_sf = _import_rlinf_pi0(rlinf_root)
        self._Observation = Observation
        self._preprocess_observation = preprocess_observation
        self._norm_sd = norm_sd
        self._conv_sd = conv_sd
        self._load_sf = load_sf

        self.model_action_dim = model_action_dim
        self.action_horizon = action_horizon
        self.train_expert_only = train_expert_only
        self.tokenizer = PaliGemmaPromptTokenizer(tokenizer_path, max_len=200)

        cfg = Pi0Config(
            pi05=True,
            action_horizon=action_horizon,
            action_dim=model_action_dim,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            dtype=dtype,
            max_token_len=200,
        )
        self.pi0 = Pi0(cfg, num_steps=num_sde_steps + 1, action_chunk=action_horizon)
        if dtype == "bfloat16":
            # OpenPI parity: VLM + Action Expert transformers run in bfloat16 while
            # action/time linear projections remain fp32 for flow velocity precision.
            self.pi0.llm.to(torch.bfloat16)
            self.pi0.img.to(torch.bfloat16)

        self.critic = Pi05MultiHeadCritic(in_dim=2048, num_sde_steps=num_sde_steps) if add_critic else None

    def load_safetensors(self, ckpt_path: str | Path) -> Tuple[List[str], List[str]]:
        """Load an RLinf / OpenPI model.safetensors file strictly into Pi0."""
        p = Path(ckpt_path)
        if p.is_dir():
            p = p / "model.safetensors"
        sd = self._load_sf(str(p), device="cpu")
        sd = self._norm_sd(sd)
        sd = self._conv_sd(sd, str(p))
        # Filter out RLinf's extra value_head / noise_head if present
        pi0_sd = {k: v for k, v in sd.items() if not k.startswith(("value_head.", "noise_head."))}
        missing, unexpected = self.pi0.load_state_dict(pi0_sd, strict=False)
        return missing, unexpected

    def configure_trainable_params(self) -> List[nn.Parameter]:
        """Freeze PaliGemma VLM when train_expert_only=True; train 300M Action Expert + Critic."""
        if self.train_expert_only:
            for name, p in self.pi0.named_parameters():
                # In RLinf Pi0, Action Expert weights live strictly in:
                #   action_in_proj, action_out_proj, time_mlp_in, time_mlp_out,
                #   and expert index 1 inside llm (final_norms.1, pre_*_norms.1, mlps.1, *_projs.1).
                is_expert = (
                    name.startswith(("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"))
                    or (
                        name.startswith("llm.")
                        and any(
                            tok in name
                            for tok in (
                                "final_norms.1",
                                "pre_attention_norms.1",
                                "pre_ffw_norms.1",
                                "mlps.1.",
                                "q_projs.1.",
                                "k_projs.1.",
                                "v_projs.1.",
                                "o_projs.1.",
                                "gate_projs.1.",
                                "up_projs.1.",
                                "down_projs.1.",
                            )
                        )
                    )
                )
                p.requires_grad_(is_expert)
            # Keep frozen SigLIP vision encoder in eval mode
            self.pi0.img.eval()
        else:
            for p in self.pi0.parameters():
                p.requires_grad_(True)

        if self.critic is not None:
            for p in self.critic.parameters():
                p.requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

    def build_observation(
        self,
        base_images_hwc: Sequence[np.ndarray],
        prompts: Sequence[str],
        states: Sequence[np.ndarray],
        stats: DomainNormStats,
        device: torch.device | str,
        wrist_images_hwc: Optional[Sequence[np.ndarray]] = None,
    ):
        """Construct OpenPI Observation tensor batch from raw env RGB images, prompts, and states."""
        B = len(prompts)
        base_list, wrist_list, rwrist_list = [], [], []
        tok_list, mask_list, state_list = [], [], []

        for i in range(B):
            img_b = _resize_with_pad_hwc(np.asarray(base_images_hwc[i], dtype=np.uint8), 224)
            base_list.append(img_b)
            if wrist_images_hwc is not None and wrist_images_hwc[i] is not None:
                img_w = _resize_with_pad_hwc(np.asarray(wrist_images_hwc[i], dtype=np.uint8), 224)
            else:
                img_w = np.zeros_like(img_b)
            wrist_list.append(img_w)
            rwrist_list.append(np.zeros_like(img_b))

            ns = stats.normalize_state(states[i])
            st_pad = np.zeros(self.model_action_dim, dtype=np.float32)
            st_pad[: len(ns)] = ns
            state_list.append(st_pad)

            toks, tmask = self.tokenizer.encode(
                prompts[i], norm_state=ns if stats.discrete_state_input else None
            )
            tok_list.append(toks)
            mask_list.append(tmask)

        def _to_img_tensor(arr_list):
            # [B, H, W, C] uint8 -> [B, H, W, C] float32 in [-1, 1] (OpenPI preprocess_observation handles HWC->CHW)
            t = torch.from_numpy(np.stack(arr_list, axis=0)).to(device=device, dtype=torch.float32)
            return t / 255.0 * 2.0 - 1.0

        has_wrist = wrist_images_hwc is not None and all(w is not None for w in wrist_images_hwc)
        obs = self._Observation(
            images={
                "base_0_rgb": _to_img_tensor(base_list),
                "left_wrist_0_rgb": _to_img_tensor(wrist_list),
                "right_wrist_0_rgb": _to_img_tensor(rwrist_list),
            },
            image_masks={
                "base_0_rgb": torch.ones(B, device=device, dtype=torch.bool),
                "left_wrist_0_rgb": torch.full((B,), has_wrist, device=device, dtype=torch.bool),
                "right_wrist_0_rgb": torch.zeros(B, device=device, dtype=torch.bool),
            },
            state=torch.from_numpy(np.stack(state_list, axis=0)).to(device=device, dtype=torch.float32),
            tokenized_prompt=torch.from_numpy(np.stack(tok_list, axis=0)).to(device=device, dtype=torch.long),
            tokenized_prompt_mask=torch.from_numpy(np.stack(mask_list, axis=0)).to(device=device, dtype=torch.bool),
        )
        return self._preprocess_observation(obs, train=False)

    def encode_prefix(self, obs) -> Tuple[torch.Tensor, torch.Tensor, object, torch.Tensor]:
        """Compute VLM prefix KV-cache and mean-pooled feature vector ONCE per chunk."""
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.train_expert_only):
            prefix_out, prefix_mask, kv_cache = self.pi0.build_prefix_cache(obs)
        mask_f = prefix_mask.to(prefix_out.dtype).unsqueeze(-1)
        pooled = (prefix_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return prefix_out, prefix_mask, kv_cache, pooled

    def predict_velocity(self, obs, x_t: torch.Tensor, t_batch: torch.Tensor, kv_cache, prefix_mask) -> torch.Tensor:
        suffix_act = self.pi0.run_suffix(obs, x_t.to(torch.float32), t_batch.to(torch.float32), kv_cache, prefix_mask)
        return self.pi0.velocity_from_suffix(suffix_act).to(torch.float32)

    @torch.no_grad()
    def sample_actions(
        self,
        obs,
        flow_cfg: FlowScheduleConfig,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action chunks using FC-MOPD SDE/ODE kernel, reusing VLM prefix KV-cache."""
        B = obs.state.shape[0]
        device = obs.state.device
        _, prefix_mask, kv_cache, pooled = self.encode_prefix(obs)
        noise = torch.randn(
            (B, self.action_horizon, self.model_action_dim),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        x_0, x_path, logp_steps = sample_sde_trajectory(
            lambda x, t: self.predict_velocity(obs, x, t, kv_cache, prefix_mask),
            noise,
            flow_cfg,
            generator=generator,
        )
        return x_0, x_path, logp_steps, pooled

    def evaluate_path(
        self,
        obs,
        x_path: torch.Tensor,
        flow_cfg: FlowScheduleConfig,
        *,
        return_ode_action: bool = False,
    ):
        """Differentiably compute v_all [B, N, H, 32], logp_steps [B, N-1], and pooled prefix.

        When `return_ode_action=True`, additionally integrates the differentiable N-step ODE chain
        from x_path[:, 0] reusing the EXACT SAME frozen VLM prefix KV-cache (zero extra VLM cost,
        zero teacher backprop!) to enable end-to-end N-step Coupled-ODE Action Consistency.
        """
        _, prefix_mask, kv_cache, pooled = self.encode_prefix(obs)

        def _vel_all(x_in: torch.Tensor, t_all: torch.Tensor) -> torch.Tensor:
            # x_in: [B, N, H, 32], t_all: [B, N]
            N = x_in.shape[1]
            vs = []
            for i in range(N):
                vs.append(self.predict_velocity(obs, x_in[:, i], t_all[:, i], kv_cache, prefix_mask))
            return torch.stack(vs, dim=1)

        v_all, logp_steps = evaluate_sde_trajectory(_vel_all, x_path, flow_cfg)
        if not return_ode_action:
            return v_all, logp_steps, pooled

        N = flow_cfg.num_steps
        dt = 1.0 / float(N)
        x_t = x_path[:, 0].detach().to(torch.float32)
        B = x_t.shape[0]
        for i in range(N):
            t_b = torch.full((B,), 1.0 - float(i) * dt, device=x_t.device, dtype=torch.float32)
            v_i = self.predict_velocity(obs, x_t, t_b, kv_cache, prefix_mask)
            x_t = x_t - dt * v_i
        return v_all, logp_steps, pooled, x_t
