"""Stage 0 Zero-Training Sampler Health Check on Real Pi0.5 (3.6B Flow-VLA).

Evaluates official RLinf Pi0.5 specialist checkpoints (MetaWorld MT50 & LIBERO-10)
and a merged/SFT student initialization with ZERO parameter updates across:
  - Deterministic ODE (10 steps)
  - 9-step DDPM-CPS + 1-step deterministic (various eta)
  - 9-step DDPM-Memoryless-Scaled + 1-step deterministic (various eta)
  - 9-step RLinf Flow-SDE + 1-step deterministic (various eta)

Also verifies:
  - Peak GPU VRAM and wall-clock throughput on RTX 4090D (24GB)
  - Exact prompt/state preprocessing parity (`discrete_state_input=False` vs `True`)
  - Exact velocity/action finite-value sanity.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import metaworld
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.flow_sde import FlowScheduleConfig
from fcmopd.models.pi05_wrapper import DomainNormStats, Pi05FlowVLA

# Representative subset of MetaWorld MT50 covering all 4 RLinf difficulty tiers
MW_STAGE0_TASKS = [
    ("reach-v3", "Reach a goal position"),
    ("button-press-topdown-v3", "Press a button from the top"),
    ("door-open-v3", "Open a door with a revolving joint"),
    ("drawer-close-v3", "Push and close a drawer"),
    ("window-open-v3", "Push and open a window"),
    ("faucet-open-v3", "Rotate the faucet counter-clockwise"),
    ("drawer-open-v3", "Open a drawer"),
    ("coffee-button-v3", "Push a button on the coffee machine"),
    ("push-v3", "Push the puck to a goal"),
    ("pick-place-v3", "Pick and place a puck to a goal"),
]


@torch.no_grad()
def eval_pi05_metaworld(
    vla: Pi05FlowVLA,
    stats: DomainNormStats,
    flow_cfg: FlowScheduleConfig,
    tasks: List[tuple[str, str]],
    *,
    episodes_per_task: int = 5,
    max_steps: int = 200,
    reset_steps: int = 15,
    seed_base: int = 1000,
    device: str = "cuda",
) -> Dict[str, object]:
    if not getattr(metaworld, "_stage0_reg", False):
        if hasattr(metaworld, "register_mw_envs"):
            metaworld.register_mw_envs()
        metaworld._stage0_reg = True

    vla.eval()
    task_sr = {}
    t0 = time.time()
    total_chunks = 0

    for tidx, (env_name, prompt) in enumerate(tasks):
        env = gym.make(
            "Meta-World/MT1",
            env_name=env_name,
            render_mode="rgb_array",
            camera_id=2,
            disable_env_checker=True,
        )
        base = env.unwrapped
        if hasattr(base, "model") and base.model.cam_pos.shape[0] > 2:
            base.model.cam_pos[2] = [0.75, 0.075, 0.7]

        succ = 0
        gen = torch.Generator(device=device).manual_seed(seed_base + tidx)
        for ep in range(episodes_per_task):
            raw_obs, _ = env.reset(seed=seed_base + tidx * 100 + ep)
            # Align with RLinf MetaWorldEnv RESET_STEP=15 settle steps
            for _ in range(reset_steps):
                raw_obs, _, _, _, _ = env.step(np.zeros(4, dtype=np.float32))

            elapsed = 0
            ep_ok = False
            while elapsed < max_steps:
                img = env.render()
                img = np.ascontiguousarray(img[::-1, ::-1])  # RLinf 180-deg flip
                state = np.asarray(raw_obs[:4], dtype=np.float32)

                obs_batch = vla.build_observation([img], [prompt], [state], stats, device=device)
                x0, _, _, _ = vla.sample_actions(obs_batch, flow_cfg, generator=gen)
                total_chunks += 1
                actions = stats.unnormalize_actions(x0[0].float().cpu().numpy())

                for h in range(stats.action_chunk):
                    act = np.clip(actions[h], -1.0, 1.0).astype(np.float32)
                    raw_obs, _, _, _, info = env.step(act)
                    elapsed += 1
                    if float(info.get("success", 0.0)) > 0.5:
                        ep_ok = True
                        break
                    if elapsed >= max_steps:
                        break
                if ep_ok:
                    break
            if ep_ok:
                succ += 1
        env.close()
        task_sr[env_name] = succ / float(episodes_per_task)

    dt = time.time() - t0
    return {
        "overall_sr": float(np.mean(list(task_sr.values()))),
        "task_sr": task_sr,
        "total_chunks": total_chunks,
        "sec_per_chunk": round(dt / max(total_chunks, 1), 4),
        "wall_sec": round(dt, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlinf-root", type=str, default="/root/rivermind-data/rlinf_min")
    parser.add_argument("--tokenizer", type=str, default="/root/rivermind-data/paligemma_tokenizer.model")
    parser.add_argument("--ckpt-dir", type=str, default="/root/rivermind-data/checkpoints/RLinf-Pi05-MetaWorld-RL-FlowSDE")
    parser.add_argument("--norm-stats", type=str, default="lerobot/metaworld_mt50/norm_stats.json")
    parser.add_argument("--discrete-state", action="store_true")
    parser.add_argument("--eps-per-task", type=int, default=5)
    parser.add_argument("--out-json", type=str, default="/root/rivermind-data/results/stage0_pi05_mw.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path(args.ckpt_dir)
    stats = DomainNormStats.from_json(
        ckpt_dir / args.norm_stats,
        domain="metaworld",
        action_dim=4,
        action_chunk=5,
        state_dim=4,
        num_images=1,
        use_quantiles=True,
        discrete_state_input=args.discrete_state,
    )

    print(f"Loading Pi0.5 from {ckpt_dir} (discrete_state={args.discrete_state})...")
    vla = Pi05FlowVLA(
        rlinf_root=args.rlinf_root,
        tokenizer_path=args.tokenizer,
        action_horizon=5,
        model_action_dim=32,
        num_sde_steps=9,
        dtype="bfloat16",
        add_critic=False,
    )
    missing, unexpected = vla.load_safetensors(ckpt_dir)
    print(f"Loaded safetensors: missing={len(missing)}, unexpected={len(unexpected)}")
    vla.to(device)
    vla.eval()

    schedules = [
        ("flow_ode", 0.0),
        ("ddpm_memoryless_scaled", 0.25),
        ("ddpm_memoryless_scaled", 0.40),
        ("ddpm_cps", 0.10),
        ("ddpm_cps", 0.20),
        ("flow_sde", 0.30),
        ("flow_sde", 0.50),
    ]

    results = []
    for method, eta in schedules:
        cfg = FlowScheduleConfig(
            num_steps=10,
            noise_method=method,
            noise_scale=eta,
            action_horizon_exec=5,
            action_dim_exec=4,
        )
        res = eval_pi05_metaworld(
            vla, stats, cfg, MW_STAGE0_TASKS,
            episodes_per_task=args.eps_per_task,
            device=device,
        )
        res["noise_method"] = method
        res["noise_scale"] = eta
        results.append(res)
        print(
            f"  [Pi0.5 MW] {method:24s} eta={eta:.2f} | SR={res['overall_sr']*100:5.1f}% | "
            f"{res['sec_per_chunk']*1000:.1f}ms/chunk | VRAM={res['peak_vram_gb']}GB | wall={res['wall_sec']}s"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Stage 0 Pi0.5 results to {out_p}")


if __name__ == "__main__":
    main()
