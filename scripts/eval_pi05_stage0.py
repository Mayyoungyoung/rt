"""Stage 0 Sampler Health Check & Per-Task Profiling for Real 3.6B Pi0.5 Models.

Evaluates a real Pi0.5 checkpoint (Teacher or SFT Student) on MetaWorld or LIBERO-10
across ODE and SDE noise schedules (ddpm_cps, ddpm_memoryless_scaled, flow_sde) to:
  1. Quantify zero-training discretization / stochasticity precision preservation;
  2. Identify exact per-task teacher-student gaps for Stage 1 Go/No-Go selection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.flow_sde import FlowScheduleConfig
from fcmopd.models.pi05_wrapper import DomainNormStats, Pi05FlowVLA
from scripts.train_pi05_fcmopd import (
    MW_CLUSTERS,
    _libero_obs_to_rgb_state,
    evaluate_pi05_domain,
    make_libero_env,
    make_mw_env,
)

# Extended 12 MetaWorld tasks spanning easy-to-hard RLinf tasks for exact SFT vs Teacher profiling
MW_PROFILE_TASKS = [
    ("reach-v3", "Reach a goal position"),
    ("button-press-topdown-v3", "Press a button from the top"),
    ("door-open-v3", "Open a door with a revolving joint"),
    ("drawer-close-v3", "Push and close a drawer"),
    ("window-open-v3", "Push and open a window"),
    ("faucet-open-v3", "Rotate the faucet counter-clockwise"),
    ("coffee-button-v3", "Push a button on the coffee machine"),
    ("drawer-open-v3", "Open a drawer"),
    ("push-v3", "Push the puck to a goal"),
    ("pick-place-v3", "Pick and place a puck to a goal"),
    ("bin-picking-v3", "Grasp the puck from one bin and place it into another bin"),
    ("assembly-v3", "Pick up a nut and place it onto a peg"),
]


@torch.no_grad()
def eval_mw_custom(vla: Pi05FlowVLA, stats: DomainNormStats, flow_cfg: FlowScheduleConfig, tasks, episodes_per_task: int, device: str):
    vla.eval()
    task_sr = {}
    t0 = time.time()
    for tidx, (env_name, prompt) in enumerate(tasks):
        env = make_mw_env(env_name)
        succ = 0
        gen = torch.Generator(device=device).manual_seed(9000 + tidx)
        for ep in range(episodes_per_task):
            raw_obs, _ = env.reset(seed=9000 + tidx * 100 + ep)
            for _ in range(15):
                raw_obs, _, _, _, _ = env.step(np.zeros(4, dtype=np.float32))
            elapsed, ok = 0, False
            while elapsed < 200:
                img = np.ascontiguousarray(env.render()[::-1, ::-1])
                st = np.asarray(raw_obs[:4], dtype=np.float32)
                obs_b = vla.build_observation([img], [prompt], [st], stats, device=device)
                x0, _, _, _ = vla.sample_actions(obs_b, flow_cfg, generator=gen)
                acts = stats.unnormalize_actions(x0[0].float().cpu().numpy())
                for h in range(stats.action_chunk):
                    act = np.clip(acts[h], -1.0, 1.0).astype(np.float32)
                    raw_obs, _, _, _, info = env.step(act)
                    elapsed += 1
                    if float(info.get("success", 0.0)) > 0.5:
                        ok = True
                        break
                    if elapsed >= 200:
                        break
                if ok:
                    break
            succ += int(ok)
        env.close()
        task_sr[env_name] = succ / float(episodes_per_task)
    return {
        "overall_sr": float(np.mean(list(task_sr.values()))),
        "task_sr": task_sr,
        "wall_sec": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--domain", type=str, default="metaworld", choices=["metaworld", "libero_10"])
    parser.add_argument("--norm-stats", type=str, required=True)
    parser.add_argument("--rlinf-root", type=str, default="/root/rivermind-data/rlinf_min")
    parser.add_argument("--tokenizer", type=str, default="/root/rivermind-data/paligemma_tokenizer.model")
    parser.add_argument("--eval-eps", type=int, default=3)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = "cuda"
    if args.domain == "metaworld":
        stats = DomainNormStats.from_json(
            Path(args.norm_stats),
            domain="metaworld", action_dim=4, action_chunk=5, state_dim=4,
            num_images=1, use_quantiles=True, discrete_state_input=False,
        )
        horizon = 5
    else:
        stats = DomainNormStats.from_json(
            Path(args.norm_stats),
            domain="libero_10", action_dim=7, action_chunk=5, state_dim=8,
            num_images=2, use_quantiles=True, discrete_state_input=False,
        )
        horizon = 10

    vla = Pi05FlowVLA(
        rlinf_root=args.rlinf_root,
        tokenizer_path=args.tokenizer,
        action_horizon=horizon,
        model_action_dim=32,
        num_sde_steps=9,
        dtype="bfloat16",
        add_critic=False,
        train_expert_only=True,
    )
    missing, unexpected = vla.load_safetensors(args.ckpt)
    print(f"Loaded {args.ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    vla.to(device)
    vla.eval()

    if args.fast:
        configs = [
            ("flow_ode", 0.0),
            ("ddpm_cps", 0.10),
            ("ddpm_cps", 0.20),
            ("ddpm_memoryless_scaled", 0.40),
            ("flow_sde", 0.50),
        ]
    else:
        configs = [
            ("flow_ode", 0.0),
            ("ddpm_cps", 0.10),
            ("ddpm_cps", 0.20),
            ("ddpm_memoryless_scaled", 0.25),
            ("ddpm_memoryless_scaled", 0.40),
            ("flow_sde", 0.30),
            ("flow_sde", 0.50),
        ]

    results = []
    for method, eta in configs:
        cfg = FlowScheduleConfig(
            num_steps=10,
            noise_method=method,
            noise_scale=eta,
            action_horizon_exec=stats.action_chunk,
            action_dim_exec=stats.action_dim,
            kl_per_dim=True,
        )
        if args.domain == "metaworld":
            res = eval_mw_custom(vla, stats, cfg, MW_PROFILE_TASKS, args.eval_eps, device)
        else:
            res = evaluate_pi05_domain(vla, "libero_10", stats, cfg, episodes_per_task=args.eval_eps, device=device)
        row = {"noise_method": method, "noise_scale": eta, **res}
        results.append(row)
        print(f"  [{args.domain}] {method:24s} eta={eta:.2f} | SR={res['overall_sr']*100:5.1f}%", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"ckpt": args.ckpt, "domain": args.domain, "eval_eps": args.eval_eps, "results": results}, f, indent=2)
    print(f"Saved Stage 0 Pi0.5 results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
