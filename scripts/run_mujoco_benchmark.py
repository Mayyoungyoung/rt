"""Complete Stage 0 / Stage 1 / Stage 2 Benchmark Runner for FC-MOPD on MuJoCo MetaWorld.

Implements the exact staged experimental blueprint:
  - Stage 0 (Zero-training sampler health check):
      Evaluates Teachers & SFT Student under ODE vs ddpm_cps / ddpm_memoryless_scaled /
      flow_sde / const_noise across noise scales eta to quantify precision drop vs exploration.
  - Stage 1 (Core Hypothesis Go/No-Go Gate, fixed beta, uniform sampling):
      G1: velocity_mopd       (analytic KL + det MSE)
      G2: mopd_env_ppo        (env PPO + myopic analytic KL + det MSE, NO future KL)
      G3: fc_mopd_fixed       (G2 + TWO-LEVEL future KL credit assignment)
      G4: reopd               (ReOPD-Flow: directional leader-follower + global anneal)
  - Stage 2 (Full Dual-Constraint + Fair Baselines + Complete Ablations A1-A4):
      * fc_mopd_full          (Two-level future KL + bidirectional reversible dual beta_k + decoupled w_k)
      * pure_rl               (Pure SDE-PPO, no teacher)
      * seq_distill_rl        (Strictly equal env episodes & gradient budget: first half G1 distill, second half Pure Flow-RL!)
      * A1_intra_only         (Intra-chunk future KL only)
      * A1_inter_only         (Inter-chunk future KL only)
      * A1_no_timeout_boot    (Full future KL WITHOUT timeout bootstrapping -> checks reward hacking!)
      * A2_unsupervised_tail3 (Old design: last 3 steps unsupervised, no det MSE)
      * A2_no_det_mse         (9 SDE steps + deterministic final step WITHOUT det MSE)
      * A3_global_anneal      (Global linear beta -> 0)
      * A3_monotone_dual      (Dual beta_k forbidden to increase on regression)
      * A3_wk_in_ppo          (Broken coupling: w_k multiplied into PPO loss)
      * A4_const_noise / A4_flow_sde / A4_clipped_weight / A4_ddpm_memoryless

Every run records:
  - Full ODE and SDE evaluation SRs on held-out seeds (100 eps/task = 1,200 eps!)
  - Per-round training dynamics: SR, mean episode length, early-termination rate, KL, beta_k, delta_k, w_k
  - Wall-clock time breakdown (rollout, teacher scoring, PPO update).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.credit_assignment import EpisodeTrajectory, compute_two_level_advantages
from fcmopd.dual_constraint import ClusterDualController, DualConstraintConfig
from fcmopd.envs.metaworld_multi import (
    ALL_TASKS,
    CLUSTER_NAMES,
    CLUSTER_TASKS,
    TASK_TO_CLUSTER,
    TASK_TO_ID,
    ActionChunkEnvWrapper,
    TaskEnvPool,
)
from fcmopd.flow_sde import (
    FlowScheduleConfig,
    analytic_step_kl,
    evaluate_sde_trajectory,
    pathwise_intra_kl_and_det_mse,
    sample_sde_trajectory,
)
from fcmopd.losses import FCMOPDLossConfig, compute_fcmopd_loss
from fcmopd.models.flow_mlp import FlowActionChunkPolicy


def load_teachers_and_student(ckpt_dir: Path, device: str):
    stats = np.load(ckpt_dir / "obs_stats.npz")
    obs_mean, obs_std = stats["mean"], stats["std"]
    obs_dim = int(obs_mean.shape[0])

    def make_net():
        net = FlowActionChunkPolicy(
            obs_dim=obs_dim,
            num_tasks=len(ALL_TASKS),
            action_horizon=5,
            action_dim=4,
            hidden_dim=256,
            context_dim=256,
            num_blocks=4,
        ).to(device)
        net.set_obs_stats(torch.from_numpy(obs_mean), torch.from_numpy(obs_std))
        return net

    teachers: Dict[int, FlowActionChunkPolicy] = {}
    for cid in sorted(CLUSTER_TASKS.keys()):
        t_net = make_net()
        t_net.load_state_dict(torch.load(ckpt_dir / f"teacher_cluster{cid}.pt", map_location=device, weights_only=True))
        t_net.eval()
        for p in t_net.parameters():
            p.requires_grad_(False)
        teachers[cid] = t_net

    student = make_net()
    student.load_state_dict(torch.load(ckpt_dir / "student_sft_init.pt", map_location=device, weights_only=True))

    with open(ckpt_dir / "teachers_and_sft_summary.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    teacher_cluster_sr = {int(k): float(v["overall_sr"]) for k, v in meta["teachers"].items()}
    return teachers, student, teacher_cluster_sr, meta


@torch.no_grad()
def evaluate_policy_fast(
    policy: FlowActionChunkPolicy,
    tasks: List[str],
    flow_cfg: FlowScheduleConfig,
    *,
    episodes_per_task: int = 100,
    max_episode_steps: int = 200,
    eval_seed_base: int = 50000,
    device: str = "cuda",
    env_pool: Optional[TaskEnvPool] = None,
) -> Dict[str, object]:
    """Batched evaluation using persistent TaskEnvPool for high-throughput 100-ep evaluation."""
    policy.eval()
    task_sr: Dict[str, float] = {}
    task_len: Dict[str, float] = {}
    owns_pool = env_pool is None
    if owns_pool:
        env_pool = TaskEnvPool(tasks, pool_size=min(episodes_per_task, 10), action_horizon=policy.action_horizon, max_episode_steps=max_episode_steps)

    for task_name in tasks:
        tid = TASK_TO_ID[task_name]
        envs = env_pool.get(task_name)
        batch_n = len(envs)
        succ_total = 0
        lens = []
        gen = torch.Generator(device=device).manual_seed(eval_seed_base + tid)

        for start in range(0, episodes_per_task, batch_n):
            cur_b = min(batch_n, episodes_per_task - start)
            obs_batch = [envs[i].reset(seed=eval_seed_base + tid * 1000 + start + i) for i in range(cur_b)]
            done = [False] * cur_b
            ep_chunks = [0] * cur_b
            ep_succ = [False] * cur_b

            while not all(done):
                active_idx = [i for i in range(cur_b) if not done[i]]
                obs_t = torch.from_numpy(np.stack([obs_batch[i] for i in active_idx], axis=0)).to(device)
                tid_t = torch.full((len(active_idx),), tid, device=device, dtype=torch.long)
                ctx = policy.encode_context(obs_t, tid_t)
                noise = torch.randn(
                    (len(active_idx), policy.action_horizon, policy.action_dim),
                    device=device,
                    generator=gen,
                )
                act_chunks, _, _ = sample_sde_trajectory(
                    lambda x, t: policy.predict_velocity(x, t, ctx),
                    noise,
                    flow_cfg,
                    generator=gen,
                )
                act_np = act_chunks.cpu().numpy()
                for local_k, i in enumerate(active_idx):
                    res = envs[i].step_chunk(act_np[local_k])
                    ep_chunks[i] += 1
                    obs_batch[i] = res.next_obs
                    if res.terminated or res.truncated:
                        done[i] = True
                        ep_succ[i] = res.success

            succ_total += sum(1 for s in ep_succ if s)
            lens.extend(ep_chunks)

        task_sr[task_name] = succ_total / float(episodes_per_task)
        task_len[task_name] = float(np.mean(lens))

    if owns_pool:
        env_pool.close()

    cluster_sr = {
        cid: float(np.mean([task_sr[t] for t in ctasks if t in task_sr]))
        for cid, ctasks in CLUSTER_TASKS.items()
        if any(t in task_sr for t in ctasks)
    }
    return {
        "overall_sr": float(np.mean(list(task_sr.values()))),
        "cluster_sr": cluster_sr,
        "task_sr": task_sr,
        "mean_ep_chunks": float(np.mean(list(task_len.values()))),
    }


def run_stage0_healthcheck(ckpt_dir: Path, out_dir: Path, device: str, eval_eps: int = 100):
    """Stage 0: Zero-training sampler health check across kernels and noise scales eta."""
    print("\n================ STAGE 0: SAMPLER HEALTH CHECK ================")
    teachers, student, _, _ = load_teachers_and_student(ckpt_dir, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("flow_ode", 0.0),
        ("ddpm_cps", 0.05),
        ("ddpm_cps", 0.10),
        ("ddpm_cps", 0.15),
        ("ddpm_cps", 0.25),
        ("ddpm_memoryless_scaled", 0.15),
        ("ddpm_memoryless_scaled", 0.30),
        ("ddpm_memoryless_scaled", 0.50),
        ("flow_sde", 0.15),
        ("flow_sde", 0.30),
        ("flow_sde", 0.50),
        ("const_noise", 0.15),
        ("const_noise", 0.30),
    ]

    results = []
    env_pool = TaskEnvPool(ALL_TASKS, pool_size=10, action_horizon=student.action_horizon, max_episode_steps=200)
    for method, eta in configs:
        cfg = FlowScheduleConfig(num_steps=10, noise_method=method, noise_scale=eta)
        t_srs = {}
        for cid, t_net in teachers.items():
            r_t = evaluate_policy_fast(t_net, CLUSTER_TASKS[cid], cfg, episodes_per_task=eval_eps, device=device, env_pool=env_pool)
            t_srs[cid] = r_t["overall_sr"]
        r_s = evaluate_policy_fast(student, ALL_TASKS, cfg, episodes_per_task=eval_eps, device=device, env_pool=env_pool)
        row = {
            "noise_method": method,
            "noise_scale": eta,
            "teacher_mean_sr": float(np.mean(list(t_srs.values()))),
            "teacher_cluster_sr": t_srs,
            "student_overall_sr": r_s["overall_sr"],
            "student_cluster_sr": r_s["cluster_sr"],
        }
        results.append(row)
        print(
            f"  {method:24s} eta={eta:.2f} | Teacher={row['teacher_mean_sr']*100:5.2f}% "
            f"(C0={t_srs[0]*100:4.1f} C1={t_srs[1]*100:4.1f} C2={t_srs[2]*100:4.1f}) | "
            f"Student={row['student_overall_sr']*100:5.2f}%"
        )
    env_pool.close()

    with open(out_dir / "stage0_healthcheck.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Stage 0 results to {out_dir / 'stage0_healthcheck.json'}")
    return results


def get_experiment_spec(exp_name: str, total_rounds: int, base_beta: float, noise_method: str, noise_scale: float):
    """Map named experiment preset to exact algorithm/ablation knobs."""
    spec = {
        "method": "fc_mopd",
        "dual_mode": "fixed",
        "beta_init": base_beta,
        "use_intra": True,
        "use_inter": True,
        "bootstrap_trunc": True,
        "lambda_det": 0.5,
        "unsupervised_tail_steps": 0,
        "ablate_wk_in_ppo": False,
        "noise_method": noise_method,
        "noise_scale": noise_scale,
        "max_kl_weight": None,
        "sequential_switch_round": None,
        "use_dynamic_sampling": False,
        "w_min": 0.22,
        "fut_kl_target_std": 0.25,
        "tdg_future_kl": False,
        "use_pathwise_intra": False,
        "intra_discount": 0.35,
        "smooth_tdg": False,
        "scale_det_with_beta": False,
        "lagging_decay": 0.95,
        "hold_beta_floor_when_lagging": False,
        "delta_cal_factor": 0.45,
        "kl_gamma": 0.85,
        "kl_gae_lambda": 0.90,
        "beta_min": 0.10,
        "beta_max": 1.25,
        "inject_forgetting_round": None,
    }
    if exp_name == "G1_velocity_mopd":
        spec["method"] = "velocity_mopd"
        spec["use_intra"] = False
        spec["use_inter"] = False
    elif exp_name == "G2_mopd_env_ppo":
        spec["method"] = "mopd_env_ppo"
        spec["use_intra"] = False
        spec["use_inter"] = False
    elif exp_name == "G3_fc_mopd_fixed":
        spec["method"] = "fc_mopd"
        spec["use_intra"] = True
        spec["use_inter"] = True
    elif exp_name == "G4_reopd":
        spec["method"] = "reopd"
        spec["dual_mode"] = "global_anneal"
        spec["use_intra"] = False
        spec["use_inter"] = False
    elif exp_name == "fc_mopd_full":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
    elif exp_name == "fc_mopd_tdg":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["tdg_future_kl"] = True
    elif exp_name == "G3_fc_mopd_v2_fixed":
        spec["method"] = "fc_mopd"
        spec["use_pathwise_intra"] = True
        spec["intra_discount"] = 0.35
        spec["use_intra"] = False   # Zero double-counting: intra-chunk is discounted pathwise!
        spec["use_inter"] = True
        spec["kl_gamma"] = 0.70
        spec["kl_gae_lambda"] = 0.50
        spec["fut_kl_target_std"] = 0.15
        spec["scale_det_with_beta"] = True
        spec["lambda_det"] = 0.50
    elif exp_name == "fc_mopd_v2":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["use_pathwise_intra"] = True
        spec["intra_discount"] = 0.35  # Rollout-anchored discounted pathwise intra-chunk!
        spec["use_intra"] = False      # Zero double-counting with score-function intra!
        spec["use_inter"] = True
        spec["smooth_tdg"] = True      # Smooth teacher-dominance gate on inter-chunk future KL
        spec["kl_gamma"] = 0.70
        spec["kl_gae_lambda"] = 0.50
        spec["fut_kl_target_std"] = 0.15
        spec["scale_det_with_beta"] = True  # Unified Lagrangian: beta_k scales path KL + det MSE
        spec["lambda_det"] = 0.50
        spec["lagging_decay"] = 1.0    # Hold feasible calibrated target delta_k while climbing!
        spec["hold_beta_floor_when_lagging"] = True
        spec["delta_cal_factor"] = 0.60
        spec["beta_min"] = 0.04
        spec["beta_max"] = 1.35
    elif exp_name == "fc_mopd_v2_no_inter":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["use_pathwise_intra"] = True
        spec["intra_discount"] = 0.35
        spec["use_intra"] = False
        spec["use_inter"] = False
        spec["scale_det_with_beta"] = True
        spec["lambda_det"] = 0.50
        spec["lagging_decay"] = 1.0
        spec["hold_beta_floor_when_lagging"] = True
        spec["delta_cal_factor"] = 0.60
        spec["beta_min"] = 0.04
        spec["beta_max"] = 1.35
    elif exp_name == "fc_mopd_v2_plus":
        # Flagship surgical unification:
        #   - Proven strong-expert dual tightening (lagging_decay=0.95, beta_max=1.25 -> C0=91%+, C2=94%+)
        #   - Rollout-Anchored Discounted Pathwise Intra-Chunk (gamma_intra=0.25 -> exact zero-score-variance lookahead!)
        #   - Smooth Teacher-Dominance-Gated Low-Variance Inter-Chunk (g_1 -> 0 on weak teacher C1!)
        #   - Unified beta-scaled terminal MSE (unlocks C1 terminal action as beta_1 -> 0.05!)
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["use_pathwise_intra"] = True
        spec["intra_discount"] = 0.25
        spec["use_intra"] = False
        spec["use_inter"] = True
        spec["smooth_tdg"] = True
        spec["kl_gamma"] = 0.70
        spec["kl_gae_lambda"] = 0.50
        spec["fut_kl_target_std"] = 0.15
        spec["scale_det_with_beta"] = True
        spec["lambda_det"] = 0.50
        spec["lagging_decay"] = 0.95
        spec["hold_beta_floor_when_lagging"] = False
        spec["delta_cal_factor"] = 0.45
        spec["beta_min"] = 0.05
        spec["beta_max"] = 1.25
    elif exp_name == "fc_mopd_v2_pathwise":
        # Clean apples-to-apples flagship (identical dual [0.10, 1.25] & lambda_det=0.50 as A1_myopic_dual/fc_mopd_full):
        #   - Proposition 1 Rollout-Anchored Discounted Pathwise Intra-Chunk (gamma_intra=0.25, 28x lower variance!)
        #   - Smooth Teacher-Dominance-Gated Low-Variance Inter-Chunk (g_1 -> 0 on weak teacher C1, gentle std=0.08)
        #   - Bidirectional Reversible Dual Controller (beta in [0.10, 1.25], decoupled sampling floor)
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["use_pathwise_intra"] = True
        spec["intra_discount"] = 0.25
        spec["use_intra"] = False
        spec["use_inter"] = True
        spec["smooth_tdg"] = True
        spec["kl_gamma"] = 0.70
        spec["kl_gae_lambda"] = 0.50
        spec["fut_kl_target_std"] = 0.08
        spec["scale_det_with_beta"] = False
        spec["lambda_det"] = 0.50
        spec["lagging_decay"] = 0.95
        spec["hold_beta_floor_when_lagging"] = False
        spec["delta_cal_factor"] = 0.45
        spec["beta_min"] = 0.10
        spec["beta_max"] = 1.25
    elif exp_name == "pure_rl":
        spec["method"] = "pure_rl"
        spec["beta_init"] = 0.0
        spec["lambda_det"] = 0.0
        spec["use_intra"] = False
        spec["use_inter"] = False
    elif exp_name == "seq_distill_rl":
        spec["method"] = "velocity_mopd"  # switches to pure_rl halfway!
        spec["use_intra"] = False
        spec["use_inter"] = False
        spec["sequential_switch_round"] = total_rounds // 2
    elif exp_name == "A1_intra_only":
        spec["method"] = "fc_mopd"
        spec["use_intra"] = True
        spec["use_inter"] = False
    elif exp_name == "A1_inter_only":
        spec["method"] = "fc_mopd"
        spec["use_intra"] = False
        spec["use_inter"] = True
    elif exp_name == "A1_no_timeout_boot":
        spec["method"] = "fc_mopd"
        spec["bootstrap_trunc"] = False
    elif exp_name == "A1_undamped_fut_kl":
        spec["method"] = "fc_mopd"
        spec["fut_kl_target_std"] = None
    elif exp_name == "A1_myopic_dual":
        spec["method"] = "mopd_env_ppo"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["use_intra"] = False
        spec["use_inter"] = False
    elif exp_name == "A2_unsupervised_tail3":
        spec["method"] = "fc_mopd"
        spec["unsupervised_tail_steps"] = 3
        spec["lambda_det"] = 0.0
    elif exp_name == "A2_no_det_mse":
        spec["method"] = "fc_mopd"
        spec["lambda_det"] = 0.0
    elif exp_name == "A3_global_anneal":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "global_anneal"
        spec["use_dynamic_sampling"] = True
    elif exp_name == "A3_monotone_dual":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_monotone"
        spec["use_dynamic_sampling"] = True
    elif exp_name == "A3_wk_in_ppo":
        spec["method"] = "fc_mopd"
        spec["dual_mode"] = "dual_bidirectional"
        spec["use_dynamic_sampling"] = True
        spec["ablate_wk_in_ppo"] = True
    elif exp_name == "A4_const_noise":
        spec["method"] = "fc_mopd"
        spec["noise_method"] = "const_noise"
    elif exp_name == "A4_flow_sde":
        spec["method"] = "fc_mopd"
        spec["noise_method"] = "flow_sde"
    elif exp_name == "A4_ddpm_memoryless":
        spec["method"] = "fc_mopd"
        spec["noise_method"] = "ddpm_memoryless_scaled"
    elif exp_name == "A4_ddpm_cps":
        spec["method"] = "fc_mopd"
        spec["noise_method"] = "ddpm_cps"
        spec["noise_scale"] = 0.25
    elif exp_name == "A4_clipped_weight":
        spec["method"] = "fc_mopd"
        spec["max_kl_weight"] = 5.0
    else:
        raise ValueError(f"Unknown experiment spec: {exp_name!r}")
    return spec


def run_single_experiment(
    exp_name: str,
    seed: int,
    ckpt_dir: Path,
    out_dir: Path,
    *,
    num_rounds: int = 40,
    episodes_per_round: int = 72,
    ppo_epochs: int = 3,
    minibatch_size: int = 256,
    lr_actor: float = 8e-5,
    lr_critic: float = 1e-3,
    critic_warmup_rounds: int = 3,
    base_beta: float = 0.50,
    noise_method: str = "ddpm_memoryless_scaled",
    noise_scale: float = 0.45,
    target_ppo_kl: float = 0.04,
    eval_interval: int = 10,
    eval_eps: int = 100,
    device: str = "cuda",
) -> Dict[str, object]:
    """Run one complete training + rigorous ODE/SDE evaluation experiment for a given seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    spec = get_experiment_spec(exp_name, num_rounds, base_beta, noise_method, noise_scale)
    teachers, student, teacher_cluster_sr, meta = load_teachers_and_student(ckpt_dir, device)

    flow_cfg = FlowScheduleConfig(
        num_steps=10,
        noise_method=spec["noise_method"],
        noise_scale=spec["noise_scale"],
        kl_per_dim=True,
        max_kl_weight=spec["max_kl_weight"],
    )
    ode_cfg = FlowScheduleConfig(num_steps=10, noise_method="flow_ode", noise_scale=0.0)

    # Separate actor & critic param groups (RLinf best practice)
    critic_params = (
        list(student.critic_trunk.parameters())
        + list(student.v_env_head.parameters())
        + list(student.v_kl_incl_head.parameters())
        + list(student.v_kl_inter_head.parameters())
        + list(student.b_intra_head.parameters())
    )
    critic_ids = {id(p) for p in critic_params}
    actor_params = [p for p in student.parameters() if id(p) not in critic_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": lr_actor, "weight_decay": 1e-4},
            {"params": critic_params, "lr": lr_critic, "weight_decay": 1e-4},
        ]
    )

    dual_cfg = DualConstraintConfig(
        mode=spec["dual_mode"],
        beta_init=spec["beta_init"],
        beta_min=spec["beta_min"],
        beta_max=spec["beta_max"],
        alpha_beta=0.15,
        delta_init=1.0,
        delta_min=0.10,
        delta_max=8.0,
        relax_rate=1.20,
        tighten_rate=0.75,
        lagging_decay=spec["lagging_decay"],
        hold_beta_floor_when_lagging=spec["hold_beta_floor_when_lagging"],
        match_margin=0.04,
        regress_drop=0.06,
        w_min=spec["w_min"],
        total_rounds=num_rounds,
    )
    dual_ctrl = ClusterDualController(
        cluster_ids=sorted(CLUSTER_TASKS.keys()),
        teacher_sr=teacher_cluster_sr,
        cfg=dual_cfg,
    )

    # Reusable persistent environment pool (both for rollout and 100-ep evaluation!)
    env_pool = TaskEnvPool(ALL_TASKS, pool_size=5, action_horizon=student.action_horizon, max_episode_steps=200)
    envs = {t: env_pool.get(t)[0] for t in ALL_TASKS}

    round_logs: List[Dict[str, object]] = []
    eval_logs: List[Dict[str, object]] = []
    t_start = time.time()
    total_env_steps = 0
    total_grad_steps = 0
    calibrated_delta = False

    print(f"\n=== [{exp_name} | seed={seed}] rounds={num_rounds}, eps/rd={episodes_per_round}, beta0={spec['beta_init']}, noise={spec['noise_method']}({spec['noise_scale']}) ===")

    for r in range(num_rounds):
        # Handle Sequential Distill -> RL fair baseline switch
        active_method = spec["method"]
        if spec["sequential_switch_round"] is not None:
            active_method = "velocity_mopd" if r < spec["sequential_switch_round"] else "pure_rl"

        # 1. Allocate rollout budget across clusters
        if spec["use_dynamic_sampling"]:
            ep_alloc = dual_ctrl.allocate_episodes(episodes_per_round)
        else:
            per_c = episodes_per_round // len(CLUSTER_TASKS)
            ep_alloc = {cid: per_c for cid in sorted(CLUSTER_TASKS.keys())}

        # 2. Vectorized Online SDE Rollout (batches GPU forward across tasks -> ~10x faster!)
        t_roll0 = time.time()
        student.eval()
        trajs: List[EpisodeTrajectory] = []
        raw_obs_list, raw_tid_list, raw_xpath_list, raw_logp_list, raw_w_list = [], [], [], [], []
        succ_by_cluster: Dict[int, List[float]] = {c: [] for c in CLUSTER_TASKS}
        ep_lens = []
        early_terms = 0
        trunc_count = 0

        # Build list of (cid, task_name) episodes to collect this round
        ep_queue = []
        for cid, n_eps in ep_alloc.items():
            ctasks = CLUSTER_TASKS[cid]
            for ep_i in range(n_eps):
                ep_queue.append((cid, ctasks[ep_i % len(ctasks)]))

        # Group into waves so every available env in env_pool runs in parallel on GPU!
        per_task_queue: Dict[str, List[int]] = {t: [] for t in ALL_TASKS}
        for cid, t_name in ep_queue:
            per_task_queue[t_name].append(cid)

        pool_k = env_pool.pool_size
        while any(per_task_queue.values()):
            wave_slots = []  # list of (env, cid, t_name, tid)
            for t_name in ALL_TASKS:
                q = per_task_queue[t_name]
                if not q:
                    continue
                take = min(pool_k, len(q))
                envs_t = env_pool.get(t_name)
                tid = TASK_TO_ID[t_name]
                for slot_i in range(take):
                    cid = q.pop(0)
                    wave_slots.append((envs_t[slot_i], cid, t_name, tid))

            W = len(wave_slots)
            obs_b = [slot[0].reset(seed=int(rng.integers(0, 40000))) for slot in wave_slots]
            done = [False] * W
            w_obs = [[] for _ in range(W)]
            w_xp = [[] for _ in range(W)]
            w_lp = [[] for _ in range(W)]
            w_r = [[] for _ in range(W)]
            w_term = [[] for _ in range(W)]
            w_trunc = [[] for _ in range(W)]
            w_ve = [[] for _ in range(W)]
            w_vki = [[] for _ in range(W)]
            w_vkint = [[] for _ in range(W)]
            w_bi = [[] for _ in range(W)]
            w_succ = [0.0] * W
            w_venv_last = [0.0] * W
            w_vkl_last = [0.0] * W

            with torch.no_grad():
                while not all(done):
                    active = [i for i in range(W) if not done[i]]
                    obs_t = torch.from_numpy(np.stack([obs_b[i] for i in active], axis=0)).to(device)
                    tid_t = torch.tensor([wave_slots[i][3] for i in active], device=device, dtype=torch.long)
                    ctx = student.encode_context(obs_t, tid_t)
                    v_e, v_ki, v_kint, b_int = student.predict_values(ctx, detach_context=True)

                    noise = torch.randn((len(active), student.action_horizon, student.action_dim), device=device)
                    act_chunks, x_paths, logp_s = sample_sde_trajectory(
                        lambda x, t: student.predict_velocity(x, t, ctx),
                        noise,
                        flow_cfg,
                    )
                    act_np = act_chunks.cpu().numpy()
                    xp_cpu = x_paths.cpu()
                    lp_cpu = logp_s.cpu()
                    ve_cpu = v_e.cpu().tolist()
                    vki_cpu = v_ki.cpu().tolist()
                    vkint_cpu = v_kint.cpu().tolist()
                    bi_cpu = b_int.cpu()

                    finished_now = []
                    for lk, i in enumerate(active):
                        res = wave_slots[i][0].step_chunk(act_np[lk])
                        total_env_steps += res.steps_executed
                        w_obs[i].append(obs_b[i].copy())
                        w_xp[i].append(xp_cpu[lk])
                        w_lp[i].append(lp_cpu[lk])
                        w_r[i].append(res.reward)
                        w_term[i].append(res.terminated)
                        w_trunc[i].append(res.truncated)
                        w_ve[i].append(ve_cpu[lk])
                        w_vki[i].append(vki_cpu[lk])
                        w_vkint[i].append(vkint_cpu[lk])
                        w_bi[i].append(bi_cpu[lk])
                        obs_b[i] = res.next_obs
                        if res.terminated or res.truncated:
                            done[i] = True
                            w_succ[i] = 1.0 if res.success else 0.0
                            if res.terminated:
                                early_terms += 1
                            if res.truncated:
                                trunc_count += 1
                            finished_now.append(i)

                    if finished_now:
                        obs_nt = torch.from_numpy(np.stack([obs_b[i] for i in finished_now], axis=0)).to(device)
                        tid_nt = torch.tensor([wave_slots[i][3] for i in finished_now], device=device, dtype=torch.long)
                        ctx_n = student.encode_context(obs_nt, tid_nt)
                        ve_n, vki_n, _, _ = student.predict_values(ctx_n, detach_context=True)
                        for lk, i in enumerate(finished_now):
                            w_venv_last[i] = float(ve_n[lk].item())
                            w_vkl_last[i] = float(vki_n[lk].item())

            for i in range(W):
                _, cid, t_name, tid = wave_slots[i]
                T_ep = len(w_obs[i])
                ep_lens.append(T_ep)
                succ_by_cluster[cid].append(w_succ[i])
                raw_obs_list.append(torch.from_numpy(np.asarray(w_obs[i], dtype=np.float32)))
                raw_tid_list.append(torch.full((T_ep,), tid, dtype=torch.long))
                raw_xpath_list.append(torch.stack(w_xp[i], dim=0))
                raw_logp_list.append(torch.stack(w_lp[i], dim=0))
                raw_w_list.append(torch.full((T_ep,), dual_ctrl.weights[cid], dtype=torch.float32))
                trajs.append(
                    EpisodeTrajectory(
                        cluster_id=cid,
                        domain=CLUSTER_NAMES[cid],
                        task_name=t_name,
                        success=w_succ[i],
                        r_env=torch.tensor(w_r[i], dtype=torch.float32),
                        terminated=torch.tensor(w_term[i], dtype=torch.bool),
                        truncated=torch.tensor(w_trunc[i], dtype=torch.bool),
                        kl_steps=torch.zeros((T_ep, flow_cfg.num_steps - 1), dtype=torch.float32),
                        v_env=torch.tensor(w_ve[i], dtype=torch.float32),
                        v_kl_incl=torch.tensor(w_vki[i], dtype=torch.float32),
                        v_kl_inter=torch.tensor(w_vkint[i], dtype=torch.float32),
                        v_env_next_last=w_venv_last[i],
                        v_kl_incl_next_last=w_vkl_last[i],
                        b_intra_pred=torch.stack(w_bi[i], dim=0),
                    )
                )
        t_roll = time.time() - t_roll0

        # 3. Offline Specialist Teacher Scoring (honestly runs each domain teacher's own encoder!)
        t_teach0 = time.time()
        all_obs_t = torch.cat(raw_obs_list, dim=0)       # [N_chunks, obs_dim]
        all_tid_t = torch.cat(raw_tid_list, dim=0)       # [N_chunks]
        all_xpath_t = torch.cat(raw_xpath_list, dim=0)   # [N_chunks, N+1, H, D]
        all_logp_t = torch.cat(raw_logp_list, dim=0)     # [N_chunks, M]
        all_wk_t = torch.cat(raw_w_list, dim=0)          # [N_chunks]

        N_chunks = all_obs_t.shape[0]
        N_steps = flow_cfg.num_steps
        M_steps = N_steps - 1
        all_vt_t = torch.zeros((N_chunks, N_steps, student.action_horizon, student.action_dim), dtype=torch.float32)
        all_kl_t = torch.zeros((N_chunks, M_steps), dtype=torch.float32)

        # Build cluster_id per chunk to batch each teacher cleanly
        chunk_cids = torch.tensor(
            [tr.cluster_id for tr in trajs for _ in range(tr.r_env.shape[0])],
            dtype=torch.long,
        )
        t_grid = torch.linspace(1.0, 1.0 / N_steps, N_steps, device=device)

        with torch.no_grad():
            for cid, t_net in teachers.items():
                idx = torch.nonzero(chunk_cids == cid, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                for s_i in range(0, idx.numel(), 512):
                    sub = idx[s_i : s_i + 512]
                    b_obs = all_obs_t[sub].to(device)
                    b_tid = all_tid_t[sub].to(device)
                    b_xin = all_xpath_t[sub, :-1].to(device)
                    b_t = t_grid.unsqueeze(0).expand(sub.numel(), N_steps)
                    # Teacher encodes observation with its OWN encoder!
                    c_T = t_net.encode_context(b_obs, b_tid)
                    v_T = t_net.predict_velocity_all_steps(b_xin, b_t, c_T)
                    c_S = student.encode_context(b_obs, b_tid)
                    v_S = student.predict_velocity_all_steps(b_xin, b_t, c_S)
                    kl_s = analytic_step_kl(v_S[:, :M_steps], v_T[:, :M_steps], flow_cfg)
                    all_vt_t[sub] = v_T.cpu()
                    all_kl_t[sub] = kl_s.cpu()

        # Populate per-trajectory kl_steps
        cursor = 0
        for tr in trajs:
            L = tr.r_env.shape[0]
            tr.kl_steps = all_kl_t[cursor : cursor + L]
            cursor += L

        mean_kl_by_cluster = {}
        for cid in sorted(CLUSTER_TASKS.keys()):
            mask = chunk_cids == cid
            mean_kl_by_cluster[cid] = float(all_kl_t[mask].sum(dim=-1).mean().item()) if mask.any() else 0.0

        if not calibrated_delta and spec["dual_mode"] in ("dual_bidirectional", "dual_monotone"):
            dual_ctrl.calibrate_initial_delta(mean_kl_by_cluster, factor=spec["delta_cal_factor"])
            calibrated_delta = True

        t_teach = time.time() - t_teach0

        # 4. Two-Level Future KL Credit Assignment (with James-Stein SNR variance damping)
        # When tdg_future_kl=True, gate future-KL penalty to 0 on clusters where the
        # student posterior already matches/surpasses a weak teacher (avoiding penalizing
        # better-than-teacher exploration while keeping full future-KL on expert clusters!).
        if spec["tdg_future_kl"]:
            beta_adv_map = {
                cid: (
                    dual_ctrl.beta[cid]
                    if dual_ctrl.teacher_sr[cid] > dual_ctrl.trackers[cid].mean - 0.02
                    else 0.0
                )
                for cid in dual_ctrl.cluster_ids
            }
        else:
            beta_adv_map = dual_ctrl.beta

        dom_gates = dual_ctrl.teacher_dominance_gates(margin=0.03, temp=0.12) if spec["smooth_tdg"] else None
        batch_adv = compute_two_level_advantages(
            trajs,
            beta_by_cluster=beta_adv_map,
            gamma=0.99,
            gae_lambda=0.95,
            kl_gamma=spec["kl_gamma"],
            kl_gae_lambda=spec["kl_gae_lambda"],
            use_intra_future_kl=spec["use_intra"],
            use_inter_future_kl=spec["use_inter"],
            bootstrap_on_truncation=spec["bootstrap_trunc"],
            use_critic_intra_baseline=(r >= critic_warmup_rounds),
            normalize_env_adv=False,
            fut_kl_target_std=spec["fut_kl_target_std"],
            clip_fut_kl_adv=5.0,
            dominance_gate_by_cluster=dom_gates,
        )

        # 5. PPO + Analytic (or Pathwise) KL + Terminal Det MSE + Multi-Head Critic Updates
        t_upd0 = time.time()
        student.train()
        ppo_active = (r >= critic_warmup_rounds) or (active_method == "velocity_mopd")
        reopd_alpha = max(0.0, 1.0 - float(r) / float(max(num_rounds - 1, 1)))
        loss_cfg = FCMOPDLossConfig(
            method=active_method,
            ppo_clip_eps=0.2,
            lambda_det=spec["lambda_det"],
            value_loss_coef=0.5,
            reopd_alpha=reopd_alpha,
            reopd_directional_gate=True,
            ablate_multiply_wk_into_ppo=spec["ablate_wk_in_ppo"],
            unsupervised_tail_steps=spec["unsupervised_tail_steps"],
            scale_det_with_beta=spec["scale_det_with_beta"],
        )

        metrics_acc: Dict[str, List[float]] = {
            "loss_ppo": [], "loss_kl": [], "loss_det": [], "loss_critic": [], "approx_kl": [], "clip_frac": []
        }
        early_stopped = False
        ppo_epoch_active = ppo_active

        for ep_ppo in range(ppo_epochs):
            perm = torch.randperm(N_chunks)
            ep_approx_kls = []
            for start in range(0, N_chunks, minibatch_size):
                idx = perm[start : start + minibatch_size]
                if idx.numel() < 4:
                    continue
                b_obs = all_obs_t[idx].to(device)
                b_tid = all_tid_t[idx].to(device)
                b_xp = all_xpath_t[idx].to(device)
                b_lp_old = all_logp_t[idx].to(device)
                b_vt = all_vt_t[idx].to(device)
                b_wk = all_wk_t[idx].to(device)

                ctx = student.encode_context(b_obs, b_tid)
                v_s_all, logp_new = evaluate_sde_trajectory(
                    lambda x_in, t_in: student.predict_velocity_all_steps(x_in, t_in, ctx),
                    b_xp,
                    flow_cfg,
                )
                v_e_p, v_ki_p, v_kint_p, b_int_p = student.predict_values(ctx, detach_context=True)

                kl_ov, det_ov = None, None
                if spec["use_pathwise_intra"]:
                    b_cids = batch_adv.cluster_ids[idx].to(device)
                    kl_ov = torch.zeros(idx.numel(), device=device, dtype=torch.float32)
                    det_ov = torch.zeros(idx.numel(), device=device, dtype=torch.float32)
                    for cid_k, t_net in teachers.items():
                        m_c = b_cids == cid_k
                        if not m_c.any():
                            continue
                        with torch.no_grad():
                            c_T_m = t_net.encode_context(b_obs[m_c], b_tid[m_c])
                        ctx_m = ctx[m_c]
                        kl_m, det_m, _ = pathwise_intra_kl_and_det_mse(
                            lambda x_s, t_s, _c=ctx_m: student.predict_velocity(x_s, t_s, _c),
                            lambda x_t, t_t, _tn=t_net, _ct=c_T_m: _tn.predict_velocity(x_t, t_t, _ct),
                            b_xp[m_c, 0],
                            flow_cfg,
                            x_path_rollout=b_xp[m_c],
                            intra_discount=spec["intra_discount"],
                            detach_teacher_input=False,
                            unsupervised_tail_steps=spec["unsupervised_tail_steps"],
                        )
                        kl_ov[m_c] = kl_m
                        det_ov[m_c] = det_m

                out_loss = compute_fcmopd_loss(
                    v_student_all=v_s_all,
                    v_teacher_all=b_vt,
                    logp_new_steps=logp_new,
                    logp_old_steps=b_lp_old,
                    adv_ppo_steps=batch_adv.adv_ppo_steps[idx].to(device),
                    adv_env=batch_adv.adv_env[idx].to(device),
                    beta_batch=torch.tensor(
                        [dual_ctrl.beta[int(c)] for c in batch_adv.cluster_ids[idx].tolist()],
                        device=device,
                        dtype=torch.float32,
                    ),
                    v_env_pred=v_e_p,
                    ret_env=batch_adv.ret_env[idx].to(device),
                    v_kl_incl_pred=v_ki_p,
                    ret_kl_incl=batch_adv.ret_kl_incl[idx].to(device),
                    v_kl_inter_pred=v_kint_p,
                    ret_kl_inter=batch_adv.ret_kl_inter[idx].to(device),
                    b_intra_pred=b_int_p,
                    fut_intra_kl=batch_adv.fut_intra_kl[idx].to(device),
                    flow_cfg=flow_cfg,
                    loss_cfg=loss_cfg,
                    ppo_active=ppo_epoch_active,
                    sample_weights_batch=b_wk,
                    x_path=b_xp,
                    loss_kl_override=kl_ov,
                    loss_det_override=det_ov,
                )

                optimizer.zero_grad()
                out_loss["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                total_grad_steps += 1

                for k in metrics_acc:
                    metrics_acc[k].append(float(out_loss[k].item()))
                ep_approx_kls.append(float(out_loss["approx_kl"].item()))

            if ppo_epoch_active and active_method != "velocity_mopd" and ep_approx_kls:
                if float(np.mean(ep_approx_kls)) > target_ppo_kl:
                    early_stopped = True
                    # Pause PPO surrogate on remaining epochs without starving supervised KL/det updates!
                    ppo_epoch_active = False

        # Extra fast critic-only fitting (2 passes) so V_env, V_kl_incl, V_kl_inter, b_intra
        # stay tightly calibrated even when PPO early-stops!
        for _ in range(2):
            perm_c = torch.randperm(N_chunks)
            for start in range(0, N_chunks, minibatch_size):
                idx = perm_c[start : start + minibatch_size]
                if idx.numel() < 4:
                    continue
                with torch.no_grad():
                    ctx_c = student.encode_context(all_obs_t[idx].to(device), all_tid_t[idx].to(device))
                ve_c, vki_c, vkint_c, bi_c = student.predict_values(ctx_c, detach_context=True)
                lc = (
                    torch.nn.functional.mse_loss(ve_c, batch_adv.ret_env[idx].to(device))
                    + torch.nn.functional.mse_loss(vki_c, batch_adv.ret_kl_incl[idx].to(device))
                    + torch.nn.functional.mse_loss(vkint_c, batch_adv.ret_kl_inter[idx].to(device))
                    + torch.nn.functional.mse_loss(bi_c, batch_adv.fut_intra_kl[idx].to(device))
                )
                optimizer.zero_grad()
                lc.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                optimizer.step()

        t_upd = time.time() - t_upd0

        # 6. Cluster-level Bidirectional Dual Update
        dual_snap = dual_ctrl.step(r, succ_by_cluster, mean_kl_by_cluster)

        train_sr_all = float(np.mean([s for lst in succ_by_cluster.values() for s in lst]))
        train_sr_c = {c: float(np.mean(lst)) if lst else 0.0 for c, lst in succ_by_cluster.items()}
        r_log = {
            "round": r,
            "active_method": active_method,
            "train_sr": train_sr_all,
            "train_sr_cluster": train_sr_c,
            "mean_ep_chunks": float(np.mean(ep_lens)),
            "early_term_rate": early_terms / float(max(len(trajs), 1)),
            "trunc_rate": trunc_count / float(max(len(trajs), 1)),
            "mean_kl_cluster": mean_kl_by_cluster,
            "beta": dual_snap["beta"],
            "delta": dual_snap["delta"],
            "weights": dual_snap["weights"],
            "dual_event": dual_snap["event"],
            "loss_ppo": float(np.mean(metrics_acc["loss_ppo"])),
            "loss_kl": float(np.mean(metrics_acc["loss_kl"])),
            "loss_det": float(np.mean(metrics_acc["loss_det"])),
            "loss_critic": float(np.mean(metrics_acc["loss_critic"])),
            "approx_kl": float(np.mean(metrics_acc["approx_kl"])),
            "clip_frac": float(np.mean(metrics_acc["clip_frac"])),
            "ppo_early_stop": early_stopped,
            "time_rollout_s": round(t_roll, 2),
            "time_teacher_s": round(t_teach, 2),
            "time_update_s": round(t_upd, 2),
            "total_env_steps": total_env_steps,
            "total_grad_steps": total_grad_steps,
        }
        round_logs.append(r_log)

        if (r + 1) % 5 == 0 or r == 0 or r == num_rounds - 1:
            b_str = ",".join(f"{dual_ctrl.beta[c]:.3f}" for c in sorted(CLUSTER_TASKS.keys()))
            c_str = ",".join(f"{train_sr_c[c]*100:4.1f}" for c in sorted(CLUSTER_TASKS.keys()))
            print(
                f"  rd {r+1:2d}/{num_rounds} | trainSR={train_sr_all*100:5.1f}% [{c_str}] | "
                f"KL={r_log['loss_kl']:.3f} det={r_log['loss_det']:.3f} | "
                f"len={r_log['mean_ep_chunks']:4.1f} | beta=[{b_str}] | t={t_roll+t_teach+t_upd:.1f}s"
            )

        # Intermediate & final held-out evaluation
        if (r + 1) % eval_interval == 0 or r == num_rounds - 1:
            cur_eval_eps = eval_eps if (r == num_rounds - 1) else min(eval_eps, 30)
            ev_ode = evaluate_policy_fast(student, ALL_TASKS, ode_cfg, episodes_per_task=cur_eval_eps, device=device, env_pool=env_pool)
            ev_sde = evaluate_policy_fast(student, ALL_TASKS, flow_cfg, episodes_per_task=cur_eval_eps, device=device, env_pool=env_pool)
            ev_rec = {
                "round": r + 1,
                "eval_eps_per_task": cur_eval_eps,
                "ode": ev_ode,
                "sde": ev_sde,
            }
            eval_logs.append(ev_rec)
            print(
                f"  >>> EVAL rd {r+1:2d} ({cur_eval_eps} eps/task): "
                f"ODE={ev_ode['overall_sr']*100:5.2f}% "
                f"(C0={ev_ode['cluster_sr'][0]*100:4.1f} C1={ev_ode['cluster_sr'][1]*100:4.1f} C2={ev_ode['cluster_sr'][2]*100:4.1f}) | "
                f"SDE={ev_sde['overall_sr']*100:5.2f}%"
            )

    env_pool.close()

    total_wall = round(time.time() - t_start, 1)
    result = {
        "exp_name": exp_name,
        "seed": seed,
        "spec": spec,
        "num_rounds": num_rounds,
        "episodes_per_round": episodes_per_round,
        "total_env_steps": total_env_steps,
        "total_grad_steps": total_grad_steps,
        "wall_clock_sec": total_wall,
        "teacher_cluster_sr": teacher_cluster_sr,
        "final_eval": eval_logs[-1],
        "eval_history": eval_logs,
        "round_history": round_logs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{exp_name}_seed{seed}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved {out_file} (wall={total_wall}s)")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["stage0", "run"])
    parser.add_argument("--exp", type=str, default="G3_fc_mopd_fixed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/mujoco_mt12")
    parser.add_argument("--out-dir", type=str, default="results/mujoco_mt12")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--eps-per-round", type=int, default=72)
    parser.add_argument("--base-beta", type=float, default=0.50)
    parser.add_argument("--noise-method", type=str, default="ddpm_memoryless_scaled")
    parser.add_argument("--noise-scale", type=float, default=0.45)
    parser.add_argument("--lr-actor", type=float, default=8e-5)
    parser.add_argument("--target-ppo-kl", type=float, default=0.04)
    parser.add_argument("--eval-eps", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.stage == "stage0":
        run_stage0_healthcheck(Path(args.ckpt_dir), Path(args.out_dir), args.device, eval_eps=args.eval_eps)
    else:
        for seed in args.seeds:
            run_single_experiment(
                exp_name=args.exp,
                seed=seed,
                ckpt_dir=Path(args.ckpt_dir),
                out_dir=Path(args.out_dir),
                num_rounds=args.rounds,
                episodes_per_round=args.eps_per_round,
                lr_actor=args.lr_actor,
                base_beta=args.base_beta,
                noise_method=args.noise_method,
                noise_scale=args.noise_scale,
                target_ppo_kl=args.target_ppo_kl,
                eval_eps=args.eval_eps,
                device=args.device,
            )


if __name__ == "__main__":
    main()
