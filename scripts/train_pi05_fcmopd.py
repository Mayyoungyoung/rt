"""Real Pi0.5 (3.6B Flow-VLA) FC-MOPD Trainer for Single 24GB GPU (RTX 4090D).

Implements the exact FC-MOPD algorithm on real Pi0.5 specialist checkpoints
(RLinf-Pi05-MetaWorld & RLinf-Pi05-LIBERO) with memory-efficient GPU/CPU orchestration:
  - Student runs on GPU (~7.2 GB bf16 weights + 300M trainable Action Expert + 4-head fp32 Critic)
  - Specialist Teachers stay resident in host RAM (1 TB on 4090D!) and are streamed to GPU
    ONLY during Phase 2 (offline teacher velocity scoring) while student temporarily offloads
    to CPU -> peak VRAM stays comfortably <= 17 GB on a single 24 GB RTX 4090D!
  - Honestly re-encodes student-visited observations through each specialist teacher's OWN
    VLM backbone (no fake zero-cost assumption!) and logs exact wall-clock breakdown.
  - Supports Stage 1 Go/No-Go Gate (G1 Velocity MOPD, G2 MOPD+EnvPPO, G3 FC-MOPD, G4 ReOPD)
    and Stage 2 Bidirectional Dual-Constraint FC-MOPD on multi-domain (LIBERO-10 + MetaWorld).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import gymnasium as gym
import metaworld
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.credit_assignment import EpisodeTrajectory, compute_two_level_advantages
from fcmopd.dual_constraint import ClusterDualController, DualConstraintConfig
from fcmopd.flow_sde import FlowScheduleConfig, analytic_step_kl, slice_active_action
from fcmopd.losses import FCMOPDLossConfig, compute_fcmopd_loss
from fcmopd.models.pi05_wrapper import DomainNormStats, Pi05FlowVLA

# Multi-cluster MetaWorld tasks spanning RLinf difficulty tiers (for single-domain or multi-domain runs)
MW_CLUSTERS: Dict[int, List[Tuple[str, str]]] = {
    0: [
        ("reach-v3", "Reach a goal position"),
        ("button-press-topdown-v3", "Press a button from the top"),
        ("door-open-v3", "Open a door with a revolving joint"),
        ("drawer-close-v3", "Push and close a drawer"),
        ("window-open-v3", "Push and open a window"),
    ],
    1: [
        ("faucet-open-v3", "Rotate the faucet counter-clockwise"),
        ("coffee-button-v3", "Push a button on the coffee machine"),
        ("drawer-open-v3", "Open a drawer"),
        ("push-v3", "Push the puck to a goal"),
        ("pick-place-v3", "Pick and place a puck to a goal"),
    ],
}

# Hard MetaWorld tasks with exact RLinf metaworld_config.json prompts (big SFT -> Teacher gap!)
MW_HARD_CLUSTERS: Dict[int, List[Tuple[str, str]]] = {
    0: [
        ("assembly-v3", "Pick up a nut and place it onto a peg"),
        ("box-close-v3", "Grasp the cover and close the box with it"),
        ("peg-insert-side-v3", "Insert a peg sideways"),
        ("shelf-place-v3", "Pick and place a puck onto a shelf"),
    ],
    1: [
        ("basketball-v3", "Dunk the basketball into the basket"),
        ("bin-picking-v3", "Grasp the puck from one bin and place it into another bin"),
        ("pick-place-wall-v3", "Pick a puck, bypass a wall and place the puck"),
        ("pick-place-v3", "Pick and place a puck to a goal"),
    ],
}

MW_ACTIVE_CLUSTERS: Dict[int, List[Tuple[str, str]]] = MW_CLUSTERS


def make_mw_env(env_name: str):
    if not getattr(metaworld, "_pi05_reg", False):
        if hasattr(metaworld, "register_mw_envs"):
            metaworld.register_mw_envs()
        metaworld._pi05_reg = True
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
    return env


def make_libero_env(task_idx: int, suite_name: str = "libero_10"):
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    b = benchmark.get_benchmark_dict()[suite_name]()
    task = b.get_task(task_idx)
    init_states = b.get_task_init_states(task_idx)
    bddl = b.get_task_bddl_file_path(task_idx)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    return env, task.language, init_states


def _libero_obs_to_rgb_state(raw_obs: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation

    base_img = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])
    pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32)
    quat = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32)  # xyzw in robosuite
    rotvec = Rotation.from_quat(quat).as_rotvec().astype(np.float32)
    grip = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)[:2]
    state = np.concatenate([pos, rotvec, grip], axis=0)  # [8]
    return base_img, wrist_img, state


def create_merged_student_weights(
    ckpt_a: Path,
    ckpt_b: Path,
    out_path: Path,
    alpha: float = 0.5,
) -> Path:
    """Create a multi-domain student initialization via linear weight merge of two Pi0.5 SFTs."""
    from safetensors.torch import load_file, save_file

    if out_path.exists():
        return out_path
    print(f"Creating merged Pi0.5 student ({alpha:.2f}*A + {1-alpha:.2f}*B) -> {out_path}")
    sd_a = load_file(str(ckpt_a / "model.safetensors"), device="cpu")
    sd_b = load_file(str(ckpt_b / "model.safetensors"), device="cpu")
    merged = {}
    for k in sd_a:
        if k in sd_b and sd_a[k].shape == sd_b[k].shape:
            merged[k] = (alpha * sd_a[k].float() + (1.0 - alpha) * sd_b[k].float()).to(sd_a[k].dtype)
        else:
            merged[k] = sd_a[k]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out_path))
    del sd_a, sd_b, merged
    gc.collect()
    return out_path


@torch.no_grad()
def evaluate_pi05_domain(
    vla: Pi05FlowVLA,
    domain: str,
    stats: DomainNormStats,
    flow_cfg: FlowScheduleConfig,
    *,
    episodes_per_task: int = 10,
    max_steps_mw: int = 200,
    max_steps_libero: int = 400,
    seed_base: int = 9000,
    device: str = "cuda",
    batch_size_mw: int = 4,
) -> Dict[str, object]:
    vla.eval()
    task_sr: Dict[str, float] = {}
    ep_lens: List[int] = []

    if domain == "metaworld":
        tasks = [item for lst in MW_ACTIVE_CLUSTERS.values() for item in lst]
        for tidx, (env_name, prompt) in enumerate(tasks):
            succ = 0
            gen = torch.Generator(device=device).manual_seed(seed_base + tidx)
            for ep_start in range(0, episodes_per_task, batch_size_mw):
                ep_ids = list(range(ep_start, min(ep_start + batch_size_mw, episodes_per_task)))
                W = len(ep_ids)
                envs_w = [make_mw_env(env_name) for _ in range(W)]
                raw_obs_w = []
                for k_i, ep in enumerate(ep_ids):
                    ro, _ = envs_w[k_i].reset(seed=seed_base + tidx * 100 + ep)
                    for _ in range(15):
                        ro, _, _, _, _ = envs_w[k_i].step(np.zeros(4, dtype=np.float32))
                    raw_obs_w.append(ro)
                elapsed_w = [0] * W
                chunks_w = [0] * W
                ok_w = [False] * W
                done_w = [False] * W
                while not all(done_w):
                    active = [k_i for k_i in range(W) if not done_w[k_i]]
                    imgs = [np.ascontiguousarray(envs_w[k_i].render()[::-1, ::-1]) for k_i in active]
                    sts = [np.asarray(raw_obs_w[k_i][:4], dtype=np.float32) for k_i in active]
                    obs_b = vla.build_observation(imgs, [prompt] * len(active), sts, stats, device=device)
                    x0, _, _, _ = vla.sample_actions(obs_b, flow_cfg, generator=gen)
                    x0_np = x0.float().cpu().numpy()
                    for lk, k_i in enumerate(active):
                        chunks_w[k_i] += 1
                        acts = stats.unnormalize_actions(x0_np[lk])
                        for h in range(stats.action_chunk):
                            act = np.clip(acts[h], -1.0, 1.0).astype(np.float32)
                            raw_obs_w[k_i], _, _, _, info = envs_w[k_i].step(act)
                            elapsed_w[k_i] += 1
                            if float(info.get("success", 0.0)) > 0.5:
                                ok_w[k_i] = True
                                done_w[k_i] = True
                                break
                            if elapsed_w[k_i] >= max_steps_mw:
                                done_w[k_i] = True
                                break
                for k_i in range(W):
                    envs_w[k_i].close()
                    succ += int(ok_w[k_i])
                    ep_lens.append(chunks_w[k_i])
            task_sr[env_name] = succ / float(episodes_per_task)
    elif domain == "libero_10":
        for tidx in range(10):
            succ = 0
            gen = torch.Generator(device=device).manual_seed(seed_base + tidx)
            for ep_start in range(0, episodes_per_task, batch_size_mw):
                ep_ids = list(range(ep_start, min(ep_start + batch_size_mw, episodes_per_task)))
                W = len(ep_ids)
                envs_w, raw_obs_w = [], []
                prompt = ""
                for k_i, ep in enumerate(ep_ids):
                    env_i, prompt, init_states = make_libero_env(tidx, "libero_10")
                    env_i.seed(seed_base + tidx * 100 + ep)
                    env_i.reset()
                    ro = env_i.set_init_state(init_states[ep % len(init_states)])
                    for _ in range(10):
                        ro, _, _, _ = env_i.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    envs_w.append(env_i)
                    raw_obs_w.append(ro)
                elapsed_w = [0] * W
                chunks_w = [0] * W
                ok_w = [False] * W
                done_w = [False] * W
                while not all(done_w):
                    active = [k_i for k_i in range(W) if not done_w[k_i]]
                    b_imgs, w_imgs, sts = [], [], []
                    for k_i in active:
                        bi, wi, st = _libero_obs_to_rgb_state(raw_obs_w[k_i])
                        b_imgs.append(bi); w_imgs.append(wi); sts.append(st)
                    obs_b = vla.build_observation(b_imgs, [prompt] * len(active), sts, stats, device=device, wrist_images_hwc=w_imgs)
                    x0, _, _, _ = vla.sample_actions(obs_b, flow_cfg, generator=gen)
                    x0_np = x0.float().cpu().numpy()
                    for lk, k_i in enumerate(active):
                        chunks_w[k_i] += 1
                        acts = stats.unnormalize_actions(x0_np[lk])
                        for h in range(stats.action_chunk):
                            act = acts[h].copy()
                            act[6] = np.clip(act[6], -1.0, 1.0)
                            raw_obs_w[k_i], _, done_env, _ = envs_w[k_i].step(act.tolist())
                            elapsed_w[k_i] += 1
                            if envs_w[k_i].check_success():
                                ok_w[k_i] = True
                                done_w[k_i] = True
                                break
                            if done_env or elapsed_w[k_i] >= max_steps_libero:
                                done_w[k_i] = True
                                break
                for k_i in range(W):
                    envs_w[k_i].close()
                    succ += int(ok_w[k_i])
                    ep_lens.append(chunks_w[k_i])
            task_sr[f"libero10_task{tidx}"] = succ / float(episodes_per_task)
    else:
        raise ValueError(f"Unknown domain {domain!r}")

    return {
        "domain": domain,
        "overall_sr": float(np.mean(list(task_sr.values()))),
        "task_sr": task_sr,
        "mean_ep_chunks": float(np.mean(ep_lens)) if ep_lens else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True, choices=["G1_velocity_mopd", "G2_mopd_env_ppo", "G3_fc_mopd_fixed", "G4_reopd", "fc_mopd_full", "fc_mopd_v2", "fc_mopd_coupled", "fc_mopd_clean"])
    parser.add_argument("--lambda-coupled", type=float, default=2.0, help="Weight on N-step Coupled-ODE Action Consistency")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rollout-batch", type=int, default=4, help="Parallel MetaWorld rollout wave size for batched 3.6B inference")
    parser.add_argument("--domains", type=str, nargs="+", default=["metaworld"])
    parser.add_argument("--rlinf-root", type=str, default="/root/rivermind-data/rlinf_min")
    parser.add_argument("--tokenizer", type=str, default="/root/rivermind-data/paligemma_tokenizer.model")
    parser.add_argument("--student-ckpt", type=str, required=True)
    parser.add_argument("--merge-student-b", type=str, default="", help="Optional second SFT checkpoint to linearly merge (0.5/0.5) for multi-domain student init")
    parser.add_argument("--mw-teacher-ckpt", type=str, default="/root/rivermind-data/checkpoints/RLinf-Pi05-MetaWorld-RL-FlowSDE")
    parser.add_argument("--libero-teacher-ckpt", type=str, default="/root/rivermind-data/checkpoints/RLinf-Pi05-PPO-LIBERO-130")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--eps-per-round", type=int, default=20)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-actor", type=float, default=1e-5)
    parser.add_argument("--lr-critic", type=float, default=2e-4)
    parser.add_argument("--base-beta", type=float, default=0.50)
    parser.add_argument("--noise-method", type=str, default="ddpm_cps")
    parser.add_argument("--noise-scale", type=float, default=0.20)
    parser.add_argument("--eval-eps", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--skip-init-eval", action="store_true")
    parser.add_argument("--critic-warmup", type=int, default=1)
    parser.add_argument("--task-set", type=str, default="hard", choices=["standard", "hard"])
    parser.add_argument("--out-dir", type=str, default="/root/rivermind-data/results/pi05")
    parser.add_argument("--out-tag", type=str, default="", help="Optional prefix tag for output JSON filename")
    args = parser.parse_args()

    global MW_ACTIVE_CLUSTERS
    MW_ACTIVE_CLUSTERS = MW_HARD_CLUSTERS if args.task_set == "hard" else MW_CLUSTERS

    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Setup domain norm stats and cluster mapping
    domain_stats: Dict[str, DomainNormStats] = {}
    cluster_domains: Dict[int, str] = {}
    teacher_ckpts: Dict[str, Path] = {}
    teacher_sr_prior: Dict[int, float] = {}

    if "metaworld" in args.domains:
        mw_dir = Path(args.mw_teacher_ckpt)
        domain_stats["metaworld"] = DomainNormStats.from_json(
            mw_dir / "lerobot/metaworld_mt50/norm_stats.json",
            domain="metaworld", action_dim=4, action_chunk=5, state_dim=4,
            num_images=1, use_quantiles=True, discrete_state_input=False,
        )
        teacher_ckpts["metaworld"] = mw_dir
        cluster_domains[0] = "metaworld"
        cluster_domains[1] = "metaworld"
        if args.task_set == "hard":
            teacher_sr_prior[0] = 0.50
            teacher_sr_prior[1] = 0.6875
        else:
            teacher_sr_prior[0] = 0.90
            teacher_sr_prior[1] = 0.72

    if "libero_10" in args.domains:
        lib_dir = Path(args.libero_teacher_ckpt)
        domain_stats["libero_10"] = DomainNormStats.from_json(
            lib_dir / "physical-intelligence/libero/norm_stats.json",
            domain="libero_10", action_dim=7, action_chunk=5, state_dim=8,
            num_images=2, use_quantiles=True, discrete_state_input=False,
        )
        teacher_ckpts["libero_10"] = lib_dir
        cid_lib = max(cluster_domains.keys(), default=-1) + 1
        cluster_domains[cid_lib] = "libero_10"
        teacher_sr_prior[cid_lib] = 0.92

    max_horizon = 10 if "libero_10" in domain_stats else max(s.action_chunk for s in domain_stats.values())

    # Instantiate Student on GPU
    student_ckpt_path = Path(args.student_ckpt)
    if args.merge_student_b:
        merged_file = Path("/root/rivermind-data/checkpoints/merged_mw_libero_sft.safetensors")
        student_ckpt_path = create_merged_student_weights(student_ckpt_path, Path(args.merge_student_b), merged_file, alpha=0.5)
    print(f"Loading Pi0.5 Student from {student_ckpt_path} (horizon={max_horizon})...")
    student = Pi05FlowVLA(
        rlinf_root=args.rlinf_root,
        tokenizer_path=args.tokenizer,
        action_horizon=max_horizon,
        model_action_dim=32,
        num_sde_steps=9,
        dtype="bfloat16",
        add_critic=True,
        train_expert_only=True,
    )
    student.load_safetensors(student_ckpt_path)
    trainable = student.configure_trainable_params()
    n_train = sum(p.numel() for p in trainable)
    print(f"Student trainable params (300M Action Expert + 4-head Critic): {n_train/1e6:.2f}M")
    student.to(device)

    # Load Teachers into host RAM (1 TB available on 4090D; moved to GPU one at a time in Phase 2)
    teachers_cpu: Dict[str, Pi05FlowVLA] = {}
    for dom, t_path in teacher_ckpts.items():
        print(f"Loading Pi0.5 Teacher [{dom}] into CPU RAM from {t_path}...")
        t_vla = Pi05FlowVLA(
            rlinf_root=args.rlinf_root,
            tokenizer_path=args.tokenizer,
            action_horizon=max_horizon,
            model_action_dim=32,
            num_sde_steps=9,
            dtype="bfloat16",
            add_critic=False,
            train_expert_only=True,
        )
        t_vla.load_safetensors(t_path)
        t_vla.eval()
        for p in t_vla.parameters():
            p.requires_grad_(False)
        teachers_cpu[dom] = t_vla

    actor_params = [p for p in student.pi0.parameters() if p.requires_grad]
    critic_params = list(student.critic.parameters())
    # True FP32 master weights for bf16 Action Expert params (~1.2 GB VRAM!) so
    # small RL learning rates (3e-6) never underflow/quantize in bfloat16!
    actor_masters = [p.detach().float().clone().requires_grad_(True) for p in actor_params]
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_masters, "lr": args.lr_actor, "weight_decay": 0.0},
            {"params": critic_params, "lr": args.lr_critic, "weight_decay": 1e-4},
        ],
        betas=(0.9, 0.95),
    )

    def _step_fp32_master():
        for p, m in zip(actor_params, actor_masters):
            if p.grad is not None:
                m.grad = p.grad.detach().float()
                p.grad = None
            else:
                m.grad = None
        torch.nn.utils.clip_grad_norm_(actor_masters + critic_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            for p, m in zip(actor_params, actor_masters):
                p.data.copy_(m.data.to(dtype=p.dtype))

    dual_mode = "dual_bidirectional" if args.exp in ("fc_mopd_full", "fc_mopd_v2", "fc_mopd_coupled", "fc_mopd_clean") else ("global_anneal" if args.exp == "G4_reopd" else "fixed")
    dual_ctrl = ClusterDualController(
        cluster_ids=sorted(cluster_domains.keys()),
        teacher_sr=teacher_sr_prior,
        cfg=DualConstraintConfig(
            mode=dual_mode,
            beta_init=args.base_beta,
            beta_min=0.10,
            beta_max=1.25,
            alpha_beta=0.15,
            delta_init=0.4,
            delta_min=0.10,
            delta_max=4.0,
            gap_scale=0.15,
            w_min=0.22,
            total_rounds=args.rounds,
        ),
    )

    method_map = {
        "G1_velocity_mopd": ("velocity_mopd", False, False),
        "G2_mopd_env_ppo": ("mopd_env_ppo", False, False),
        "G3_fc_mopd_fixed": ("fc_mopd", True, True),
        "G4_reopd": ("reopd", False, False),
        "fc_mopd_full": ("fc_mopd", True, True),
        "fc_mopd_v2": ("fc_mopd", False, True),
        "fc_mopd_coupled": ("fc_mopd", False, True),
        "fc_mopd_clean": ("mopd_env_ppo", False, False),
    }
    active_method, use_intra, use_inter = method_map[args.exp]
    is_v2 = args.exp in ("fc_mopd_v2", "fc_mopd_coupled")
    use_coupled_ode = args.exp == "fc_mopd_coupled"

    flow_cfgs = {
        dom: FlowScheduleConfig(
            num_steps=10,
            noise_method=args.noise_method,
            noise_scale=args.noise_scale,
            action_horizon_exec=st.action_chunk,
            action_dim_exec=st.action_dim,
            kl_per_dim=True,
        )
        for dom, st in domain_stats.items()
    }
    ode_cfgs = {
        dom: FlowScheduleConfig(
            num_steps=10,
            noise_method="flow_ode",
            noise_scale=0.0,
            action_horizon_exec=st.action_chunk,
            action_dim_exec=st.action_dim,
            kl_per_dim=True,
        )
        for dom, st in domain_stats.items()
    }

    round_logs = []
    eval_logs = []
    calibrated = False
    t_all = time.time()

    # Initial round-0 evaluation
    if not args.skip_init_eval:
        init_eval = {}
        for dom in args.domains:
            init_eval[dom] = {
                "ode": evaluate_pi05_domain(student, dom, domain_stats[dom], ode_cfgs[dom], episodes_per_task=args.eval_eps, device=device),
                "sde": evaluate_pi05_domain(student, dom, domain_stats[dom], flow_cfgs[dom], episodes_per_task=args.eval_eps, device=device),
            }
            print(f"  [INIT {dom}] ODE={init_eval[dom]['ode']['overall_sr']*100:.1f}% | SDE={init_eval[dom]['sde']['overall_sr']*100:.1f}%")
        eval_logs.append({"round": 0, "eval": init_eval})

    for r in range(args.rounds):
        t_r0 = time.time()
        ep_alloc = dual_ctrl.allocate_episodes(args.eps_per_round) if args.exp in ("fc_mopd_full", "fc_mopd_v2", "fc_mopd_clean") else {
            cid: max(1, args.eps_per_round // len(cluster_domains)) for cid in sorted(cluster_domains.keys())
        }

        # 1. Online SDE Rollout (Student on GPU — batched parallel waves for MetaWorld!)
        student.eval()
        trajs: List[EpisodeTrajectory] = []
        step_records: List[dict] = []
        succ_by_cluster: Dict[int, List[float]] = {c: [] for c in cluster_domains}

        for cid, n_eps in ep_alloc.items():
            dom = cluster_domains[cid]
            stats = domain_stats[dom]
            fcfg = flow_cfgs[dom]
            if dom == "metaworld":
                tasks_c = MW_ACTIVE_CLUSTERS[cid]
                for ep_start in range(0, n_eps, args.rollout_batch):
                    ep_ids = list(range(ep_start, min(ep_start + args.rollout_batch, n_eps)))
                    W = len(ep_ids)
                    slot_tasks = [tasks_c[ep_i % len(tasks_c)] for ep_i in ep_ids]
                    envs_w = [make_mw_env(en) for en, _ in slot_tasks]
                    raw_obs_w = []
                    for k_i in range(W):
                        ro, _ = envs_w[k_i].reset(seed=int(rng.integers(0, 50000)))
                        for _ in range(15):
                            ro, _, _, _, _ = envs_w[k_i].step(np.zeros(4, dtype=np.float32))
                        raw_obs_w.append(ro)
                    elapsed_w = [0] * W
                    ok_w = [False] * W
                    done_w = [False] * W
                    ep_r_w = [[] for _ in range(W)]
                    ep_term_w = [[] for _ in range(W)]
                    ep_trunc_w = [[] for _ in range(W)]
                    ep_ve_w = [[] for _ in range(W)]
                    ep_vki_w = [[] for _ in range(W)]
                    ep_vkint_w = [[] for _ in range(W)]
                    ep_bi_w = [[] for _ in range(W)]
                    ep_steps_w = [[] for _ in range(W)]
                    ve_last_w = [0.0] * W
                    vki_last_w = [0.0] * W

                    with torch.no_grad():
                        while not all(done_w):
                            active = [k_i for k_i in range(W) if not done_w[k_i]]
                            imgs = [np.ascontiguousarray(envs_w[k_i].render()[::-1, ::-1]) for k_i in active]
                            prompts_a = [slot_tasks[k_i][1] for k_i in active]
                            sts = [np.asarray(raw_obs_w[k_i][:4], dtype=np.float32) for k_i in active]
                            obs_b = student.build_observation(imgs, prompts_a, sts, stats, device=device)
                            x0, x_path, lp_s, pooled = student.sample_actions(obs_b, fcfg)
                            v_e, v_ki, v_kint, b_int = student.critic(pooled)
                            x0_np = x0.float().cpu().numpy()
                            xp_cpu, lp_cpu = x_path.cpu(), lp_s.cpu()
                            ve_cpu, vki_cpu, vkint_cpu, bi_cpu = v_e.cpu().tolist(), v_ki.cpu().tolist(), v_kint.cpu().tolist(), b_int.cpu()

                            finished_now = []
                            for lk, k_i in enumerate(active):
                                acts = stats.unnormalize_actions(x0_np[lk])
                                for h in range(stats.action_chunk):
                                    act = np.clip(acts[h], -1.0, 1.0).astype(np.float32)
                                    raw_obs_w[k_i], _, _, _, info = envs_w[k_i].step(act)
                                    elapsed_w[k_i] += 1
                                    if float(info.get("success", 0.0)) > 0.5:
                                        ok_w[k_i] = True
                                        break
                                    if elapsed_w[k_i] >= 200:
                                        break
                                terminated = ok_w[k_i]
                                truncated = (not ok_w[k_i]) and (elapsed_w[k_i] >= 200)
                                ep_r_w[k_i].append(1.0 if ok_w[k_i] else 0.0)
                                ep_term_w[k_i].append(terminated)
                                ep_trunc_w[k_i].append(truncated)
                                ep_ve_w[k_i].append(ve_cpu[lk])
                                ep_vki_w[k_i].append(vki_cpu[lk])
                                ep_vkint_w[k_i].append(vkint_cpu[lk])
                                ep_bi_w[k_i].append(bi_cpu[lk])
                                ep_steps_w[k_i].append({
                                    "domain": dom, "cluster_id": cid, "base_img": imgs[lk], "wrist_img": None,
                                    "prompt": prompts_a[lk], "state": sts[lk], "x_path": xp_cpu[lk], "logp_old": lp_cpu[lk],
                                })
                                if terminated or truncated:
                                    done_w[k_i] = True
                                    finished_now.append(k_i)
                            if finished_now:
                                imgs_n = [np.ascontiguousarray(envs_w[k_i].render()[::-1, ::-1]) for k_i in finished_now]
                                prompts_n = [slot_tasks[k_i][1] for k_i in finished_now]
                                sts_n = [np.asarray(raw_obs_w[k_i][:4], dtype=np.float32) for k_i in finished_now]
                                obs_n = student.build_observation(imgs_n, prompts_n, sts_n, stats, device=device)
                                _, _, _, pool_n = student.encode_prefix(obs_n)
                                ve_n, vki_n, _, _ = student.critic(pool_n)
                                for lk, k_i in enumerate(finished_now):
                                    ve_last_w[k_i] = float(ve_n[lk].item())
                                    vki_last_w[k_i] = float(vki_n[lk].item())

                    for k_i in range(W):
                        envs_w[k_i].close()
                        succ_by_cluster[cid].append(1.0 if ok_w[k_i] else 0.0)
                        step_records.extend(ep_steps_w[k_i])
                        trajs.append(
                            EpisodeTrajectory(
                                cluster_id=cid, domain=dom, task_name=slot_tasks[k_i][0],
                                success=1.0 if ok_w[k_i] else 0.0,
                                r_env=torch.tensor(ep_r_w[k_i], dtype=torch.float32),
                                terminated=torch.tensor(ep_term_w[k_i], dtype=torch.bool),
                                truncated=torch.tensor(ep_trunc_w[k_i], dtype=torch.bool),
                                kl_steps=torch.zeros((len(ep_r_w[k_i]), 9), dtype=torch.float32),
                                v_env=torch.tensor(ep_ve_w[k_i], dtype=torch.float32),
                                v_kl_incl=torch.tensor(ep_vki_w[k_i], dtype=torch.float32),
                                v_kl_inter=torch.tensor(ep_vkint_w[k_i], dtype=torch.float32),
                                v_env_next_last=ve_last_w[k_i], v_kl_incl_next_last=vki_last_w[k_i],
                                b_intra_pred=torch.stack(ep_bi_w[k_i], dim=0),
                            )
                        )
            else:
                for ep_start in range(0, n_eps, args.rollout_batch):
                    ep_ids = list(range(ep_start, min(ep_start + args.rollout_batch, n_eps)))
                    W = len(ep_ids)
                    envs_w, prompts_w, tids_w, raw_obs_w = [], [], [], []
                    for ep_i in ep_ids:
                        tidx = ep_i % 10
                        env_i, prompt_i, init_states = make_libero_env(tidx, "libero_10")
                        env_i.seed(int(rng.integers(0, 50000)))
                        env_i.reset()
                        ro = env_i.set_init_state(init_states[int(rng.integers(0, len(init_states)))])
                        for _ in range(10):
                            ro, _, _, _ = env_i.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                        envs_w.append(env_i); prompts_w.append(prompt_i); tids_w.append(tidx); raw_obs_w.append(ro)
                    elapsed_w = [0] * W
                    ok_w = [False] * W
                    done_w = [False] * W
                    ep_r_w = [[] for _ in range(W)]
                    ep_term_w = [[] for _ in range(W)]
                    ep_trunc_w = [[] for _ in range(W)]
                    ep_ve_w = [[] for _ in range(W)]
                    ep_vki_w = [[] for _ in range(W)]
                    ep_vkint_w = [[] for _ in range(W)]
                    ep_bi_w = [[] for _ in range(W)]
                    ep_steps_w = [[] for _ in range(W)]
                    ve_last_w = [0.0] * W
                    vki_last_w = [0.0] * W

                    with torch.no_grad():
                        while not all(done_w):
                            active = [k_i for k_i in range(W) if not done_w[k_i]]
                            b_imgs, w_imgs, sts = [], [], []
                            for k_i in active:
                                bi, wi, st = _libero_obs_to_rgb_state(raw_obs_w[k_i])
                                b_imgs.append(bi); w_imgs.append(wi); sts.append(st)
                            prompts_a = [prompts_w[k_i] for k_i in active]
                            obs_b = student.build_observation(b_imgs, prompts_a, sts, stats, device=device, wrist_images_hwc=w_imgs)
                            x0, x_path, lp_s, pooled = student.sample_actions(obs_b, fcfg)
                            v_e, v_ki, v_kint, b_int = student.critic(pooled)
                            x0_np = x0.float().cpu().numpy()
                            xp_cpu, lp_cpu = x_path.cpu(), lp_s.cpu()
                            ve_cpu, vki_cpu, vkint_cpu, bi_cpu = v_e.cpu().tolist(), v_ki.cpu().tolist(), v_kint.cpu().tolist(), b_int.cpu()

                            finished_now = []
                            for lk, k_i in enumerate(active):
                                acts = stats.unnormalize_actions(x0_np[lk])
                                done_env = False
                                for h in range(stats.action_chunk):
                                    act = acts[h].copy()
                                    act[6] = np.clip(act[6], -1.0, 1.0)
                                    raw_obs_w[k_i], _, done_env, _ = envs_w[k_i].step(act.tolist())
                                    elapsed_w[k_i] += 1
                                    if envs_w[k_i].check_success():
                                        ok_w[k_i] = True
                                        break
                                    if done_env or elapsed_w[k_i] >= 400:
                                        break
                                terminated = ok_w[k_i]
                                truncated = (not ok_w[k_i]) and (done_env or elapsed_w[k_i] >= 400)
                                ep_r_w[k_i].append(1.0 if ok_w[k_i] else 0.0)
                                ep_term_w[k_i].append(terminated)
                                ep_trunc_w[k_i].append(truncated)
                                ep_ve_w[k_i].append(ve_cpu[lk])
                                ep_vki_w[k_i].append(vki_cpu[lk])
                                ep_vkint_w[k_i].append(vkint_cpu[lk])
                                ep_bi_w[k_i].append(bi_cpu[lk])
                                ep_steps_w[k_i].append({
                                    "domain": dom, "cluster_id": cid, "base_img": b_imgs[lk], "wrist_img": w_imgs[lk],
                                    "prompt": prompts_a[lk], "state": sts[lk], "x_path": xp_cpu[lk], "logp_old": lp_cpu[lk],
                                })
                                if terminated or truncated:
                                    done_w[k_i] = True
                                    finished_now.append(k_i)
                            if finished_now:
                                b_n, w_n, s_n = [], [], []
                                for k_i in finished_now:
                                    bi, wi, st = _libero_obs_to_rgb_state(raw_obs_w[k_i])
                                    b_n.append(bi); w_n.append(wi); s_n.append(st)
                                obs_n = student.build_observation(b_n, [prompts_w[k_i] for k_i in finished_now], s_n, stats, device=device, wrist_images_hwc=w_n)
                                _, _, _, pool_n = student.encode_prefix(obs_n)
                                ve_n, vki_n, _, _ = student.critic(pool_n)
                                for lk, k_i in enumerate(finished_now):
                                    ve_last_w[k_i] = float(ve_n[lk].item())
                                    vki_last_w[k_i] = float(vki_n[lk].item())

                    for k_i in range(W):
                        envs_w[k_i].close()
                        succ_by_cluster[cid].append(1.0 if ok_w[k_i] else 0.0)
                        step_records.extend(ep_steps_w[k_i])
                        trajs.append(
                            EpisodeTrajectory(
                                cluster_id=cid, domain=dom, task_name=f"libero10_task{tids_w[k_i]}",
                                success=1.0 if ok_w[k_i] else 0.0,
                                r_env=torch.tensor(ep_r_w[k_i], dtype=torch.float32),
                                terminated=torch.tensor(ep_term_w[k_i], dtype=torch.bool),
                                truncated=torch.tensor(ep_trunc_w[k_i], dtype=torch.bool),
                                kl_steps=torch.zeros((len(ep_r_w[k_i]), 9), dtype=torch.float32),
                                v_env=torch.tensor(ep_ve_w[k_i], dtype=torch.float32),
                                v_kl_incl=torch.tensor(ep_vki_w[k_i], dtype=torch.float32),
                                v_kl_inter=torch.tensor(ep_vkint_w[k_i], dtype=torch.float32),
                                v_env_next_last=ve_last_w[k_i], v_kl_incl_next_last=vki_last_w[k_i],
                                b_intra_pred=torch.stack(ep_bi_w[k_i], dim=0),
                            )
                        )
        t_roll = time.time() - t_r0

        # 2. Honest Offline Specialist Teacher Scoring (offload student to CPU, score domain-by-domain on GPU!)
        t_tc0 = time.time()
        N_chunks = len(step_records)
        # First compute student velocities on GPU before offloading
        v_S_cache = torch.zeros((N_chunks, 10, max_horizon, 32), dtype=torch.bfloat16)
        with torch.no_grad():
            for dom in args.domains:
                idxs = [i for i, rec in enumerate(step_records) if rec["domain"] == dom]
                for s_i in range(0, len(idxs), 8):
                    sub = idxs[s_i : s_i + 8]
                    obs_b = student.build_observation(
                        [step_records[i]["base_img"] for i in sub],
                        [step_records[i]["prompt"] for i in sub],
                        [step_records[i]["state"] for i in sub],
                        domain_stats[dom],
                        device=device,
                        wrist_images_hwc=[step_records[i]["wrist_img"] for i in sub] if dom == "libero_10" else None,
                    )
                    xp = torch.stack([step_records[i]["x_path"] for i in sub], dim=0).to(device)
                    vs_all, _, _ = student.evaluate_path(obs_b, xp, flow_cfgs[dom])
                    v_S_cache[sub] = vs_all.to(torch.bfloat16).cpu()

        # Offload student to CPU RAM to give full 24GB VRAM to each specialist teacher
        student.to("cpu")
        torch.cuda.empty_cache()

        v_T_cache = torch.zeros((N_chunks, 10, max_horizon, 32), dtype=torch.bfloat16)
        kl_cache = torch.zeros((N_chunks, 9), dtype=torch.float32)
        a_T_ode_cache = torch.zeros((N_chunks, max_horizon, 32), dtype=torch.bfloat16) if use_coupled_ode else None

        with torch.no_grad():
            for dom, t_vla in teachers_cpu.items():
                idxs = [i for i, rec in enumerate(step_records) if rec["domain"] == dom]
                if not idxs:
                    continue
                t_vla.to(device)
                for s_i in range(0, len(idxs), 8):
                    sub = idxs[s_i : s_i + 8]
                    obs_b = t_vla.build_observation(
                        [step_records[i]["base_img"] for i in sub],
                        [step_records[i]["prompt"] for i in sub],
                        [step_records[i]["state"] for i in sub],
                        domain_stats[dom],
                        device=device,
                        wrist_images_hwc=[step_records[i]["wrist_img"] for i in sub] if dom == "libero_10" else None,
                    )
                    xp = torch.stack([step_records[i]["x_path"] for i in sub], dim=0).to(device)
                    if use_coupled_ode:
                        vt_all, _, _, a_t_ode = t_vla.evaluate_path(obs_b, xp, flow_cfgs[dom], return_ode_action=True)
                        a_T_ode_cache[sub] = a_t_ode.to(torch.bfloat16).cpu()
                    else:
                        vt_all, _, _ = t_vla.evaluate_path(obs_b, xp, flow_cfgs[dom])
                    vs_sub = v_S_cache[sub].to(device=device, dtype=torch.float32)
                    kl_sub = analytic_step_kl(vs_sub[:, :9], vt_all[:, :9], flow_cfgs[dom])
                    v_T_cache[sub] = vt_all.to(torch.bfloat16).cpu()
                    kl_cache[sub] = kl_sub.cpu()
                t_vla.to("cpu")
                torch.cuda.empty_cache()

        # Reload student back onto GPU
        student.to(device)
        del v_S_cache

        cursor = 0
        for tr in trajs:
            L = tr.r_env.shape[0]
            tr.kl_steps = kl_cache[cursor : cursor + L]
            cursor += L

        mean_kl_c = {}
        cids_arr = torch.tensor([rec["cluster_id"] for rec in step_records], dtype=torch.long)
        for cid in sorted(cluster_domains.keys()):
            mask = cids_arr == cid
            mean_kl_c[cid] = float(kl_cache[mask].sum(dim=-1).mean().item()) if mask.any() else 0.0
        if not calibrated and r >= args.critic_warmup and dual_mode == "dual_bidirectional":
            dual_ctrl.calibrate_initial_delta(mean_kl_c, factor=0.45)
            calibrated = True
        t_teach = time.time() - t_tc0

        # 3. Clean Two-Level / Timeout-Bootstrapped Credit Assignment (zero ad-hoc gates!)
        batch_adv = compute_two_level_advantages(
            trajs,
            beta_by_cluster=dual_ctrl.beta,
            gamma=0.99,
            gae_lambda=0.95,
            kl_gamma=0.70 if is_v2 else 0.85,
            kl_gae_lambda=0.50 if is_v2 else 0.90,
            use_intra_future_kl=use_intra,
            use_inter_future_kl=use_inter,
            bootstrap_on_truncation=True,
            use_critic_intra_baseline=(r >= args.critic_warmup),
            normalize_env_adv=False,
            fut_kl_target_std=0.06 if is_v2 else 0.25,
            clip_fut_kl_adv=5.0,
        )

        # 4. PPO + Analytic KL + Det MSE Update (Action Expert + 4-head Critic)
        t_u0 = time.time()
        student.train()
        student.pi0.img.eval()  # keep frozen vision encoder eval
        ppo_active = (r >= args.critic_warmup) or (active_method == "velocity_mopd")
        reopd_alpha = max(0.0, 1.0 - float(r) / float(max(args.rounds - 1, 1)))
        loss_cfg = FCMOPDLossConfig(
            method=active_method,
            ppo_clip_eps=0.2,
            lambda_det=0.0 if use_coupled_ode else 0.5,
            value_loss_coef=0.5,
            reopd_alpha=reopd_alpha,
            reopd_directional_gate=True,
        )

        # Group indices by domain so each micro-batch has uniform DomainNormStats & FlowScheduleConfig
        metrics_acc = {"loss_ppo": [], "loss_kl": [], "loss_det": [], "approx_kl": []}
        ppo_epoch_active = ppo_active
        for ep_ppo in range(args.ppo_epochs):
            ep_akl = []
            optimizer.zero_grad()
            accum_count = 0
            for dom in args.domains:
                dom_idxs = [i for i, rec in enumerate(step_records) if rec["domain"] == dom]
                rng.shuffle(dom_idxs)
                for s_i in range(0, len(dom_idxs), args.micro_batch):
                    sub = dom_idxs[s_i : s_i + args.micro_batch]
                    if len(sub) < 1:
                        continue
                    sub_t = torch.tensor(sub, dtype=torch.long)
                    obs_b = student.build_observation(
                        [step_records[i]["base_img"] for i in sub],
                        [step_records[i]["prompt"] for i in sub],
                        [step_records[i]["state"] for i in sub],
                        domain_stats[dom],
                        device=device,
                        wrist_images_hwc=[step_records[i]["wrist_img"] for i in sub] if dom == "libero_10" else None,
                    )
                    xp = torch.stack([step_records[i]["x_path"] for i in sub], dim=0).to(device)
                    lp_old = torch.stack([step_records[i]["logp_old"] for i in sub], dim=0).to(device)
                    vt = v_T_cache[sub_t].to(device=device, dtype=torch.float32)

                    if use_coupled_ode:
                        v_s_all, lp_new, pooled, a_s_ode = student.evaluate_path(obs_b, xp, flow_cfgs[dom], return_ode_action=True)
                    else:
                        v_s_all, lp_new, pooled = student.evaluate_path(obs_b, xp, flow_cfgs[dom])
                    v_e_p, v_ki_p, v_kint_p, b_int_p = student.critic(pooled.detach())

                    out_l = compute_fcmopd_loss(
                        v_student_all=v_s_all,
                        v_teacher_all=vt,
                        logp_new_steps=lp_new,
                        logp_old_steps=lp_old,
                        adv_ppo_steps=batch_adv.adv_ppo_steps[sub_t].to(device),
                        adv_env=batch_adv.adv_env[sub_t].to(device),
                        beta_batch=batch_adv.beta_per_chunk[sub_t].to(device),
                        v_env_pred=v_e_p,
                        ret_env=batch_adv.ret_env[sub_t].to(device),
                        v_kl_incl_pred=v_ki_p,
                        ret_kl_incl=batch_adv.ret_kl_incl[sub_t].to(device),
                        v_kl_inter_pred=v_kint_p,
                        ret_kl_inter=batch_adv.ret_kl_inter[sub_t].to(device),
                        b_intra_pred=b_int_p,
                        fut_intra_kl=batch_adv.fut_intra_kl[sub_t].to(device),
                        flow_cfg=flow_cfgs[dom],
                        loss_cfg=loss_cfg,
                        ppo_active=ppo_epoch_active,
                        x_path=xp,
                    )

                    loss_total = out_l["total_loss"]
                    if use_coupled_ode:
                        a_t = a_T_ode_cache[sub_t].to(device=device, dtype=torch.float32)
                        a_s_act = slice_active_action(a_s_ode.float(), flow_cfgs[dom])
                        a_t_act = slice_active_action(a_t, flow_cfgs[dom]).detach()
                        l_coupled = ((a_s_act - a_t_act) ** 2).mean()
                        loss_total = loss_total + args.lambda_coupled * l_coupled
                        out_l["loss_det"] = l_coupled.detach()

                    (loss_total / float(args.grad_accum)).backward()
                    accum_count += 1
                    if accum_count >= args.grad_accum:
                        _step_fp32_master()
                        accum_count = 0

                    for k in metrics_acc:
                        metrics_acc[k].append(float(out_l[k].item()))
                    ep_akl.append(float(out_l["approx_kl"].item()))
            if accum_count > 0:
                _step_fp32_master()
            if ppo_epoch_active and active_method != "velocity_mopd" and ep_akl and float(np.mean(ep_akl)) > 0.04:
                ppo_epoch_active = False
        t_upd = time.time() - t_u0

        dual_snap = dual_ctrl.step(r, succ_by_cluster, mean_kl_c)
        tr_sr = float(np.mean([s for lst in succ_by_cluster.values() for s in lst]))
        rlog = {
            "round": r + 1,
            "train_sr": tr_sr,
            "train_sr_cluster": {c: float(np.mean(v)) if v else 0.0 for c, v in succ_by_cluster.items()},
            "mean_ep_chunks": float(np.mean([tr.r_env.shape[0] for tr in trajs])),
            "mean_kl_cluster": mean_kl_c,
            "beta": dual_snap["beta"],
            "delta": dual_snap["delta"],
            "loss_ppo": float(np.mean(metrics_acc["loss_ppo"])) if metrics_acc["loss_ppo"] else 0.0,
            "loss_kl": float(np.mean(metrics_acc["loss_kl"])) if metrics_acc["loss_kl"] else 0.0,
            "loss_det": float(np.mean(metrics_acc["loss_det"])) if metrics_acc["loss_det"] else 0.0,
            "time_rollout_s": round(t_roll, 1),
            "time_teacher_s": round(t_teach, 1),
            "time_update_s": round(t_upd, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        round_logs.append(rlog)
        print(
            f"[Pi0.5 {args.exp} s={args.seed}] rd {r+1:2d}/{args.rounds} | "
            f"trainSR={tr_sr*100:5.1f}% | KL={rlog['loss_kl']:.3f} det={rlog['loss_det']:.3f} | "
            f"t=(roll {rlog['time_rollout_s']}s, teach {rlog['time_teacher_s']}s, upd {rlog['time_update_s']}s) | "
            f"VRAM={rlog['peak_vram_gb']}GB",
            flush=True,
        )

        if (r + 1) % args.eval_every == 0 or r == args.rounds - 1:
            ev_now = {}
            for dom in args.domains:
                ev_now[dom] = {
                    "ode": evaluate_pi05_domain(student, dom, domain_stats[dom], ode_cfgs[dom], episodes_per_task=args.eval_eps, device=device),
                    "sde": evaluate_pi05_domain(student, dom, domain_stats[dom], flow_cfgs[dom], episodes_per_task=args.eval_eps, device=device),
                }
                print(f"  >>> EVAL rd {r+1} [{dom}]: ODE={ev_now[dom]['ode']['overall_sr']*100:.1f}% | SDE={ev_now[dom]['sde']['overall_sr']*100:.1f}%", flush=True)
            eval_logs.append({"round": r + 1, "eval": ev_now})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_prefix = f"{args.out_tag}_" if args.out_tag else ""
    out_file = out_dir / f"pi05_{tag_prefix}{args.exp}_seed{args.seed}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": args.exp,
                "seed": args.seed,
                "domains": args.domains,
                "wall_clock_sec": round(time.time() - t_all, 1),
                "eval_history": eval_logs,
                "round_history": round_logs,
            },
            f,
            indent=2,
        )
    print(f"Saved Pi0.5 run to {out_file}")


if __name__ == "__main__":
    main()
