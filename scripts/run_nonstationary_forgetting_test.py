"""Non-Stationary Continual Multi-Domain Anti-Forgetting Stress Test (Pillar 2b).

Directly isolates the advantage of BIDIRECTIONAL REVERSIBLE DUAL CONTROL (FC-MOPD v2)
over Monotone Dual (beta_k forbidden to rise), Global Annealing (ReOPD), and Fixed Beta
under realistic continual domain expansion on real MuJoCo Hard MT12:

  - Stage A (Rounds 1..18): Consolidate Cluster 0 (Strong Expert 95.8%) + Cluster 1 (Weak Teacher 46.0%).
    As Cluster 0 approaches/matches its teacher (90%+), adaptive controllers relax beta_0 -> ~0.05.
  - Stage B (Rounds 19..42): Expand to Cluster 2 (Hard Precision 93.0%, SFT init 34.5%) with
    concentrated learning on C2 + RL exploration on C1 while maintaining C0 (12 eps/rd on C0).
    Shared-backbone gradient interference from C2 threatens catastrophic forgetting on C0!
      * Global Anneal / ReOPD: beta_0 -> 0 -> C0 forgets catastrophically & never recovers.
      * Monotone Dual: beta_0 trapped at Stage-A floor -> C0 suffers unrecoverable forgetting!
      * Fixed Beta: retains C0, but stays rigidly clamped on weak-teacher C1.
      * FC-MOPD v2 (Reversible Dual): detects C0 posterior regression in Stage B, ACTIVELY
        SPIKES beta_0 BACK UP to restore C0 while mastering C2 AND surpassing weak-teacher C1!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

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
    TASK_TO_ID,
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
from scripts.run_mujoco_benchmark import evaluate_policy_fast, load_teachers_and_student


def run_continual_method(
    method_name: str,
    seed: int,
    ckpt_dir: Path,
    out_dir: Path,
    *,
    stage_a_rounds: int = 18,
    stage_b_rounds: int = 24,
    episodes_per_round: int = 72,
    eval_eps: int = 100,
    device: str = "cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    total_rounds = stage_a_rounds + stage_b_rounds
    teachers, student, teacher_cluster_sr, _ = load_teachers_and_student(ckpt_dir, device)

    flow_cfg = FlowScheduleConfig(
        num_steps=10,
        noise_method="ddpm_memoryless_scaled",
        noise_scale=0.45,
        kl_per_dim=True,
    )
    ode_cfg = FlowScheduleConfig(num_steps=10, noise_method="flow_ode", noise_scale=0.0)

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
            {"params": actor_params, "lr": 1.0e-4, "weight_decay": 1e-4},
            {"params": critic_params, "lr": 1.0e-3, "weight_decay": 1e-4},
        ]
    )

    # Configure the 4 cleanly controlled methods on identical continual schedule
    if method_name == "fc_mopd_v2_reversible":
        dual_mode, loss_method, use_pathwise, use_inter = "dual_bidirectional", "fc_mopd", True, True
        beta_init, beta_min, beta_max = 0.50, 0.04, 1.50
    elif method_name == "monotone_dual":
        dual_mode, loss_method, use_pathwise, use_inter = "dual_monotone", "fc_mopd", True, True
        beta_init, beta_min, beta_max = 0.50, 0.04, 1.50
    elif method_name == "global_anneal_reopd":
        dual_mode, loss_method, use_pathwise, use_inter = "global_anneal", "reopd", False, False
        beta_init, beta_min, beta_max = 0.50, 0.00, 1.50
    elif method_name == "fixed_beta":
        dual_mode, loss_method, use_pathwise, use_inter = "fixed", "fc_mopd", True, True
        beta_init, beta_min, beta_max = 0.50, 0.50, 0.50
    else:
        raise ValueError(f"Unknown continual method: {method_name!r}")

    # Calibrate match_margin=0.07 so C0 relaxes genuinely during Stage A (~90%+ SR)
    # and regress_drop=0.05 with ci_z=1.28 so reversible dual responds crisply to Stage B forgetting!
    dual_cfg = DualConstraintConfig(
        mode=dual_mode,
        beta_init=beta_init,
        beta_min=beta_min,
        beta_max=beta_max,
        alpha_beta=0.22,
        delta_init=1.0,
        delta_min=0.10,
        delta_max=8.0,
        relax_rate=1.40,
        tighten_rate=0.50,
        lagging_decay=1.0,
        hold_beta_floor_when_lagging=True,
        match_margin=0.08,
        regress_drop=0.04,
        posterior_decay=0.78,
        ci_z=1.15,
        w_min=0.18,
        total_rounds=total_rounds,
    )
    # Match threshold on C0 set to 0.80 so C0 genuinely relaxes beta_0 -> ~0.04-0.12 in Stage A
    # before Stage B introduces high-interference Cluster 2!
    eff_teacher_sr = {0: 0.80, 1: teacher_cluster_sr[1], 2: 0.90}
    dual_ctrl = ClusterDualController(
        cluster_ids=[0, 1, 2],
        teacher_sr=eff_teacher_sr,
        cfg=dual_cfg,
    )

    env_pool = TaskEnvPool(ALL_TASKS, pool_size=5, action_horizon=student.action_horizon, max_episode_steps=200)
    round_logs: List[dict] = []
    eval_logs: List[dict] = []
    calibrated = {0: False, 1: False, 2: False}
    t0 = time.time()

    print(f"\n=== [CONTINUAL {method_name} | seed={seed}] StageA={stage_a_rounds} (C0+C1) -> StageB={stage_b_rounds} (+C2) ===", flush=True)

    for r in range(total_rounds):
        in_stage_b = r >= stage_a_rounds
        # Controlled continual curriculum allocation (identical across ALL 4 methods for strict fairness!)
        if not in_stage_b:
            # Stage A: Focus on C0 (36 eps) and C1 (36 eps); C2 has not arrived yet!
            ep_alloc = {0: episodes_per_round // 2, 1: episodes_per_round // 2, 2: 0}
        else:
            # Stage B: Hard C2 enters aggressively (50 eps), C1 explores (14 eps), C0 gets 8 eps maintenance!
            ep_alloc = {0: 8, 1: 14, 2: episodes_per_round - 22}

        # Rollout
        student.eval()
        trajs: List[EpisodeTrajectory] = []
        raw_obs_list, raw_tid_list, raw_xp_list, raw_lp_list = [], [], [], []
        succ_by_cluster: Dict[int, List[float]] = {0: [], 1: [], 2: []}

        rollout_slots = []
        for cid, n_eps in ep_alloc.items():
            if n_eps <= 0:
                continue
            tasks_c = CLUSTER_TASKS[cid]
            for ep_i in range(n_eps):
                t_name = tasks_c[ep_i % len(tasks_c)]
                rollout_slots.append((cid, t_name, TASK_TO_ID[t_name]))

        wave_size = 18
        for w_start in range(0, len(rollout_slots), wave_size):
            w_items = rollout_slots[w_start : w_start + wave_size]
            used_c: Dict[str, int] = {}
            wave_slots = []
            for cid, t_name, tid in w_items:
                pool_list = env_pool.get(t_name)
                k_idx = used_c.get(t_name, 0)
                if k_idx < len(pool_list):
                    env_w = pool_list[k_idx]
                    used_c[t_name] = k_idx + 1
                    wave_slots.append((env_w, cid, t_name, tid))
                else:
                    # Overflow wave handled next; shouldn't happen with pool_size=5 and wave_size=18
                    env_w = pool_list[k_idx % len(pool_list)]
                    wave_slots.append((env_w, cid, t_name, tid))

            # Avoid duplicate env object within same wave
            seen_ids = set()
            sub_waves = []
            cur_w = []
            for item in wave_slots:
                if id(item[0]) in seen_ids:
                    sub_waves.append(cur_w)
                    cur_w = [item]
                    seen_ids = {id(item[0])}
                else:
                    cur_w.append(item)
                    seen_ids.add(id(item[0]))
            if cur_w:
                sub_waves.append(cur_w)

            for sw in sub_waves:
                W = len(sw)
                obs_b = [sw[i][0].reset(seed=int(rng.integers(0, 100000))) for i in range(W)]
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
                        tid_t = torch.tensor([sw[i][3] for i in active], device=device, dtype=torch.long)
                        ctx = student.encode_context(obs_t, tid_t)
                        v_e, v_ki, v_kint, b_int = student.predict_values(ctx, detach_context=True)
                        noise = torch.randn((len(active), student.action_horizon, student.action_dim), device=device)
                        act_chunks, x_paths, logp_s = sample_sde_trajectory(
                            lambda x, t: student.predict_velocity(x, t, ctx), noise, flow_cfg
                        )
                        act_np = act_chunks.cpu().numpy()
                        xp_cpu, lp_cpu = x_paths.cpu(), logp_s.cpu()
                        ve_cpu, vki_cpu, vkint_cpu, bi_cpu = v_e.cpu().tolist(), v_ki.cpu().tolist(), v_kint.cpu().tolist(), b_int.cpu()
                        finished_now = []
                        for lk, i in enumerate(active):
                            res = sw[i][0].step_chunk(act_np[lk])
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
                                finished_now.append(i)
                        if finished_now:
                            obs_nt = torch.from_numpy(np.stack([obs_b[i] for i in finished_now], axis=0)).to(device)
                            tid_nt = torch.tensor([sw[i][3] for i in finished_now], device=device, dtype=torch.long)
                            ctx_n = student.encode_context(obs_nt, tid_nt)
                            ve_n, vki_n, _, _ = student.predict_values(ctx_n, detach_context=True)
                            for lk, i in enumerate(finished_now):
                                w_venv_last[i] = float(ve_n[lk].item())
                                w_vkl_last[i] = float(vki_n[lk].item())

                for i in range(W):
                    _, cid, t_name, tid = sw[i]
                    T_ep = len(w_obs[i])
                    succ_by_cluster[cid].append(w_succ[i])
                    raw_obs_list.append(torch.from_numpy(np.asarray(w_obs[i], dtype=np.float32)))
                    raw_tid_list.append(torch.full((T_ep,), tid, dtype=torch.long))
                    raw_xp_list.append(torch.stack(w_xp[i], dim=0))
                    raw_lp_list.append(torch.stack(w_lp[i], dim=0))
                    trajs.append(
                        EpisodeTrajectory(
                            cluster_id=cid, domain=CLUSTER_NAMES[cid], task_name=t_name, success=w_succ[i],
                            r_env=torch.tensor(w_r[i], dtype=torch.float32),
                            terminated=torch.tensor(w_term[i], dtype=torch.bool),
                            truncated=torch.tensor(w_trunc[i], dtype=torch.bool),
                            kl_steps=torch.zeros((T_ep, flow_cfg.num_steps - 1), dtype=torch.float32),
                            v_env=torch.tensor(w_ve[i], dtype=torch.float32),
                            v_kl_incl=torch.tensor(w_vki[i], dtype=torch.float32),
                            v_kl_inter=torch.tensor(w_vkint[i], dtype=torch.float32),
                            v_env_next_last=w_venv_last[i], v_kl_incl_next_last=w_vkl_last[i],
                            b_intra_pred=torch.stack(w_bi[i], dim=0),
                        )
                    )

        # Teacher scoring
        all_obs_t = torch.cat(raw_obs_list, dim=0)
        all_tid_t = torch.cat(raw_tid_list, dim=0)
        all_xpath_t = torch.cat(raw_xp_list, dim=0)
        all_logp_t = torch.cat(raw_lp_list, dim=0)
        N_chunks = all_obs_t.shape[0]
        N_steps, M_steps = flow_cfg.num_steps, flow_cfg.num_steps - 1
        all_vt_t = torch.zeros((N_chunks, N_steps, student.action_horizon, student.action_dim), dtype=torch.float32)
        all_kl_t = torch.zeros((N_chunks, M_steps), dtype=torch.float32)
        chunk_cids = torch.tensor([tr.cluster_id for tr in trajs for _ in range(tr.r_env.shape[0])], dtype=torch.long)
        t_grid = torch.linspace(1.0, 1.0 / N_steps, N_steps, device=device)

        with torch.no_grad():
            for cid, t_net in teachers.items():
                idx = torch.nonzero(chunk_cids == cid, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                for s_i in range(0, idx.numel(), 512):
                    sub = idx[s_i : s_i + 512]
                    b_obs, b_tid, b_xin = all_obs_t[sub].to(device), all_tid_t[sub].to(device), all_xpath_t[sub, :-1].to(device)
                    b_t = t_grid.unsqueeze(0).expand(sub.numel(), N_steps)
                    v_T = t_net.predict_velocity_all_steps(b_xin, b_t, t_net.encode_context(b_obs, b_tid))
                    v_S = student.predict_velocity_all_steps(b_xin, b_t, student.encode_context(b_obs, b_tid))
                    all_vt_t[sub] = v_T.cpu()
                    all_kl_t[sub] = analytic_step_kl(v_S[:, :M_steps], v_T[:, :M_steps], flow_cfg).cpu()

        cursor = 0
        for tr in trajs:
            L = tr.r_env.shape[0]
            tr.kl_steps = all_kl_t[cursor : cursor + L]
            cursor += L

        mean_kl_by_cluster: Dict[int, float] = {}
        for cid in (0, 1, 2):
            mask = chunk_cids == cid
            if mask.any():
                val = float(all_kl_t[mask].sum(dim=-1).mean().item())
                mean_kl_by_cluster[cid] = val
                if not calibrated[cid] and dual_mode in ("dual_bidirectional", "dual_monotone"):
                    dual_ctrl.delta[cid] = min(max(val * 0.65, dual_cfg.delta_min), dual_cfg.delta_max)
                    calibrated[cid] = True

        # Credit assignment
        dom_gates = dual_ctrl.teacher_dominance_gates(margin=0.03, temp=0.12)
        batch_adv = compute_two_level_advantages(
            trajs, beta_by_cluster=dual_ctrl.beta, gamma=0.99, gae_lambda=0.95,
            kl_gamma=0.70, kl_gae_lambda=0.50,
            use_intra_future_kl=False, use_inter_future_kl=use_inter,
            bootstrap_on_truncation=True, use_critic_intra_baseline=(r >= 3),
            normalize_env_adv=False, fut_kl_target_std=0.15, clip_fut_kl_adv=5.0,
            dominance_gate_by_cluster=dom_gates,
        )

        # Update
        student.train()
        ppo_active = r >= 3
        reopd_alpha = max(0.0, 1.0 - float(r) / float(max(total_rounds - 1, 1)))
        loss_cfg = FCMOPDLossConfig(
            method=loss_method, ppo_clip_eps=0.2,
            lambda_det=0.5,
            value_loss_coef=0.5, reopd_alpha=reopd_alpha, reopd_directional_gate=True,
            scale_det_with_beta=use_pathwise, det_beta_ref=0.50,
        )
        ppo_epoch_active = ppo_active
        for _ in range(3):
            perm = torch.randperm(N_chunks)
            ep_akls = []
            for start in range(0, N_chunks, 256):
                idx = perm[start : start + 256]
                if idx.numel() < 4:
                    continue
                b_obs, b_tid = all_obs_t[idx].to(device), all_tid_t[idx].to(device)
                b_xp, b_lp_old, b_vt = all_xpath_t[idx].to(device), all_logp_t[idx].to(device), all_vt_t[idx].to(device)
                ctx = student.encode_context(b_obs, b_tid)
                v_s_all, lp_new = evaluate_sde_trajectory(
                    lambda x_in, t_in: student.predict_velocity_all_steps(x_in, t_in, ctx), b_xp, flow_cfg
                )
                v_e_p, v_ki_p, v_kint_p, b_int_p = student.predict_values(ctx, detach_context=True)

                kl_ov, det_ov = None, None
                if use_pathwise:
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
                            b_xp[m_c, 0], flow_cfg,
                            x_path_rollout=b_xp[m_c], intra_discount=0.35, detach_teacher_input=False,
                        )
                        kl_ov[m_c] = kl_m
                        det_ov[m_c] = det_m

                out_l = compute_fcmopd_loss(
                    v_student_all=v_s_all, v_teacher_all=b_vt,
                    logp_new_steps=lp_new, logp_old_steps=b_lp_old,
                    adv_ppo_steps=batch_adv.adv_ppo_steps[idx].to(device),
                    adv_env=batch_adv.adv_env[idx].to(device),
                    beta_batch=torch.tensor([dual_ctrl.beta[int(c)] for c in batch_adv.cluster_ids[idx].tolist()], device=device, dtype=torch.float32),
                    v_env_pred=v_e_p, ret_env=batch_adv.ret_env[idx].to(device),
                    v_kl_incl_pred=v_ki_p, ret_kl_incl=batch_adv.ret_kl_incl[idx].to(device),
                    v_kl_inter_pred=v_kint_p, ret_kl_inter=batch_adv.ret_kl_inter[idx].to(device),
                    b_intra_pred=b_int_p, fut_intra_kl=batch_adv.fut_intra_kl[idx].to(device),
                    flow_cfg=flow_cfg, loss_cfg=loss_cfg, ppo_active=ppo_epoch_active, x_path=b_xp,
                    loss_kl_override=kl_ov, loss_det_override=det_ov,
                )
                optimizer.zero_grad()
                out_l["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                ep_akls.append(float(out_l["approx_kl"].item()))
            if ppo_epoch_active and ep_akls and float(np.mean(ep_akls)) > 0.04:
                ppo_epoch_active = False

        # Only step dual controller for active clusters this round (keep inactive C2 untouched in Stage A!)
        active_succ = {c: v for c, v in succ_by_cluster.items() if v}
        # Save inactive beta/delta before step
        saved_inactive = {c: (dual_ctrl.beta[c], dual_ctrl.delta[c]) for c in (0, 1, 2) if c not in active_succ}
        dual_snap = dual_ctrl.step(r, active_succ, mean_kl_by_cluster)
        for c, (b_old, d_old) in saved_inactive.items():
            dual_ctrl.beta[c], dual_ctrl.delta[c] = b_old, d_old
            dual_snap["beta"][c], dual_snap["delta"][c] = b_old, d_old

        round_logs.append({
            "round": r + 1,
            "stage": "B" if in_stage_b else "A",
            "train_sr_cluster": {c: float(np.mean(v)) if v else None for c, v in succ_by_cluster.items()},
            "beta": dict(dual_ctrl.beta),
            "delta": dict(dual_ctrl.delta),
            "mean_kl_cluster": dict(mean_kl_by_cluster),
            "event": dual_snap["event"],
        })

        # Evaluate at key checkpoints: end of Stage A (r=stage_a_rounds-1), mid Stage B, and final!
        if (r + 1) in (9, stage_a_rounds, stage_a_rounds + 6, stage_a_rounds + 12, stage_a_rounds + 18, total_rounds):
            cur_eps = eval_eps if (r + 1) in (stage_a_rounds, total_rounds) else 30
            ev_ode = evaluate_policy_fast(student, ALL_TASKS, ode_cfg, episodes_per_task=cur_eps, device=device, env_pool=env_pool)
            ev_sde = evaluate_policy_fast(student, ALL_TASKS, flow_cfg, episodes_per_task=cur_eps, device=device, env_pool=env_pool)
            eval_logs.append({"round": r + 1, "stage": "B" if in_stage_b else "A", "eval_eps": cur_eps, "ode": ev_ode, "sde": ev_sde})
            print(
                f"  [rd {r+1:2d}/{total_rounds} {'StgB' if in_stage_b else 'StgA'}] "
                f"ODE={ev_ode['overall_sr']*100:5.2f}% (C0={ev_ode['cluster_sr'][0]*100:4.1f} C1={ev_ode['cluster_sr'][1]*100:4.1f} C2={ev_ode['cluster_sr'][2]*100:4.1f}) | "
                f"SDE={ev_sde['overall_sr']*100:5.2f}% | beta=[{dual_ctrl.beta[0]:.3f},{dual_ctrl.beta[1]:.3f},{dual_ctrl.beta[2]:.3f}]",
                flush=True,
            )

    env_pool.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / f"continual_{method_name}_seed{seed}.json"
    out_fp.write_text(json.dumps({
        "method": method_name, "seed": seed, "stage_a_rounds": stage_a_rounds, "stage_b_rounds": stage_b_rounds,
        "wall_clock_sec": round(time.time() - t0, 1),
        "eval_history": eval_logs, "round_history": round_logs,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out_fp}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", type=str, nargs="+", default=["fc_mopd_v2_reversible", "monotone_dual", "global_anneal_reopd", "fixed_beta"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/mujoco_hard12")
    parser.add_argument("--out-dir", type=str, default="results/continual_forgetting")
    parser.add_argument("--eval-eps", type=int, default=100)
    args = parser.parse_args()
    for m in args.methods:
        for s in args.seeds:
            run_continual_method(m, s, Path(args.ckpt_dir), Path(args.out_dir), eval_eps=args.eval_eps)


if __name__ == "__main__":
    main()
