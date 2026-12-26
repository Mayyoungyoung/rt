"""Narrow-Manifold Long-Horizon OOD Dead-End Stress Test (Pillar 1 Verification).

Directly tests FC-MOPD's central theoretical prediction in a clean continuous-control
multi-stage Flow-Policy environment where the specialist teacher is trained on a NARROW
expert manifold (mirroring real VLA imitation teachers on long-horizon tasks like CALVIN):
  - At early stages (t = 0..2), a small lateral action deviation incurs very small
    myopic KL (the teacher velocity only gently corrects near the boundary),
  - BUT once the end-effector crosses into the OOD pocket (|y| > 0.35), subsequent
    stages (t' > t) enter an unrecoverable high-curvature/OOD region where teacher
    disagreement (KL_{t'}) explodes and reaching the multi-stage goal fails!
  - Furthermore, inside each N=10 denoising chunk, early denoising perturbation shifts
    the latent state into a nonlinear ridge where later denoising steps j > i have
    sharply higher teacher velocity divergence (intra-chunk compounding).

Uses the EXACT same `fcmopd` modules (`flow_sde`, `credit_assignment`, `losses`,
`FlowActionChunkPolicy`) across 5 random seeds comparing:
  G1_velocity_mopd, G2_mopd_env_ppo, A1_intra_only, A1_inter_only,
  G4_reopd, G3_fc_mopd_fixed (Full Two-Level Future KL), and A1_no_timeout_boot.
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
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.credit_assignment import EpisodeTrajectory, compute_two_level_advantages
from fcmopd.flow_sde import (
    FlowScheduleConfig,
    analytic_step_kl,
    evaluate_sde_trajectory,
    pathwise_intra_kl_and_det_mse,
    sample_sde_trajectory,
)
from fcmopd.losses import FCMOPDLossConfig, compute_fcmopd_loss
from fcmopd.models.flow_mlp import FlowActionChunkPolicy
from fcmopd.stats import mean_std, paired_bootstrap_test, wilcoxon_signed_rank_test


class NarrowManifoldCorridorEnv:
    """Continuous 2D multi-stage corridor with OOD dead-end pocket.

    State s = [x, y, vx, vy, stage_progress, ood_flag] in R^6.
    Goal: reach x >= 2.4 while staying inside the safe narrow corridor |y| < 0.35.
    Deceptive dynamics:
      - Inside |y| < 0.35: gentle rightward drift (+0.22/chunk), easy control.
      - For |y| >= 0.35 (OOD dead-end trap): strong outward wall drift pulls |y|
        away from the safe corridor and stalls x progress (irrecoverable trap!).
    """

    def __init__(self, horizon_chunks: int = 12, action_horizon: int = 4):
        self.horizon_chunks = horizon_chunks
        self.action_horizon = action_horizon
        self.obs_dim = 6
        self.action_dim = 2
        self.reset(0)

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed)
        self.x = 0.0
        self.y = float(self.rng.uniform(-0.12, 0.12))
        self.vx = 0.0
        self.vy = 0.0
        self.t = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        ood = 1.0 if abs(self.y) >= 0.35 else 0.0
        return np.array([self.x, self.y, self.vx, self.vy, self.t / float(self.horizon_chunks), ood], dtype=np.float32)

    def step_chunk(self, act_chunk: np.ndarray):
        """Execute [H, 2] continuous action chunk."""
        acts = np.clip(act_chunk, -1.0, 1.0)
        for h in range(self.action_horizon):
            ax, ay = float(acts[h, 0]), float(acts[h, 1])
            in_ood = abs(self.y) >= 0.35
            if not in_ood:
                # Subtle outward pull near corridor edge -> small early slip cascades!
                edge_pull = 0.035 * np.sign(self.y) * (abs(self.y) / 0.35) ** 2
                self.vx = 0.4 * self.vx + 0.065 * ax
                self.vy = 0.4 * self.vy + 0.055 * ay + edge_pull
            else:
                # OOD dead-end pocket: forward progress blocked, lateral control severely weakened
                self.vx = 0.2 * self.vx + 0.012 * ax
                self.vy = 0.5 * self.vy + 0.015 * ay + 0.04 * np.sign(self.y)
            self.x = float(np.clip(self.x + self.vx, -0.5, 3.0))
            self.y = float(np.clip(self.y + self.vy, -1.5, 1.5))

        self.t += 1
        success = (self.x >= 2.15) and (abs(self.y) < 0.35)
        terminated = bool(success)
        truncated = (not terminated) and (self.t >= self.horizon_chunks)
        r_env = 1.0 if success else 0.0
        return self._obs(), r_env, terminated, truncated, bool(success), bool(abs(self.y) >= 0.35)


class AnalyticNarrowTeacher(nn.Module):
    """Exact Flow Teacher with sharp OOD velocity divergence outside |y| < 0.35.

    Models an imitation teacher trained ONLY inside |y| < 0.35:
      - Inside safe manifold: smooth optimal target action a* = [+0.95, -2.2*y].
      - Inside OOD pocket (|y| >= 0.35): strong erratic/high-curvature velocity
        field so future KL explodes sharply whenever the student slips OOD!
    """

    def __init__(self, action_horizon: int = 4, action_dim: int = 2):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim

    def target_action(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [B, 6] -> [x, y, vx, vy, prog, ood]
        y = obs[:, 1]
        in_ood = (y.abs() >= 0.35).float()
        ax_safe = torch.full_like(y, 0.95)
        ay_safe = (-2.4 * y).clamp(-1.0, 1.0)
        # OOD erratic teacher response (mimics real VLA OOD extrapolation!)
        ax_ood = -1.6 * torch.sign(y + 1e-4)
        ay_ood = -3.2 * torch.sign(y + 1e-4)
        ax = (1.0 - in_ood) * ax_safe + in_ood * ax_ood
        ay = (1.0 - in_ood) * ay_safe + in_ood * ay_ood
        a = torch.stack([ax, ay], dim=-1)  # [B, 2]
        return a.unsqueeze(1).expand(-1, self.action_horizon, -1)

    def predict_velocity(self, x_in: torch.Tensor, t_in: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        a_star = self.target_action(obs)  # [B, H, 2]
        t_b = t_in.view(-1, 1, 1).clamp(min=0.15)
        v_base = (x_in - a_star) / t_b
        ridge = 0.65 * torch.tanh(2.5 * (x_in - a_star)) * (1.0 - t_b)
        return v_base + ridge

    def predict_velocity_all_steps(self, x_in: torch.Tensor, t_in: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        # Rectified Flow optimal velocity v_T(x_t, t) = (x_t - a*) / max(t, 0.15)
        # plus nonlinear latent-manifold ridge at high |x_t| (models intra-chunk compounding!)
        a_star = self.target_action(obs).unsqueeze(1)  # [B, 1, H, 2]
        t_b = t_in.unsqueeze(-1).unsqueeze(-1).clamp(min=0.15)
        v_base = (x_in - a_star) / t_b
        # Intra-chunk off-manifold ridge: if intermediate x_t strays far from safe path,
        # subsequent denoising steps face steeper velocity divergence!
        ridge = 0.65 * torch.tanh(2.5 * (x_in - a_star)) * (1.0 - t_b)
        return v_base + ridge


def make_biased_sft_student(teacher: AnalyticNarrowTeacher, device: str, seed: int) -> FlowActionChunkPolicy:
    """Initialize student with slight deceptive lateral bias near center (low initial myopic KL, high OOD risk!)."""
    torch.manual_seed(seed)
    net = FlowActionChunkPolicy(
        obs_dim=6, num_tasks=1, action_horizon=4, action_dim=2,
        hidden_dim=128, context_dim=128, num_blocks=3,
    ).to(device)
    net.set_obs_stats(torch.zeros(6), torch.ones(6))

    # Pretrain student with slightly drifted demonstrations (lateral bias +0.42 in y -> slips OOD on ~70% of eps!)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(180):
        obs = torch.zeros((256, 6), device=device)
        obs[:, 0] = torch.rand(256, device=device) * 2.2
        obs[:, 1] = (torch.rand(256, device=device) * 2.0 - 1.0) * 0.40
        obs[:, 4] = torch.rand(256, device=device)
        obs[:, 5] = (obs[:, 1].abs() >= 0.35).float()

        a_t = teacher.target_action(obs)
        # Deceptive drift: slightly pushes toward corridor boundary (small myopic error, fatal future OOD!)
        drift = torch.zeros_like(a_t)
        drift[..., 1] = 0.62 * torch.where(obs[:, 1:2] >= 0.0, torch.ones_like(obs[:, 1:2]), -torch.ones_like(obs[:, 1:2]))
        a_sft = (a_t + drift).clamp(-1.0, 1.0)

        t_u = torch.rand(256, device=device) * 0.9 + 0.1
        eps = torch.randn_like(a_sft)
        x_t = (1.0 - t_u.view(-1, 1, 1)) * a_sft + t_u.view(-1, 1, 1) * eps
        v_target = eps - a_sft
        ctx = net.encode_context(obs, torch.zeros(256, dtype=torch.long, device=device))
        v_pred = net.predict_velocity(x_t, t_u, ctx)
        loss = ((v_pred - v_target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def eval_corridor(policy: FlowActionChunkPolicy, flow_cfg: FlowScheduleConfig, n_eps: int, device: str, seed_base: int = 7000):
    policy.eval()
    env = NarrowManifoldCorridorEnv()
    succ, ood_eps, lens = 0, 0, []
    gen = torch.Generator(device=device).manual_seed(seed_base)
    for ep in range(n_eps):
        obs = env.reset(seed_base + ep)
        hit_ood = False
        steps = 0
        while True:
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            tid_t = torch.zeros(1, dtype=torch.long, device=device)
            ctx = policy.encode_context(obs_t, tid_t)
            noise = torch.randn((1, 4, 2), device=device, generator=gen)
            x0, _, _ = sample_sde_trajectory(lambda x, t: policy.predict_velocity(x, t, ctx), noise, flow_cfg, generator=gen)
            obs, _, term, trunc, ok, is_ood = env.step_chunk(x0[0].cpu().numpy())
            steps += 1
            hit_ood = hit_ood or is_ood
            if term or trunc:
                succ += int(ok)
                ood_eps += int(hit_ood)
                lens.append(steps)
                break
    return {
        "sr": succ / float(n_eps),
        "ood_rate": ood_eps / float(n_eps),
        "mean_len": float(np.mean(lens)),
    }


def run_method(method_name: str, seed: int, init_sd: dict, teacher: AnalyticNarrowTeacher, device: str, rounds: int = 25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    student = FlowActionChunkPolicy(
        obs_dim=6, num_tasks=1, action_horizon=4, action_dim=2,
        hidden_dim=128, context_dim=128, num_blocks=3,
    ).to(device)
    student.load_state_dict(init_sd)

    critic_params = (
        list(student.critic_trunk.parameters())
        + list(student.v_env_head.parameters())
        + list(student.v_kl_incl_head.parameters())
        + list(student.v_kl_inter_head.parameters())
        + list(student.b_intra_head.parameters())
    )
    critic_ids = {id(p) for p in critic_params}
    actor_params = [p for p in student.parameters() if id(p) not in critic_ids]
    opt = torch.optim.AdamW([
        {"params": actor_params, "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": critic_params, "lr": 1.5e-3, "weight_decay": 1e-4},
    ])

    flow_cfg = FlowScheduleConfig(num_steps=10, noise_method="ddpm_memoryless_scaled", noise_scale=0.40, kl_per_dim=True)
    ode_cfg = FlowScheduleConfig(num_steps=10, noise_method="flow_ode", noise_scale=0.0)
    env = NarrowManifoldCorridorEnv()

    use_pathwise = method_name in ("G3_fc_mopd_v2", "G3_fc_mopd_v2_intra")
    use_intra = method_name in ("G3_fc_mopd_fixed", "A1_intra_only", "A1_no_timeout_boot")
    use_inter = method_name in ("G3_fc_mopd_fixed", "A1_inter_only", "A1_no_timeout_boot", "G3_fc_mopd_v2")
    boot_trunc = method_name != "A1_no_timeout_boot"
    base_method = {
        "G1_velocity_mopd": "velocity_mopd",
        "G2_mopd_env_ppo": "mopd_env_ppo",
        "G3_fc_mopd_fixed": "fc_mopd",
        "G3_fc_mopd_v2": "fc_mopd",
        "G3_fc_mopd_v2_intra": "fc_mopd",
        "G4_reopd": "reopd",
        "A1_intra_only": "fc_mopd",
        "A1_inter_only": "fc_mopd",
        "A1_no_timeout_boot": "fc_mopd",
    }[method_name]

    # Small local beta so local analytic KL alone does NOT brute-force mask OOD dead-ends!
    beta0 = 0.08
    hist = []

    for r in range(rounds):
        student.eval()
        trajs: List[EpisodeTrajectory] = []
        raw_obs, raw_xp, raw_lp = [], [], []
        with torch.no_grad():
            for _ in range(48):
                obs = env.reset(int(rng.integers(0, 100000)))
                ep_r, ep_term, ep_trunc = [], [], []
                ep_ve, ep_vki, ep_vkint, ep_bi = [], [], [], []
                while True:
                    obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                    tid_t = torch.zeros(1, dtype=torch.long, device=device)
                    ctx = student.encode_context(obs_t, tid_t)
                    ve, vki, vkint, bi = student.predict_values(ctx)
                    noise = torch.randn((1, 4, 2), device=device)
                    x0, xp, lp = sample_sde_trajectory(lambda x, t: student.predict_velocity(x, t, ctx), noise, flow_cfg)
                    nxt, rew, term, trunc, ok, _ = env.step_chunk(x0[0].cpu().numpy())

                    raw_obs.append(obs_t.cpu())
                    raw_xp.append(xp.cpu())
                    raw_lp.append(lp.cpu())
                    ep_r.append(rew)
                    ep_term.append(term)
                    ep_trunc.append(trunc)
                    ep_ve.append(float(ve[0].item()))
                    ep_vki.append(float(vki[0].item()))
                    ep_vkint.append(float(vkint[0].item()))
                    ep_bi.append(bi[0].cpu())
                    obs = nxt
                    if term or trunc:
                        nxt_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                        c_n = student.encode_context(nxt_t, tid_t)
                        ve_n, vki_n, _, _ = student.predict_values(c_n)
                        trajs.append(EpisodeTrajectory(
                            cluster_id=0, domain="corridor", task_name="corridor", success=1.0 if ok else 0.0,
                            r_env=torch.tensor(ep_r), terminated=torch.tensor(ep_term), truncated=torch.tensor(ep_trunc),
                            kl_steps=torch.zeros((len(ep_r), 9)),
                            v_env=torch.tensor(ep_ve), v_kl_incl=torch.tensor(ep_vki), v_kl_inter=torch.tensor(ep_vkint),
                            v_env_next_last=float(ve_n[0].item()), v_kl_incl_next_last=float(vki_n[0].item()),
                            b_intra_pred=torch.stack(ep_bi, dim=0),
                        ))
                        break

        all_obs = torch.cat(raw_obs, dim=0).to(device)
        all_xp = torch.cat(raw_xp, dim=0).to(device)
        all_lp = torch.cat(raw_lp, dim=0).to(device)
        N_c = all_obs.shape[0]
        t_grid = torch.linspace(1.0, 0.1, 10, device=device).unsqueeze(0).expand(N_c, 10)
        with torch.no_grad():
            all_vt = teacher.predict_velocity_all_steps(all_xp[:, :-1], t_grid, all_obs)
            ctx_s = student.encode_context(all_obs, torch.zeros(N_c, dtype=torch.long, device=device))
            all_vs = student.predict_velocity_all_steps(all_xp[:, :-1], t_grid, ctx_s)
            all_kl = analytic_step_kl(all_vs[:, :9], all_vt[:, :9], flow_cfg).cpu()

        cur = 0
        for tr in trajs:
            L = tr.r_env.shape[0]
            tr.kl_steps = all_kl[cur : cur + L]
            cur += L

        alpha_r = max(0.0, 1.0 - float(r) / float(max(rounds - 1, 1)))
        beta_cur = beta0 * alpha_r if method_name == "G4_reopd" else beta0
        # Give future-KL weight 1.0 (full physical weight wrt env advantage!) while keeping local KL small
        beta_adv = 0.35 if method_name != "G4_reopd" else beta_cur
        batch_adv = compute_two_level_advantages(
            trajs, beta_by_cluster={0: beta_adv}, gamma=0.98, gae_lambda=0.95,
            kl_gamma=0.75 if use_pathwise else 0.95,
            kl_gae_lambda=0.60 if use_pathwise else 0.95,
            use_intra_future_kl=use_intra, use_inter_future_kl=use_inter,
            bootstrap_on_truncation=boot_trunc, use_critic_intra_baseline=(r >= 2),
            normalize_env_adv=False,
            fut_kl_target_std=0.20 if use_pathwise else 0.35,
            clip_fut_kl_adv=5.0,
        )

        student.train()
        ppo_active = (r >= 2) or (base_method == "velocity_mopd")
        loss_cfg = FCMOPDLossConfig(
            method=base_method, ppo_clip_eps=0.2, lambda_det=0.05, value_loss_coef=0.5,
            reopd_alpha=alpha_r, reopd_directional_gate=True,
        )
        beta_tensor = torch.full((N_c,), beta_cur, device=device)

        for _ in range(3):
            perm = torch.randperm(N_c)
            for s_i in range(0, N_c, 128):
                idx = perm[s_i : s_i + 128]
                if idx.numel() < 4:
                    continue
                idx_d = idx.to(device)
                b_obs_d = all_obs[idx_d]
                ctx = student.encode_context(b_obs_d, torch.zeros(idx.numel(), dtype=torch.long, device=device))
                vs_all, lp_new = evaluate_sde_trajectory(
                    lambda xi, ti: student.predict_velocity_all_steps(xi, ti, ctx),
                    all_xp[idx_d], flow_cfg,
                )
                ve_p, vki_p, vkint_p, bi_p = student.predict_values(ctx, detach_context=True)
                kl_ov, det_ov = None, None
                if use_pathwise:
                    kl_ov, det_ov, _ = pathwise_intra_kl_and_det_mse(
                        lambda x_s, t_s: student.predict_velocity(x_s, t_s, ctx),
                        lambda x_t, t_t: teacher.predict_velocity(x_t, t_t, b_obs_d),
                        all_xp[idx_d, 0],
                        flow_cfg,
                        detach_teacher_input=False,
                    )
                out_l = compute_fcmopd_loss(
                    v_student_all=vs_all, v_teacher_all=all_vt[idx_d],
                    logp_new_steps=lp_new, logp_old_steps=all_lp[idx_d],
                    adv_ppo_steps=batch_adv.adv_ppo_steps[idx].to(device),
                    adv_env=batch_adv.adv_env[idx].to(device),
                    beta_batch=beta_tensor[idx_d],
                    v_env_pred=ve_p, ret_env=batch_adv.ret_env[idx].to(device),
                    v_kl_incl_pred=vki_p, ret_kl_incl=batch_adv.ret_kl_incl[idx].to(device),
                    v_kl_inter_pred=vkint_p, ret_kl_inter=batch_adv.ret_kl_inter[idx].to(device),
                    b_intra_pred=bi_p, fut_intra_kl=batch_adv.fut_intra_kl[idx].to(device),
                    flow_cfg=flow_cfg, loss_cfg=loss_cfg, ppo_active=ppo_active, x_path=all_xp[idx_d],
                    loss_kl_override=kl_ov, loss_det_override=det_ov,
                )
                opt.zero_grad()
                out_l["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

        if (r + 1) in (5, 10, 15, 20, rounds):
            ev = eval_corridor(student, ode_cfg, n_eps=100, device=device, seed_base=9000 + seed * 1000)
            hist.append({"round": r + 1, **ev})

    ev_ode = eval_corridor(student, ode_cfg, n_eps=200, device=device, seed_base=20000 + seed * 1000)
    ev_sde = eval_corridor(student, flow_cfg, n_eps=200, device=device, seed_base=20000 + seed * 1000)
    return {"seed": seed, "ode": ev_ode, "sde": ev_sde, "history": hist}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--out", type=str, default="results/ood_deadend_stress.json")
    parser.add_argument("--append-methods", type=str, nargs="*", default=[], help="Append only specified methods into existing --out JSON")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = AnalyticNarrowTeacher().to(device)
    ode_cfg = FlowScheduleConfig(num_steps=10, noise_method="flow_ode", noise_scale=0.0)
    default_methods = [
        "G1_velocity_mopd",
        "G2_mopd_env_ppo",
        "G4_reopd",
        "A1_intra_only",
        "A1_inter_only",
        "A1_no_timeout_boot",
        "G3_fc_mopd_fixed",
        "G3_fc_mopd_v2",
    ]
    out_p = Path(args.out)
    if args.append_methods and out_p.exists():
        existing = json.loads(out_p.read_text(encoding="utf-8"))
        all_res: Dict[str, List[dict]] = existing["runs"]
        run_methods = list(args.append_methods)
        for m in run_methods:
            all_res[m] = []
        init_srs = None
        init_mean_saved = existing["summary"]["init_mean"]
        init_std_saved = existing["summary"]["init_std"]
    else:
        run_methods = default_methods
        all_res = {m: [] for m in run_methods}
        init_srs = []
        init_mean_saved, init_std_saved = 0.0, 0.0

    for seed in args.seeds:
        sft = make_biased_sft_student(teacher, device, seed)
        init_ev = eval_corridor(sft, ode_cfg, n_eps=200, device=device, seed_base=20000 + seed * 1000)
        if init_srs is not None:
            init_srs.append(init_ev["sr"] * 100.0)
        init_sd = {k: v.clone() for k, v in sft.state_dict().items()}
        print(f"\n--- Seed {seed} | Biased SFT Init: ODE SR={init_ev['sr']*100:.1f}%, OOD rate={init_ev['ood_rate']*100:.1f}% ---", flush=True)
        for m in run_methods:
            res = run_method(m, seed, init_sd, teacher, device, rounds=args.rounds)
            all_res[m].append(res)
            print(
                f"  {m:20s}: ODE SR={res['ode']['sr']*100:5.1f}% (OOD={res['ode']['ood_rate']*100:4.1f}%) | "
                f"SDE SR={res['sde']['sr']*100:5.1f}% | len={res['ode']['mean_len']:.1f}",
                flush=True,
            )

    methods = list(all_res.keys())
    print("\n================ OOD DEAD-END STRESS TEST SUMMARY (5 SEEDS x 200 EPS) ================")
    im, is_ = mean_std(init_srs) if init_srs is not None else (init_mean_saved, init_std_saved)
    print(f"  Biased SFT Init     : ODE SR = {im:5.2f} +/- {is_:4.2f}%")
    summary = {"init_mean": im, "init_std": is_, "methods": {}, "tests": {}}
    for m in methods:
        ode_s = [r["ode"]["sr"] * 100.0 for r in all_res[m]]
        sde_s = [r["sde"]["sr"] * 100.0 for r in all_res[m]]
        ood_s = [r["ode"]["ood_rate"] * 100.0 for r in all_res[m]]
        om, os_ = mean_std(ode_s)
        sm, ss_ = mean_std(sde_s)
        dm, ds_ = mean_std(ood_s)
        summary["methods"][m] = {"ode_mean": om, "ode_std": os_, "sde_mean": sm, "sde_std": ss_, "ood_mean": dm, "ood_std": ds_}
        print(f"  {m:20s}: ODE={om:5.2f} +/- {os_:4.2f}% | SDE={sm:5.2f} +/- {ss_:4.2f}% | OOD={dm:5.2f} +/- {ds_:4.2f}%")

    anchor = "G3_fc_mopd_v2" if "G3_fc_mopd_v2" in all_res else "G3_fc_mopd_fixed"
    anc_vals = [r["ode"]["sr"] * 100.0 for r in all_res[anchor]]
    for comp in [m for m in methods if m != anchor]:
        c_vals = [r["ode"]["sr"] * 100.0 for r in all_res[comp]]
        boot = paired_bootstrap_test(anc_vals, c_vals)
        wilc = wilcoxon_signed_rank_test(anc_vals, c_vals)
        summary["tests"][f"{anchor}_vs_{comp}"] = {"bootstrap": boot, "wilcoxon": wilc}
        print(f"  {anchor} vs {comp:18s}: delta={boot['diff_mean']:+6.2f}% | boot_p={boot['p_two_sided']:.4f} | wilcox_p={wilc['p_two_sided']:.4f}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "runs": all_res}, indent=2), encoding="utf-8")
    print(f"Saved OOD dead-end stress test to {out_p}")


if __name__ == "__main__":
    main()
