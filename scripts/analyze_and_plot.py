"""Aggregate multi-seed JSON results, run paired statistical tests, and generate publication figures."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fcmopd.stats import mean_std, paired_bootstrap_test, summarize_vs_teacher, wilcoxon_signed_rank_test


def load_runs(results_dir: Path) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for fp in sorted(results_dir.glob("*_seed*.json")):
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        grouped[d["exp_name"]].append(d)
    return dict(grouped)


def summarize_results(results_dir: Path, teacher_summary_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped = load_runs(results_dir)
    if not grouped:
        print(f"No *_seed*.json files found in {results_dir}")
        return

    with open(teacher_summary_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    teacher_task_sr = {}
    for cid, td in meta["teachers"].items():
        teacher_task_sr.update(td["task_sr"])
    teacher_mean = float(np.mean(list(teacher_task_sr.values())))
    sft_ode = meta["sft_student"]["overall_sr"]
    sft_c = meta["sft_student"]["cluster_sr"]

    table_rows = []
    print("\n================ MULTI-SEED SUMMARY TABLE (ODE & SDE, 100 eps/task) ================")
    print(f"  Specialist Teachers Mean: {teacher_mean*100:.2f}%  (C0={meta['teachers']['0']['overall_sr']*100:.1f}%, C1={meta['teachers']['1']['overall_sr']*100:.1f}%, C2={meta['teachers']['2']['overall_sr']*100:.1f}%)")
    print(f"  Multi-Domain SFT Init:    {sft_ode*100:.2f}%  (C0={sft_c['0']*100:.1f}%, C1={sft_c['1']*100:.1f}%, C2={sft_c['2']*100:.1f}%)")
    print("-" * 115)
    print(f"{'Method':26s} | {'Seeds':5s} | {'ODE SR (%)':15s} | {'SDE SR (%)':15s} | {'C0 / C1 / C2 ODE (%)':22s} | {'Surpass T':9s} | {'EpLen':6s}")
    print("-" * 115)

    per_method_task_means: Dict[str, Dict[str, float]] = {}

    for exp_name, runs in sorted(grouped.items()):
        ode_srs = [r["final_eval"]["ode"]["overall_sr"] * 100.0 for r in runs]
        sde_srs = [r["final_eval"]["sde"]["overall_sr"] * 100.0 for r in runs]
        c0_m, _ = mean_std([r["final_eval"]["ode"]["cluster_sr"]["0"] * 100.0 for r in runs])
        c1_m, _ = mean_std([r["final_eval"]["ode"]["cluster_sr"]["1"] * 100.0 for r in runs])
        c2_m, _ = mean_std([r["final_eval"]["ode"]["cluster_sr"]["2"] * 100.0 for r in runs])
        ep_len_m, _ = mean_std([r["final_eval"]["ode"]["mean_ep_chunks"] for r in runs])

        # Average task SR across seeds
        tasks = sorted(runs[0]["final_eval"]["ode"]["task_sr"].keys())
        task_avg = {t: float(np.mean([r["final_eval"]["ode"]["task_sr"][t] for r in runs])) for t in tasks}
        per_method_task_means[exp_name] = task_avg
        vs_t = summarize_vs_teacher(task_avg, teacher_task_sr)

        om, os_ = mean_std(ode_srs)
        sm, ss_ = mean_std(sde_srs)
        print(
            f"{exp_name:26s} | {len(runs):5d} | {om:6.2f} +/- {os_:4.2f} | "
            f"{sm:6.2f} +/- {ss_:4.2f} | {c0_m:5.1f} / {c1_m:5.1f} / {c2_m:5.1f}   | "
            f"{vs_t['surpass_count']:2d}/{vs_t['n_tasks']:2d}    | {ep_len_m:5.1f}"
        )
        table_rows.append({
            "exp_name": exp_name,
            "n_seeds": len(runs),
            "ode_mean": om, "ode_std": os_,
            "sde_mean": sm, "sde_std": ss_,
            "c0_ode": c0_m, "c1_ode": c1_m, "c2_ode": c2_m,
            "mean_ep_chunks": ep_len_m,
            "vs_teacher": vs_t,
        })

    # Paired statistical tests between FC-MOPD and key competitors across task*seed pairs
    comparisons = {}
    anchor_list = ["fc_mopd_full", "G3_fc_mopd_fixed"]
    comp_list = ["G1_velocity_mopd", "G2_mopd_env_ppo", "G4_reopd", "seq_distill_rl", "pure_rl", "A1_no_timeout_boot", "A3_monotone_dual", "A3_global_anneal", "A3_wk_in_ppo"]
    print("\n================ PAIRED STATISTICAL SIGNIFICANCE TESTS ================")
    for anchor in anchor_list:
        if anchor not in grouped:
            continue
        for comp in comp_list:
            if comp not in grouped:
                continue
            # Pair on common seeds x tasks
            a_by_seed = {r["seed"]: r["final_eval"]["ode"]["task_sr"] for r in grouped[anchor]}
            b_by_seed = {r["seed"]: r["final_eval"]["ode"]["task_sr"] for r in grouped[comp]}
            common_seeds = sorted(set(a_by_seed.keys()) & set(b_by_seed.keys()))
            if not common_seeds:
                continue
            a_vals, b_vals = [], []
            for s in common_seeds:
                for t in sorted(a_by_seed[s].keys()):
                    a_vals.append(a_by_seed[s][t] * 100.0)
                    b_vals.append(b_by_seed[s][t] * 100.0)
            boot = paired_bootstrap_test(a_vals, b_vals)
            wilc = wilcoxon_signed_rank_test(a_vals, b_vals)
            key = f"{anchor}_vs_{comp}"
            comparisons[key] = {"n_pairs": len(a_vals), "bootstrap": boot, "wilcoxon": wilc}
            print(
                f"  {anchor:18s} vs {comp:20s} (n={len(a_vals):2d}): "
                f"delta={boot['diff_mean']:+6.2f}% [95%CI: {boot['ci_low']:+5.2f}, {boot['ci_high']:+5.2f}] | "
                f"boot_p={boot['p_two_sided']:.4f} | wilcox_p={wilc['p_two_sided']:.4f}"
            )

    summary_out = {
        "teacher_mean_sr": teacher_mean * 100.0,
        "sft_mean_sr": sft_ode * 100.0,
        "table": table_rows,
        "pairwise_tests": comparisons,
    }
    with open(out_dir / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)

    # Plot 1: Learning Curves (Stage 1 Gate + Full FC-MOPD)
    plot_methods = [m for m in ["G1_velocity_mopd", "G2_mopd_env_ppo", "G4_reopd", "G3_fc_mopd_fixed", "fc_mopd_full", "seq_distill_rl", "pure_rl"] if m in grouped]
    if plot_methods:
        plt.figure(figsize=(8.5, 5.2), dpi=160)
        colors = {
            "G1_velocity_mopd": "#7f7f7f",
            "G2_mopd_env_ppo": "#1f77b4",
            "G4_reopd": "#ff7f0e",
            "G3_fc_mopd_fixed": "#2ca02c",
            "fc_mopd_full": "#d62728",
            "seq_distill_rl": "#9467bd",
            "pure_rl": "#8c564b",
        }
        for m in plot_methods:
            runs = grouped[m]
            rounds = [e["round"] for e in runs[0]["eval_history"]]
            mat = np.array([[e["ode"]["overall_sr"] * 100.0 for e in r["eval_history"]] for r in runs])
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0)
            c = colors.get(m, None)
            plt.plot(rounds, mu, marker="o", linewidth=2.2, label=m, color=c)
            plt.fill_between(rounds, mu - sd, mu + sd, alpha=0.16, color=c)
        plt.axhline(teacher_mean * 100.0, linestyle="--", color="black", linewidth=1.5, label=f"Specialist Teachers ({teacher_mean*100:.1f}%)")
        plt.axhline(sft_ode * 100.0, linestyle=":", color="gray", linewidth=1.3, label=f"Multi-Domain SFT ({sft_ode*100:.1f}%)")
        plt.xlabel("Training Round", fontsize=11)
        plt.ylabel("Held-Out Evaluation Success Rate (ODE, %)", fontsize=11)
        plt.title("FC-MOPD vs. Baselines on Multi-Domain MetaWorld (12 Tasks)", fontsize=12)
        plt.grid(alpha=0.3)
        plt.legend(fontsize=8.5, loc="lower right")
        plt.tight_layout()
        plt.savefig(out_dir / "fig1_learning_curves.png")
        plt.close()

    # Plot 2: Bidirectional Dual Dynamics (beta_k, delta_k, cluster SR) for fc_mopd_full
    if "fc_mopd_full" in grouped:
        run0 = grouped["fc_mopd_full"][0]
        hist = run0["round_history"]
        rds = [h["round"] + 1 for h in hist]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)
        c_labels = {0: "Cluster 0 (Articulated)", 1: "Cluster 1 (Subopt Teacher)", 2: "Cluster 2 (Hard Precision)"}
        for cid in [0, 1, 2]:
            ck = str(cid)
            axes[0].plot(rds, [h["train_sr_cluster"][ck] * 100.0 for h in hist], label=c_labels[cid], linewidth=1.8)
            axes[0].axhline(meta["teachers"][ck]["overall_sr"] * 100.0, linestyle="--", alpha=0.5)
            axes[1].plot(rds, [h["beta"][ck] for h in hist], label=c_labels[cid], linewidth=2.0)
            axes[2].plot(rds, [h["delta"][ck] for h in hist], label=c_labels[cid], linewidth=2.0)
        axes[0].set_title("Cluster Rollout SR (%) vs Teacher")
        axes[0].set_xlabel("Round"); axes[0].set_ylabel("Success Rate (%)"); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
        axes[1].set_title(r"Bidirectional Dual Multiplier $\beta_k$")
        axes[1].set_xlabel("Round"); axes[1].set_ylabel(r"$\beta_k$"); axes[1].grid(alpha=0.3)
        axes[2].set_title(r"Adaptive KL Budget $\delta_k$")
        axes[2].set_xlabel("Round"); axes[2].set_ylabel(r"$\delta_k$"); axes[2].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "fig2_dual_dynamics.png")
        plt.close()

    # Plot 3: Reward-Hacking Diagnostic (Episode Length & Early Termination with/without Timeout Bootstrap)
    rh_methods = [m for m in ["G3_fc_mopd_fixed", "A1_no_timeout_boot", "G2_mopd_env_ppo"] if m in grouped]
    if len(rh_methods) >= 2:
        plt.figure(figsize=(7.5, 4.5), dpi=160)
        for m in rh_methods:
            runs = grouped[m]
            rds = [h["round"] + 1 for h in runs[0]["round_history"]]
            mat = np.array([[h["mean_ep_chunks"] for h in r["round_history"]] for r in runs])
            mu, sd = mat.mean(axis=0), mat.std(axis=0)
            plt.plot(rds, mu, linewidth=2.0, label=m)
            plt.fill_between(rds, mu - sd, mu + sd, alpha=0.18)
        plt.xlabel("Training Round"); plt.ylabel("Mean Episode Length (Chunks)")
        plt.title("Timeout Bootstrapping Diagnostics (Episode Length Stability)")
        plt.grid(alpha=0.3); plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "fig3_timeout_bootstrap_eplen.png")
        plt.close()

    print(f"\nSaved summary stats & figures to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results/mujoco_mt12")
    parser.add_argument("--teacher-summary", type=str, default="checkpoints/mujoco_mt12/teachers_and_sft_summary.json")
    parser.add_argument("--out-dir", type=str, default="results/analysis")
    args = parser.parse_args()
    summarize_results(Path(args.results_dir), Path(args.teacher_summary), Path(args.out_dir))


if __name__ == "__main__":
    main()
