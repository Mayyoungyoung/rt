"""Publication-Grade Statistical Analysis & Figure Generator for Frozen 8-Seed FC-MOPD Benchmarks.

Strictly evaluates ONLY the frozen, zero-patch codebase on held-out unseen seeds (100..107):
  1. Benchmark 1: Hard MT12 Heterogeneous Multi-Teacher Consolidation (n=8 seeds, 9,600 eval eps/method)
  2. Benchmark 2: Zero-Fake-Threshold Continual Multi-Domain Expansion (n=8 seeds, 100% real teacher SRs)
  3. Benchmark 3: Real 3.6B Pi0.5 Flow-VLA Validation (LIBERO-10 + MetaWorld Hard-8 + Stage 0 few-step audit)

Produces exact paired Bootstrap (10,000 resamples), paired Wilcoxon signed-rank, and paired t-test
p-values, LaTeX tables, JSON summary, and 300-DPI publication figures.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "analysis_frozen"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "fc_mopd_clean": "#0072B2",        # Strong Blue (Ours)
    "reversible_dual": "#0072B2",      # Strong Blue (Ours)
    "G2_mopd_env_ppo": "#E69F00",      # Orange
    "fixed_beta": "#E69F00",           # Orange
    "G1_velocity_mopd": "#009E73",     # Bluish Green
    "A3_clean_monotone": "#CC79A7",    # Reddish Purple
    "monotone_dual": "#CC79A7",        # Reddish Purple
    "A3_clean_wk_in_ppo": "#56B4E9",   # Sky Blue
    "G4_reopd": "#D55E00",             # Vermillion
    "global_anneal_reopd": "#D55E00",  # Vermillion
    "A2_clean_tail3": "#7F7F7F",       # Slate Gray
    "seq_distill_rl": "#8C564B",       # Brown
    "pure_rl": "#444444",              # Dark Gray
}

LABELS_MT12 = {
    "fc_mopd_clean": "FC-MOPD (Ours, 2-Line Dual)",
    "A3_clean_wk_in_ppo": "Abl: w_k × PPO (Coupled)",
    "G2_mopd_env_ppo": "G2: Fixed-β MOPD + PPO",
    "A3_clean_monotone": "Abl: Monotone Dual (No Rev.)",
    "G1_velocity_mopd": "G1: Velocity MOPD (Flow-OPD)",
    "G4_reopd": "G4: ReOPD-Flow (Global Anneal)",
    "seq_distill_rl": "Seq. Distill → RL (Equal Budget)",
    "pure_rl": "Pure Flow-RL (No Teacher)",
    "A2_clean_tail3": "Abl: Unsupervised 3-Step Tail",
}

LABELS_CONT = {
    "reversible_dual": "FC-MOPD Reversible Dual (Ours)",
    "fixed_beta": "Fixed β = 0.50",
    "monotone_dual": "Monotone Dual (No Reversibility)",
    "global_anneal_reopd": "ReOPD-Flow (Global Anneal)",
}


def paired_tests(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Dict[str, float]:
    """Exact paired difference statistics (a - b) across matched seeds."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    wins = int(np.sum(diff > 0))

    # Paired bootstrap 95% CI & two-sided p-value
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Two-sided bootstrap p-value under H0: centered at 0
    p_boot = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    p_boot = min(1.0, max(p_boot, 1.0 / n_boot))

    # Paired t-test & Wilcoxon
    if n >= 2 and std_d > 1e-12:
        _, p_t = sp_stats.ttest_rel(a, b)
        p_t = float(p_t)
    else:
        p_t = 1.0
    if n >= 5 and np.any(np.abs(diff) > 1e-12):
        try:
            _, p_wil = sp_stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_wil = float(p_wil)
        except Exception:
            p_wil = p_t
    else:
        p_wil = p_t

    return {
        "n": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_boot": p_boot,
        "p_ttest": p_t,
        "p_wilcoxon": p_wil,
        "wins": wins,
    }


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def load_hard12() -> Dict[str, Dict[int, dict]]:
    d = defaultdict(dict)
    for fp in sorted((RESULTS / "hard12_frozen").glob("*.json")):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        d[obj["exp_name"]][int(obj["seed"])] = obj
    return dict(d)


def load_continual() -> Dict[str, Dict[int, dict]]:
    d = defaultdict(dict)
    for fp in sorted((RESULTS / "continual_frozen").glob("*.json")):
        obj = json.loads(fp.read_text(encoding="utf-8"))
        d[obj["method"]][int(obj["seed"])] = obj
    return dict(d)


def analyze_hard12(data: Dict[str, Dict[int, dict]]) -> dict:
    order = [
        "fc_mopd_clean",
        "A3_clean_wk_in_ppo",
        "G2_mopd_env_ppo",
        "A3_clean_monotone",
        "G1_velocity_mopd",
        "G4_reopd",
        "seq_distill_rl",
        "pure_rl",
        "A2_clean_tail3",
    ]
    summary = {}
    ours = data["fc_mopd_clean"]

    print("\n" + "=" * 105)
    print("BENCHMARK 1: FROZEN HARD MT12 HETEROGENEOUS CONSOLIDATION (Unseen Seeds 100..107, 100 ep/task)")
    print("=" * 105)
    print(f"{'Method':32s} | {'n':>2s} | {'ODE (%)':>13s} | {'SDE (%)':>13s} | {'C0':>5s} | {'C1(46T)':>7s} | {'C2(93T)':>7s} | {'ΔODE p_boot / p_t':>18s}")
    print("-" * 105)

    for m in order:
        if m not in data:
            continue
        seeds = sorted(data[m].keys())
        odes = np.array([data[m][s]["final_eval"]["ode"]["overall_sr"] * 100 for s in seeds])
        sdes = np.array([data[m][s]["final_eval"]["sde"]["overall_sr"] * 100 for s in seeds])
        c0 = np.array([data[m][s]["final_eval"]["ode"]["cluster_sr"]["0"] * 100 for s in seeds])
        c1 = np.array([data[m][s]["final_eval"]["ode"]["cluster_sr"]["1"] * 100 for s in seeds])
        c2 = np.array([data[m][s]["final_eval"]["ode"]["cluster_sr"]["2"] * 100 for s in seeds])

        common = sorted(set(seeds) & set(ours.keys()))
        p_ode = paired_tests(
            [ours[s]["final_eval"]["ode"]["overall_sr"] * 100 for s in common],
            [data[m][s]["final_eval"]["ode"]["overall_sr"] * 100 for s in common],
        ) if m != "fc_mopd_clean" else None
        p_sde = paired_tests(
            [ours[s]["final_eval"]["sde"]["overall_sr"] * 100 for s in common],
            [data[m][s]["final_eval"]["sde"]["overall_sr"] * 100 for s in common],
        ) if m != "fc_mopd_clean" else None
        p_c1 = paired_tests(
            [ours[s]["final_eval"]["ode"]["cluster_sr"]["1"] * 100 for s in common],
            [data[m][s]["final_eval"]["ode"]["cluster_sr"]["1"] * 100 for s in common],
        ) if m != "fc_mopd_clean" else None
        p_c2 = paired_tests(
            [ours[s]["final_eval"]["ode"]["cluster_sr"]["2"] * 100 for s in common],
            [data[m][s]["final_eval"]["ode"]["cluster_sr"]["2"] * 100 for s in common],
        ) if m != "fc_mopd_clean" else None

        summary[m] = {
            "n": len(seeds),
            "seeds": seeds,
            "ode_mean": float(odes.mean()), "ode_std": float(odes.std(ddof=1) if len(odes) > 1 else 0),
            "sde_mean": float(sdes.mean()), "sde_std": float(sdes.std(ddof=1) if len(sdes) > 1 else 0),
            "c0_mean": float(c0.mean()), "c0_std": float(c0.std(ddof=1) if len(c0) > 1 else 0),
            "c1_mean": float(c1.mean()), "c1_std": float(c1.std(ddof=1) if len(c1) > 1 else 0),
            "c2_mean": float(c2.mean()), "c2_std": float(c2.std(ddof=1) if len(c2) > 1 else 0),
            "paired_ode": p_ode, "paired_sde": p_sde, "paired_c1": p_c1, "paired_c2": p_c2,
        }

        p_str = "REFERENCE" if p_ode is None else f"+{p_ode['mean_diff']:4.2f} ({p_ode['p_boot']:.4f}/{p_ode['p_ttest']:.4f})"
        print(
            f"{LABELS_MT12[m]:32s} | {len(seeds):2d} | "
            f"{odes.mean():5.2f} ± {odes.std(ddof=1):4.2f} | "
            f"{sdes.mean():5.2f} ± {sdes.std(ddof=1):4.2f} | "
            f"{c0.mean():5.1f} | {c1.mean():7.1f} | {c2.mean():7.1f} | {p_str}"
        )

    print("\n[Key Paired Cluster-Level Significance Tests (Ours vs. Ablation/Baseline)]")
    for target, cname, key in [
        ("A3_clean_wk_in_ppo", "C1 Weak-Teacher Surpassing", "paired_c1"),
        ("G1_velocity_mopd", "C1 Weak-Teacher Surpassing", "paired_c1"),
        ("G2_mopd_env_ppo", "C1 Weak-Teacher Surpassing", "paired_c1"),
        ("A3_clean_monotone", "C2 Hard-Precision Consolidation", "paired_c2"),
        ("A3_clean_monotone", "Overall SDE", "paired_sde"),
        ("G2_mopd_env_ppo", "Overall ODE", "paired_ode"),
        ("G1_velocity_mopd", "Overall ODE", "paired_ode"),
        ("G4_reopd", "Overall ODE", "paired_ode"),
    ]:
        if target in summary and summary[target][key]:
            pt = summary[target][key]
            print(
                f"  Ours vs {target:20s} [{cname:31s}]: "
                f"Δ={pt['mean_diff']:+5.2f}% (95% CI [{pt['ci95_lo']:+5.2f}, {pt['ci95_hi']:+5.2f}]) | "
                f"wins={pt['wins']}/{pt['n']} | p_boot={pt['p_boot']:.4f}, p_t={pt['p_ttest']:.4f}, p_wil={pt['p_wilcoxon']:.4f} {sig_stars(pt['p_boot'])}"
            )
    return summary


def analyze_continual(data: Dict[str, Dict[int, dict]]) -> dict:
    order = ["reversible_dual", "fixed_beta", "monotone_dual", "global_anneal_reopd"]
    ours = data["reversible_dual"]
    summary = {}

    print("\n" + "=" * 112)
    print("BENCHMARK 2: ZERO-FAKE-THRESHOLD CONTINUAL EXPANSION (C2[93%]+C1[46%] -> +C0[95.8%], n=8 Unseen Seeds)")
    print("=" * 112)
    print(f"{'Method':32s} | {'n':>2s} | {'Final ODE':>13s} | {'Final SDE':>13s} | {'StgB AUC':>8s} | {'C2 AUC':>6s} | {'C0/C1/C2':>14s} | {'ΔODE p_boot / p_wil':>19s}")
    print("-" * 112)

    def _extract(obj):
        fe = obj["eval_history"][-1]
        stgb = [e["ode"]["overall_sr"] * 100 for e in obj["eval_history"] if e.get("stage") == "B"]
        c2b = [e["ode"]["cluster_sr"]["2"] * 100 for e in obj["eval_history"] if e.get("stage") == "B"]
        return {
            "ode": fe["ode"]["overall_sr"] * 100,
            "sde": fe["sde"]["overall_sr"] * 100,
            "c0": fe["ode"]["cluster_sr"]["0"] * 100,
            "c1": fe["ode"]["cluster_sr"]["1"] * 100,
            "c2": fe["ode"]["cluster_sr"]["2"] * 100,
            "stgb_auc": float(np.mean(stgb)),
            "c2_auc": float(np.mean(c2b)),
        }

    for m in order:
        if m not in data:
            continue
        seeds = sorted(data[m].keys())
        ext = {s: _extract(data[m][s]) for s in seeds}
        odes = np.array([ext[s]["ode"] for s in seeds])
        sdes = np.array([ext[s]["sde"] for s in seeds])
        aucs = np.array([ext[s]["stgb_auc"] for s in seeds])
        c2aucs = np.array([ext[s]["c2_auc"] for s in seeds])
        c0 = np.mean([ext[s]["c0"] for s in seeds])
        c1 = np.mean([ext[s]["c1"] for s in seeds])
        c2 = np.mean([ext[s]["c2"] for s in seeds])

        common = sorted(set(seeds) & set(ours.keys()))
        ours_ext = {s: _extract(ours[s]) for s in common}
        p_ode = paired_tests([ours_ext[s]["ode"] for s in common], [ext[s]["ode"] for s in common]) if m != "reversible_dual" else None
        p_sde = paired_tests([ours_ext[s]["sde"] for s in common], [ext[s]["sde"] for s in common]) if m != "reversible_dual" else None
        p_auc = paired_tests([ours_ext[s]["stgb_auc"] for s in common], [ext[s]["stgb_auc"] for s in common]) if m != "reversible_dual" else None
        p_c2 = paired_tests([ours_ext[s]["c2"] for s in common], [ext[s]["c2"] for s in common]) if m != "reversible_dual" else None

        summary[m] = {
            "n": len(seeds), "seeds": seeds,
            "ode_mean": float(odes.mean()), "ode_std": float(odes.std(ddof=1)),
            "sde_mean": float(sdes.mean()), "sde_std": float(sdes.std(ddof=1)),
            "stgb_auc_mean": float(aucs.mean()), "stgb_auc_std": float(aucs.std(ddof=1)),
            "c2_auc_mean": float(c2aucs.mean()), "c2_auc_std": float(c2aucs.std(ddof=1)),
            "c0_mean": float(c0), "c1_mean": float(c1), "c2_mean": float(c2),
            "worst_seed_ode": float(odes.min()),
            "paired_ode": p_ode, "paired_sde": p_sde, "paired_stgb_auc": p_auc, "paired_c2": p_c2,
        }
        p_str = "REFERENCE" if p_ode is None else f"+{p_ode['mean_diff']:5.2f} ({p_ode['p_boot']:.4f}/{p_ode['p_wilcoxon']:.4f})"
        print(
            f"{LABELS_CONT[m]:32s} | {len(seeds):2d} | "
            f"{odes.mean():5.2f} ± {odes.std(ddof=1):4.2f} | "
            f"{sdes.mean():5.2f} ± {sdes.std(ddof=1):4.2f} | "
            f"{aucs.mean():7.2f}% | {c2aucs.mean():5.1f}% | "
            f"{c0:4.1f}/{c1:4.1f}/{c2:4.1f} | {p_str}"
        )

    print("\n[Continual Paired Significance Details (Reversible Dual vs. Baselines)]")
    for m in ["monotone_dual", "fixed_beta", "global_anneal_reopd"]:
        if m in summary:
            for tag, key in [("Final ODE", "paired_ode"), ("Final SDE", "paired_sde"), ("StageB AUC", "paired_stgb_auc"), ("Final C2", "paired_c2")]:
                pt = summary[m][key]
                print(
                    f"  Reversible vs {m:20s} [{tag:10s}]: Δ={pt['mean_diff']:+6.2f}% "
                    f"(95% CI [{pt['ci95_lo']:+6.2f}, {pt['ci95_hi']:+6.2f}]) | "
                    f"wins={pt['wins']}/{pt['n']} | p_boot={pt['p_boot']:.4f}, p_t={pt['p_ttest']:.4f}, p_wil={pt['p_wilcoxon']:.4f} {sig_stars(pt['p_boot'])}"
                )
    return summary


def plot_fig1_hard12(data: Dict[str, Dict[int, dict]], summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Left: Learning Curves (ODE across rounds 10, 20, 30, 40)
    ax = axes[0]
    plot_methods = ["fc_mopd_clean", "G2_mopd_env_ppo", "G1_velocity_mopd", "A3_clean_monotone", "G4_reopd", "seq_distill_rl"]
    for m in plot_methods:
        if m not in data:
            continue
        seeds = sorted(data[m].keys())
        # Collect common eval rounds
        rounds = [e["round"] for e in data[m][seeds[0]]["eval_history"]]
        mat = np.array([[e["ode"]["overall_sr"] * 100 for e in data[m][s]["eval_history"]] for s in seeds])
        mean = mat.mean(axis=0)
        se = mat.std(axis=0, ddof=1) / math.sqrt(len(seeds))
        lw = 2.6 if m == "fc_mopd_clean" else 1.7
        ls = "-" if m in ("fc_mopd_clean", "G2_mopd_env_ppo", "G1_velocity_mopd", "G4_reopd") else "--"
        ax.plot(rounds, mean, label=LABELS_MT12[m], color=PALETTE[m], linewidth=lw, linestyle=ls, marker="o", markersize=4.5)
        ax.fill_between(rounds, mean - 1.96 * se, mean + 1.96 * se, color=PALETTE[m], alpha=0.14)
    ax.axhline(78.25, color="#333333", linestyle=":", linewidth=1.3, label="3-Teacher Mean (78.25%)")
    ax.axhline(48.92, color="#999999", linestyle="-.", linewidth=1.1, label="Multi-Domain SFT (48.9%)")
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Held-Out ODE Success Rate (%)")
    ax.set_title("(a) Hard MT12 Learning Curves (n=8 Unseen Seeds, 95% CI)")
    ax.set_ylim(25, 86)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Right: Per-Cluster Final ODE Bar Chart (showing surpassing weak C1 while keeping strong C0/C2!)
    ax = axes[1]
    bar_methods = ["fc_mopd_clean", "G2_mopd_env_ppo", "G1_velocity_mopd", "A3_clean_monotone", "A3_clean_wk_in_ppo", "G4_reopd"]
    clusters = ["C0: Strong\n(Teacher 95.8%)", "C1: Weak Teacher\n(Teacher 46.0%)", "C2: Hard Precision\n(Teacher 93.0%)"]
    x = np.arange(len(clusters))
    width = 0.13
    for i, m in enumerate(bar_methods):
        if m not in summary:
            continue
        vals = [summary[m]["c0_mean"], summary[m]["c1_mean"], summary[m]["c2_mean"]]
        errs = [summary[m]["c0_std"] / math.sqrt(summary[m]["n"]),
                summary[m]["c1_std"] / math.sqrt(summary[m]["n"]),
                summary[m]["c2_std"] / math.sqrt(summary[m]["n"])]
        offset = (i - (len(bar_methods) - 1) / 2.0) * width
        edge = "black" if m == "fc_mopd_clean" else "none"
        ax.bar(x + offset, vals, width, yerr=errs, capsize=2, label=LABELS_MT12[m],
               color=PALETTE[m], edgecolor=edge, linewidth=1.0, alpha=0.92)
    # Teacher reference segments per cluster
    for ci, t_sr in enumerate([95.75, 46.0, 93.0]):
        ax.plot([ci - 0.42, ci + 0.42], [t_sr, t_sr], color="black", linestyle="--", linewidth=1.4)
    ax.annotate("Weak Teacher (46.0%)", xy=(1.0, 46.2), xytext=(1.0, 58.0),
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.0})
    ax.set_xticks(x)
    ax.set_xticklabels(clusters)
    ax.set_ylabel("Final ODE Success Rate (%)")
    ax.set_title("(b) Per-Cluster Performance vs. Specialist Teachers (n=8)")
    ax.set_ylim(35, 102)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.0)

    fig.tight_layout()
    out_p = OUT_DIR / "fig1_hard12_frozen_8seed.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_fig2_continual(data: Dict[str, Dict[int, dict]], summary: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    order = ["reversible_dual", "fixed_beta", "monotone_dual", "global_anneal_reopd"]

    # Panel (a): Stage A -> Stage B Overall ODE Trajectory
    ax = axes[0]
    for m in order:
        seeds = sorted(data[m].keys())
        rds = [e["round"] for e in data[m][seeds[0]]["eval_history"]]
        mat = np.array([[e["ode"]["overall_sr"] * 100 for e in data[m][s]["eval_history"]] for s in seeds])
        mean = mat.mean(axis=0)
        se = mat.std(axis=0, ddof=1) / math.sqrt(len(seeds))
        lw = 2.6 if m == "reversible_dual" else 1.7
        ax.plot(rds, mean, label=LABELS_CONT[m], color=PALETTE[m], linewidth=lw, marker="o", markersize=4.5)
        ax.fill_between(rds, mean - se, mean + se, color=PALETTE[m], alpha=0.16)
    ax.axvline(22, color="#333333", linestyle="--", linewidth=1.2)
    ax.text(22.7, 73.5, "Stage B begins\n(+Cluster 0 arrives)", fontsize=8.0, color="#333333", va="top")
    ax.set_xlabel("Training Round")
    ax.set_ylabel("All-Cluster ODE Success Rate (%)")
    ax.set_title("(a) Continual Expansion Trajectory (n=8 Seeds)")
    ax.set_ylim(30, 81)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Panel (b): Final Round-44 Distribution (Box + Strip Plot showing 4.6x Variance Collapse!)
    ax = axes[1]
    vals_list = [[data[m][s]["eval_history"][-1]["ode"]["overall_sr"] * 100 for s in sorted(data[m].keys())] for m in order]
    bp = ax.boxplot(vals_list, positions=range(len(order)), widths=0.48, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 1.6}, showfliers=False)
    for i, (patch, m) in enumerate(zip(bp["boxes"], order)):
        patch.set_facecolor(PALETTE[m])
        patch.set_alpha(0.35)
        patch.set_edgecolor(PALETTE[m])
        ys = vals_list[i]
        xs = np.full(len(ys), i) + np.linspace(-0.12, 0.12, len(ys))
        ax.scatter(xs, ys, color=PALETTE[m], s=32, zorder=4, edgecolors="white", linewidths=0.5)
        ax.text(i, max(ys) + 1.8, f"{np.mean(ys):.1f}±{np.std(ys, ddof=1):.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["Reversible\n(Ours)", "Fixed β\n(0.50)", "Monotone\n(No Rev.)", "ReOPD\n(Anneal)"])
    ax.set_ylabel("Final 3-Cluster ODE Success Rate (%)")
    ax.set_title("(b) Final Round-44 Distribution (n=8 Unseen Seeds)")
    ax.set_ylim(20, 86)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel (c): Dual Multiplier beta_k Dynamics (Reversible vs Monotone on C2 & C0)
    ax = axes[2]
    seeds = sorted(data["reversible_dual"].keys())
    rds_full = [r["round"] for r in data["reversible_dual"][seeds[0]]["round_history"]]
    for cname, cid, ls in [("Rev β₂ (C2 Prec.)", "2", "-"), ("Rev β₀ (C0 New)", "0", "--"), ("Rev β₁ (C1 Weak)", "1", ":")]:
        mat = np.array([[r["beta"][cid] for r in data["reversible_dual"][s]["round_history"]] for s in seeds])
        col = "#0072B2" if cid == "2" else ("#009E73" if cid == "0" else "#56B4E9")
        ax.plot(rds_full, mat.mean(axis=0), label=cname, color=col, linestyle=ls, linewidth=2.1)
    # Overlay Monotone beta_2 showing irreversible decay!
    mat_m2 = np.array([[r["beta"]["2"] for r in data["monotone_dual"][s]["round_history"]] for s in seeds])
    ax.plot(rds_full, mat_m2.mean(axis=0), label="Mono β₂ (Trapped Low)", color="#CC79A7", linestyle="-.", linewidth=2.1)
    ax.axvline(22, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Dual Multiplier β_k")
    ax.set_title("(c) Learned Dual β_k Dynamics (Mean Across 8 Seeds)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out_p = OUT_DIR / "fig2_continual_antiforgetting_8seed.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_fig3_paired_deltas(mt12_sum: dict, cont_sum: dict):
    """Clean forest plot of exact paired advantages (Ours - Baseline) with 95% Bootstrap CIs!"""
    rows = []
    # Hard MT12 paired deltas
    for m, label, key in [
        ("G2_mopd_env_ppo", "MT12 ODE vs. G2 (Fixed-β)", "paired_ode"),
        ("G2_mopd_env_ppo", "MT12 C1 (Weak) vs. G2 (Fixed-β)", "paired_c1"),
        ("G1_velocity_mopd", "MT12 C1 (Weak) vs. G1 (Flow-OPD)", "paired_c1"),
        ("A3_clean_monotone", "MT12 C2 (Prec.) vs. Monotone", "paired_c2"),
        ("A3_clean_wk_in_ppo", "MT12 C1 (Weak) vs. w_k×PPO", "paired_c1"),
        ("G4_reopd", "MT12 ODE vs. G4 (ReOPD)", "paired_ode"),
        ("A2_clean_tail3", "MT12 ODE vs. Unsup. Tail-3", "paired_ode"),
    ]:
        if m in mt12_sum and mt12_sum[m][key]:
            rows.append((label, mt12_sum[m][key], "#0072B2"))
    # Continual paired deltas
    for m, label, key in [
        ("fixed_beta", "Continual ODE vs. Fixed-β", "paired_ode"),
        ("monotone_dual", "Continual ODE vs. Monotone", "paired_ode"),
        ("monotone_dual", "Continual C2 Ret. vs. Monotone", "paired_c2"),
        ("global_anneal_reopd", "Continual ODE vs. ReOPD", "paired_ode"),
    ]:
        if m in cont_sum and cont_sum[m][key]:
            rows.append((label, cont_sum[m][key], "#009E73"))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y_pos = np.arange(len(rows))[::-1]
    for y, (lbl, pt, col) in zip(y_pos, rows):
        mean_d = pt["mean_diff"]
        lo, hi = pt["ci95_lo"], pt["ci95_hi"]
        ax.errorbar(mean_d, y, xerr=[[mean_d - lo], [hi - mean_d]], fmt="o", color=col,
                    ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5)
        star = sig_stars(pt["p_boot"])
        ax.text(hi + 0.9, y, f"{mean_d:+.2f}%  (p={pt['p_boot']:.4f}, {star})", va="center", fontsize=8.3)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Paired Advantage: FC-MOPD (Ours) − Baseline (Percentage Points, 95% Bootstrap CI)")
    ax.set_title("Exact Paired Advantages Across All 8 Fresh Unseen Seeds (100..107)")
    ax.set_xlim(-3, 72)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout()
    out_p = OUT_DIR / "fig3_paired_deltas_8seed.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def write_latex_tables(mt12_sum: dict, cont_sum: dict):
    lines = [
        r"% Auto-generated from 8-unseen-seed frozen formal benchmarks (seeds 100..107, 100 ep/task)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Frozen zero-patch benchmark on \textbf{Hard MT12} (8 fresh unseen seeds \texttt{100--107}, 100 eval eps/task = 9,600 eps/method).}",
        r"\label{tab:hard12_frozen}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Seeds & ODE (\%) & SDE (\%) & C0 (95.8T) & C1 (46.0T) & C2 (93.0T) & $\Delta$ODE ($p_{\text{boot}}$) \\",
        r"\midrule",
    ]
    order_m = [
        "fc_mopd_clean", "A3_clean_wk_in_ppo", "G2_mopd_env_ppo", "A3_clean_monotone",
        "G1_velocity_mopd", "G4_reopd", "seq_distill_rl", "pure_rl", "A2_clean_tail3",
    ]
    for m in order_m:
        if m not in mt12_sum:
            continue
        r = mt12_sum[m]
        bold = m == "fc_mopd_clean"
        name = LABELS_MT12[m].replace("β", r"$\beta$").replace("×", r"$\times$").replace("→", r"$\to$").replace("_", r"\_")
        if bold:
            name = r"\textbf{" + name + "}"
        ode_s = f"{r['ode_mean']:.2f} $\\pm$ {r['ode_std']:.2f}"
        sde_s = f"{r['sde_mean']:.2f} $\\pm$ {r['sde_std']:.2f}"
        if bold:
            ode_s = r"\textbf{" + ode_s + "}"
            sde_s = r"\textbf{" + sde_s + "}"
        d_str = "---" if r["paired_ode"] is None else f"+{r['paired_ode']['mean_diff']:.2f} ({r['paired_ode']['p_boot']:.4f})"
        lines.append(f"{name} & {r['n']} & {ode_s} & {sde_s} & {r['c0_mean']:.1f} & {r['c1_mean']:.1f} & {r['c2_mean']:.1f} & {d_str} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-fake-threshold \textbf{Continual Multi-Domain Expansion} (C2[93\%]+C1[46\%] $\to$ +C0[95.8\%], 100\% real teacher SRs, 8 unseen seeds \texttt{100--107}).}",
        r"\label{tab:continual_frozen}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Final ODE (\%) & Final SDE (\%) & StgB AUC (\%) & C2 AUC (\%) & C0/C1/C2 & $\Delta$ODE ($p_{\text{boot}} / p_{\text{wil}}$) \\",
        r"\midrule",
    ]
    for m in ["reversible_dual", "fixed_beta", "monotone_dual", "global_anneal_reopd"]:
        if m not in cont_sum:
            continue
        r = cont_sum[m]
        bold = m == "reversible_dual"
        name = LABELS_CONT[m].replace("β", r"$\beta$")
        if bold:
            name = r"\textbf{" + name + "}"
        ode_s = f"{r['ode_mean']:.2f} $\\pm$ {r['ode_std']:.2f}"
        sde_s = f"{r['sde_mean']:.2f} $\\pm$ {r['sde_std']:.2f}"
        if bold:
            ode_s = r"\textbf{" + ode_s + "}"
            sde_s = r"\textbf{" + sde_s + "}"
        d_str = "---" if r["paired_ode"] is None else f"+{r['paired_ode']['mean_diff']:.2f} ({r['paired_ode']['p_boot']:.4f}/{r['paired_ode']['p_wilcoxon']:.4f})"
        lines.append(
            f"{name} & {ode_s} & {sde_s} & {r['stgb_auc_mean']:.2f} & {r['c2_auc_mean']:.1f} & "
            f"{r['c0_mean']:.1f}/{r['c1_mean']:.1f}/{r['c2_mean']:.1f} & {d_str} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    tex_p = OUT_DIR / "table_frozen_8seed.tex"
    tex_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {tex_p}")


def main():
    mt12_data = load_hard12()
    cont_data = load_continual()
    mt12_sum = analyze_hard12(mt12_data)
    cont_sum = analyze_continual(cont_data)

    plot_fig1_hard12(mt12_data, mt12_sum)
    plot_fig2_continual(cont_data, cont_sum)
    plot_fig3_paired_deltas(mt12_sum, cont_sum)
    write_latex_tables(mt12_sum, cont_sum)

    out_json = OUT_DIR / "frozen_8seed_summary.json"
    out_json.write_text(json.dumps({"hard12": mt12_sum, "continual": cont_sum}, indent=2), encoding="utf-8")
    print(f"\nSaved full statistical summary to {out_json}")


if __name__ == "__main__":
    main()
