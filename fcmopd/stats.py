"""Rigorous statistical evaluation utilities for multi-seed RL / VLA benchmarks.

Provides:
  - Wilson score confidence intervals for per-task / aggregate success rates.
  - Multi-seed mean +/- std reporting.
  - Paired Bootstrap hypothesis test (two-sided & one-sided p-value + 95% CI on delta).
  - Exact / asymptotic Wilcoxon signed-rank test across tasks or seeds.
  - Task-level win/tie/loss breakdown vs. teachers and competing baselines (ReOPD / G2).
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np


def wilson_ci(successes: int, trials: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Return (rate, lower, upper) Wilson score confidence interval."""
    if trials <= 0:
        return 0.0, 0.0, 0.0
    p = float(successes) / float(trials)
    denom = 1.0 + (z * z) / trials
    center = (p + (z * z) / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / trials + (z * z) / (4.0 * trials * trials))
    return p, max(0.0, center - half), min(1.0, center + half)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap test for mean(A) - mean(B).

    Returns:
        diff_mean: mean(A - B)
        ci_low, ci_high: 95% bootstrap percentile CI for diff
        p_one_sided: P(mean(A - B) <= 0) under null shift / bootstrap distribution
        p_two_sided: two-sided p-value testing H0: E[A - B] = 0
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of identical shape.")

    diff = a - b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    # Studentized / centered null bootstrap for accurate two-sided p-value
    centered = diff - obs
    null_means = centered[idx].mean(axis=1)
    p_two = float((np.abs(null_means) >= abs(obs) - 1e-12).mean())
    p_one = float((null_means >= obs - 1e-12).mean())
    return {
        "diff_mean": obs,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_one_sided": p_one,
        "p_two_sided": p_two,
    }


def wilcoxon_signed_rank_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test (uses scipy if available, else normal approx)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size == 0:
        return {"stat": 0.0, "p_two_sided": 1.0, "n_nonzero": 0}
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        return {
            "stat": float(res.statistic),
            "p_two_sided": float(res.pvalue),
            "n_nonzero": int(nz.size),
        }
    except Exception:
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_plus = float(ranks[nz > 0].sum())
        n = float(nz.size)
        mu = n * (n + 1.0) / 4.0
        sigma = math.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0)
        z = (w_plus - mu) / max(sigma, 1e-12)
        p_two = math.erfc(abs(z) / math.sqrt(2.0))
        return {"stat": w_plus, "p_two_sided": float(p_two), "n_nonzero": int(nz.size)}


def summarize_vs_teacher(
    student_task_sr: Dict[str, float],
    teacher_task_sr: Dict[str, float],
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Summarize task-level surpass/match/below counts and paired stats."""
    tasks = sorted(set(student_task_sr.keys()) & set(teacher_task_sr.keys()))
    s_vals = [float(student_task_sr[t]) for t in tasks]
    t_vals = [float(teacher_task_sr[t]) for t in tasks]
    wins = sum(1 for s, t in zip(s_vals, t_vals) if s > t + tol)
    ties = sum(1 for s, t in zip(s_vals, t_vals) if abs(s - t) <= tol)
    losses = len(tasks) - wins - ties
    boot = paired_bootstrap_test(s_vals, t_vals)
    wilc = wilcoxon_signed_rank_test(s_vals, t_vals)
    return {
        "n_tasks": len(tasks),
        "student_mean_sr": float(np.mean(s_vals)),
        "teacher_mean_sr": float(np.mean(t_vals)),
        "delta_sr": float(np.mean(s_vals) - np.mean(t_vals)),
        "surpass_count": wins,
        "tie_count": ties,
        "below_count": losses,
        "surpass_frac": wins / float(max(len(tasks), 1)),
        "bootstrap_p_two_sided": boot["p_two_sided"],
        "bootstrap_ci_low": boot["ci_low"],
        "bootstrap_ci_high": boot["ci_high"],
        "wilcoxon_p_two_sided": wilc["p_two_sided"],
    }
