"""Dual Constrained Multi-Teacher Optimization with Bidirectional Reversible Beta.

Secondary contribution of FC-MOPD:
Formulates multi-domain consolidation + surpassing teachers as a constrained optimization:
    max_theta  E[sum_t gamma^t r_t^env]
    s.t.       E_{d_k}[KL_k(theta)] <= delta_k,   for each domain/task cluster k in K.

Key features:
  1. Cluster-level (domain / semantic cluster) tracking via discounted Beta-Binomial
     posterior for statistically stable success-rate estimation under small rollout budgets.
  2. Bidirectional KL budget delta_k scheduling:
       - RELAX (delta_k up -> beta_k down): When student posterior lower bound approaches
         or matches teacher SR_T^k, expand delta_k so RL can push student beyond teacher.
       - TIGHTEN (delta_k down -> beta_k RISES!): When student regresses / forgets relative
         to its peak or teacher threshold, contract delta_k so dual ascent actively pulls
         beta_k BACK UP and prevents catastrophic forgetting across domains.
  3. Complete decoupling of rollout allocation weights w_k from PPO loss:
       - w_k = max(w_min, norm(max(0, SR_T^k - SR_S^k))) ONLY allocates rollout episodes,
         with a hard floor w_min > 0 so matched domains keep receiving RL exploration samples.
       - PPO loss NEVER multiplies by w_k; the teacher-vs-reward trade-off is governed
         solely by the dual multiplier beta_k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple


DualMode = Literal[
    "dual_bidirectional",  # Full FC-MOPD: reversible delta_k + dual log-beta update
    "dual_monotone",       # Ablation A3: delta_k can only increase (beta_k cannot recover)
    "global_anneal",       # ReOPD-style global schedule decaying beta -> 0
    "fixed",               # Constant beta across all clusters and rounds
]


@dataclass
class DualConstraintConfig:
    mode: DualMode = "dual_bidirectional"
    beta_init: float = 0.5
    beta_min: float = 0.01
    beta_max: float = 10.0
    alpha_beta: float = 0.25         # Dual step size on log(beta_k)
    # KL budget bounds (calibrated in Stage 0 or from initial round KL)
    delta_init: float = 0.5
    delta_min: float = 0.05
    delta_max: float = 8.0
    # Bidirectional delta adjustment rates
    relax_rate: float = 1.25         # Multiplier when matching teacher
    tighten_rate: float = 0.70       # Multiplier when regressing
    lagging_decay: float = 0.95      # Optional gentle decay while lagging (1.0 = hold feasible target!)
    hold_beta_floor_when_lagging: bool = False  # Prevent beta_k collapsing below beta_init before matching teacher!
    match_margin: float = 0.05       # Posterior LCB >= SR_T - match_margin -> relax
    regress_drop: float = 0.08       # Posterior UCB < peak_mean - regress_drop -> tighten
    # Discounted Beta-Binomial posterior (exponential forgetting keeps recent rounds fresh)
    posterior_prior_alpha: float = 1.0
    posterior_prior_beta: float = 1.0
    posterior_decay: float = 0.85    # Effective window ~ 1/(1-0.85) ~ 6.7 rounds
    ci_z: float = 1.645              # 90% one-sided / ~90% interval normal approx on Beta
    # Decoupled sampling weight allocation with hard floor
    w_min: float = 0.15
    sampling_temp: float = 1.0
    # For global_anneal baseline
    total_rounds: int = 50
    anneal_end_beta: float = 0.0


@dataclass
class BetaBinomialTracker:
    """Discounted Beta-Binomial posterior tracker for cluster success rate."""

    alpha: float = 1.0
    beta: float = 1.0
    decay: float = 0.85
    peak_mean: float = 0.0
    last_round_sr: float = 0.0
    total_episodes: int = 0
    history_sr: List[float] = field(default_factory=list)

    def update(self, successes: Sequence[float]) -> Tuple[float, float, float]:
        """Update posterior with a round of episode binary outcomes in [0, 1]."""
        n = len(successes)
        if n == 0:
            return self.mean, self.lcb(), self.ucb()
        s = float(sum(successes))
        f = float(n) - s
        self.last_round_sr = s / float(n)
        self.total_episodes += n
        self.history_sr.append(self.last_round_sr)

        # Keep weakly informative prior floor (1.0) while decaying old pseudo-counts
        self.alpha = 1.0 + self.decay * (self.alpha - 1.0) + s
        self.beta = 1.0 + self.decay * (self.beta - 1.0) + f
        if self.mean > self.peak_mean and self.total_episodes >= 8:
            self.peak_mean = self.mean
        return self.mean, self.lcb(), self.ucb()

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def std(self) -> float:
        ab = self.alpha + self.beta
        return math.sqrt((self.alpha * self.beta) / (ab * ab * (ab + 1.0)))

    def lcb(self, z: float = 1.645) -> float:
        return max(0.0, self.mean - z * self.std)

    def ucb(self, z: float = 1.645) -> float:
        return min(1.0, self.mean + z * self.std)


class ClusterDualController:
    """Manages cluster-level (beta_k, delta_k, w_k) with bidirectional dual control."""

    def __init__(
        self,
        cluster_ids: Sequence[int],
        teacher_sr: Dict[int, float],
        cfg: DualConstraintConfig,
    ):
        self.cfg = cfg
        self.cluster_ids = [int(k) for k in cluster_ids]
        self.teacher_sr = {int(k): float(teacher_sr[k]) for k in self.cluster_ids}
        self.beta: Dict[int, float] = {k: float(cfg.beta_init) for k in self.cluster_ids}
        self.delta: Dict[int, float] = {k: float(cfg.delta_init) for k in self.cluster_ids}
        self.trackers: Dict[int, BetaBinomialTracker] = {
            k: BetaBinomialTracker(
                alpha=cfg.posterior_prior_alpha,
                beta=cfg.posterior_prior_beta,
                decay=cfg.posterior_decay,
            )
            for k in self.cluster_ids
        }
        # Uniform initial sampling weights
        n_k = max(len(self.cluster_ids), 1)
        self.weights: Dict[int, float] = {k: 1.0 / n_k for k in self.cluster_ids}
        self.history: List[Dict[str, object]] = []

    def calibrate_initial_delta(self, mean_kl_by_cluster: Dict[int, float], factor: float = 1.0) -> None:
        """Optional round-0 calibration of delta_k to match empirical initial KL scale."""
        for k in self.cluster_ids:
            if k in mean_kl_by_cluster and mean_kl_by_cluster[k] > 0:
                val = float(mean_kl_by_cluster[k]) * float(factor)
                self.delta[k] = min(max(val, self.cfg.delta_min), self.cfg.delta_max)

    def allocate_episodes(self, total_budget: int) -> Dict[int, int]:
        """Allocate integer episode counts across clusters using decoupled weights w_k."""
        n_k = len(self.cluster_ids)
        if total_budget < n_k:
            raise ValueError(f"total_budget ({total_budget}) must be >= num_clusters ({n_k}).")

        # Ensure every cluster gets at least 1 episode and respects w_min floor
        raw = {k: self.weights[k] * total_budget for k in self.cluster_ids}
        counts = {k: max(1, int(math.floor(raw[k]))) for k in self.cluster_ids}
        rem = total_budget - sum(counts.values())
        if rem > 0:
            order = sorted(self.cluster_ids, key=lambda k: raw[k] - counts[k], reverse=True)
            for k in order[:rem]:
                counts[k] += 1
        elif rem < 0:
            order = sorted(self.cluster_ids, key=lambda k: counts[k], reverse=True)
            for k in order:
                while rem < 0 and counts[k] > 1:
                    counts[k] -= 1
                    rem += 1
        return counts

    def step(
        self,
        round_idx: int,
        successes_by_cluster: Dict[int, Sequence[float]],
        mean_kl_by_cluster: Dict[int, float],
    ) -> Dict[str, Dict[int, float]]:
        """Update posteriors, bidirectional KL budgets delta_k, dual beta_k, and w_k."""
        cfg = self.cfg
        events: Dict[int, str] = {}

        # 1. Update Beta-Binomial posteriors
        for k in self.cluster_ids:
            if k in successes_by_cluster:
                self.trackers[k].update(successes_by_cluster[k])

        # 2. Update delta_k and beta_k according to selected mode
        if cfg.mode == "fixed":
            for k in self.cluster_ids:
                events[k] = "fixed"
        elif cfg.mode == "global_anneal":
            frac = min(1.0, float(round_idx + 1) / float(max(cfg.total_rounds, 1)))
            beta_now = cfg.beta_init * (1.0 - frac) + cfg.anneal_end_beta * frac
            for k in self.cluster_ids:
                self.beta[k] = max(0.0, beta_now)
                events[k] = "anneal"
        elif cfg.mode in ("dual_bidirectional", "dual_monotone"):
            for k in self.cluster_ids:
                tr = self.trackers[k]
                sr_t = self.teacher_sr[k]
                lcb = tr.lcb(cfg.ci_z)
                ucb = tr.ucb(cfg.ci_z)

                # Teacher-dominance-aware posterior bidirectional control:
                #   1. Only tighten toward teacher k if smoothed posterior UCB genuinely
                #      regresses below peak AND teacher k is actually strong enough to rescue
                #      the student (sr_t >= tr.mean - 0.03); never drag a student back down
                #      to a weaker sub-optimal teacher!
                #   2. Relax budget delta_k (letting beta_k -> beta_min) once posterior
                #      matches/exceeds teacher k so online RL can leap beyond teacher k.
                #   3. While student still lags behind teacher k (tr.mean < sr_t - margin),
                #      keep delta_k tight (contract slowly toward delta_min) so teacher
                #      distillation remains strong until student catches up.
                teacher_can_help = (sr_t >= tr.mean + 0.08) or (sr_t >= max(tr.mean + 0.04, tr.peak_mean - 0.05))
                regressed = (
                    cfg.mode == "dual_bidirectional"
                    and teacher_can_help
                    and tr.peak_mean > 0.15
                    and tr.total_episodes >= 16
                    and (ucb < tr.peak_mean - cfg.regress_drop)
                )
                matched = (tr.mean >= sr_t - 0.02) and (lcb >= sr_t - cfg.match_margin - 0.06)
                lagging = tr.mean < (sr_t - cfg.match_margin)

                kl_k = float(mean_kl_by_cluster.get(k, self.delta[k]))
                if regressed:
                    # Immediately pull KL budget strictly below current KL so dual ascent
                    # actively drives beta_k BACK UP to rescue the forgotten domain!
                    self.delta[k] = max(cfg.delta_min, min(self.delta[k] * cfg.tighten_rate, 0.60 * max(kl_k, cfg.delta_min)))
                    events[k] = "tighten_regress"
                elif matched:
                    self.delta[k] = min(cfg.delta_max, self.delta[k] * cfg.relax_rate)
                    events[k] = "relax_matched"
                elif lagging:
                    # Keep budget anchored while still catching up to strong teacher
                    self.delta[k] = max(cfg.delta_min, self.delta[k] * cfg.lagging_decay)
                    events[k] = "hold_lagging"
                else:
                    events[k] = "hold"

                # Dual ascent / descent on log(beta_k)
                # Normalized violation keeps step size invariant across KL magnitudes
                rel_viol = (kl_k - self.delta[k]) / max(self.delta[k], 1e-4)
                rel_viol = max(-2.0, min(2.0, rel_viol))

                log_beta = math.log(max(self.beta[k], 1e-8)) + cfg.alpha_beta * rel_viol
                # If genuinely regressing below a stronger teacher, enforce crisp upward recovery
                if regressed:
                    log_beta = max(log_beta, math.log(max(self.beta[k], 1e-8)) + 1.5 * cfg.alpha_beta)
                    if cfg.hold_beta_floor_when_lagging:
                        log_beta = max(log_beta, math.log(max(0.75 * cfg.beta_init, cfg.beta_min)))
                # If lagging behind a strong teacher (not yet matched), prevent premature beta collapse
                # to beta_min (which degrades into ReOPD/Pure-RL forgetting!) while capping runaway beta
                # so teacher distillation and environment PPO work synergistically!
                if cfg.hold_beta_floor_when_lagging and lagging and not regressed:
                    log_beta = max(math.log(max(0.75 * cfg.beta_init, cfg.beta_min)),
                                   min(log_beta, math.log(min(1.40 * cfg.beta_init, cfg.beta_max))))
                # If clearly surpassing a weak teacher, allow smooth downward release
                if matched and tr.mean > sr_t + 0.02 and rel_viol >= 0.0:
                    log_beta -= 0.4 * cfg.alpha_beta
                log_beta = max(math.log(cfg.beta_min), min(math.log(cfg.beta_max), log_beta))
                new_beta = math.exp(log_beta)

                if cfg.mode == "dual_monotone":
                    # Ablation: forbid beta_k from ever increasing
                    new_beta = min(self.beta[k], new_beta)

                self.beta[k] = new_beta
        else:
            raise ValueError(f"Unknown dual mode: {cfg.mode!r}")

        # 3. Update decoupled rollout sampling weights w_k with hard floor w_min
        self._update_sampling_weights()

        snapshot = {
            "round": round_idx,
            "beta": dict(self.beta),
            "delta": dict(self.delta),
            "weights": dict(self.weights),
            "sr_mean": {k: self.trackers[k].mean for k in self.cluster_ids},
            "sr_lcb": {k: self.trackers[k].lcb(cfg.ci_z) for k in self.cluster_ids},
            "sr_last": {k: self.trackers[k].last_round_sr for k in self.cluster_ids},
            "mean_kl": {k: float(mean_kl_by_cluster.get(k, 0.0)) for k in self.cluster_ids},
            "event": events,
        }
        self.history.append(snapshot)
        return snapshot

    def _update_sampling_weights(self) -> None:
        """Compute w_k = max(w_min, norm(gap_k)) renormalized to sum to 1."""
        n_k = len(self.cluster_ids)
        if n_k == 0:
            return
        w_min = min(self.cfg.w_min, 1.0 / n_k)
        gaps = {}
        for k in self.cluster_ids:
            gap = max(0.0, self.teacher_sr[k] - self.trackers[k].mean)
            gaps[k] = gap + 1e-4
        gap_sum = sum(gaps.values())
        # Convex mix of hard floor and normalized gap proportion
        rem_mass = max(0.0, 1.0 - n_k * w_min)
        for k in self.cluster_ids:
            self.weights[k] = w_min + rem_mass * (gaps[k] / gap_sum)

    def teacher_dominance_gates(self, margin: float = 0.04, temp: float = 0.12) -> Dict[int, float]:
        """Smooth gate g_k in [0, 1] measuring whether specialist teacher k dominates student.

        g_k = 1.0 when student lags well behind teacher k (full lookahead protection),
        g_k -> 0.0 once student matches/surpasses a weak teacher (pure RL surpassing freedom).
        """
        gates: Dict[int, float] = {}
        t_safe = max(float(temp), 1e-4)
        for k in self.cluster_ids:
            gap = self.teacher_sr[k] - self.trackers[k].mean
            g = (gap + float(margin)) / t_safe
            gates[k] = max(0.0, min(1.0, g))
        return gates
