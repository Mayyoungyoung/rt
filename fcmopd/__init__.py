"""FC-MOPD: Future-Credited Constrained Multi-Teacher On-Policy Flow Distillation."""

from .flow_sde import (
    FlowScheduleConfig,
    get_timesteps,
    step_transition_params,
    sample_sde_trajectory,
    evaluate_sde_trajectory,
    analytic_step_kl,
    terminal_det_mse,
)
from .credit_assignment import (
    TrajectoryBatch,
    compute_two_level_advantages,
)
from .dual_constraint import (
    ClusterDualController,
    BetaBinomialTracker,
    DualConstraintConfig,
)
from .losses import (
    FCMOPDLossConfig,
    compute_fcmopd_loss,
)

__all__ = [
    "FlowScheduleConfig",
    "get_timesteps",
    "step_transition_params",
    "sample_sde_trajectory",
    "evaluate_sde_trajectory",
    "analytic_step_kl",
    "terminal_det_mse",
    "TrajectoryBatch",
    "compute_two_level_advantages",
    "ClusterDualController",
    "BetaBinomialTracker",
    "DualConstraintConfig",
    "FCMOPDLossConfig",
    "compute_fcmopd_loss",
]
