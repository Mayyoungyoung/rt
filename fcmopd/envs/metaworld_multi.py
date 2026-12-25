"""Multi-Domain MetaWorld v3 Environment Suite for FC-MOPD Experiments.

Defines 3 heterogeneous manipulation clusters (4 tasks each = 12 tasks total)
designed to mirror multi-domain VLA consolidation (LIBERO / MT50 / CALVIN):
  - Cluster 0 (Domain A - Fast/High-SR Reaching & Articulated):
      reach-v3, button-press-topdown-v3, door-open-v3, window-open-v3
  - Cluster 1 (Domain B - Medium/Sub-optimal Teacher, Room to Surpass!):
      drawer-close-v3, faucet-open-v3, coffee-button-v3, handle-press-v3
  - Cluster 2 (Domain C - Hard/Long-Horizon Precision Manipulation):
      drawer-open-v3, push-v3, pick-place-v3, peg-insert-side-v3

CRITICAL RL DESIGN SAFEGUARDS:
  1. Explicit separation of `terminated` (true task success!) vs `truncated`
     (episode reached max_episode_steps time limit) — essential for verifying
     timeout bootstrapping prevents future-KL reward hacking!
  2. Uses `gym.make("Meta-World/MT1", env_name=...)` so instantiation is <0.2s
     (vs ~50s for full MT50 construction) while sharing identical MuJoCo physics
     and official `Sawyer*V3Policy` scripted experts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import metaworld
import metaworld.policies as mw_policies
import numpy as np

if not getattr(metaworld, "_fcmopd_registered", False):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Overriding environment.*")
        if hasattr(metaworld, "register_mw_envs"):
            metaworld.register_mw_envs()
    metaworld._fcmopd_registered = True


CLUSTER_TASKS: Dict[int, List[str]] = {
    0: [
        "reach-v3",
        "button-press-topdown-v3",
        "door-open-v3",
        "window-open-v3",
    ],
    1: [
        "drawer-close-v3",
        "faucet-open-v3",
        "coffee-button-v3",
        "handle-press-v3",
    ],
    2: [
        "drawer-open-v3",
        "push-v3",
        "pick-place-v3",
        "peg-insert-side-v3",
    ],
}

CLUSTER_NAMES: Dict[int, str] = {
    0: "DomainA_Articulated",
    1: "DomainB_SuboptTeacher",
    2: "DomainC_HardPrecision",
}

POLICY_CLASS_MAP: Dict[str, str] = {
    "reach-v3": "SawyerReachV3Policy",
    "button-press-topdown-v3": "SawyerButtonPressTopdownV3Policy",
    "door-open-v3": "SawyerDoorOpenV3Policy",
    "window-open-v3": "SawyerWindowOpenV3Policy",
    "drawer-close-v3": "SawyerDrawerCloseV3Policy",
    "faucet-open-v3": "SawyerFaucetOpenV3Policy",
    "coffee-button-v3": "SawyerCoffeeButtonV3Policy",
    "handle-press-v3": "SawyerHandlePressV3Policy",
    "drawer-open-v3": "SawyerDrawerOpenV3Policy",
    "push-v3": "SawyerPushV3Policy",
    "pick-place-v3": "SawyerPickPlaceV3Policy",
    "peg-insert-side-v3": "SawyerPegInsertionSideV3Policy",
}

ALL_TASKS: List[str] = [t for c in sorted(CLUSTER_TASKS.keys()) for t in CLUSTER_TASKS[c]]
TASK_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ALL_TASKS)}
TASK_TO_CLUSTER: Dict[str, int] = {
    name: cid for cid, names in CLUSTER_TASKS.items() for name in names
}


def get_scripted_policy(task_name: str):
    cls_name = POLICY_CLASS_MAP[task_name]
    return getattr(mw_policies, cls_name)()


def make_metaworld_env(
    task_name: str,
    seed: Optional[int] = None,
    render_mode: Optional[str] = None,
    max_episode_steps: int = 200,
) -> gym.Env:
    """Create a fast single-task MetaWorld v3 env with clean reset/step semantics."""
    kwargs = {"env_name": task_name, "disable_env_checker": True}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
        kwargs["camera_id"] = 2
    env = gym.make("Meta-World/MT1", **kwargs)
    if render_mode is not None:
        # Align camera position with RLinf Pi0.5 MetaWorld SFT convention
        base = env.unwrapped
        if hasattr(base, "model") and base.model.cam_pos.shape[0] > 2:
            base.model.cam_pos[2] = [0.75, 0.075, 0.7]
    if seed is not None:
        env.reset(seed=seed)
    return env


@dataclass
class ChunkStepResult:
    next_obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    success: bool
    steps_executed: int


class ActionChunkEnvWrapper:
    """Executes an action chunk of length H (e.g. 5) per policy decision step.

    Reward design (realistic sparse+success-terminated robotics setting):
      - `terminated = True` immediately upon achieving task success (`info["success"] > 0`),
        giving terminal reward `r_env = 1.0`.
      - If max_episode_steps is reached without success, `truncated = True`, `terminated = False`,
        `r_env = 0.0` (so value bootstrapping MUST occur at timeout!).
      - Optionally adds a tiny dense shaping bonus if requested (default 0.0 = pure sparse 0/1).
    """

    def __init__(
        self,
        task_name: str,
        action_horizon: int = 5,
        max_episode_steps: int = 200,
        dense_reward_scale: float = 0.0,
        terminate_on_success: bool = True,
    ):
        self.task_name = task_name
        self.task_id = TASK_TO_ID[task_name]
        self.cluster_id = TASK_TO_CLUSTER[task_name]
        self.action_horizon = action_horizon
        self.max_episode_steps = max_episode_steps
        self.dense_reward_scale = dense_reward_scale
        self.terminate_on_success = terminate_on_success
        self.env = make_metaworld_env(task_name)
        self.elapsed = 0
        self.succeeded = False

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        obs, _ = self.env.reset(seed=seed)
        self.elapsed = 0
        self.succeeded = False
        return np.asarray(obs, dtype=np.float32)

    def step_chunk(self, action_chunk: np.ndarray) -> ChunkStepResult:
        """Execute up to H actions [H, 4] in the simulator."""
        H = min(len(action_chunk), self.action_horizon)
        dense_sum = 0.0
        steps_exec = 0
        obs = None
        for h in range(H):
            act = np.clip(action_chunk[h], -1.0, 1.0).astype(np.float32)
            obs, r_dense, _, _, info = self.env.step(act)
            self.elapsed += 1
            steps_exec += 1
            dense_sum += float(r_dense)
            if float(info.get("success", 0.0)) > 0.5:
                self.succeeded = True
                if self.terminate_on_success:
                    break
            if self.elapsed >= self.max_episode_steps:
                break

        obs_arr = np.asarray(obs, dtype=np.float32)
        terminated = bool(self.succeeded and self.terminate_on_success)
        truncated = bool((not terminated) and (self.elapsed >= self.max_episode_steps))
        sparse_r = 1.0 if self.succeeded else 0.0
        reward = sparse_r + self.dense_reward_scale * dense_sum
        return ChunkStepResult(
            next_obs=obs_arr,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            success=self.succeeded,
            steps_executed=steps_exec,
        )

    def close(self):
        self.env.close()
