"""Multi-Domain Hard MetaWorld v3 Manipulation Suite for FC-MOPD Experiments.

Defines 3 heterogeneous multi-phase manipulation clusters (4 tasks each = 12 tasks)
selected from RLinf's medium/hard/very_hard tiers so specialist teachers are
non-saturated (leaving genuine room to surpass sub-optimal teachers via online RL)
and long-horizon compounding errors expose the myopic KL failure mode:

  - Cluster 0 (Domain A - Obstacle & Tool Manipulation, Strong Teacher ~85-95%):
      reach-wall-v3, push-wall-v3, box-close-v3, hammer-v3
  - Cluster 1 (Domain B - Dynamic & Grasp Manipulation, Sub-optimal Teacher ~55-75%):
      bin-picking-v3, basketball-v3, soccer-v3, sweep-into-v3
  - Cluster 2 (Domain C - Long-Horizon Precision Manipulation, Hard SFT Start ~10-30%):
      assembly-v3, shelf-place-v3, pick-place-wall-v3, peg-insert-side-v3

CRITICAL RL DESIGN SAFEGUARDS:
  1. Explicit separation of `terminated` (true task success!) vs `truncated`
     (max_episode_steps time limit) for exact timeout value bootstrapping.
  2. Persistent `TaskEnvPool` avoids repeated `gym.make` MuJoCo XML rebuilds,
     making 100-episode-per-task (1,200 total episodes) evaluations ~10x faster.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional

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
        "reach-wall-v3",
        "push-wall-v3",
        "box-close-v3",
        "hammer-v3",
    ],
    1: [
        "bin-picking-v3",
        "basketball-v3",
        "soccer-v3",
        "sweep-into-v3",
    ],
    2: [
        "assembly-v3",
        "shelf-place-v3",
        "pick-place-wall-v3",
        "peg-insert-side-v3",
    ],
}

CLUSTER_NAMES: Dict[int, str] = {
    0: "DomainA_ObstacleTool",
    1: "DomainB_SuboptGrasp",
    2: "DomainC_HardPrecision",
}

POLICY_CLASS_MAP: Dict[str, str] = {
    "reach-wall-v3": "SawyerReachWallV3Policy",
    "push-wall-v3": "SawyerPushWallV3Policy",
    "box-close-v3": "SawyerBoxCloseV3Policy",
    "hammer-v3": "SawyerHammerV3Policy",
    "bin-picking-v3": "SawyerBinPickingV3Policy",
    "basketball-v3": "SawyerBasketballV3Policy",
    "soccer-v3": "SawyerSoccerV3Policy",
    "sweep-into-v3": "SawyerSweepIntoV3Policy",
    "assembly-v3": "SawyerAssemblyV3Policy",
    "shelf-place-v3": "SawyerShelfPlaceV3Policy",
    "pick-place-wall-v3": "SawyerPickPlaceWallV3Policy",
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
) -> gym.Env:
    kwargs = {"env_name": task_name, "disable_env_checker": True}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
        kwargs["camera_id"] = 2
    env = gym.make("Meta-World/MT1", **kwargs)
    if render_mode is not None:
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
    """Executes an action chunk of length H per policy decision with exact term/trunc semantics."""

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


class TaskEnvPool:
    """Reusable pool of K MuJoCo env instances per task (created ONCE, zero XML rebuild overhead)."""

    def __init__(self, tasks: List[str], pool_size: int = 8, action_horizon: int = 5, max_episode_steps: int = 200):
        self.pool_size = pool_size
        self.pools: Dict[str, List[ActionChunkEnvWrapper]] = {
            t: [
                ActionChunkEnvWrapper(t, action_horizon=action_horizon, max_episode_steps=max_episode_steps)
                for _ in range(pool_size)
            ]
            for t in tasks
        }

    def get(self, task_name: str) -> List[ActionChunkEnvWrapper]:
        return self.pools[task_name]

    def close(self):
        for lst in self.pools.values():
            for e in lst:
                e.close()
