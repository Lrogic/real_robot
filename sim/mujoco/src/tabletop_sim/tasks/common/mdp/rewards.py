"""Reward terms shared by the tasks (unweighted, stateless). Weights, including the
1/reward_normalization factor and the sign of penalties, are applied through
``RewardTermCfg.weight``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import curriculum, observations

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor


def joint_speed_excess(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, speed_threshold: float
) -> torch.Tensor:
  """Sum over the selected joints of (|qvel| - threshold)^2, counting only the
  part of each joint's speed above the threshold. Use with a nonpositive weight."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  excess = (joint_vel.abs() - speed_threshold).clamp_min(0.0)
  return (excess**2).sum(dim=-1)


def gripper_switch(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """1 on a control step whose gripper command differs from the previous
  step's (see ``GripperAction.switched``), else 0. Use with a nonpositive
  weight."""
  term = env.action_manager.get_term(action_name)
  return term.switched.float()  # type: ignore[attr-defined]


def table_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """In [0, 1]: fraction of the sensor's force history (the control step's
  physics substeps) in which any of its primaries pushes on its secondary. Use
  with a nonpositive weight."""
  sensor: ContactSensor = env.scene[sensor_name]
  history = sensor.data.force_history  # [B, N, H, 3]
  assert history is not None
  touching = (torch.linalg.norm(history, dim=-1) > 0.0).any(dim=1)  # [B, H]
  return touching.float().mean(dim=-1)


def action_rate_clipped(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """Sum over one action term's dims of (clip(a_t) - clip(a_{t-1}))^2, with clip to [-1, 1],
  times the episode's curriculum difficulty: the change the term actually applies. mjlab's
  ``action_rate_l2`` reads the raw policy output, which is unbounded."""
  mgr = env.action_manager
  sl = observations.action_term_slice(env, action_name)
  a, prev = mgr.action[:, sl].clamp(-1.0, 1.0), mgr.prev_action[:, sl].clamp(-1.0, 1.0)
  return torch.sum(torch.square(a - prev), dim=1) * curriculum.episode_difficulty(env)


def joint_vel_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """mjlab's ``joint_vel_l2`` (sum of squared joint velocities), times the episode's
  curriculum difficulty."""
  joint_vel = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(joint_vel), dim=1) * curriculum.episode_difficulty(env)
