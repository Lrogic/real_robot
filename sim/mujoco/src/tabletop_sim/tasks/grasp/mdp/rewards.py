"""Reward terms (unweighted, stateless). Weights, including the
1/reward_normalization factor and the sign of penalties, are applied through
``RewardTermCfg.weight``. Grasp parameters (``sensor_names`` ...
``max_angle_deg``) are forwarded to :func:`task_state.is_grasped`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.grasp.mdp import curriculum, observations, task_state

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

AxisPair = tuple[tuple[float, float, float], tuple[float, float, float]]


def reach(
  env: ManagerBasedRlEnv,
  tcp_cfg: SceneEntityCfg,
  object_cfg: SceneEntityCfg,
  scale: float,
) -> torch.Tensor:
  d = task_state.tcp_to_object_dist(env, tcp_cfg, object_cfg)
  return 1.0 - torch.tanh(scale * d)


def grasp(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: AxisPair,
  min_force: float,
  max_angle_deg: float,
) -> torch.Tensor:
  return task_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg
  ).float()


def lift_target(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_cfg: SceneEntityCfg,
  scale: float,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: AxisPair,
  min_force: float,
  max_angle_deg: float,
) -> torch.Tensor:
  grasped = task_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg
  )
  dist = task_state.object_to_target_dist(env, command_name, object_cfg)
  return grasped.float() * (1.0 - torch.tanh(scale * dist))


def stable_hold(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_cfg: SceneEntityCfg,
  lift_threshold: float,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: AxisPair,
  min_force: float,
  max_angle_deg: float,
) -> torch.Tensor:
  """In [0, 1]: grasped, within ``lift_threshold`` of the target, and still.
  Also the per-step value of the ``mean_hold_score`` metric."""
  grasped = task_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg
  )
  within_target_tolerance = task_state.is_lifted(env, command_name, object_cfg, lift_threshold)
  lin, ang = task_state.object_speeds(env, object_cfg)
  still = task_state.stillness_from_speeds(lin, ang)
  return grasped.float() * within_target_tolerance.float() * still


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


def action_rate_clipped(env: ManagerBasedRlEnv, action_name: str, by_difficulty: bool = False) -> torch.Tensor:
  """Sum over one action term's dims of (clip(a_t) - clip(a_{t-1}))^2, with clip to [-1, 1]:
  the change the term actually applies. mjlab's ``action_rate_l2`` reads the raw policy output,
  which is unbounded. ``by_difficulty`` multiplies by the episode's curriculum difficulty."""
  mgr = env.action_manager
  sl = observations.action_term_slice(env, action_name)
  a, prev = mgr.action[:, sl].clamp(-1.0, 1.0), mgr.prev_action[:, sl].clamp(-1.0, 1.0)
  out = torch.sum(torch.square(a - prev), dim=1)
  return out * curriculum.episode_difficulty(env) if by_difficulty else out


def joint_vel_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg, by_difficulty: bool = False) -> torch.Tensor:
  """mjlab's ``joint_vel_l2`` (sum of squared joint velocities), optionally times the episode's
  curriculum difficulty."""
  out = torch.sum(torch.square(env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
  return out * curriculum.episode_difficulty(env) if by_difficulty else out
