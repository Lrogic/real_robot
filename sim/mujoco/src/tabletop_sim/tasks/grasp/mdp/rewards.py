"""Grasp reward terms (unweighted, stateless). Weights, including the
1/reward_normalization factor and the sign of penalties, are applied through
``RewardTermCfg.weight``. Grasp parameters (``sensor_names`` ...
``max_closure``) are forwarded to the common ``task_state.is_grasped``. The smoothness,
speed, gripper-switch and contact penalties are in ``tasks/common/mdp/rewards.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.grasp.mdp import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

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
  gripper_cfg: SceneEntityCfg,
  open_pos: float,
  closed_pos: float,
  max_closure: float,
) -> torch.Tensor:
  return common_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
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
  gripper_cfg: SceneEntityCfg,
  open_pos: float,
  closed_pos: float,
  max_closure: float,
) -> torch.Tensor:
  grasped = common_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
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
  gripper_cfg: SceneEntityCfg,
  open_pos: float,
  closed_pos: float,
  max_closure: float,
) -> torch.Tensor:
  """In [0, 1]: grasped, within ``lift_threshold`` of the target, and still.
  Also the per-step value of the ``mean_hold_score`` metric."""
  grasped = common_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
  )
  within_target_tolerance = task_state.is_lifted(env, command_name, object_cfg, lift_threshold)
  lin, ang = common_state.object_speeds(env, object_cfg)
  still = common_state.stillness_from_speeds(lin, ang)
  return grasped.float() * within_target_tolerance.float() * still
