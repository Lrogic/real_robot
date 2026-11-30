"""Observation terms. Poses and displacement vectors are expressed in the robot
root (base) frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul, quat_unique
from tabletop_sim.tasks.grasp.mdp import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def joint_pos(
  env: ManagerBasedRlEnv, arm_cfg: SceneEntityCfg, gripper_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Arm joints then (left, right) gripper joints."""
  q = env.scene[arm_cfg.name].data.joint_pos
  return torch.cat((q[:, arm_cfg.joint_ids], q[:, gripper_cfg.joint_ids]), dim=-1)


def joint_vel(
  env: ManagerBasedRlEnv, arm_cfg: SceneEntityCfg, gripper_cfg: SceneEntityCfg
) -> torch.Tensor:
  qd = env.scene[arm_cfg.name].data.joint_vel
  return torch.cat((qd[:, arm_cfg.joint_ids], qd[:, gripper_cfg.joint_ids]), dim=-1)


def ee_pose(env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg) -> torch.Tensor:
  pos, quat = task_state.tcp_pose_w(env, tcp_cfg)
  return task_state.root_relative_pose(env, tcp_cfg.name, pos, quat)


def gripper_width(
  env: ManagerBasedRlEnv, gripper_cfg: SceneEntityCfg, open_pos: float, closed_pos: float
) -> torch.Tensor:
  """Normalised closure (closed = 1, open = 0); name kept from the old task."""
  q = env.scene[gripper_cfg.name].data.joint_pos[:, gripper_cfg.joint_ids]
  return task_state.gripper_closure(q[:, 0], q[:, 1], open_pos, closed_pos).unsqueeze(-1)


def object_pose(
  env: ManagerBasedRlEnv, object_cfg: SceneEntityCfg, robot_name: str = "robot"
) -> torch.Tensor:
  pos, quat = task_state.object_pose_w(env, object_cfg)
  return task_state.root_relative_pose(env, robot_name, pos, quat)


def tcp_to_obj_pos(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  tcp_pos, _ = task_state.tcp_pose_w(env, tcp_cfg)
  obj_pos, _ = task_state.object_pose_w(env, object_cfg)
  return task_state.root_relative_vec(env, tcp_cfg.name, obj_pos - tcp_pos)


def obj_to_goal_pos(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_cfg: SceneEntityCfg,
  robot_name: str = "robot",
) -> torch.Tensor:
  obj_pos, _ = task_state.object_pose_w(env, object_cfg)
  delta = task_state.goal(env, command_name).target_pos - obj_pos
  return task_state.root_relative_vec(env, robot_name, delta)


# Actor counterparts of the three terms above. They read the perceived object
# pose and actor goal cached for this control step, and never sample noise.


def perceived_object_pose(
  env: ManagerBasedRlEnv, perception_name: str, robot_name: str = "robot"
) -> torch.Tensor:
  p = task_state.perception(env, perception_name)
  return task_state.root_relative_pose(env, robot_name, p.pos_w, p.quat_w)


def perceived_tcp_to_obj_pos(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, perception_name: str
) -> torch.Tensor:
  tcp_pos, _ = task_state.tcp_pose_w(env, tcp_cfg)
  obj_pos = task_state.perception(env, perception_name).pos_w
  return task_state.root_relative_vec(env, tcp_cfg.name, obj_pos - tcp_pos)


def perceived_obj_to_goal_pos(
  env: ManagerBasedRlEnv, perception_name: str, robot_name: str = "robot"
) -> torch.Tensor:
  p = task_state.perception(env, perception_name)
  return task_state.root_relative_vec(env, robot_name, p.actor_target_pos - p.pos_w)


def is_grasped(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: tuple[tuple[float, float, float], tuple[float, float, float]],
  min_force: float,
  max_angle_deg: float,
) -> torch.Tensor:
  grasped = task_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg
  )
  return grasped.float().unsqueeze(-1)


# Relative-pose and last-action terms (grasp with ``smooth_relative_v2``, and the release task).


def relative_pose_b(
  env: ManagerBasedRlEnv,
  robot_name: str,
  pos_from: torch.Tensor,
  quat_from: torch.Tensor,
  pos_to: torch.Tensor,
  quat_to: torch.Tensor,
) -> torch.Tensor:
  """World poses -> [dp (base axes), q_b_to * q_b_from^-1 (w >= 0)]."""
  q_bw = quat_inv(env.scene[robot_name].data.root_link_quat_w)
  dp = quat_apply_inverse(env.scene[robot_name].data.root_link_quat_w, pos_to - pos_from)
  q_to_b, q_from_b = quat_mul(q_bw, quat_to), quat_mul(q_bw, quat_from)
  return torch.cat((dp, quat_unique(quat_mul(q_to_b, quat_inv(q_from_b)))), dim=-1)


def tcp_to_obj_pose(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  """TCP to object: position difference and relative rotation, base axes."""
  tcp_pos, tcp_quat = task_state.tcp_pose_w(env, tcp_cfg)
  obj_pos, obj_quat = task_state.object_pose_w(env, object_cfg)
  return relative_pose_b(env, tcp_cfg.name, tcp_pos, tcp_quat, obj_pos, obj_quat)


def perceived_tcp_to_obj_pose(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, perception_name: str
) -> torch.Tensor:
  tcp_pos, tcp_quat = task_state.tcp_pose_w(env, tcp_cfg)
  p = task_state.perception(env, perception_name)
  return relative_pose_b(env, tcp_cfg.name, tcp_pos, tcp_quat, p.pos_w, p.quat_w)


def action_term_slice(env: ManagerBasedRlEnv, action_name: str) -> slice:
  """Where one action term's values sit in the action manager's full action vector."""
  mgr = env.action_manager
  start = 0
  for name, dim in zip(mgr.active_terms, mgr.action_term_dim):
    if name == action_name:
      return slice(start, start + dim)
    start += dim
  raise KeyError(f"no action term {action_name!r}")


def last_action_clipped(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  """One action term's part of the previous control step's action, clipped to [-1, 1] as the
  term applies it. During observation computation ``action_manager.action`` still holds the
  action just applied; it is zero after a reset."""
  return env.action_manager.action[:, action_term_slice(env, action_name)].clamp(-1.0, 1.0)
