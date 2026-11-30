"""Stateless task checks shared by rewards, observations and metrics. Every
function recomputes from the current sim state and the goal command; none of
them keeps memory between calls.

Robot elements are passed as resolved ``SceneEntityCfg``s (``tcp_cfg`` with one
site, ``finger_cfg`` with the two finger bodies in (left, right) order); the
object as ``object_cfg``.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_unique,
  subtract_frame_transforms,
)
from tabletop_sim.tasks.grasp.mdp.commands import GraspGoalCommand
from tabletop_sim.tasks.grasp.mdp.perception import PerceivedObjectPose

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor


# Pure math.


def gripper_closure(
  left: torch.Tensor, right: torch.Tensor, open_pos: float, closed_pos: float
) -> torch.Tensor:
  """Unitless jaw closure: fully closed = 1, fully open = 0."""
  opening = ((left + right) * 0.5 - closed_pos) / (open_pos - closed_pos)
  return 1.0 - opening.clamp(0.0, 1.0)


@functools.lru_cache(maxsize=32)
def _const(values: tuple, device: str) -> torch.Tensor:
  return torch.tensor(values, dtype=torch.float, device=device)


# State accessors.


def goal(env: ManagerBasedRlEnv, command_name: str) -> GraspGoalCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, GraspGoalCommand)
  return term


def perception(env: ManagerBasedRlEnv, perception_name: str) -> PerceivedObjectPose:
  """The actor's corrupted object pose and goal; only actor observations read it."""
  term = env.command_manager.get_term(perception_name)
  assert isinstance(term, PerceivedObjectPose)
  return term


def tcp_pose_w(env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
  robot: Entity = env.scene[tcp_cfg.name]
  # A selection covering every site resolves to slice(None) instead of a list.
  ids = tcp_cfg.site_ids
  site = 0 if isinstance(ids, slice) else ids[0]
  return robot.data.site_pos_w[:, site], robot.data.site_quat_w[:, site]


def object_pose_w(
  env: ManagerBasedRlEnv, object_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
  obj: Entity = env.scene[object_cfg.name]
  return obj.data.root_link_pos_w, obj.data.root_link_quat_w


def root_relative_pose(
  env: ManagerBasedRlEnv, robot_name: str, pos_w: torch.Tensor, quat_w: torch.Tensor
) -> torch.Tensor:
  """World pose -> [x, y, z, qw, qx, qy, qz] in the robot root frame, with
  qw >= 0. q and -q are the same rotation; the policy sees the four numbers, so
  observations built outside the simulator must apply the same sign rule."""
  root = env.scene[robot_name].data.root_link_pose_w
  pos_b, quat_b = subtract_frame_transforms(root[:, :3], root[:, 3:7], pos_w, quat_w)
  return torch.cat((pos_b, quat_unique(quat_b)), dim=-1)


def root_relative_vec(env: ManagerBasedRlEnv, robot_name: str, vec_w: torch.Tensor) -> torch.Tensor:
  """World-axis free vector (e.g. a displacement) -> robot root axes."""
  return quat_apply_inverse(env.scene[robot_name].data.root_link_quat_w, vec_w)


# Grasp detection.


def finger_contact_forces(
  env: ManagerBasedRlEnv, sensor_names: tuple[str, str]
) -> torch.Tensor:
  """Net contact force the object exerts on each finger, world frame. [N, 2, 3]."""
  forces = []
  for name in sensor_names:
    sensor: ContactSensor = env.scene[name]
    assert sensor.data.force is not None
    forces.append(sensor.data.force[:, 0])
  # The sensor reports the primary's (finger's) force on the secondary (object).
  return -torch.stack(forces, dim=1)


def is_grasped(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: tuple[tuple[float, float, float], tuple[float, float, float]],
  min_force: float,
  max_angle_deg: float,
) -> torch.Tensor:
  """Both fingers push on the object with at least ``min_force`` newtons, within
  ``max_angle_deg`` of their outward axis (ManiSkill's ``is_grasping`` test)."""
  forces = finger_contact_forces(env, sensor_names)
  robot: Entity = env.scene[finger_cfg.name]
  finger_quat = robot.data.body_link_quat_w[:, finger_cfg.body_ids]
  axes_local = _const(finger_outward_axes, env.device).expand(env.num_envs, 2, 3)
  axes = quat_apply(finger_quat, axes_local)
  magnitude = torch.linalg.norm(forces, dim=-1)
  cos = torch.sum(forces * axes, dim=-1) / magnitude.clamp_min(1e-9)
  per_finger = (magnitude >= min_force) & (cos >= math.cos(math.radians(max_angle_deg)))
  return per_finger.all(dim=-1)


# Distances.


def tcp_to_object_dist(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  tcp_pos, _ = tcp_pose_w(env, tcp_cfg)
  obj_pos, _ = object_pose_w(env, object_cfg)
  return torch.linalg.norm(obj_pos - tcp_pos, dim=-1)


def object_to_target_dist(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  obj_pos, _ = object_pose_w(env, object_cfg)
  return torch.linalg.norm(obj_pos - goal(env, command_name).target_pos, dim=-1)


def is_lifted(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg, lift_threshold: float
) -> torch.Tensor:
  return object_to_target_dist(env, command_name, object_cfg) <= lift_threshold


# Velocities.


def stillness_from_speeds(
  lin: torch.Tensor, ang: torch.Tensor, speed_scale: float = 5.0, spin_scale: float = 2.0
) -> torch.Tensor:
  """In (0, 1]: (1 - tanh(speed_scale * speed)) * (1 - tanh(spin_scale * spin)); 1 at rest.
  The defaults are ``stable_hold``'s scales."""
  return (1.0 - torch.tanh(speed_scale * lin)) * (1.0 - torch.tanh(spin_scale * ang))


def object_speeds(
  env: ManagerBasedRlEnv, object_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
  """(linear m/s, angular rad/s) speed of the object."""
  data = env.scene[object_cfg.name].data
  return (
    torch.linalg.norm(data.root_link_lin_vel_w, dim=-1),
    torch.linalg.norm(data.root_link_ang_vel_w, dim=-1),
  )
