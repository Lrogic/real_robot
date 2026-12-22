"""Grasp reset events: placement of the scene's objects, the manipulated one optionally seated
on the support surface by size variant. The domain randomization events are in ``tasks/common/mdp/events.py``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul
from tabletop_sim.tasks.common.mdp import object_size

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg


def reset_object_from_pose_list(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  entity_name: str,
  poses: tuple[tuple[float, ...], ...],
) -> None:
  """Place an object at a pose drawn uniformly from ``poses`` (world frame,
  relative to each env origin), with zero velocity."""
  env_ids = resolve_env_ids(env, env_ids)
  entity: Entity = env.scene[entity_name]
  table = torch.tensor(poses, dtype=torch.float, device=env.device)
  choice = torch.randint(0, table.shape[0], (len(env_ids),), device=env.device)
  pose = table[choice].clone()
  pose[:, :3] += env.scene.env_origins[env_ids]

  if entity.is_fixed_base:
    entity.write_mocap_pose_to_sim(pose, env_ids=env_ids)
  else:
    state = torch.zeros(len(env_ids), 13, device=env.device)
    state[:, :7] = pose
    entity.write_root_state_to_sim(state, env_ids=env_ids)


def _sample_disk_and_yaw(
  env: ManagerBasedRlEnv, n: int, radius: float, yaw_range_deg: float
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(n, 3)`` horizontal offsets uniform over a disk's area, and ``(n, 4)`` world z turns
  uniform in ``[-yaw_range_deg, yaw_range_deg]``."""
  angle = torch.rand(n, device=env.device) * (2.0 * math.pi)
  # Square-root keeps the sample uniform over the disk area.
  radial = radius * torch.sqrt(torch.rand(n, device=env.device))
  offset = torch.stack((radial * torch.cos(angle), radial * torch.sin(angle), torch.zeros_like(angle)), -1)
  yaw = (torch.rand(n, device=env.device) * 2.0 - 1.0) * math.radians(yaw_range_deg)
  z_axis = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(n, 3)
  return offset, quat_from_angle_axis(yaw, z_axis)


def _sample_xy_in_disk_with_yaw(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  entity: Entity,
  radius: float,
  yaw_range_deg: float,
) -> torch.Tensor:
  """World-frame root states for :func:`reset_object_xy_in_disk_with_yaw`."""
  state = entity.data.default_root_state[env_ids].clone()
  offset, yaw_quat = _sample_disk_and_yaw(env, len(env_ids), radius, yaw_range_deg)
  state[:, 0:3] += env.scene.env_origins[env_ids] + offset
  # Left-multiply so the rotation is about the world z-axis.
  state[:, 3:7] = quat_mul(yaw_quat, state[:, 3:7])
  return state


def reset_unit_in_disk_with_yaw(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  entity_names: tuple[str, ...],
  frame_position: tuple[float, float, float],
  radius: float,
  yaw_range_deg: float,
) -> None:
  """Move a scene placement unit (an object, or a group with fixed relative poses) as one rigid
  piece: every member's default pose is turned by one world z yaw about ``frame_position``
  (relative to the env origin) and shifted by one offset uniform over a disk. Velocities are
  zero. Static members move too."""
  env_ids = resolve_env_ids(env, env_ids)
  offset, yaw_quat = _sample_disk_and_yaw(env, len(env_ids), radius, yaw_range_deg)
  frame = torch.tensor(frame_position, dtype=torch.float, device=env.device)
  origins = env.scene.env_origins[env_ids]
  for name in entity_names:
    entity: Entity = env.scene[name]
    default = entity.data.default_root_state[env_ids, :7]
    state = torch.zeros(len(env_ids), 13, device=env.device)
    state[:, :3] = origins + frame + offset + quat_apply(yaw_quat, default[:, :3] - frame)
    state[:, 3:7] = quat_mul(yaw_quat, default[:, 3:7])
    if entity.is_fixed_base:
      entity.write_mocap_pose_to_sim(state[:, :7], env_ids=env_ids)
    else:
      entity.write_root_state_to_sim(state, env_ids=env_ids)


def reset_object_xy_in_disk_with_yaw(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  entity_name: str,
  radius: float,
  yaw_range_deg: float,
) -> None:
  """Place an object uniformly in a disk of ``radius`` (m) around its default
  xy, and rotate it about the world z-axis by a yaw sampled uniformly from
  ``[-yaw_range_deg, yaw_range_deg]`` degrees. The yaw is applied on top of the
  default orientation. z and velocity stay at their default values."""
  env_ids = resolve_env_ids(env, env_ids)
  entity: Entity = env.scene[entity_name]
  state = _sample_xy_in_disk_with_yaw(env, env_ids, entity, radius, yaw_range_deg)
  entity.write_root_state_to_sim(state, env_ids=env_ids)


class ResetObjectOnSupport(ManagerTermBase):
  """:func:`reset_object_xy_in_disk_with_yaw`, then the root height that puts
  the lowest collision point of the env's size variant, under the sampled
  orientation, ``clearance`` above the support plane:

    root_z = env_origin_z + support_height - lowest_collision_z + clearance

  The geometry is cached per variant at init (see
  :func:`object_size.collision_points_per_variant`), so resets do no mesh work
  and never change an env's variant. mjlab runs ``forward()`` after the reset
  events and before the command captures the lift goal from this pose.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._points, self._variant = object_size.collision_points_per_variant(
      env, cfg.params["entity_name"]
    )

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    entity_name: str,
    radius: float,
    yaw_range_deg: float,
    support_height: float,
    clearance: float,
  ) -> None:
    env_ids = resolve_env_ids(env, env_ids).to(torch.long)
    entity: Entity = env.scene[entity_name]
    state = _sample_xy_in_disk_with_yaw(env, env_ids, entity, radius, yaw_range_deg)
    lowest = object_size.lowest_point_z(self._points[self._variant[env_ids]], state[:, 3:7])
    state[:, 2] = env.scene.env_origins[env_ids, 2] + support_height - lowest + clearance
    entity.write_root_state_to_sim(state, env_ids=env_ids)
