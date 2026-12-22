"""Grasp compatibility: a dense reward for a desired TCP pose relative to the manipulated
object (``task.grasp_compatibility``, schema in ``scene/config.py::GraspCompatibilityConfig``).

Object-agnostic: the target pose, the object's symmetry and its canonical orientation all come
from the task config. Ground-truth sim poses, in the robot base frame:

  R_c   = the object's symmetric copy closest to the canonical orientation
  p_rel = R_c^T (p_tcp - p_obj),  q_rel = R_c^-1 q_tcp
  e_p   = |p_rel - s p*|          (s: the env's size variant scale)
  e_R   = 2 acos(clamp(|<q_rel, q*>|, 0, 1))   (computed as 2 atan2(|v|, |w|), see quat_angle)
  r_pos = f (1 - tanh(k_p e_p)) + (1 - f) (1 - tanh(c_p e_p))
  r_rot = f (1 - tanh(k_R e_R)) + (1 - f) (1 - tanh(c_R e_R))
  r     = w_p r_pos + w_R r_rot + w_j r_pos r_rot

f (``fine_fraction``) blends the sharp fine scales k with the broad coarse scales c, which
give a signal from far away (f = 1: fine only).

The reward (not the metric) is then multiplied by the gripper gate :func:`gripper_gate`:
1 while the object is grasped, else c + (1 - c) * opening_fraction with c =
``closed_gripper_factor``. A closed gripper holding nothing is never at a grasp, for any
object, so it keeps only the share c; c = 1 is no gate.

:func:`compatibility_terms` is the pure batched math (tested on CPU); :func:`grasp_compatibility`
is the reward term; ``tasks/grasp/mdp/metrics.py::GraspedLiftedPoseError`` the conditional
error metrics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul, quat_unique, subtract_frame_transforms
from tabletop_sim.tasks.common.mdp import object_size
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.common.mdp.symmetry import closest_symmetric_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from tabletop_sim.scene.config import GraspCompatibilityConfig


class CompatibilityTerms(NamedTuple):
  reward: torch.Tensor
  """Unweighted compatibility reward in [0, w_p + w_R + w_j] (1 with the default weights)."""
  position_reward: torch.Tensor
  rotation_reward: torch.Tensor
  position_error: torch.Tensor
  """m"""
  rotation_error: torch.Tensor
  """rad, in [0, pi]"""


def quat_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Angle (rad, in [0, pi]) of the rotation between unit quaternions, sign-independent:
  2 atan2(|v|, |w|) of q2^-1 q1, which equals 2 acos(clamp(|<q1, q2>|, 0, 1)) but stays
  accurate near 0, where float32 acos loses about 1e-3 rad."""
  d = quat_mul(quat_inv(q2), q1)
  return 2.0 * torch.atan2(torch.linalg.norm(d[..., 1:], dim=-1), d[..., 0].abs())


def combine(r_pos, r_rot, position_weight=0.25, rotation_weight=0.25, joint_weight=0.5):
  """w_p r_pos + w_R r_rot + w_j r_pos r_rot: each term alone gives a signal, the product
  rewards both at once."""
  return position_weight * r_pos + rotation_weight * r_rot + joint_weight * r_pos * r_rot


def blend(error, fine_scale, coarse_scale, fine_fraction):
  """f (1 - tanh(k e)) + (1 - f) (1 - tanh(c e)): 1 at e = 0, falling to 0."""
  return 1.0 - fine_fraction * torch.tanh(fine_scale * error) - (1.0 - fine_fraction) * torch.tanh(coarse_scale * error)


def gripper_gate(closure: torch.Tensor, grasped: torch.Tensor, closed_gripper_factor: float) -> torch.Tensor:
  """1 where ``grasped``, else c + (1 - c) * (1 - closure): c for a fully closed gripper,
  1 for a fully open one. ``closure`` in [0, 1] (``task_state.gripper_closure``)."""
  c = closed_gripper_factor
  opened = c + (1.0 - c) * (1.0 - closure.clamp(0.0, 1.0))
  return torch.where(grasped, torch.ones_like(opened), opened)


def compatibility_terms(
  tcp_pos: torch.Tensor,
  tcp_quat: torch.Tensor,
  obj_pos: torch.Tensor,
  obj_quat: torch.Tensor,
  scale: torch.Tensor,
  *,
  canonical_quat: torch.Tensor,
  target_position: torch.Tensor,
  target_quaternion: torch.Tensor,
  symmetry: str,
  fine_position_scale: float,
  fine_rotation_scale: float,
  position_weight: float,
  rotation_weight: float,
  joint_weight: float,
  fine_fraction: float = 1.0,
  coarse_position_scale: float = 5.0,
  coarse_rotation_scale: float = 0.5,
) -> CompatibilityTerms:
  """Batched: poses ``(N, 3)``/``(N, 4)`` in one common frame (the frame ``canonical_quat`` is
  given in), ``scale`` ``(N,)``; ``canonical_quat``, ``target_position`` and
  ``target_quaternion`` are ``(4,)``/``(3,)``/``(4,)`` or per-env ``(N, ...)``."""
  n = tcp_pos.shape[0]
  tcp_quat = tcp_quat / torch.linalg.norm(tcp_quat, dim=-1, keepdim=True).clamp_min(1e-12)
  obj_quat = obj_quat / torch.linalg.norm(obj_quat, dim=-1, keepdim=True).clamp_min(1e-12)
  canonical = canonical_quat.expand(n, 4)
  target_q = target_quaternion.expand(n, 4)
  target_q = target_q / torch.linalg.norm(target_q, dim=-1, keepdim=True).clamp_min(1e-12)

  corrected = closest_symmetric_quat(obj_quat, canonical, symmetry)
  p_rel = quat_apply_inverse(corrected, tcp_pos - obj_pos)
  q_rel = quat_unique(quat_mul(quat_inv(corrected), tcp_quat))

  e_p = torch.linalg.norm(p_rel - scale[:, None] * target_position.expand(n, 3), dim=-1)
  e_r = quat_angle(q_rel, target_q)
  r_pos = blend(e_p, fine_position_scale, coarse_position_scale, fine_fraction)
  r_rot = blend(e_r, fine_rotation_scale, coarse_rotation_scale, fine_fraction)
  reward = combine(r_pos, r_rot, position_weight, rotation_weight, joint_weight)
  return CompatibilityTerms(reward, r_pos, r_rot, e_p, e_r)


def config_params(cfg: GraspCompatibilityConfig) -> dict:
  """The term parameters from the task config (plain tuples and floats)."""
  return {
    "symmetry": cfg.symmetry,
    "canonical_quat": tuple(cfg.canonical_quat),
    "target_position": tuple(cfg.target_position),
    "target_quaternion": tuple(cfg.target_quaternion),
    "fine_position_scale": cfg.fine_position_scale,
    "fine_rotation_scale": cfg.fine_rotation_scale,
    "position_weight": cfg.position_weight,
    "rotation_weight": cfg.rotation_weight,
    "joint_weight": cfg.joint_weight,
    "fine_fraction": cfg.fine_fraction,
    "coarse_position_scale": cfg.coarse_position_scale,
    "coarse_rotation_scale": cfg.coarse_rotation_scale,
  }


def env_terms(
  env: ManagerBasedRlEnv,
  tcp_cfg: SceneEntityCfg,
  object_cfg: SceneEntityCfg,
  symmetry: str,
  canonical_quat: tuple[float, ...],
  target_position: tuple[float, ...],
  target_quaternion: tuple[float, ...],
  fine_position_scale: float,
  fine_rotation_scale: float,
  position_weight: float,
  rotation_weight: float,
  joint_weight: float,
  fine_fraction: float = 1.0,
  coarse_position_scale: float = 5.0,
  coarse_rotation_scale: float = 0.5,
) -> CompatibilityTerms:
  """:func:`compatibility_terms` on the sim's TCP and object poses in the robot root frame."""
  root = env.scene[tcp_cfg.name].data.root_link_pose_w
  tcp_pos_w, tcp_quat_w = common_state.tcp_pose_w(env, tcp_cfg)
  obj_pos_w, obj_quat_w = common_state.object_pose_w(env, object_cfg)
  tcp_pos, tcp_quat = subtract_frame_transforms(root[:, :3], root[:, 3:7], tcp_pos_w, tcp_quat_w)
  obj_pos, obj_quat = subtract_frame_transforms(root[:, :3], root[:, 3:7], obj_pos_w, obj_quat_w)
  const = common_state._const
  return compatibility_terms(
    tcp_pos, tcp_quat, obj_pos, obj_quat,
    object_size.assigned_scale(env, object_cfg.name),
    canonical_quat=const(tuple(canonical_quat), env.device),
    target_position=const(tuple(target_position), env.device),
    target_quaternion=const(tuple(target_quaternion), env.device),
    symmetry=symmetry,
    fine_position_scale=fine_position_scale,
    fine_rotation_scale=fine_rotation_scale,
    position_weight=position_weight,
    rotation_weight=rotation_weight,
    joint_weight=joint_weight,
    fine_fraction=fine_fraction,
    coarse_position_scale=coarse_position_scale,
    coarse_rotation_scale=coarse_rotation_scale,
  )


def grasp_compatibility(
  env: ManagerBasedRlEnv,
  tcp_cfg: SceneEntityCfg,
  object_cfg: SceneEntityCfg,
  symmetry: str,
  canonical_quat: tuple[float, ...],
  target_position: tuple[float, ...],
  target_quaternion: tuple[float, ...],
  fine_position_scale: float,
  fine_rotation_scale: float,
  position_weight: float,
  rotation_weight: float,
  joint_weight: float,
  fine_fraction: float = 1.0,
  coarse_position_scale: float = 5.0,
  coarse_rotation_scale: float = 0.5,
  closed_gripper_factor: float = 1.0,
  sensor_names: tuple[str, str] | None = None,
  finger_cfg: SceneEntityCfg | None = None,
  finger_outward_axes: tuple | None = None,
  min_force: float = 0.0,
  max_angle_deg: float = 90.0,
  gripper_cfg: SceneEntityCfg | None = None,
  open_pos: float = 0.0,
  closed_pos: float = 0.0,
  max_closure: float = 1.0,
) -> torch.Tensor:
  """Reward term (and, with ``reduce="mean"`` and no gate, the ``grasp_compatibility``
  metric): the unweighted compatibility reward, every step. With ``closed_gripper_factor`` < 1
  it is multiplied by :func:`gripper_gate`, which needs the ``is_grasped`` parameters
  (``Entities.grasp_params``)."""
  reward = env_terms(
    env, tcp_cfg, object_cfg, symmetry, canonical_quat, target_position, target_quaternion,
    fine_position_scale, fine_rotation_scale, position_weight, rotation_weight, joint_weight,
    fine_fraction, coarse_position_scale, coarse_rotation_scale,
  ).reward
  if closed_gripper_factor >= 1.0:
    return reward
  q = env.scene[gripper_cfg.name].data.joint_pos[:, gripper_cfg.joint_ids]
  closure = common_state.gripper_closure(q[:, 0], q[:, 1], open_pos, closed_pos)
  grasped = common_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
  )
  return reward * gripper_gate(closure, grasped, closed_gripper_factor)
