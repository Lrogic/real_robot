"""Anchor-frame placement and symmetric goal orientations (box: the 180-degree turns
about the object's axes; spin_z: any turn about its own z, e.g. a roll about its axis).

The anchor frame sits on the support surface: origin at a sampled point, z up,
x/y turned by the sampled yaw. Relative objects and the goal are given in it,
and world pose = ``T_world_anchor @ pose_in_anchor``. Shared by the start-state
generator and the release env.
"""

from __future__ import annotations

import math

import torch

from mjlab.utils.lab_api.math import (
  combine_frame_transforms,
  quat_apply,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  quat_unique,
)

# 180-degree turns about the object's own x, y and z axes, plus the identity.
BOX_SYMMETRIES = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def symmetry_quats(symmetry: str, device: torch.device | str) -> torch.Tensor:
  """``(K, 4)`` object-frame rotations that leave the object unchanged."""
  if symmetry == "box":
    return torch.tensor(BOX_SYMMETRIES, dtype=torch.float, device=device)
  if symmetry == "none":
    return torch.tensor(BOX_SYMMETRIES[:1], dtype=torch.float, device=device)
  if symmetry == "spin_z":
    raise ValueError("spin_z is continuous: use closest_symmetric_quat")
  raise ValueError(f"unknown goal symmetry {symmetry!r}")


def twist_about_z(q: torch.Tensor) -> torch.Tensor:
  """The rotation about z nearest to ``q`` (swing-twist decomposition: ``(w, 0, 0, z)``
  normalized). When ``q`` is a half turn about an axis in the xy plane every turn about z
  is equally near; the identity is returned."""
  t = torch.zeros_like(q)
  t[:, 0], t[:, 3] = q[:, 0], q[:, 3]
  norm = torch.linalg.norm(t, dim=-1, keepdim=True)
  ident = torch.zeros_like(q)
  ident[:, 0] = 1.0
  return torch.where(norm > 1e-6, t / norm.clamp_min(1e-12), ident)


def sample_anchor(
  n: int,
  center: tuple[float, float],
  radius: float,
  yaw_deg: float,
  yaw_range_deg: float,
  height: float,
  device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Anchor poses relative to the env origin: xy uniform over the disk area,
  z = ``height`` (the support plane), yaw uniform in ``yaw_deg +- yaw_range_deg``."""
  angle = torch.rand(n, device=device) * (2.0 * math.pi)
  radial = radius * torch.sqrt(torch.rand(n, device=device))
  pos = torch.zeros(n, 3, device=device)
  pos[:, 0] = center[0] + radial * torch.cos(angle)
  pos[:, 1] = center[1] + radial * torch.sin(angle)
  pos[:, 2] = height
  yaw = math.radians(yaw_deg) + (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(yaw_range_deg)
  z_axis = torch.tensor([0.0, 0.0, 1.0], device=device).expand(n, 3)
  return pos, quat_from_angle_axis(yaw, z_axis)


def compose(
  anchor_pos: torch.Tensor, anchor_quat: torch.Tensor, pose_in_anchor: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
  """``T_world_anchor @ pose_in_anchor`` for every anchor."""
  local = torch.tensor(pose_in_anchor, dtype=torch.float, device=anchor_pos.device)
  local = local.expand(anchor_pos.shape[0], 7)
  return combine_frame_transforms(anchor_pos, anchor_quat, local[:, :3], local[:, 3:])


def rotation_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Angle (rad, in [0, pi]) of the rotation between two orientations."""
  dot = torch.sum(q1 * q2, dim=-1).abs().clamp(max=1.0)
  return 2.0 * torch.acos(dot)


def closest_symmetric_quat(
  goal_quat: torch.Tensor, current_quat: torch.Tensor, symmetry: str
) -> torch.Tensor:
  """The symmetric copy ``goal @ S`` nearest to ``current_quat``, w >= 0. For spin_z,
  ``S`` is the turn about the goal's own z nearest to ``goal^-1 @ current``."""
  if symmetry == "spin_z":
    return quat_unique(quat_mul(goal_quat, twist_about_z(quat_mul(quat_inv(goal_quat), current_quat))))
  sym = symmetry_quats(symmetry, goal_quat.device)  # (K, 4)
  n, k = goal_quat.shape[0], sym.shape[0]
  candidates = quat_mul(
    goal_quat[:, None, :].expand(n, k, 4).reshape(-1, 4), sym[None].expand(n, k, 4).reshape(-1, 4)
  ).reshape(n, k, 4)
  angles = rotation_angle(candidates, current_quat[:, None, :].expand(n, k, 4))
  best = angles.argmin(dim=-1)
  return quat_unique(candidates[torch.arange(n, device=goal_quat.device), best])


def symmetric_rotation_distance(
  goal_quat: torch.Tensor, current_quat: torch.Tensor, symmetry: str
) -> torch.Tensor:
  """Angle (rad) from ``current_quat`` to the nearest symmetric goal orientation."""
  return rotation_angle(closest_symmetric_quat(goal_quat, current_quat, symmetry), current_quat)


def sample_ball_cap(
  n: int, radius: float, min_height: float, device: torch.device | str, tries: int = 64
) -> torch.Tensor:
  """``(n, 3)`` offsets uniform over the part of the ball of ``radius`` with
  z >= ``min_height`` (rejection sampling from the enclosing box)."""
  lo = torch.tensor([-radius, -radius, min_height], device=device)
  hi = torch.tensor([radius, radius, radius], device=device)
  out = torch.empty(n, 3, device=device)
  todo = torch.arange(n, device=device)
  while len(todo) > 0:
    cand = lo + torch.rand(len(todo), tries, 3, device=device) * (hi - lo)
    ok = torch.linalg.norm(cand, dim=-1) <= radius
    has = ok.any(dim=1)
    first = ok.float().argmax(dim=1)
    out[todo[has]] = cand[has, first[has]]
    todo = todo[~has]
  return out


def clipped_normal(n: int, std: tuple[float, ...], device: torch.device | str, clip_sigma: float = 2.0) -> torch.Tensor:
  """``(n, len(std))`` samples of N(0, std) per component, each clipped at ``clip_sigma`` std."""
  s = torch.tensor(std, dtype=torch.float, device=device)
  return torch.maximum(torch.minimum(torch.randn(n, len(std), device=device) * s, clip_sigma * s), -clip_sigma * s)


def offset_pose(
  anchor_quat: torch.Tensor,
  pos: torch.Tensor,
  quat: torch.Tensor,
  offset: torch.Tensor,
  rotvec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """``pos``/``quat`` moved by ``offset`` and turned by the rotation vector ``rotvec``
  about its own centre, both ``(n, 3)`` in the anchor frame given by ``anchor_quat``."""
  shift = quat_apply(anchor_quat, offset)
  rv = quat_apply(anchor_quat, rotvec)
  angle = torch.linalg.norm(rv, dim=-1)
  turn = quat_from_angle_axis(angle, rv / angle.clamp_min(1e-12)[:, None])
  return pos + shift, quat_unique(quat_mul(turn, quat))


def relative_rotation(q_to: torch.Tensor, q_from: torch.Tensor) -> torch.Tensor:
  """``q_to * q_from^-1``: the rotation (same frame as both) taking ``q_from`` to ``q_to``."""
  return quat_mul(q_to, quat_inv(q_from))
