"""Object symmetries shared by the tasks: the symmetric copies of an orientation (box: the
180-degree turns about the object's axes; spin_z: any turn about its own z, e.g. a cup or a roll
about its axis; none) and the angle between orientations.

Symmetry is applied in three places, each with its own function here, shared by the rewards, the
release goals and the motion planning (``tabletop_sim.planning``):

  grasp target             adjusted_quat(object, its nominal)          grasp_in_world
  goals in the reference   adjusted_quat(reference, its nominal)       goal_in_world
  goal orientation         closest_symmetric_quat(goal, object now)

They only choose which equivalent orientation a target is computed from; the simulated state and
what the policy observes stay as they are."""

from __future__ import annotations

import torch

from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, quat_unique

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


def adjusted_quat(quat: torch.Tensor, nominal_quat: torch.Tensor, symmetry: str) -> torch.Tensor:
  """The symmetric copy of an object's orientation nearest to its nominal one. A spun cup
  comes out unspun; a turned mug (``none``) stays as it is."""
  return closest_symmetric_quat(quat, nominal_quat.expand_as(quat), symmetry)


def grasp_in_world(
  object_pos: torch.Tensor,
  object_quat: torch.Tensor,
  nominal_quat: torch.Tensor,
  symmetry: str,
  grasp_pos: torch.Tensor,
  grasp_quat: torch.Tensor,
  scale: torch.Tensor | float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """TCP pose of an object-relative grasp. ``scale`` (the object's size factor) multiplies
  the grasp position, as in the grasp compatibility reward."""
  quat = adjusted_quat(object_quat, nominal_quat, symmetry)
  if isinstance(scale, torch.Tensor):
    scale = scale[:, None]
  pos = object_pos + quat_apply(quat, scale * grasp_pos.expand_as(object_pos))
  return pos, quat_unique(quat_mul(quat, grasp_quat.expand_as(quat)))


def goal_in_world(
  reference_pos: torch.Tensor,
  reference_quat: torch.Tensor,
  nominal_quat: torch.Tensor,
  symmetry: str,
  goal_pos: torch.Tensor,
  goal_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """An object goal given in the reference frame, as a world pose:
  ``p_G = p_R + R_adj p_G^R``, ``R_G = R_adj R_G^R``."""
  return grasp_in_world(reference_pos, reference_quat, nominal_quat, symmetry, goal_pos, goal_quat)
