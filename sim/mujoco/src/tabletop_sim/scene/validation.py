"""Checks that a scene's initial placements can never collide.

Everything that moves as one piece (an object, or an object group) is a placement unit. Its
region is every place its collision geometry can be at a reset: the xy disk, every yaw in the
range, and the largest size variant. Two units are accepted only if a vertical plane separates
their regions, and every unit has to stay on the support surface. Heights are ignored, so an
object may not start under an overhang of another. This rejects some layouts that would be fine,
never the reverse.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from tabletop_sim.scene.builder import object_spec
from tabletop_sim.scene.config import ConfigError, ObjectConfig, PlacementUnit, Pose, SceneConfig

MIN_GAP_M = 0.001
MAX_SINK_M = 0.002
"""How far below the support plane a nominal pose may put an object."""
_DIRECTIONS = np.radians(np.arange(0.0, 360.0, 1.0))


def pose_matrix(pose: Pose) -> np.ndarray:
  """4x4 transform of ``[x, y, z, qw, qx, qy, qz]``."""
  T = np.eye(4)
  R = np.empty(9)
  mujoco.mju_quat2Mat(R, np.asarray(pose[3:], dtype=np.float64))
  T[:3, :3], T[:3, 3] = R.reshape(3, 3), pose[:3]
  return T


@functools.lru_cache(maxsize=128)
def collision_vertices(obj: ObjectConfig, size_scale: float = 1.0) -> np.ndarray:
  """``(P, 3)`` points whose convex hull contains the object's collision geometry (what is drawn, for
  one that does not collide), in the object frame. ``size_scale`` multiplies the configured scale."""
  model = object_spec(obj).compile()
  points = []
  for g in range(model.ngeom):
    if obj.collides and not (model.geom_contype[g] or model.geom_conaffinity[g]):
      continue
    size, kind = model.geom_size[g], model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
      m = model.geom_dataid[g]
      local = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
    else:
      half = {
        mujoco.mjtGeom.mjGEOM_BOX: size,
        mujoco.mjtGeom.mjGEOM_SPHERE: [size[0]] * 3,
        mujoco.mjtGeom.mjGEOM_CYLINDER: [size[0], size[0], size[1]],
        mujoco.mjtGeom.mjGEOM_CAPSULE: [size[0], size[0], size[0] + size[1]],
      }[mujoco.mjtGeom(kind)]
      local = np.array([[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)]) * half
    T = pose_matrix((*model.geom_pos[g], *model.geom_quat[g]))
    points.append(local @ T[:3, :3].T + T[:3, 3])
  out = np.concatenate(points) * size_scale
  out.setflags(write=False)
  return out


@dataclass(frozen=True)
class Region:
  """Where a unit's footprint can be, as its support function in the xy plane."""

  name: str
  center: np.ndarray
  reach: np.ndarray
  """Farthest the footprint gets from ``center`` along each of ``_DIRECTIONS``, disk included."""


def _swept_reach(points_xy: np.ndarray, yaw_range: float) -> np.ndarray:
  """Largest ``n . Rz(yaw) p`` over the points and ``|yaw| <= yaw_range``, per direction n."""
  radius = np.linalg.norm(points_xy, axis=1)
  angle = np.arctan2(points_xy[:, 1], points_xy[:, 0])
  off = np.abs((_DIRECTIONS[:, None] - angle + math.pi) % (2 * math.pi) - math.pi)
  return (radius * np.cos(np.maximum(off - yaw_range, 0.0))).max(axis=1)


def unit_points(scene: SceneConfig, unit: PlacementUnit, max_scale: float = 1.0) -> np.ndarray:
  """Collision points of every member at its nominal pose, relative to the unit frame's origin
  (world axes). ``max_scale`` applies to the manipulated object."""
  out = []
  for name in unit.members:
    obj = scene.object(name)
    T = pose_matrix(obj.nominal_pose)
    scale = max_scale if name == scene.manipulated_object else 1.0
    out.append(collision_vertices(obj, scale) @ T[:3, :3].T + T[:3, 3])
  return np.concatenate(out) - np.asarray(unit.nominal_pose[:3])


def region(scene: SceneConfig, unit: PlacementUnit, max_scale: float = 1.0) -> Region:
  pr = unit.pose_randomization
  points = unit_points(scene, unit, max_scale)[:, :2]
  reach = _swept_reach(points, min(math.radians(pr.yaw_range_deg), math.pi)) + pr.xy_radius
  return Region(unit.name, np.asarray(unit.nominal_pose[:2]), reach)


def gap(a: Region, b: Region) -> float:
  """Width (m) of the widest vertical slab between the two regions; negative if there is none."""
  n = np.stack((np.cos(_DIRECTIONS), np.sin(_DIRECTIONS)), axis=1)
  opposite = np.roll(b.reach, len(_DIRECTIONS) // 2)
  return float((n @ (b.center - a.center) - a.reach - opposite).max())


def validate_layout(scene: SceneConfig, max_scale: float = 1.0) -> None:
  """Raise :class:`ConfigError`, listing every problem, if two units could overlap at a reset, or
  one could leave or sink into the support surface. ``max_scale``: the manipulated object's
  largest size variant."""
  if scene.support_surface is None:
    return  # Nothing says which object the others stand on.
  support, height = scene.support_surface.object, scene.support_height()

  def top(u: PlacementUnit) -> float:
    return float(unit_points(scene, u)[:, 2].max()) + u.nominal_pose[2]

  units = [u for u in scene.placement_units if u.name != support]
  if support is None:  # Only its height is given: whatever does not rise above it carries the rest.
    units = [u for u in units if top(u) > height + MAX_SINK_M]
  units = [u for u in units if all(len(scene.object(m).initial_poses) == 1 for m in u.members)]
  regions = [region(scene, u, max_scale) for u in units]
  problems = []

  def describe(u: PlacementUnit) -> str:
    pr = u.pose_randomization
    return f"{u.name!r} at {list(u.nominal_pose[:2])} (+-{pr.xy_radius:g} m, +-{pr.yaw_range_deg:g} deg)"

  for i, a in enumerate(regions):
    for j in range(i + 1, len(regions)):
      g = gap(a, regions[j])
      if g < MIN_GAP_M:
        problems.append(
          f"{describe(units[i])} and {describe(units[j])} can overlap: their start regions are "
          f"{1000 * MIN_GAP_M - 1000 * g:.0f} mm too close. Move one, or reduce xy_radius or yaw_range_deg"
        )
  if support is not None:
    table = scene.object(support)
    T = pose_matrix(table.nominal_pose)
    corners = (collision_vertices(table) @ T[:3, :3].T + T[:3, 3])[:, :2]
    center = corners.mean(axis=0)
    # Outward normals of the (rectangular, horizontal) top face.
    axes = [T[:2, k] for k in range(3) if abs(T[2, k]) < 0.5]
    for u, r in zip(units, regions, strict=True):
      for axis in axes:
        for n in (axis, -axis):
          edge = float(((corners - center) @ n).max())
          k = round(math.degrees(math.atan2(n[1], n[0]))) % 360
          # The direction grid is 1 deg; the farthest point cannot be missed by more than this.
          slack = float(r.reach.max()) * math.radians(0.5)
          over = float((r.center - center) @ n) + float(r.reach[k]) + slack - edge
          if over > 0:
            problems.append(
              f"{describe(u)} can reach {1000 * over:.0f} mm past the edge of the support surface "
              f"{support!r}"
            )
  for u in units:
    sink = height - float((unit_points(scene, u)[:, 2]).min() + u.nominal_pose[2])
    if sink > MAX_SINK_M:
      problems.append(f"{u.name!r}: its nominal pose is {1000 * sink:.1f} mm into the support surface")
  if problems:
    raise ConfigError(f"scene {scene.scene_name!r}: invalid start layout:\n  " + "\n  ".join(problems))
