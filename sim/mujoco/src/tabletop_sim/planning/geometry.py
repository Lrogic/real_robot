"""Collision geometry of the scene's objects for planning: the convex parts MuJoCo collides with,
as planes (batched inside tests), as cuRobo obstacles (``world.py``) and as spheres (the carried
object). Concave objects stay concave: every part of a convex decomposition is kept apart.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull

from tabletop_sim.scene.builder import object_spec
from tabletop_sim.scene.config import ObjectConfig
from tabletop_sim.scene.validation import pose_matrix


@dataclass(frozen=True, eq=False)
class ConvexPart:
  """One convex collision geom, in the object (or robot link) frame."""

  vertices: np.ndarray
  """``(V, 3)`` hull vertices."""
  faces: np.ndarray
  """``(F, 3)`` outward triangles."""
  planes: np.ndarray
  """``(K, 4)``: outside where ``n . p + d > 0`` for some row ``(n, d)``."""
  box: tuple[np.ndarray, np.ndarray] | None = None
  """``(4x4 pose, half extents)`` when the geom is a box."""


def _hull(points: np.ndarray, box=None) -> ConvexPart:
  mesh = trimesh.convex.convex_hull(points)
  planes = np.unique(np.round(ConvexHull(points).equations, 7), axis=0)
  return ConvexPart(np.asarray(mesh.vertices), np.asarray(mesh.faces), planes, box)


def geom_part(model: mujoco.MjModel, g: int, T: np.ndarray | None = None) -> ConvexPart:
  """Compiled geom ``g`` in the frame ``T`` maps its body frame into."""
  kind, size = mujoco.mjtGeom(model.geom_type[g]), model.geom_size[g]
  G = pose_matrix((*model.geom_pos[g], *model.geom_quat[g]))
  if T is not None:
    G = T @ G
  box = None
  if kind == mujoco.mjtGeom.mjGEOM_MESH:
    m = model.geom_dataid[g]
    local = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
  elif kind == mujoco.mjtGeom.mjGEOM_BOX:
    local = np.array([[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)]) * size
    box = (G, size.copy())
  elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
    local = trimesh.creation.icosphere(subdivisions=2, radius=size[0]).vertices
  elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
    local = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=32).vertices
  elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
    ball = trimesh.creation.icosphere(subdivisions=2, radius=size[0]).vertices
    local = np.concatenate([ball + [0, 0, s * size[1]] for s in (-1, 1)])
  else:
    raise ValueError(f"unsupported collision geom type {kind}")
  return _hull(np.asarray(local, dtype=np.float64) @ G[:3, :3].T + G[:3, 3], box)


@functools.lru_cache(maxsize=64)
def object_parts(obj: ObjectConfig) -> tuple[ConvexPart, ...]:
  """The object's collision geoms at size scale 1, in its frame."""
  model = object_spec(obj).compile()
  return tuple(
    geom_part(model, g) for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]
  )


@dataclass
class ObjectGeometry:
  """Batched queries against a union of convex parts."""

  parts: tuple[ConvexPart, ...]
  device: torch.device | str = "cpu"
  _normals: torch.Tensor = field(init=False)
  _offsets: torch.Tensor = field(init=False)

  def __post_init__(self) -> None:
    k = max(len(p.planes) for p in self.parts)
    # Padding rows (n = 0, d = -1e3) never decide a maximum.
    planes = np.zeros((len(self.parts), k, 4))
    planes[..., 3] = -1.0e3
    for i, p in enumerate(self.parts):
      planes[i, : len(p.planes)] = p.planes
    t = torch.tensor(planes, dtype=torch.float, device=self.device)
    self._normals, self._offsets = t[..., :3], t[..., 3]

  @property
  def vertices(self) -> np.ndarray:
    return np.concatenate([p.vertices for p in self.parts])

  def signed_distance(
    self, points: torch.Tensor, scale: torch.Tensor | None = None, max_elements: int = 200_000_000
  ) -> torch.Tensor:
    """``(N, M)`` for ``(N, M, 3)`` points in the object frame: negative inside, where its size
    is the depth below the surface of the deepest part; positive outside, where it is at most the
    distance (exact beside a face). ``scale``: ``(N,)`` size factors of the object."""
    n, m, _ = points.shape
    if scale is not None:
      points = points / scale[:, None, None]
    flat = points.reshape(-1, 3)
    step = max(1, max_elements // self._offsets.numel())
    out = torch.cat(
      [
        (torch.einsum("mc,pkc->mpk", chunk, self._normals) + self._offsets).amax(-1).amin(-1)
        for chunk in flat.split(step)
      ]
    ).reshape(n, m)
    return out if scale is None else out * scale[:, None]


@functools.lru_cache(maxsize=64)
def object_geometry(obj: ObjectConfig, device: str = "cpu") -> ObjectGeometry:
  return ObjectGeometry(object_parts(obj), device)


def box_grid(half: np.ndarray, spacing: float) -> np.ndarray:
  """Points filling a box centred at the origin, faces included."""
  axes = [np.linspace(-h, h, max(2, int(np.ceil(2 * h / spacing)) + 1)) for h in half]
  return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


@functools.lru_cache(maxsize=64)
def _packed(parts: tuple[ConvexPart, ...], num_spheres: int, max_growth: float, seed: int) -> np.ndarray:
  geometry = ObjectGeometry(parts)
  rng = np.random.default_rng(seed)
  volumes = np.array([ConvexHull(p.vertices).volume for p in parts])
  counts = np.maximum(20, (3000 * volumes / volumes.sum()).astype(int))
  inner, surface = [], []
  for part, count in zip(parts, counts, strict=True):
    lo, hi = part.vertices.min(0), part.vertices.max(0)
    found = [part.vertices.mean(0, keepdims=True)]  # A sliver that random points miss has its centre.
    for _ in range(50):
      p = rng.uniform(lo, hi, (4 * count, 3))
      found.append(p[(p @ part.planes[:, :3].T + part.planes[:, 3]).max(1) < 0])
      if sum(map(len, found)) >= count:
        break
    inner.append(np.concatenate(found)[:count])
    mesh = trimesh.Trimesh(part.vertices, part.faces, process=False)
    surface.append(np.concatenate((trimesh.sample.sample_surface(mesh, max(count // 4, 20), seed=seed)[0], part.vertices)))

  def depth(points: np.ndarray) -> np.ndarray:
    return -geometry.signed_distance(torch.tensor(points, dtype=torch.float)[None])[0].numpy()

  p, skin = np.concatenate(inner), np.concatenate(surface)
  skin = skin[depth(skin) < 1e-4]  # Not the faces where parts meet.
  radius = depth(p).clip(1e-4)
  covers = np.linalg.norm(p[:, None] - p[None], axis=-1) <= radius[:, None]
  reach = np.linalg.norm(p[:, None] - skin[None], axis=-1) - radius[:, None]
  bare = np.ones(len(p), dtype=bool)
  gap = np.full(len(skin), np.inf)
  free = np.ones(len(p), dtype=bool)
  chosen: list[int] = []
  while len(chosen) < min(num_spheres, len(p)):
    gain = (covers & bare).sum(1) * free
    best = int(gain.argmax())
    # First the volume; once a sphere adds little of it, the surface point left farthest out.
    if gain[best] < 0.01 * len(p):
      best = int(np.where(free, reach[:, int(gap.argmax())], np.inf).argmin())
    chosen.append(best)
    free[best] = False
    bare &= ~covers[best]
    gap = np.minimum(gap, reach[best])
  centers, r = p[chosen], radius[chosen]
  # Each surface point still bare pulls its nearest sphere out to it, within max_growth.
  nearest = reach[chosen].argmin(0)
  growth = np.zeros(len(chosen))
  np.maximum.at(growth, nearest, gap)
  out = np.zeros((num_spheres, 4))
  out[:, 3] = -100.0  # cuRobo's mark for an unused sphere.
  out[: len(chosen), :3], out[: len(chosen), 3] = centers, r + growth.clip(0, max_growth)
  out.setflags(write=False)
  return out


def automatic_sphere_count(parts: tuple[ConvexPart, ...]) -> int:
  """cuRobo's own rule (``estimate_sphere_count`` in its ``sphere_fit/sphere_count.py``): one sphere
  per 15 cm^3 of the bounding box, 3 to 100."""
  vertices = np.concatenate([p.vertices for p in parts])
  return int(np.clip(int(np.prod(np.ptp(vertices, axis=0) * 100) / 15), 3, 100))


def pack_spheres(
  parts: tuple[ConvexPart, ...], num_spheres: int | None, max_growth: float = 0.002, seed: int = 0
) -> np.ndarray:
  """``(num_spheres, 4)`` centres and radii standing for the parts' volume: spheres inscribed in
  the parts, picked for the volume and then the surface they cover, each grown by at most
  ``max_growth`` towards what is still bare (a thin wall comes out up to that much thicker). None:
  :func:`automatic_sphere_count` of them."""
  if num_spheres is None:
    num_spheres = automatic_sphere_count(parts)
  return _packed(parts, num_spheres, max_growth, seed)
