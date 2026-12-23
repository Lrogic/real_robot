"""Grasp candidates from the manipulated object's mesh alone, and the geometric test that drops the
hopeless ones. Nothing here knows what the object is.

A candidate is a TCP pose relative to the object plus the finger gap before closing. The candidates
are every combination of

  approach   the TCP's +x axis, from ``azimuth_samples`` sides at each of ``elevations_deg`` (world
             directions at the object's nominal pose: elevation 90 comes straight down)
  roll       ``roll_samples`` turns of the fingers about it
  position   the object's vertices are projected onto the gripper's axes; the cell centres of the
             ``lateral_samples`` grid over their extent along the closing axis (TCP y) and across
             the fingers (TCP z), and ``depth_samples`` fingertip depths from the object's near end
             to its far end
  opening    ``gripper_openings_m``: the total gap between the pads, two carriage strokes

Straight down, a turn of the side and a roll are the same: such copies are left out.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_matrix, quat_unique
from tabletop_sim.planning.config import GraspEvaluationConfig, GraspSamplingConfig
from tabletop_sim.planning.geometry import ConvexPart, box_grid, object_geometry
from tabletop_sim.planning.robot_model import RobotModel, compose, invert
from tabletop_sim.scene.config import SceneConfig

LINE_SPACING_M = 0.001
POINT_SPACING_M = 0.003
CHUNK = 256


@dataclass
class Candidates:
  ids: torch.Tensor
  """``(N,)`` row of the ``grasp_grid``."""
  grasps: torch.Tensor
  """``(N, 7)`` TCP pose in the object frame at nominal size."""
  openings: torch.Tensor
  """``(N,)`` total gap between the finger pads before closing (m)."""

  def __len__(self) -> int:
    return len(self.ids)

  def __getitem__(self, rows: torch.Tensor) -> Candidates:
    return Candidates(self.ids[rows], self.grasps[rows], self.openings[rows])

  def to(self, device: str) -> Candidates:
    return Candidates(self.ids.to(device), self.grasps.to(device), self.openings.to(device))


def approach_rotation(azimuth: torch.Tensor, elevation: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
  """``(N, 3, 3)`` world orientation of the TCP (columns: approach, closing, across). The gripper
  comes from ``azimuth`` and ``elevation`` (rad) and points back at the object; at roll 0 it closes
  horizontally."""
  ca, sa, ce, se = azimuth.cos(), azimuth.sin(), elevation.cos(), elevation.sin()
  x = -torch.stack((ce * ca, ce * sa, se), -1)
  y0 = torch.stack((-sa, ca, torch.zeros_like(sa)), -1)
  z0 = torch.linalg.cross(x, y0)
  cr, sr = roll.cos()[:, None], roll.sin()[:, None]
  return torch.stack((x, cr * y0 + sr * z0, cr * z0 - sr * y0), -1)


@functools.lru_cache(maxsize=4)
def grasp_grid(cfg: GraspSamplingConfig) -> dict[str, torch.Tensor]:
  """The settings of every candidate, by its id: angles (deg), grid cells and the opening (m)."""
  turns = lambda n: [360.0 * k / n for k in range(n)]  # noqa: E731
  directions = torch.tensor(
    [(a, e, r) for e in cfg.elevations_deg for a in turns(cfg.azimuth_samples) for r in turns(cfg.roll_samples)],
    dtype=torch.double,
  )
  R = approach_rotation(*torch.deg2rad(directions).T).flatten(1)
  _, first = np.unique(np.round(R.numpy(), 6) + 0.0, axis=0, return_index=True)
  directions = directions[torch.from_numpy(np.sort(first))]
  rest = torch.cartesian_prod(
    torch.arange(cfg.depth_samples).double(), *(torch.arange(n).double() for n in cfg.lateral_samples),
    torch.tensor(cfg.gripper_openings_m, dtype=torch.double),
  )  # fmt: skip
  d, r = len(directions), len(rest)
  rows = torch.cat((directions.repeat_interleave(r, 0), rest.repeat(d, 1)), 1)
  names = ("azimuth_deg", "elevation_deg", "roll_deg", "depth", "closing", "across", "opening_m")
  return dict(zip(names, rows.unbind(1), strict=True))


def sample_candidates(scene: SceneConfig, robot: RobotModel, cfg: GraspSamplingConfig, seed: int) -> Candidates:
  cfg.check_openings(robot.emb)
  grid = grasp_grid(cfg)
  ids = torch.arange(len(grid["depth"]))
  if cfg.num_candidates is not None and cfg.num_candidates < len(ids):
    ids = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))[: cfg.num_candidates].sort().values
  grid, n = {k: v[ids] for k, v in grid.items()}, len(ids)
  R_world = approach_rotation(*(torch.deg2rad(grid[k]) for k in ("azimuth_deg", "elevation_deg", "roll_deg")))
  nominal = torch.tensor(scene.manipulated.nominal_pose[3:], dtype=torch.double).expand(n, 4)
  R = torch.stack([quat_apply_inverse(nominal, R_world[..., k]) for k in range(3)], -1)

  vertices = torch.tensor(object_geometry(scene.manipulated).vertices, dtype=torch.double)
  # The extent depends on the direction only, and there are few of those.
  _, direction = np.unique(np.round(R.flatten(1).numpy(), 9), axis=0, return_inverse=True)
  direction = torch.from_numpy(direction.reshape(-1))
  first = torch.full((int(direction.max()) + 1,), n).scatter_reduce(0, direction, torch.arange(n), "amin")
  p = torch.einsum("vj,djk->dvk", vertices, R[first])
  low3, high3 = p.amin(1)[direction], p.amax(1)[direction]
  cells = torch.tensor([cfg.depth_samples, *cfg.lateral_samples])
  cell = torch.stack([grid[k] for k in ("depth", "closing", "across")], -1)
  # Depth: the fingertips reach at least one step past the near end, at most the far end.
  share = torch.cat(((cell[:, :1] + 1) / cells[0], (cell[:, 1:] + 0.5) / cells[1:]), -1)
  local = low3 + share * (high3 - low3)
  position = torch.einsum("njk,nk->nj", R, local)
  return Candidates(ids, torch.cat((position, quat_unique(quat_from_matrix(R))), -1).float(), grid["opening_m"].float())


def _fill(part: ConvexPart, spacing: float) -> np.ndarray:
  """Points in and on a convex part."""
  lo, hi = part.vertices.min(0), part.vertices.max(0)
  p = box_grid((hi - lo) / 2, spacing) + (lo + hi) / 2
  p = p[(p @ part.planes[:, :3].T + part.planes[:, 3]).max(1) < 1e-6]
  return np.concatenate((p, part.vertices))


class GeometricFilter:
  """Conservative tests of the open gripper at a candidate pose: it drops only what cannot work."""

  def __init__(self, scene: SceneConfig, robot: RobotModel, cfg: GraspEvaluationConfig, device: str):
    self.scene, self.cfg, self.device = scene, cfg, device
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float, device=device)  # noqa: E731
    g = robot.gripper
    self.object = object_geometry(scene.manipulated, device)
    self.nominal = t(scene.manipulated.nominal_pose)
    others = [o for o in scene.objects if o.name != scene.manipulated_object]
    self.others = [(object_geometry(o, device), t(o.nominal_pose)) for o in others]
    self.points = [t(np.concatenate([_fill(p, POINT_SPACING_M) for p in f])) for f in g.fingers]
    self.points.append(t(np.concatenate([_fill(p, 2 * POINT_SPACING_M) for p in g.palm])))
    self.slide = [t(a) for a in g.slide] + [torch.zeros(3, device=device)]
    self.planes = [[t(p.planes) for p in f] for f in (*g.fingers, g.palm)]
    # The object's own surface, for walls thinner than the spacing of the gripper's points.
    surface = []
    for part in self.object.parts:
      mesh = trimesh.Trimesh(part.vertices, part.faces, process=False)
      surface += [part.vertices, trimesh.sample.sample_surface(mesh, 150, seed=0)[0]]
    self.surface = t(np.concatenate(surface))
    x = torch.linspace(g.pad_x[0], g.pad_x[1], 8, device=device)
    z = torch.linspace(g.pad_z[0], g.pad_z[1], 8, device=device)
    self.pad = torch.stack(torch.meshgrid(x, z, indexing="ij"), -1).reshape(-1, 2)

  def _between_pads(self, grasps: torch.Tensor, opening: float) -> torch.Tensor:
    """Share of the pad area with some of the object in front of it."""
    m = max(2, round(opening / LINE_SPACING_M))
    y = (torch.arange(m, device=self.device) + 0.5) / m * opening - opening / 2
    p = torch.cat((self.pad[:, None, :1].expand(-1, m, 1), y[None, :, None].expand(len(self.pad), m, 1),
                   self.pad[:, None, 1:].expand(-1, m, 1)), -1).reshape(-1, 3)  # fmt: skip
    inside = self.object.signed_distance(self._place(p, grasps)) < 0
    return inside.reshape(len(grasps), len(self.pad), m).any(-1).float().mean(-1)

  @staticmethod
  def _place(points: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    n, m = len(pose), len(points)
    return pose[:, None, :3] + quat_apply(pose[:, None, 3:].expand(n, m, 4), points.expand(n, m, 3))

  def __call__(self, candidates: Candidates) -> tuple[torch.Tensor, dict[str, int]]:
    """``(N,)`` feasible, and how many each test dropped."""
    c = candidates.to(self.device)
    tolerance = self.cfg.penetration_tolerance_m
    ok = torch.zeros(len(c), dtype=torch.bool, device=self.device)
    dropped = {"overlap": 0, "scene_collision": 0, "nothing_between_pads": 0}
    for opening in c.openings.unique().tolist():
      for ids in (c.openings == opening).nonzero().squeeze(-1).split(CHUNK):
        # The object's surface in the TCP frame against the gripper's parts, then the reverse.
        grasps = c.grasps[ids]
        good = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        surface = self._place(self.surface, invert(grasps))
        for slide, parts in zip(self.slide, self.planes, strict=True):
          moved = surface - slide * opening / 2
          for planes in parts:
            depth = (moved @ planes[:, :3].T + planes[:, 3]).amax(-1).amin(-1)
            good &= depth > -tolerance
        ids, grasps = self._keep(ids, grasps, good, dropped, "overlap")
        points = torch.cat([p + s * opening / 2 for p, s in zip(self.points, self.slide, strict=True)])
        if len(ids):
          good = (self.object.signed_distance(self._place(points, grasps)) > -tolerance).all(-1)
          ids, grasps = self._keep(ids, grasps, good, dropped, "overlap")
        if len(ids):
          world = compose(self.nominal.expand(len(ids), 7), grasps)
          good = torch.ones(len(ids), dtype=torch.bool, device=self.device)
          for geometry, pose in self.others:
            tcp = compose(invert(pose).expand(len(ids), 7), world)
            good &= (geometry.signed_distance(self._place(points, tcp)) > -tolerance).all(-1)
          ground = self.scene.ground_altitude
          if ground is not None:
            good &= (self._place(points, world)[..., 2] > ground - tolerance).all(-1)
          ids, grasps = self._keep(ids, grasps, good, dropped, "scene_collision")
        if len(ids):
          good = self._between_pads(grasps, opening) >= max(self.cfg.min_pad_contact, 1e-6)
          ids, grasps = self._keep(ids, grasps, good, dropped, "nothing_between_pads")
        ok[ids] = True
    return ok.to(candidates.ids.device), dropped

  @staticmethod
  def _keep(ids, grasps, good, dropped, name):
    dropped[name] += int((~good).sum())
    return ids[good], grasps[good]
