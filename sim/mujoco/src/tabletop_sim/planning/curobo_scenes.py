"""The collision worlds of cuRobo's lanes, moved instead of loaded.

``BatchMotionPlanner.update_world`` builds every obstacle anew for one lane at a time, which took
longer than the planning. The shapes never change, only where they are and the size of the
manipulated object. So a mesh is given to cuRobo once per size, and after that the arrays of its
``SceneData`` are written for all lanes in one go. ``tests/test_curobo_scenes.py`` and
``scripts/check_planner.py`` compare them with what cuRobo's own loading writes."""

from __future__ import annotations

import numpy as np
import torch

from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply
from tabletop_sim.planning.geometry import ConvexPart
from tabletop_sim.planning.robot_model import _pose, compose, invert
from tabletop_sim.scene.validation import pose_matrix

GROUND = "ground"
GROUND_SIZE_M = (4.0, 4.0, 0.1)


def pose_list(T: np.ndarray) -> list[float]:
  return [float(v) for v in _pose(T)]


class LaneScenes:
  """``data``: cuRobo's ``SceneData``. ``parts``: the obstacles' convex parts by object, ``scaled``:
  the object whose size differs between problems, ``ground``: pose (base frame) of the ground's box."""

  def __init__(self, data, parts: dict[str, tuple[ConvexPart, ...]], scaled: str, ground: np.ndarray | None):
    self.data, self.parts, self.scaled, self.ground = data, parts, scaled, ground
    self.device = data.device_cfg.device
    self._vertices: dict[str, np.ndarray] = {}
    self._sizes: dict[tuple[tuple[str, ...], float], tuple[torch.Tensor, ...]] = {}
    self._boxes: dict[tuple[str, ...], tuple[torch.Tensor, ...]] = {}

  def _mesh_name(self, name: str, k: int, size: float) -> str:
    # cuRobo keeps meshes on the GPU by name, so every size needs a name of its own.
    return f"{name}/{k}@{size if name == self.scaled else 1.0:.6f}"

  def rebuild(self, lane: int, names: list[str], poses: dict[str, np.ndarray], scale: float) -> None:
    """One lane through cuRobo's own loading: the slow way, for the first use of a size and to compare."""
    from curobo.scene import Cuboid, Mesh, Scene

    cuboids, meshes = [], []
    for name in names:
      T = pose_matrix(tuple(poses[name]))
      size = scale if name == self.scaled else 1.0
      for k, part in enumerate(self.parts[name]):
        if part.box is not None:
          G, half = part.box
          at = T @ np.block([[G[:3, :3], size * G[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])
          cuboids.append(Cuboid(name=f"{name}/{k}", pose=pose_list(at), dims=(2 * size * half).tolist()))
          continue
        key = self._mesh_name(name, k, size)
        if key not in self._vertices:
          self._vertices[key] = (part.vertices * size).astype(np.float32)
        meshes.append(Mesh(name=key, pose=pose_list(T), vertices=self._vertices[key], faces=part.faces))
    if self.ground is not None:
      cuboids.append(Cuboid(name=GROUND, pose=pose_list(self.ground), dims=list(GROUND_SIZE_M)))
    self.data.load_from_scene_cfg(Scene(cuboid=cuboids, mesh=meshes), lane)

  def _meshes_of(self, names: tuple[str, ...], size: float) -> tuple[torch.Tensor, ...]:
    """cuRobo's mesh ids and their local bounds (lower, upper) at a size of the scaled object."""
    key = (names, round(size, 6))
    if key not in self._sizes:
      here = [self._mesh_name(n, k, size) for n in names for k, p in enumerate(self.parts[n]) if p.box is None]
      cache = self.data.meshes.wp_cache if self.data.meshes is not None else {}
      if any(n not in cache for n in here):
        self.rebuild(0, list(names), dict.fromkeys(names, np.array([0, 0, 0, 1.0, 0, 0, 0])), size)
      ids = torch.tensor([cache[n].mesh_id for n in here], dtype=torch.int64, device=self.device)
      bounds = [torch.stack(cache[n].get_bounds()) for n in here]
      stacked = torch.stack(bounds) if bounds else torch.zeros(0, 2, 3, device=self.device)
      self._sizes[key] = (ids, stacked[:, 0], stacked[:, 1])
    return self._sizes[key]

  def _boxes_of(self, names: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    """Object, whether it is the scaled one, pose in the object and half extents of every box. The
    ground belongs to the row past the last object."""
    if names not in self._boxes:
      rows = [(i, n == self.scaled, pose_list(p.box[0]), p.box[1]) for i, n in enumerate(names) for p in self.parts[n] if p.box is not None]
      if self.ground is not None:
        rows.append((len(names), False, pose_list(self.ground), np.array(GROUND_SIZE_M) / 2))
      t = lambda k, dtype, shape: torch.tensor(np.array([r[k] for r in rows]).reshape(shape), dtype=dtype, device=self.device)  # noqa: E731
      self._boxes[names] = (t(0, torch.long, -1), t(1, torch.bool, -1), t(2, torch.float, (-1, 7)), t(3, torch.float, (-1, 3)))
    return self._boxes[names]

  def move(self, names: list[str], poses: torch.Tensor, scales: torch.Tensor) -> None:
    """Lanes 0 to L-1 hold the obstacles ``names`` at ``poses`` ``(L, len(names), 7)`` (base frame),
    the scaled object at the sizes ``scales`` ``(L,)``."""
    names_, lanes = tuple(names), len(poses)
    per_lane = [self._meshes_of(names_, s) for s in scales.tolist()]
    still = torch.zeros(lanes, 1, 7, device=self.device)
    still[..., 3] = 1.0
    frames = torch.cat((poses.float(), still), 1)

    boxes = self.data.cuboids
    if boxes is not None:
      of, grows, local, half = self._boxes_of(names_)
      size = torch.where(grows, scales[:, None].float(), 1.0)[..., None]
      n = len(of)
      at = compose(frames[:, of], torch.cat((local[:, :3] * size, local[None, :, 3:].expand(lanes, -1, -1)), -1))
      labels = [f"{m}/{k}" for m in names for k, p in enumerate(self.parts[m]) if p.box is not None]
      labels += [GROUND] if self.ground is not None else []
      boxes.dims[:lanes, :n, :3] = 2 * size * half
      self._place(boxes, lanes, at, torch.zeros_like(at[..., :3]), size * half, [labels] * lanes)
    meshes = self.data.meshes
    if meshes is not None:
      ids, lower, upper = (torch.stack([p[k] for p in per_lane]) for k in range(3))
      of = [i for i, m in enumerate(names) for p in self.parts[m] if p.box is None]
      n = len(of)
      meshes.mesh_ids[:lanes, :n] = ids
      meshes.dims[:lanes, :n, :3] = upper - lower
      # Whole rows, padding too, as cuRobo's own loading leaves them.
      meshes.bounds[:lanes, :n] = 0.0
      meshes.bounds[:lanes, :n, :3], meshes.bounds[:lanes, :n, 4:7] = lower, upper
      labels = [[self._mesh_name(m, k, s) for m in names for k, p in enumerate(self.parts[m]) if p.box is None] for s in scales.tolist()]
      self._place(meshes, lanes, frames[:, of], (lower + upper) / 2, (upper - lower) / 2, labels)

  def _place(self, store, lanes: int, at: torch.Tensor, center: torch.Tensor, half: torch.Tensor, labels: list[list[str]]) -> None:
    """Poses ``at`` ``(L, n, 7)`` and the boxes around the turned shapes, which cuRobo looks at first."""
    n = at.shape[1]
    store.inv_pose[:lanes, :n, :7] = invert(at)
    store.world_bounds[:lanes, :n] = 0.0
    store.world_bounds[:lanes, :n, :3] = at[..., :3] + quat_apply(at[..., 3:], center.expand_as(at[..., :3]))
    turned = matrix_from_quat(at[..., 3:]).abs() @ half.expand_as(at[..., :3])[..., None]
    store.world_bounds[:lanes, :n, 4:7] = turned[..., 0]
    store.enable[:lanes, :n], store.enable[:lanes, n:] = 1, 0
    store.count[:lanes] = n
    for lane in range(lanes):
      store.names[lane] = labels[lane] + [None] * (store.max_n - n)

  def contents(self) -> dict[str, torch.Tensor]:
    """What cuRobo's collision checks read, for comparing: the poses as matrices, and nothing of
    slots that are off."""
    out = {}
    for kind, store in (("boxes", self.data.cuboids), ("meshes", self.data.meshes)):
      if store is None:
        continue
      on = store.enable.bool()[..., None]
      rows = {"rotation": matrix_from_quat(store.inv_pose[..., 3:7]).flatten(-2), "position": store.inv_pose[..., :3],
              "dims": store.dims[..., :3], "world_bounds": store.world_bounds}  # fmt: skip
      if kind == "meshes":
        rows |= {"bounds": store.bounds, "mesh_ids": store.mesh_ids[..., None]}
      out |= {f"{kind}/{k}": torch.where(on, v, torch.zeros_like(v)) for k, v in rows.items()}
      out |= {f"{kind}/enable": store.enable.clone(), f"{kind}/count": store.count.clone()}
    return out


def difference(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> tuple[float, str]:
  """The largest difference between two ``contents`` and where it is."""
  worst = {k: (a[k].double() - b[k].double()).abs().max().item() if a[k].numel() else 0.0 for k in a}
  name = max(worst, key=worst.__getitem__)
  return worst[name], name


__all__ = ["LaneScenes", "difference", "pose_list"]
