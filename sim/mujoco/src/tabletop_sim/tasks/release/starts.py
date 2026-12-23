"""Release start-state datasets: what ``scripts/generate_release_starts.py``
writes and the release reset restores.

A dataset is a ``.pt`` file (a dict of tensors, one row per start state) and a
``<name>.meta.json`` beside it. Poses and positions are relative to the env
origin (world axes); quaternions are (w, x, y, z).

  robot_joint_pos, robot_joint_vel   (N, J)  every robot joint, ``joint_names`` order
  robot_joint_pos_target             (N, J)  the last position command
  object_root_state                  (N, 13) pos, quat, lin vel, ang vel
  support_root_state                 (N, S, 13) reference objects, ``support_names`` order
  goal_pose                          (N, 7)  the clean release goal (not symmetry-reduced)
  reference_pose                     (N, 7)  the reference frame, symmetry-adjusted
  transport_goal_pose                (N, 7)  the perturbed destination the transport was given
  variant_scale                      (N,)    size-variant factor of the manipulated object
  physics_state.KEYS                         the physics multipliers it was simulated with
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from tabletop_sim.scene.config import ConfigError, SceneConfig
from tabletop_sim.scene.release_config import ReleaseTaskConfig
from tabletop_sim.tasks.common.mdp import physics_state

FORMAT_VERSION = 2
"""1: the scripted generator's (no recorded physics; placed by an anchor)."""
TENSOR_KEYS = (
  "robot_joint_pos",
  "robot_joint_vel",
  "robot_joint_pos_target",
  "object_root_state",
  "support_root_state",
  "goal_pose",
  "reference_pose",
  "transport_goal_pose",
  "variant_scale",
  *physics_state.KEYS,
)


def meta_path(dataset: Path) -> Path:
  return dataset.with_suffix(".meta.json")


def _scene_params(scene: SceneConfig) -> dict[str, Any]:
  """Everything about the scene that shapes a start state (not its colours or cameras)."""
  objects = []
  for o in scene.objects:
    d = asdict(o)
    for name in ("color", "texture_path", "asset_path", "collision_asset_path"):
      d.pop(name)
    if o.collides:
      d.pop("collides")  # Datasets from before the option have no such key.
    # Files by name, so that a dataset can move between checkouts.
    d["collision_asset_paths"] = [f"{p.parent.name}/{p.name}" for p in o.collision_asset_paths]
    objects.append(d)
  return {
    "scene_name": scene.scene_name,
    "robot": asdict(scene.robot),
    "manipulated_object": scene.manipulated_object,
    "reference_object": scene.reference_object,
    "object_groups": [asdict(g) for g in scene.object_groups],
    "objects": objects,
  }


def generation_key(task: ReleaseTaskConfig, scene: SceneConfig) -> dict[str, Any]:
  """What a dataset must have been made with to serve ``task`` in ``scene``."""
  dr = task.domain_randomization
  friction = asdict(dr.friction)
  friction.pop("support_object")  # Drawn by the release env.
  start = asdict(task.start)
  start.pop("dataset")
  return {
    "scene": _scene_params(scene),
    "goals": asdict(task.goals),
    "start": start,
    "physics": {
      "stiffness_damping_enabled": dr.stiffness_damping_enabled,
      "stiffness_scale_range": dr.stiffness_scale_range,
      "damping_scale_range": dr.damping_scale_range,
      "joint_friction": asdict(dr.joint_friction),
      "friction": friction,
    },
  }


def _differences(want: Any, have: Any, where: str = "") -> list[str]:
  if isinstance(want, dict) and isinstance(have, dict):
    return [
      line
      for k in sorted(set(want) | set(have))
      for line in _differences(want.get(k), have.get(k), f"{where}.{k}" if where else k)
    ]
  if isinstance(want, list) and isinstance(have, list) and len(want) == len(have):
    return [line for i, (w, h) in enumerate(zip(want, have)) for line in _differences(w, h, f"{where}[{i}]")]
  return [] if want == have else [f"{where}: the dataset has {have}, the configs {want}"]


def file_sha256(path: Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def read_meta(dataset: Path) -> dict[str, Any]:
  path = meta_path(dataset)
  if not dataset.is_file() or not path.is_file():
    raise ConfigError(
      f"release start dataset {dataset} (or its {path.name}) not found; generate it with "
      "scripts/generate_release_starts.py"
    )
  return json.loads(path.read_text())


def check_meta(task: ReleaseTaskConfig, scene: SceneConfig, meta: dict[str, Any]) -> None:
  """Raise if the dataset was not generated for this scene, these goals, start settings and
  physics ranges, or these size variants."""
  dataset = task.start.dataset
  again = "regenerate it with scripts/generate_release_starts.py"
  if meta.get("format_version") != FORMAT_VERSION:
    raise ConfigError(
      f"{dataset}: format version {meta.get('format_version')} != {FORMAT_VERSION}; {again}"
    )
  want = json.loads(json.dumps(generation_key(task, scene)))
  wrong = _differences(want, {k: meta.get(k) for k in want})
  if wrong:
    raise ConfigError(f"{dataset} was generated with other settings; {again}:\n  " + "\n  ".join(wrong))
  sizes = task.domain_randomization.object_size_variants
  want_scales = sorted(sizes.scales) if sizes.enabled else [1.0]
  have = set(round(s, 6) for s in meta.get("variant_scales", []))
  missing = [s for s in want_scales if round(s, 6) not in have]
  if missing:
    raise ConfigError(f"{dataset} has no start states for size scales {missing}; {again}")


@dataclass
class ReleaseStarts:
  """A loaded dataset, on the env device."""

  tensors: dict[str, torch.Tensor]
  joint_names: tuple[str, ...]
  support_names: tuple[str, ...]

  @property
  def num_rows(self) -> int:
    return int(self.tensors["variant_scale"].shape[0])

  def rows_for_scales(self, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per env: (first row, row count) of the rows recorded at that env's scale.
    Rows are sorted by scale at load time."""
    have = self.tensors["variant_scale"]
    values, counts = torch.unique_consecutive(have, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    match = (scales[:, None] - values[None, :]).abs() < 1e-5
    if not bool(match.any(dim=1).all()):
      missing = sorted(set(scales[~match.any(dim=1)].tolist()))
      raise ValueError(f"release start dataset has no rows at size scales {missing}")
    idx = match.float().argmax(dim=1)
    return starts[idx], counts[idx]

  @classmethod
  def load(cls, path: Path, device: torch.device | str) -> ReleaseStarts:
    data = torch.load(path, map_location="cpu", weights_only=False)
    tensors = {k: torch.as_tensor(data[k]).float() for k in TENSOR_KEYS}
    order = torch.argsort(tensors["variant_scale"], stable=True)
    tensors = {k: v[order].to(device) for k, v in tensors.items()}
    return cls(tensors, tuple(data["joint_names"]), tuple(data["support_names"]))


def save(path: Path, rows: dict[str, torch.Tensor], joint_names, support_names, meta: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = {k: rows[k].detach().cpu() for k in TENSOR_KEYS}
  payload["joint_names"] = list(joint_names)
  payload["support_names"] = list(support_names)
  torch.save(payload, path)
  meta = {**meta, "format_version": FORMAT_VERSION, "rows": int(rows["variant_scale"].shape[0])}
  meta["sha256"] = file_sha256(path)
  meta_path(path).write_text(json.dumps(meta, indent=2) + "\n")
