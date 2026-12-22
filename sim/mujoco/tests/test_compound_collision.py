"""Multi-part convex collision meshes: config, mass/inertia, budgets, and sim."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from tabletop_sim.scene import read_config
from tabletop_sim.scene import ConfigError, load_scene_config, object_spec
from tabletop_sim.scene.builder import _box_mesh
from tabletop_sim.tasks.common.env_cfg import (
  NCONMAX_PER_EXTRA_GEOM,
  NJMAX_PER_EXTRA_GEOM,
  contact_budgets,
)
from tabletop_sim.tasks.grasp.env_cfg import make_grasp_env_cfg
from task_files import CUBE_SCENE, task_file

SIZE_TASK = task_file("size_variants")
DEVICE = "cuda:0"
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _write(path: Path, data: dict) -> Path:
  path.write_text(json.dumps(data))
  return path


def _write_box_obj(path: Path, extents: tuple[float, float, float], offset=(0.0, 0.0, 0.0)) -> Path:
  verts, faces = _box_mesh(extents)
  v = np.asarray(verts).reshape(-1, 3) + np.asarray(offset, dtype=float)
  tris = np.asarray(faces).reshape(-1, 3)
  lines = [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in v]
  lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in tris]
  path.write_text("\n".join(lines) + "\n")
  return path


def _write_unequal_parts(tmp_path: Path) -> tuple[Path, Path, list[Path]]:
  """Visual mesh + two unequal-volume convex boxes (8:1 volume ratio)."""
  visual = _write_box_obj(tmp_path / "visual.obj", (0.08, 0.04, 0.04))
  col_dir = tmp_path / "collision"
  col_dir.mkdir()
  # Part 0: 40x40x40 mm centered at x=0 (volume 64 cm^3)
  p0 = _write_box_obj(col_dir / "part_00.obj", (0.04, 0.04, 0.04), offset=(0.0, 0.0, 0.0))
  # Part 1: 20x20x20 mm centered at x=+0.05 (volume 8 cm^3)
  p1 = _write_box_obj(col_dir / "part_01.obj", (0.02, 0.02, 0.02), offset=(0.05, 0.0, 0.0))
  return visual, col_dir, [p0, p1]


def _scene_with_mesh_obj(tmp_path: Path, obj: dict) -> Path:
  data = read_config(CUBE_SCENE)
  data["objects"] = [data["objects"][0], obj]
  data["manipulated_object"] = obj["name"]
  data["support_surface"] = {"object": "table"}
  return _write(tmp_path / "scene.json", data)


def _base_mesh_obj(visual: Path, **extra) -> dict:
  obj = {
    "name": "compound",
    "primitive": "mesh",
    "dynamic": True,
    "asset_path": str(visual),
    "density": 1000.0,
    "friction": [1.0, 0.005, 0.0001],
    "color": [0.6, 0.6, 0.6, 1.0],
    "initial_poses": [[-0.25, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]],
  }
  obj.update(extra)
  return obj


def test_collision_directory_and_explicit_list_load(tmp_path):
  visual, col_dir, parts = _write_unequal_parts(tmp_path)
  # Non-mesh files inside collision dir are ignored.
  (col_dir / "README.txt").write_text("ignored")

  s_dir = load_scene_config(
    _scene_with_mesh_obj(tmp_path, _base_mesh_obj(visual, collision_asset_path=str(col_dir)))
  )
  assert s_dir.manipulated.collision_asset_path == col_dir.resolve()
  assert s_dir.manipulated.collision_asset_paths == tuple(p.resolve() for p in parts)
  assert s_dir.manipulated.num_collision_geoms == 2

  s_list = load_scene_config(
    _scene_with_mesh_obj(
      tmp_path, _base_mesh_obj(visual, collision_asset_paths=[str(p) for p in parts])
    )
  )
  assert s_list.manipulated.collision_asset_path is None
  assert s_list.manipulated.collision_asset_paths == tuple(p.resolve() for p in parts)
  assert s_list.manipulated.num_collision_geoms == 2


def test_compound_collision_validation_errors(tmp_path):
  visual, col_dir, parts = _write_unequal_parts(tmp_path)
  empty_dir = tmp_path / "empty"
  empty_dir.mkdir()

  with pytest.raises(ConfigError, match="no .* files"):
    load_scene_config(
      _scene_with_mesh_obj(tmp_path, _base_mesh_obj(visual, collision_asset_path=str(empty_dir)))
    )

  with pytest.raises(ConfigError, match="at most one"):
    load_scene_config(
      _scene_with_mesh_obj(
        tmp_path,
        _base_mesh_obj(
          visual, collision_asset_path=str(col_dir), collision_asset_paths=[str(parts[0])]
        ),
      )
    )

  with pytest.raises(ConfigError, match="cannot be combined"):
    load_scene_config(
      _scene_with_mesh_obj(
        tmp_path,
        _base_mesh_obj(visual, collision_size=[0.04, 0.04, 0.04], collision_asset_path=str(col_dir)),
      )
    )

  with pytest.raises(ConfigError, match="non-empty list"):
    load_scene_config(
      _scene_with_mesh_obj(tmp_path, _base_mesh_obj(visual, collision_asset_paths=[]))
    )

  # Rejected on non-mesh primitives.
  data = read_config(CUBE_SCENE)
  data["objects"][1]["collision_asset_paths"] = [str(parts[0])]
  with pytest.raises(ConfigError, match="only valid for mesh"):
    load_scene_config(_write(tmp_path / "prim.json", data))


def test_compound_mass_is_volume_weighted_and_scales_cubically(tmp_path):
  visual, col_dir, _ = _write_unequal_parts(tmp_path)
  scene = load_scene_config(
    _scene_with_mesh_obj(
      tmp_path, _base_mesh_obj(visual, collision_asset_path=str(col_dir), mass=0.27)
    )
  )
  obj = scene.manipulated

  m1 = object_spec(obj).compile()
  # 1 visual + 2 collision geoms.
  assert m1.ngeom == 3
  assert mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, "compound_collision_00") >= 0
  assert mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, "compound_collision_01") >= 0
  # Total mass equals target mass (NOT N * mass).
  assert float(m1.body_mass[1]) == pytest.approx(0.27, rel=1e-5)
  # Volume ratio is 8:1 at x=0 and x=0.05 -> CoM_x = (1/9) * 0.05.
  assert float(m1.body_ipos[1, 0]) == pytest.approx(0.05 / 9.0, rel=1e-5)

  for s in (0.9, 1.1):
    ms = object_spec(obj, size_scale=s).compile()
    assert float(ms.body_mass[1]) == pytest.approx(0.27 * s**3, rel=1e-5)
    assert float(ms.body_ipos[1, 0]) == pytest.approx((0.05 / 9.0) * s, rel=1e-5)
    np.testing.assert_allclose(ms.body_inertia[1], m1.body_inertia[1] * s**5, rtol=1e-4)


def test_contact_budgets_scale_with_compound_geoms(tmp_path):
  visual, col_dir, _ = _write_unequal_parts(tmp_path)
  single = load_scene_config(CUBE_SCENE)
  compound = load_scene_config(
    _scene_with_mesh_obj(tmp_path, _base_mesh_obj(visual, collision_asset_path=str(col_dir)))
  )
  c0, j0 = contact_budgets(single)
  c1, j1 = contact_budgets(compound)
  # Same number of objects (2), +1 extra collision geom.
  assert c1 - c0 == NCONMAX_PER_EXTRA_GEOM
  assert j1 - j0 == NJMAX_PER_EXTRA_GEOM


@needs_cuda
def test_compound_object_runs_with_size_variants_and_friction_dr(tmp_path):
  visual, col_dir, _ = _write_unequal_parts(tmp_path)
  scene_path = _scene_with_mesh_obj(
    tmp_path, _base_mesh_obj(visual, collision_asset_path=str(col_dir), mass=0.15)
  )
  task_data = read_config(SIZE_TASK)
  task_data["domain_randomization"]["object_size_variants"]["scales"] = [0.9, 1.0, 1.1]
  task_data["domain_randomization"]["friction"]["enabled"] = True
  task_path = _write(tmp_path / "task.json", task_data)

  cfg = make_grasp_env_cfg(scene_path, task_path, num_envs=6)
  env = ManagerBasedRlEnv(cfg, device=DEVICE)
  try:
    obs, _ = env.reset()
    # Both collision geoms should be seated on z=0 (lowest point of part_00 is -0.02 * s).
    z = env.scene["compound"].data.root_link_pos_w[:, 2]
    scales = torch.tensor([0.9, 1.0, 1.1], device=DEVICE)[
      env.sim.world_to_variant["compound"]
    ]
    torch.testing.assert_close(z, 0.02 * scales, atol=1e-4, rtol=1e-4)

    actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=DEVICE)
    for _ in range(5):
      obs, rew, terminated, truncated, _ = env.step(actions)
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(rew).all()
      assert not terminated.any()
  finally:
    env.close()
