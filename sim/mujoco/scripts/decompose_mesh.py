"""Decompose any non-convex mesh into convex collision parts using CoACD.

Exports one OBJ per convex hull (``part_00.obj``, ``part_01.obj``, ...) into an
output directory that can be referenced directly from a scene JSON via
``"collision_asset_path": "<path/to/collision>"``.

  python scripts/decompose_mesh.py path/to/mesh.obj [-o path/to/collision]
                                   [--max-hulls 16] [--threshold 0.05]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np


def _load_mesh(path: Path):
  import trimesh

  loaded = trimesh.load(str(path), force="mesh", process=False)
  if isinstance(loaded, trimesh.Scene):
    meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
    if not meshes:
      raise ValueError(f"no triangle meshes found in {path}")
    loaded = trimesh.util.concatenate(meshes)
  if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
    raise ValueError(f"expected a non-empty triangle mesh, got {type(loaded).__name__}")
  # Loading splits a vertex per texture coordinate (and normal), which opens the
  # mesh along its texture seams. Collision only needs positions: weld them back.
  loaded.merge_vertices(merge_tex=True, merge_norm=True)
  return loaded


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
  lines = [f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in verts]
  lines += [f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}" for a, b, c in faces]
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_mujoco_compile(part_paths: list[Path]) -> tuple[float, int]:
  """Compile all exported parts in MuJoCo and return (total_volume, total_hull_verts)."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="obj")
  body.add_freejoint(name="obj_joint")
  for i, p in enumerate(part_paths):
    name = f"part_{i:02d}"
    spec.add_mesh(name=name, file=str(p))
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, density=1.0)
  model = spec.compile()
  total_verts = sum(int(model.mesh_vertnum[i]) for i in range(model.nmesh))
  return float(model.body_mass[1]), total_verts


def decompose(
  mesh_path: Path,
  out_dir: Path,
  *,
  threshold: float = 0.05,
  max_hulls: int = 16,
  max_hull_verts: int = 64,
  preprocess_mode: str = "auto",
  resolution: int = 2000,
  mcts_iterations: int = 150,
  seed: int = 0,
  verbose: bool = False,
) -> list[Path]:
  try:
    import coacd
  except ImportError as exc:
    raise SystemExit(
      "coacd is required for convex decomposition. Install it with: pip install coacd"
    ) from exc

  mesh = _load_mesh(mesh_path)
  if not verbose:
    coacd.set_log_level("error")

  coacd_mesh = coacd.Mesh(
    np.asarray(mesh.vertices, dtype=np.float64),
    np.asarray(mesh.faces, dtype=np.int32),
  )
  parts = coacd.run_coacd(
    coacd_mesh,
    threshold=threshold,
    max_convex_hull=max_hulls,
    preprocess_mode=preprocess_mode,
    preprocess_resolution=50,
    resolution=resolution,
    mcts_iterations=mcts_iterations,
    decimate=max_hull_verts > 0,
    max_ch_vertex=max_hull_verts if max_hull_verts > 0 else 256,
    seed=seed,
  )
  if not parts:
    raise RuntimeError(f"CoACD returned no convex parts for {mesh_path}")

  out_dir.mkdir(parents=True, exist_ok=True)
  for old in out_dir.glob("part_*.obj"):
    old.unlink()

  written: list[Path] = []
  for i, (verts, faces) in enumerate(parts):
    part_path = out_dir / f"part_{i:02d}.obj"
    _write_obj(part_path, np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))
    written.append(part_path)

  vol_parts, total_verts = _verify_mujoco_compile(written)
  print(f"Decomposed {mesh_path} -> {out_dir}")
  print(f"  parts: {len(written)}, total vertices: {total_verts}")
  print(f"  compiled convex-parts volume: {vol_parts * 1e6:.2f} cm^3")
  if mesh.is_watertight and mesh.volume > 0:
    ratio = vol_parts / float(mesh.volume)
    print(f"  input mesh volume:            {float(mesh.volume) * 1e6:.2f} cm^3 (ratio {ratio:.3f})")
  return written


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("mesh", type=Path, help="input non-convex mesh (.obj, .stl, .ply, ...)")
  parser.add_argument(
    "-o",
    "--output-dir",
    type=Path,
    default=None,
    help="directory for part_XX.obj outputs (default: <mesh_dir>/collision)",
  )
  parser.add_argument(
    "--threshold",
    type=float,
    default=0.05,
    help="CoACD concavity threshold in (0.01, 1.0]; lower = tighter fit, more parts (default: 0.05)",
  )
  parser.add_argument(
    "--max-hulls",
    type=int,
    default=16,
    help="maximum number of convex parts (-1 for unlimited; default: 16)",
  )
  parser.add_argument(
    "--max-hull-verts",
    type=int,
    default=64,
    help="maximum vertices per convex hull (default: 64)",
  )
  parser.add_argument(
    "--preprocess-mode",
    choices=("auto", "on", "off"),
    default="auto",
    help="CoACD manifold preprocessing (default: auto)",
  )
  parser.add_argument(
    "--resolution",
    type=int,
    default=2000,
    help="CoACD sampling resolution (default: 2000)",
  )
  parser.add_argument(
    "--mcts-iterations",
    type=int,
    default=150,
    help="CoACD MCTS iterations (default: 150)",
  )
  parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
  parser.add_argument("--verbose", action="store_true", help="show CoACD logs")
  args = parser.parse_args(argv)

  mesh_path = args.mesh.resolve()
  if not mesh_path.is_file():
    sys.exit(f"mesh file not found: {mesh_path}")
  out_dir = (args.output_dir or (mesh_path.parent / "collision")).resolve()

  decompose(
    mesh_path,
    out_dir,
    threshold=args.threshold,
    max_hulls=args.max_hulls,
    max_hull_verts=args.max_hull_verts,
    preprocess_mode=args.preprocess_mode,
    resolution=args.resolution,
    mcts_iterations=args.mcts_iterations,
    seed=args.seed,
    verbose=args.verbose,
  )


if __name__ == "__main__":
  main()
