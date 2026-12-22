"""Show a mesh object's collision shape before and after convex decomposition,
side by side in the MuJoCo viewer (plain mujoco: no mjlab, no GPU).

  python scripts/view_collision.py --scene JSON --object NAME
  python scripts/view_collision.py --mesh path/to/mesh.obj [--collision path/to/collision] [--scale S]
                                   [--texture PNG] [--no-viewer]

Left, "original_hull": the visual mesh as one collision geom, i.e. what the
object collides as without a ``collision_asset_path`` (MuJoCo collides every
mesh geom as its convex hull). Right, "decomposed_<N>_parts": each convex part,
one colour per part. With --scene the parts are the object's
``collision_asset_path`` / ``collision_asset_paths``; with --mesh they default
to ``<mesh_dir>/collision`` (``decompose_mesh.py``'s output). Paths and scale
come from the scene JSON through the same loader training uses.

The viewer starts with the "Convex Hull" render flag on (key H toggles it), so
collision geoms are drawn as the hulls MuJoCo actually collides with. The
collision geoms are in group 0 and the textured visual meshes in group 2: keys
0 and 2 toggle them.

Printed per side: hull vertex counts and the hull volume (the sum over parts, so
overlapping parts count twice), next to the visual mesh's own volume (its
triangles' signed volume, approximate when the mesh is not closed).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

_COLORS = (
  (0.90, 0.30, 0.25), (0.25, 0.60, 0.90), (0.35, 0.80, 0.35), (0.95, 0.75, 0.20),
  (0.70, 0.40, 0.85), (0.20, 0.80, 0.80), (0.95, 0.50, 0.70), (0.60, 0.60, 0.60),
)
_ALPHA = 0.55
_MESH_EXTENSIONS = (".obj", ".stl")


def _load_scene_config_module():
  """tabletop_sim.scene.config by file path: it needs only pyyaml, but importing it
  through the package would pull in the mjlab scene builder."""
  path = Path(__file__).resolve().parents[1] / "src" / "tabletop_sim" / "scene" / "config.py"
  spec = importlib.util.spec_from_file_location("_tabletop_scene_config", path)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module  # dataclasses resolves string annotations through it
  spec.loader.exec_module(module)
  return module


def _from_scene(scene_path: Path, name: str) -> dict:
  config = _load_scene_config_module()
  scene = config.load_scene_config(scene_path)
  objects = {o.name: o for o in scene.objects}
  if name not in objects:
    raise SystemExit(f"no object {name!r} in {scene_path}; objects: {sorted(objects)}")
  obj = objects[name]
  if obj.primitive != "mesh":
    raise SystemExit(f"object {name!r} is a {obj.primitive}, not a mesh")
  if obj.collision_size:
    print(f"note: {name!r} collides as a collision_size box {list(obj.collision_size)} in training, "
          "not as the mesh shapes shown here")
  parts = tuple(obj.collision_asset_paths)
  if parts == (obj.asset_path,):
    parts = ()  # no collision_asset_path: the visual mesh is the collision mesh
  return dict(name=name, mesh=obj.asset_path, parts=parts, scale=tuple(obj.scale), texture=obj.texture_path)


def _from_files(mesh: Path, collision: Path | None, scale: float, texture: Path | None) -> dict:
  mesh = mesh.resolve()
  if not mesh.is_file():
    raise SystemExit(f"mesh file not found: {mesh}")
  collision = (collision or mesh.parent / "collision").resolve()
  if collision.is_dir():
    parts = tuple(sorted(p for p in collision.iterdir() if p.is_file() and p.suffix.lower() in _MESH_EXTENSIONS))
  elif collision.is_file():
    parts = (collision,)
  else:
    parts = ()
  if not parts:
    print(f"note: no collision parts at {collision}; showing the original hull only")
  if texture is None:
    candidate = mesh.with_suffix(".png")
    texture = candidate if candidate.is_file() else None
  return dict(name=mesh.stem, mesh=mesh, parts=parts, scale=(scale,) * 3, texture=texture)


def _mesh_extent(mesh: Path, scale) -> np.ndarray:
  spec = mujoco.MjSpec()
  spec.add_mesh(name="m", file=str(mesh), scale=list(scale))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", contype=0, conaffinity=0)
  model = spec.compile()
  verts = model.mesh_vert[model.mesh_vertadr[0]: model.mesh_vertadr[0] + model.mesh_vertnum[0]]
  return verts.max(0) - verts.min(0)


def build(obj: dict) -> tuple[mujoco.MjModel, float]:
  """The model and the x offset of each copy (left at -offset, right at +offset)."""
  extent = _mesh_extent(obj["mesh"], obj["scale"])
  offset = 0.5 * float(extent.max()) + 0.03
  scale = list(obj["scale"])
  spec = mujoco.MjSpec()
  spec.option.gravity = [0.0, 0.0, 0.0]
  material = None
  if obj["texture"] is not None:
    spec.add_texture(name="tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(obj["texture"]))
    mat = spec.add_material(name="mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "tex"
    material = "mat"
  # The visual mesh gets its own asset, so only the collision copy carries a hull.
  spec.add_mesh(name="visual", file=str(obj["mesh"]), scale=scale)

  def add_visual(body):
    kwargs = {"material": material} if material else {"rgba": [0.8, 0.8, 0.8, 1.0]}
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="visual", contype=0, conaffinity=0,
                  group=2, density=0.0, **kwargs)

  def add_collision(body, mesh_name: str, file: Path, color):
    mesh = spec.add_mesh(name=mesh_name, file=str(file), scale=scale)
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX  # body mass = hull volume at density 1
    body.add_geom(name=mesh_name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name,
                  rgba=[*color, _ALPHA], group=0, density=1.0)

  left = spec.worldbody.add_body(name="original_hull", pos=[-offset if obj["parts"] else 0.0, 0.0, 0.0])
  add_visual(left)
  add_collision(left, "original", obj["mesh"], _COLORS[0])
  if obj["parts"]:
    right = spec.worldbody.add_body(name=f"decomposed_{len(obj['parts'])}_parts", pos=[offset, 0.0, 0.0])
    add_visual(right)
    for i, part in enumerate(obj["parts"]):
      add_collision(right, f"part_{i:02d}", part, _COLORS[(i + 1) % len(_COLORS)])
  return spec.compile(), offset


def _hull_verts(model: mujoco.MjModel, mesh_id: int) -> int:
  adr = model.mesh_graphadr[mesh_id]
  return int(model.mesh_graph[adr]) if adr >= 0 else int(model.mesh_vertnum[mesh_id])


def _visual_volume(model: mujoco.MjModel) -> tuple[float, int]:
  """Signed volume of the visual mesh's triangles and its count of open edges."""
  m = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "visual")
  v = model.mesh_vert[model.mesh_vertadr[m]: model.mesh_vertadr[m] + model.mesh_vertnum[m]].astype(float)
  f = model.mesh_face[model.mesh_faceadr[m]: model.mesh_faceadr[m] + model.mesh_facenum[m]]
  a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
  volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
  edges = np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
  _, counts = np.unique(edges, axis=0, return_counts=True)
  return abs(volume), int((counts == 1).sum())


def report(model: mujoco.MjModel, obj: dict) -> None:
  cm3 = 1.0e6
  volume, open_edges = _visual_volume(model)
  print(f"object {obj['name']}: {obj['mesh']}")
  print(f"  scale {list(obj['scale'])}")
  closed = "closed" if open_edges == 0 else f"not closed, {open_edges} open edges: approximate"
  print(f"  visual mesh volume:    {volume * cm3:9.2f} cm^3 ({closed})")
  for body_id in range(1, model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id and model.geom_contype[g]]
    verts = [_hull_verts(model, int(model.geom_dataid[g])) for g in geoms]
    hull_volume = float(model.body_mass[body_id])
    ratio = f", visual / hull {volume / hull_volume:.3f}" if hull_volume > 0 else ""
    print(f"  {name}: {len(geoms)} geom(s), hull vertices {verts if len(verts) <= 16 else sum(verts)}")
    print(f"    hull volume:         {hull_volume * cm3:9.2f} cm^3{ratio}")


def view(model: mujoco.MjModel, offset: float) -> None:
  import mujoco.viewer

  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
      viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = True
      viewer.opt.label = mujoco.mjtLabel.mjLABEL_BODY
      viewer.cam.lookat[:] = [0.0, 0.0, 0.0]
      viewer.cam.distance = 6.0 * offset
      viewer.cam.azimuth = 90.0
      viewer.cam.elevation = -25.0
    while viewer.is_running():
      viewer.sync()
      time.sleep(0.03)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--scene", type=Path, help="scene JSON to read the object from")
  parser.add_argument("--object", help="object name in --scene")
  parser.add_argument("--mesh", type=Path, help="visual mesh (instead of --scene)")
  parser.add_argument("--collision", type=Path, default=None,
                      help="with --mesh: directory of convex parts, or one mesh (default: <mesh_dir>/collision)")
  parser.add_argument("--scale", type=float, default=1.0, help="with --mesh: uniform mesh scale")
  parser.add_argument("--texture", type=Path, default=None,
                      help="with --mesh: texture image (default: <mesh>.png if it exists)")
  parser.add_argument("--no-viewer", action="store_true", help="print the summary only")
  args = parser.parse_args()
  if (args.scene is None) == (args.mesh is None):
    parser.error("give either --scene and --object, or --mesh")
  if args.scene is not None:
    if not args.object:
      parser.error("--scene needs --object")
    obj = _from_scene(args.scene, args.object)
  else:
    obj = _from_files(args.mesh, args.collision, args.scale, args.texture)
  model, offset = build(obj)
  report(model, obj)
  if not args.no_viewer:
    view(model, offset)


if __name__ == "__main__":
  main()
