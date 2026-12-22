"""Fit the planner's spheres for the arm links with cuRobo's MorphIt, once per robot model.

  python scripts/fit_arm_spheres.py [--max-spheres N]

Writes configs/planning/arm_spheres.json, which ``planner.arm_spheres: curobo`` reads, for the robots
of all scenes. Run it again after changing a robot's collision shapes. Needs cuRobo but no GPU; about
a minute. The base (it stands on the table) and the fingers (cuRobo's spheres stick out 10 mm, into
the object to grasp) keep the rule of ``robot_model.geom_spheres``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import trimesh

from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning.geometry import ConvexPart
from tabletop_sim.planning.robot_model import ARM_SPHERES_FILE, parts_key, robot_model
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR


def fit(job: tuple[str, tuple[ConvexPart, ...], int]) -> tuple[str, list[list[float]]]:
  from curobo.sphere_fit import fit_spheres_to_mesh
  from curobo.types import DeviceCfg

  key, parts, count = job
  torch.set_num_threads(2)
  torch.manual_seed(0)
  np.random.seed(0)
  meshes = [trimesh.Trimesh(p.vertices, p.faces) for p in parts]
  mesh = meshes[0] if len(meshes) == 1 else trimesh.boolean.union(meshes, engine="manifold")
  # The device index makes cuRobo accept the CPU. It takes the count as a maximum.
  device = DeviceCfg(device=torch.device("cpu", 0), dtype=torch.float32)
  found = fit_spheres_to_mesh(mesh, num_spheres=count, device_cfg=device)
  if found.debug_info["fallback_used"] or found.debug_info["used_convex_hull"]:
    raise RuntimeError(f"cuRobo could not fit this link's own shape: {found.debug_info}")
  return key, torch.cat((found.centers, found.radii[:, None]), 1).cpu().double().numpy().round(6).tolist()


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--max-spheres", type=int, help="per link; by default as many as the rule gives it")
  args = p.parse_args()
  names = sorted({load_scene_config(f).robot.embodiment for f in (CONFIGS_DIR / "scenes").glob("*/*.yaml")})
  jobs, label = {}, {}
  for name in names:
    robot = robot_model(get_embodiment(name))
    for link in robot.fitted_links:
      key = parts_key(robot.parts[link])
      jobs[key] = (key, tuple(robot.parts[link]), args.max_spheres or len(robot.spheres[link]))
      label.setdefault(key, link)
  with ProcessPoolExecutor(5) as pool:
    fitted = dict(pool.map(fit, jobs.values()))
  for key, spheres in fitted.items():
    print(f"{label[key]}: {len(spheres)} spheres (at most {jobs[key][2]})")
  lines = [f'"{k}": {{"link": "{label[k]}", "spheres": {json.dumps(v)}}}' for k, v in fitted.items()]
  ARM_SPHERES_FILE.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")
  print(f"{len(names)} robots, {len(fitted)} different links: {ARM_SPHERES_FILE}")


if __name__ == "__main__":
  main()
