"""Show a scene's start poses and a release task's goals in the MuJoCo viewer (env ``wxai_planning``
or ``wxai_mjlab``; no CUDA, no dataset, no policy).

  python scripts/view_goals.py --scene configs/scenes/cup/tabletop_cup_stack_wxai.yaml \\
      --task configs/release/tasks/cup/release_cup_stack.yaml [--seed N]

  blue    the manipulated object where it starts
  orange  the reference object (or group) the goals are relative to
  yellow  the transport goal: the object held, just before the release policy takes over
  green   the release goal: the object after the release

Key R draws a new start as a training reset does (the scene's pose_randomization) and moves the
goals with the reference. It opens on the nominal poses. Nothing is simulated. The transport goal is
drawn without the task's transport_goal_noise, everything at size 1. The poses are printed.
"""

from __future__ import annotations

import argparse
import threading
import time
from types import SimpleNamespace

import mujoco
import mujoco.viewer
import numpy as np
import torch

from mjlab.scene import Scene, SceneCfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from tabletop_sim.embodiments import build_entity_cfg, get_embodiment
from tabletop_sim.scene import load_scene_config, scene_entity_cfgs
from tabletop_sim.scene.config import ConfigError, PlacementUnit
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.scene.validation import validate_layout
from tabletop_sim.tasks.common.mdp.symmetry import closest_symmetric_quat, goal_in_world
from tabletop_sim.tasks.grasp.mdp.events import _sample_disk_and_yaw

START = (0.15, 0.45, 1.0, 1.0)
REFERENCE = (1.0, 0.5, 0.1, 0.3)
TRANSPORT = (1.0, 0.9, 0.1, 0.35)
RELEASE = (0.1, 0.9, 0.25, 1.0)
"""RGBA. The reference is see-through because the release goal is often inside it."""


def _tensor(pose) -> torch.Tensor:
  return torch.as_tensor(pose, dtype=torch.float)[None]


class GoalViewer:
  def __init__(self, scene_file: str, task_file: str, seed: int):
    self.scene = load_scene_config(scene_file)
    self.task = load_release_task_config(task_file)
    self.reference = self.task.validate_scene(self.scene)
    sizes = self.task.domain_randomization.object_size_variants
    try:
      validate_layout(self.scene, max(sizes.scales) if sizes.enabled else 1.0)
      print("start layout: ok, no two objects can overlap at a reset")
    except ConfigError as error:  # Training refuses it. Seeing it helps to fix it.
      print(f"start layout: REFUSED by training\n{error}")
    torch.manual_seed(seed)

    emb = get_embodiment(self.scene.robot.embodiment)
    entities = scene_entity_cfgs(self.scene, build_entity_cfg(emb))
    self.model = m = Scene(SceneCfg(num_envs=1, entities=entities), device="cpu").compile()
    # The viewer also toggles reflections on R: without any, that does not show.
    m.mat_reflectance[:] = 0
    self.data = mujoco.MjData(m)
    if m.nkey:
      mujoco.mj_resetDataKeyframe(m, self.data, 0)
    obj = self.scene.manipulated_object
    self.object_geoms = self._paint(obj, START)
    for name in self.reference.members:
      self._paint(name, REFERENCE)
    self.poses: dict[str, torch.Tensor] = {}
    self.goals: list[tuple[str, torch.Tensor, tuple[float, ...]]] = []
    self.place(randomize=False)

  def _paint(self, name: str, rgba: tuple[float, ...]) -> list[int]:
    """Give the object's visible geoms one flat colour. Returns them."""
    m, body = self.model, self.model.body(f"{name}/{name}").id
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_rgba[g, 3] > 0]
    m.geom_matid[geoms] = -1
    m.geom_rgba[geoms] = rgba
    return geoms

  def _sample(self, unit: PlacementUnit) -> dict[str, torch.Tensor]:
    """The world poses of a unit's members after a reset, as ``reset_unit_in_disk_with_yaw``."""
    pr = unit.pose_randomization
    # The sampler training uses. It takes only the device from the env.
    offset, yaw = _sample_disk_and_yaw(SimpleNamespace(device="cpu"), 1, pr.xy_radius, pr.yaw_range_deg)  # type: ignore[arg-type]
    frame = _tensor(unit.nominal_pose[:3])
    out = {}
    for name in unit.members:
      starts = self.scene.object(name).initial_poses
      p = _tensor(starts[int(torch.randint(len(starts), (1,)))])
      out[name] = torch.cat((frame + offset + quat_apply(yaw, p[:, :3] - frame), quat_mul(yaw, p[:, 3:])), -1)
    return out | {unit.name: torch.cat((frame + offset, quat_mul(yaw, _tensor(unit.nominal_pose[3:]))), -1)}

  def place(self, randomize: bool) -> None:
    for unit in self.scene.placement_units:
      if randomize:
        self.poses |= self._sample(unit)
      else:
        self.poses |= {n: _tensor(self.scene.object(n).nominal_pose) for n in unit.members}
        self.poses[unit.name] = _tensor(unit.nominal_pose)
    m, d = self.model, self.data
    for o in self.scene.objects:
      body, pose = m.body(f"{o.name}/{o.name}"), self.poses[o.name][0].numpy()
      if body.jntnum[0]:
        a = m.jnt_qposadr[body.jntadr[0]]
        d.qpos[a : a + 7] = pose
      else:
        k = m.body_mocapid[body.rootid[0]]  # mjlab puts a static object under a mocap body.
        d.mocap_pos[k], d.mocap_quat[k] = pose[:3], pose[3:]
    mujoco.mj_forward(m, d)

    # The goals in the world, as the start generation and the release env compute them.
    ref, now = self.poses[self.reference.name], self.poses[self.scene.manipulated_object]
    self.goals = []
    goals = self.task.goals
    for label, goal, rgba in (
      ("transport goal", goals.transport_goal_pose, TRANSPORT), ("release goal", goals.release_goal_pose, RELEASE),
    ):  # fmt: skip
      if goal is None:
        continue
      nominal = _tensor(self.reference.nominal_pose[3:])
      pos, quat = goal_in_world(
        ref[:, :3], ref[:, 3:], nominal, self.reference.symmetry, _tensor(goal[:3]), _tensor(goal[3:])
      )
      quat = closest_symmetric_quat(quat, now[:, 3:], self.scene.manipulated.symmetry)
      self.goals.append((label, torch.cat((pos, quat), -1)[0], rgba))

  def describe(self) -> str:
    rows = [(self.scene.manipulated_object, self.poses[self.scene.manipulated_object][0])]
    rows += [(self.reference.name, self.poses[self.reference.name][0])]
    rows += [(label, pose) for label, pose, _ in self.goals]
    if self.task.goals.transport_goal_pose is None:
      rows += [("transport goal", None)]
    return "\n".join(
      f"  {name:16s} " + ("not set in the task" if pose is None else " ".join(f"{v:+.3f}" for v in pose.tolist()))
      for name, pose in rows
    )

  def draw_goals(self, scn: mujoco.MjvScene) -> None:
    """Add a copy of the object at each goal to a viewer or renderer scene."""
    m = self.model
    for _, goal, rgba in self.goals:
      pose = goal.numpy().astype(np.float64)
      for g in self.object_geoms:
        pos, quat, mat = np.zeros(3), np.zeros(4), np.zeros(9)
        mujoco.mju_mulPose(pos, quat, pose[:3], pose[3:], m.geom_pos[g], m.geom_quat[g])
        mujoco.mju_quat2Mat(mat, quat)
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(geom, int(m.geom_type[g]), m.geom_size[g], pos, mat, np.array(rgba, dtype=np.float32))
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
          geom.dataid = 2 * m.geom_dataid[g]  # 2i: mesh i itself, 2i + 1: its convex hull.
        scn.ngeom += 1

  def camera(self, cam: mujoco.MjvCamera) -> None:
    points = [self.poses[self.scene.manipulated_object][0, :3], *(goal[:3] for _, goal, _ in self.goals)]
    cam.lookat[:] = torch.stack(points).mean(0).numpy()
    cam.distance, cam.azimuth, cam.elevation = 0.75, 145.0, -25.0

  def run(self) -> None:
    pressed = threading.Event()

    def key(code: int) -> None:
      if code == ord("R"):
        pressed.set()

    with mujoco.viewer.launch_passive(self.model, self.data, key_callback=key) as viewer:
      with viewer.lock():
        self.camera(viewer.cam)
      randomize = False
      while viewer.is_running():
        if not randomize or pressed.is_set():
          pressed.clear()
          with viewer.lock():
            self.place(randomize)
            viewer.user_scn.ngeom = 0
            self.draw_goals(viewer.user_scn)
          viewer.sync()
          print(("new start" if randomize else "nominal") + "  [x y z qw qx qy qz]\n" + self.describe(), flush=True)
          randomize = True
        time.sleep(0.02)
        viewer.sync()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--scene", required=True, help="scene file with a reference_object")
  parser.add_argument("--task", required=True, help="release task file, for its goals")
  parser.add_argument("--seed", type=int, default=0, help="of the starts R draws")
  args = parser.parse_args()
  GoalViewer(args.scene, args.task, args.seed).run()


if __name__ == "__main__":
  main()
