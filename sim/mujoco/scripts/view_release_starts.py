"""Step through a release start-state dataset in the MuJoCo viewer (env ``wxai_mjlab``).

  python scripts/view_release_starts.py [--scene YAML] [--task YAML] [--dataset PT] [--row N] [--shuffle]

Shows one row at a time, as it was recorded: the arm's joints, the held object and the
reference objects. Nothing is simulated. The goal is drawn as a green sphere at its centre,
with an arrow along its z axis. For box symmetry the arrow is drawn on the copy nearest the
object; for spin_z, z is the axis the object may spin about. Each row's numbers are printed
to the terminal.

Keys (in the viewer window):
  Right / Down  next row         Left / Up  previous row
  Page Down     10 rows ahead    Page Up    10 rows back
  Home / End    first / last row

The dataset defaults to the task's start.dataset. Its size variants are not rendered: the object
is drawn at scale 1 and the row's scale is printed.
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

from mjlab.scene import Scene, SceneCfg
from tabletop_sim.embodiments import build_entity_cfg, get_embodiment
from tabletop_sim.scene import load_scene_config, scene_entity_cfgs
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.tasks.common.mdp import symmetry
from tabletop_sim.tasks.release import starts as starts_io
from tabletop_sim.tasks.release.env_cfg import DEFAULT_SCENE, DEFAULT_TASK

# GLFW key codes the viewer passes to key_callback.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269
STEPS = {KEY_RIGHT: 1, KEY_DOWN: 1, KEY_LEFT: -1, KEY_UP: -1, KEY_PAGE_DOWN: 10, KEY_PAGE_UP: -10}


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  out = np.zeros(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, dtype=float), np.asarray(q, dtype=float))
  return out


def _quat_inv(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]])


class StartViewer:
  def __init__(self, args: argparse.Namespace):
    self.scene_cfg = load_scene_config(args.scene)
    self.task = load_release_task_config(args.task)
    self.task.validate_scene(self.scene_cfg)
    dataset = Path(args.dataset) if args.dataset else self.task.start.dataset
    if dataset is None:
      raise SystemExit("the task has no start.dataset; pass --dataset")
    data = torch.load(dataset, map_location="cpu", weights_only=False)
    self.rows = {k: torch.as_tensor(data[k]).float().numpy() for k in starts_io.TENSOR_KEYS}
    self.joint_names = list(data["joint_names"])
    self.support_names = list(data["support_names"])
    self.n = len(self.rows["variant_scale"])
    self.order = np.random.default_rng(args.seed).permutation(self.n) if args.shuffle else np.arange(self.n)
    print(f"{dataset}: {self.n} rows; supports {self.support_names}")

    emb = get_embodiment(self.scene_cfg.robot.embodiment)
    entities = scene_entity_cfgs(self.scene_cfg, build_entity_cfg(emb))
    self.model = Scene(SceneCfg(num_envs=1, entities=entities), device="cpu").compile()
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.joint_qpos = [m.jnt_qposadr[m.joint(f"robot/{j}").id] for j in self.joint_names]
    obj = self.scene_cfg.manipulated_object
    self.obj_body = m.body(f"{obj}/{obj}").id
    self.free_qpos, self.mocap = {}, {}
    for name in (obj, *self.support_names):
      body = m.body(f"{name}/{name}")
      if body.jntnum[0]:
        self.free_qpos[name] = m.jnt_qposadr[body.jntadr[0]]
      else:
        self.mocap[name] = int(m.body_mocapid[body.rootid[0]])  # mjlab puts it under a mocap body.
    self.obj = obj
    self.symmetry = self.scene_cfg.manipulated.symmetry
    self.index = min(max(args.row, 0), self.n - 1)
    self.lock = threading.Lock()
    self.dirty = True

  # One row.

  def apply_row(self, k: int) -> None:
    r, d = self.rows, self.data
    mujoco.mj_resetData(self.model, d)
    for adr, value in zip(self.joint_qpos, r["robot_joint_pos"][k]):
      d.qpos[adr] = value
    a = self.free_qpos[self.obj]
    d.qpos[a : a + 7] = r["object_root_state"][k][:7]
    for s, name in enumerate(self.support_names):
      pose = r["support_root_state"][k][s][:7]
      if name in self.mocap:
        d.mocap_pos[self.mocap[name]], d.mocap_quat[self.mocap[name]] = pose[:3], pose[3:]
      else:
        a = self.free_qpos[name]
        d.qpos[a : a + 7] = pose
    mujoco.mj_forward(self.model, d)

  def goal_quat_near_object(self, k: int) -> np.ndarray:
    goal = torch.tensor(self.rows["goal_pose"][k][3:7])[None]
    cur = torch.tensor(self.rows["object_root_state"][k][3:7])[None]
    return symmetry.closest_symmetric_quat(goal, cur, self.symmetry)[0].numpy()

  def describe(self, k: int, position: int) -> str:
    """Row ``k``'s numbers; ``position`` is its place in the viewing order."""
    r = self.rows
    goal, reference = r["goal_pose"][k], r["reference_pose"][k]
    obj = r["object_root_state"][k]
    a_q = reference[3:7]
    offset = _quat_apply(_quat_inv(a_q), obj[:3] - goal[:3])
    g_near = self.goal_quat_near_object(k)
    rot = math.degrees(float(symmetry.rotation_angle(torch.tensor(g_near)[None], torch.tensor(obj[3:7])[None])[0]))
    yaw = math.degrees(2 * math.atan2(a_q[3], a_q[0]))
    speed = float(np.linalg.norm(obj[7:10]))
    return (
      f"row {k} ({position + 1}/{self.n}): scale {r['variant_scale'][k]:.2f}, reference yaw {yaw:+.1f} deg, "
      f"object - goal in the reference frame (mm) [{offset[0] * 1000:+.1f}, {offset[1] * 1000:+.1f}, "
      f"{offset[2] * 1000:+.1f}], rotation from the {self.symmetry} goal {rot:.1f} deg, speed {speed * 1000:.0f} mm/s"
    )

  def draw_goal(self, viewer, k: int) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    goal = self.rows["goal_pose"][k]
    pos = goal[:3]
    q = self.goal_quat_near_object(k)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    mujoco.mjv_initGeom(
      scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.008, 0, 0]), pos, np.eye(3).ravel(),
      np.array([0.1, 0.9, 0.2, 0.6], dtype=np.float32),
    )
    scn.ngeom += 1
    tip = pos + _quat_apply(q, [0.0, 0.0, 0.08])
    mujoco.mjv_initGeom(
      scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
      np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32),
    )
    mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.004, pos, tip)
    scn.ngeom += 1

  # Viewer.

  def key(self, keycode: int) -> None:
    with self.lock:
      if keycode in STEPS:
        self.index = (self.index + STEPS[keycode]) % self.n
      elif keycode == KEY_HOME:
        self.index = 0
      elif keycode == KEY_END:
        self.index = self.n - 1
      else:
        return
      self.dirty = True

  def run(self) -> None:
    with mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.key) as viewer:
      viewer.cam.lookat[:] = self.rows["goal_pose"][self.index][:3]
      viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.0, 200.0, -20.0
      while viewer.is_running():
        with self.lock:
          k, dirty, self.dirty = self.index, self.dirty, False
        if dirty:
          with viewer.lock():
            self.apply_row(self.order[k])
            self.draw_goal(viewer, self.order[k])
          print(self.describe(self.order[k], k), flush=True)
          viewer.sync()
        time.sleep(0.02)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--scene", default=str(DEFAULT_SCENE), help="release scene file")
  parser.add_argument("--task", default=str(DEFAULT_TASK), help="release task file")
  parser.add_argument("--dataset", default=None, help="start .pt (default: the task's start.dataset)")
  parser.add_argument("--row", type=int, default=0, help="position in the viewing order to start at")
  parser.add_argument("--shuffle", action="store_true", help="view the rows in a random order")
  parser.add_argument("--seed", type=int, default=0, help="--shuffle seed")
  args = parser.parse_args()
  StartViewer(args).run()


if __name__ == "__main__":
  main()
