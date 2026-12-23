"""What touches what, from MuJoCo's own collision shapes: plain MuJoCo on recorded or planned joint
positions, so neither the planner's spheres nor its distances are involved."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning.config import ExecutionConfig
from tabletop_sim.planning.executor import MotionLog, TrajectoryExecutor
from tabletop_sim.planning.planner import Plan
from tabletop_sim.planning.recording import MODEL_FILE, Recorder
from tabletop_sim.planning.rendering import SceneRenderer, label, montage, recording_video, save_image
from tabletop_sim.planning.robot_model import BASE_LINK
from tabletop_sim.planning.sim import PlanningSim
from tabletop_sim.scene.config import SceneConfig

CUTOFF_M = 0.10
"""Distances above this are not measured."""
RECORD_SUBSTEPS = 5
"""Physics steps between recorded states (10 ms)."""
PLAN_STRIDE = 2
"""Every how many samples of a plan are measured (0.04 s)."""
NUDGES_M = np.array([[0, 0, 0], *(s * np.array(v) for s in (1e-5, 1e-4) for v in ((1, 0.7, 0.4), (-1, -0.7, -0.4), (0.3, -1, 0.8), (-0.6, 0.5, -1)))])
"""Tried in turn where MuJoCo gives a distance of 0 (``RealShapes._distance``)."""
ROBOT, OBJECT = "robot", "object"
RED = (0.9, 0.1, 0.1, 1.0)
FINGER_NAMES = {"carriage_left": "left finger", "carriage_right": "right finger", "link_6": "gripper body"}


@dataclass
class Gap:
  distance: float
  """Smallest distance (m) between two shapes, negative where they overlap; ``CUTOFF_M`` if larger."""
  part: str
  """What moves: an arm link, a finger, the gripper body or the carried object."""
  obstacle: str
  point: tuple[float, float, float]
  """Midway between the closest points (world)."""


class RealShapes:
  """The compiled scene, posed at will. The manipulated object has its nominal size."""

  def __init__(self, scene: SceneConfig, model: mujoco.MjModel):
    self.model, self.data = model, mujoco.MjData(model)
    emb = get_embodiment(scene.robot.embodiment)
    self.held = scene.manipulated_object
    self._arm = [int(model.joint(f"robot/{j}").qposadr[0]) for j in emb.arm_joint_names]
    self._carriages = [int(model.joint(f"robot/{j}").qposadr[0]) for j in emb.gripper_joint_names]
    self._object = int(model.jnt_qposadr[model.body(f"{self.held}/{self.held}").jntadr[0]])
    self._tcp = int(model.site(f"robot/{emb.tcp_site}").id)
    support = scene.support_surface.object if scene.support_surface is not None else None
    reference = scene.touchable_reference
    self.obstacles = tuple(n for n in (support, *reference) if n is not None)
    self.reference = tuple(reference)
    shapes: dict[str, list[int]] = {}
    for g in range(model.ngeom):
      if model.geom_contype[g] or model.geom_conaffinity[g]:
        entity, _, body = model.body(model.geom_bodyid[g]).name.partition("/")
        if entity != "robot":
          shapes.setdefault(entity, []).append(g)
        elif body != BASE_LINK:
          shapes.setdefault(FINGER_NAMES.get(body, body), []).append(g)
    self._shapes = {n: s for n, s in shapes.items() if n in (self.held, *self.obstacles)}
    self.robot_parts = tuple(n for n in shapes if n not in scene_names(scene))
    self._shapes |= {n: shapes[n] for n in self.robot_parts}

  def set_state(self, qpos: np.ndarray, mocap_pos: np.ndarray, mocap_quat: np.ndarray) -> None:
    self.data.qpos[:], self.data.mocap_pos[:], self.data.mocap_quat[:] = qpos, mocap_pos, mocap_quat
    self._update()

  def set_arm(self, joints: np.ndarray, carriage: float | None = None) -> None:
    self.data.qpos[self._arm] = joints
    if carriage is not None:
      self.data.qpos[self._carriages] = carriage
    self._update()

  def _update(self) -> None:
    mujoco.mj_kinematics(self.model, self.data)

  @property
  def tcp(self) -> tuple[np.ndarray, np.ndarray]:
    """Position and rotation matrix (world)."""
    return self.data.site_xpos[self._tcp].copy(), self.data.site_xmat[self._tcp].reshape(3, 3).copy()

  def object_in_tcp(self) -> tuple[np.ndarray, np.ndarray]:
    p, R = self.tcp
    turn = np.zeros(9)
    mujoco.mju_quat2Mat(turn, self.data.qpos[self._object + 3 : self._object + 7])
    return R.T @ (self.data.qpos[self._object : self._object + 3] - p), R.T @ turn.reshape(3, 3)

  def carry(self, held: tuple[np.ndarray, np.ndarray]) -> None:
    """Put the object where the gripper, as it is posed now, holds it (``object_in_tcp``)."""
    p, R = self.tcp
    self.data.qpos[self._object : self._object + 3] = p + R @ held[0]
    mujoco.mju_mat2Quat(self.data.qpos[self._object + 3 : self._object + 7], (R @ held[1]).ravel())
    self._update()

  def gap(self, part: str, obstacle: str) -> Gap:
    m, d = self.model, self.data
    best, points, segment = CUTOFF_M, np.zeros(3), np.zeros(6)
    for a in self._shapes[part]:
      for b in self._shapes[obstacle]:
        apart = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b]
        if apart >= best:
          continue
        distance = self._distance(a, b, best, segment)
        if distance < best:
          best, points = distance, (segment[:3] + segment[3:]) / 2
    return Gap(float(best), part, obstacle, tuple(float(v) for v in points))

  def _reach(self, g: int, axis: np.ndarray) -> tuple[float, float]:
    """The interval a shape covers along a unit ``axis`` (world)."""
    m, d = self.model, self.data
    at, turn = float(axis @ d.geom_xpos[g]), d.geom_xmat[g].reshape(3, 3)
    local, size, kind = turn.T @ axis, m.geom_size[g], m.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
      k = m.geom_dataid[g]
      along = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ local
      return at + float(along.min()), at + float(along.max())
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
      half = float(np.abs(local) @ size)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      half = float(size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      half = float(size[0] + abs(local[2]) * size[1])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
      half = float(np.hypot(local[0], local[1]) * size[0] + abs(local[2]) * size[1])
    else:
      raise NotImplementedError(f"collision shape of type {kind}")
    return at - half, at + half

  def _apart(self, a: int, b: int, axis: np.ndarray) -> float:
    """The gap between two convex shapes along ``axis``: positive proves that they do not touch."""
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
      return -np.inf
    (a0, a1), (b0, b1) = self._reach(a, axis / length), self._reach(b, axis / length)
    return max(b0 - a1, a0 - b1)

  def _distance(self, a: int, b: int, cutoff: float, segment: np.ndarray) -> float:
    """``mj_geomDistance``, corrected. For boxes and meshes that are apart, MuJoCo 3.11 now and then
    returns 0 (2 % of the box pairs near the table), or the distance with the sign of an overlap (1 in
    5000 for the tape near the box). An overlap is believed only if no gap shows along the line between
    the two points it gives; after a 0, moving one shape by 0.01 mm gives the right value."""
    m, d = self.model, self.data
    kept, distance = d.geom_xpos[a].copy(), 0.0
    for nudge in NUDGES_M:
      d.geom_xpos[a] = kept + nudge
      distance = mujoco.mj_geomDistance(m, d, a, b, cutoff, segment)
      if distance < 0:
        gap = self._apart(a, b, segment[3:] - segment[:3])
        distance = min(gap, cutoff) if gap > 0 else distance
      if distance != 0:
        break
    d.geom_xpos[a] = kept
    return distance

  def gaps(self, held: bool) -> list[Gap]:
    """Every robot part against every obstacle. ``held``: the manipulated object is carried, so it is
    not one of them, and is itself measured against the reference objects."""
    obstacles = self.obstacles if held else (*self.obstacles, self.held)
    out = [self.gap(p, o) for p in self.robot_parts for o in obstacles]
    return out + [self.gap(self.held, o) for o in self.reference] if held else out


def scene_names(scene: SceneConfig) -> tuple[str, ...]:
  return ("ground", *(o.name for o in scene.objects))


def path_gaps(
  shapes: RealShapes, positions: np.ndarray, held: tuple[np.ndarray, np.ndarray] | None = None
) -> list[tuple[int, Gap]]:
  """For every pair of a part and an obstacle, the sample of the joint path ``(T, 6)`` where they are
  closest, and that gap. The rest of the scene stays as it is posed."""
  best: dict[tuple[str, str], tuple[int, Gap]] = {}
  for k, q in enumerate(positions):
    shapes.set_arm(q)
    if held is not None:
      shapes.carry(held)
    for gap in shapes.gaps(held is not None):
      key = (gap.part, gap.obstacle)
      if key not in best or gap.distance < best[key][1].distance:
        best[key] = (k, gap)
  return list(best.values())


def distance_to_path(point: np.ndarray, path: np.ndarray) -> float:
  """From a point to the line through the samples ``(T, 3)``."""
  a, step = path[:-1], np.diff(path, axis=0)
  along = ((point - a) * step).sum(1) / np.maximum((step**2).sum(1), 1e-12)
  nearest = np.concatenate((path[:1], a + np.clip(along, 0, 1)[:, None] * step))
  return float(np.linalg.norm(nearest - point, axis=1).min())


@dataclass(eq=False)  # Equal means the same one: tensors cannot be compared.
class Motion:
  """One planned motion an executor followed."""

  plan: Plan
  first: int
  """Index of its first control step since the executor was made."""
  last: int
  held: np.ndarray
  """Per env: the object was in the gripper when it began."""
  start: tuple[np.ndarray, np.ndarray, np.ndarray]
  """The states it began from, like ``Recorder.states`` but for one moment."""


class TracedExecutor(TrajectoryExecutor):
  """Also keeps the plans it followed, the largest force of every control step between the robot or
  the held object and each obstacle, and the states every ``RECORD_SUBSTEPS`` physics steps."""

  def __init__(self, sim: PlanningSim, cfg: ExecutionConfig):
    super().__init__(sim, cfg)
    self.motions: list[Motion] = []
    self.forces: list[dict[tuple[str, str], np.ndarray]] = []
    self.recorder = Recorder(sim, self, torch.arange(sim.num_envs, device=sim.device), RECORD_SUBSTEPS)
    self.recorder.__enter__()
    self.observers.append(self._trace)

  def _trace(self) -> None:
    sim = self.sim
    support = (sim.support_name,) if sim.support_name is not None else ()
    force = {(ROBOT, n): sim.robot_contact((n,)) for n in (*support, *sim.reference_names)}
    force |= {(OBJECT, n): sim.object_contact((n,)) for n in sim.reference_names}
    self.forces.append({k: v.cpu().numpy() for k, v in force.items()})

  def follow_plan(self, plan: Plan, **kwargs) -> MotionLog:
    first, held = len(self.forces), self.sim.grasped.cpu().numpy()
    now = Recorder(self.sim, self, self.recorder.envs)
    now._observe()
    start = tuple(s[0] for s in now.states())
    log = super().follow_plan(plan, **kwargs)
    self.motions.append(Motion(plan, first, len(self.forces), held, start))
    return log


class CollisionReport:
  """What the motions of a ``TracedExecutor`` touched. Make it when they are done."""

  def __init__(self, scene: SceneConfig, executor: TracedExecutor):
    self.scene, self.executor = scene, executor
    self.limit = executor.cfg.collision_force_n
    self.dt = executor.recorder.dt
    self.per_step = round(executor.sim.step_dt / self.dt)
    self.states = executor.recorder.states()
    self.shapes = RealShapes(scene, executor.sim.env.sim.mj_model)

  def _pose(self, frame: int, env: int) -> None:
    self.shapes.set_state(*(s[frame, env] for s in self.states))

  def describe(self, motion: Motion, env: int) -> dict:
    """The plan against the real shapes, the largest forces, and as ``hit`` the first contact above
    the force limit, if there was one."""
    shapes, forces = self.shapes, self.executor.forces[motion.first : motion.last]
    begin = motion.first * self.per_step
    plan = motion.plan.positions[env, : int(motion.plan.steps[env])].cpu().numpy().astype(float)
    kept = np.unique(np.append(np.arange(0, len(plan), PLAN_STRIDE), len(plan) - 1))
    shapes.set_state(*(s[env] for s in motion.start))
    held = shapes.object_in_tcp() if motion.held[env] else None
    planned = {(g.part, g.obstacle): g for _, g in path_gaps(shapes, plan[kept], held)}
    closest = min(planned.values(), key=lambda g: g.distance)
    peak = {key: np.array([f[key][env] for f in forces]) for key in forces[0]}
    path = []
    for q in plan:
      shapes.set_arm(q)
      path.append(shapes.tcp[0])
    path, off = np.array(path), []
    for f in range(begin, min(motion.last * self.per_step, len(self.states[0]))):
      self._pose(f, env)
      off.append(distance_to_path(shapes.tcp[0], path))
    out = {
      "off_path_mm": max(off) * 1e3, "off_path_seconds": int(np.argmax(off)) * self.dt,
      "plan_seconds": (len(plan) - 1) * motion.plan.dt,
      "plan_closest": {"mm": closest.distance * 1e3, "part": closest.part, "obstacle": closest.obstacle},
      "force_n": {f"{who}-{what}": float(v.max()) for (who, what), v in peak.items()},
    }
    hits = [(int((v > self.limit).argmax()), key) for key, v in peak.items() if v.max() > self.limit]
    if not hits:
      return out
    # Within the first control step above the limit, the moment and the part that came closest.
    step, (who, obstacle) = min(hits)
    frame, gap, tcp = -1, None, np.zeros(3)
    first = min(begin + step * self.per_step, len(self.states[0]) - 1)
    for f in range(first, min(first + self.per_step, len(self.states[0]))):
      self._pose(f, env)
      for part in shapes.robot_parts if who == ROBOT else (shapes.held,):
        g = shapes.gap(part, obstacle)
        if gap is None or g.distance < gap.distance:
          frame, gap, tcp = f, g, shapes.tcp[0]
    assert gap is not None
    before = planned.get((gap.part, gap.obstacle))
    v = peak[who, obstacle]
    out["hit"] = {
      "part": gap.part, "obstacle": gap.obstacle, "force_n": float(v.max()), "overlap_mm": -gap.distance * 1e3,
      "seconds": (frame - begin) * self.dt, "motion_seconds": (motion.last - motion.first) * self.per_step * self.dt,
      "control_steps": int((v > self.limit).sum()),
      "planned_gap_mm": None if before is None else before.distance * 1e3,
      "planned_touch": before is not None and before.distance < 0,
      "off_path_mm": distance_to_path(tcp, path) * 1e3,
      "point": gap.point, "frame": frame,
    }  # fmt: skip
    return out

  def all_hits(self) -> list[tuple[Motion, int, dict]]:
    """Every contact above the limit in any motion of an env that had a plan."""
    out = []
    for motion in self.executor.motions:
      forces = self.executor.forces[motion.first : motion.last]
      touched = np.max([np.max(list(f.values()), axis=0) for f in forces], axis=0) > self.limit
      for env in np.flatnonzero(touched & motion.plan.success.cpu().numpy()):
        out.append((motion, int(env), self.describe(motion, int(env))["hit"]))
    return out

  def save(self, folder: Path, hits: list[tuple[str, Motion, int, dict]], videos: int) -> None:
    """``hits.png``, two views of every ``(name, motion, env, hit)``, and videos of the first few."""
    if not hits:
      return
    folder.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(self.shapes.model, str(folder / MODEL_FILE))
    view, images = SceneRenderer(self.scene, 640, 480, mujoco.MjModel.from_binary_path(str(folder / MODEL_FILE))), []
    every = max(1, round(0.04 / self.dt))
    for k, (name, motion, env, hit) in enumerate(hits):
      view.data.qpos[:], view.data.mocap_pos[:], view.data.mocap_quat[:] = (s[hit["frame"], env] for s in self.states)
      text = f"{name}: {hit['part']} on {hit['obstacle']}\n{hit['force_n']:.1f} N, overlap {hit['overlap_mm']:.1f} mm"
      for azimuth in (130, 230):
        view.look_at(hit["point"], 0.35, azimuth, -20)
        images.append(label(view.frame(lambda v, p=hit["point"]: v.sphere(p, 0.004, RED)), text))
      if k < videos:
        frames = slice(max(motion.first * self.per_step - 1, 0), motion.last * self.per_step, every)
        file = folder / f"{name}_{hit['part'].replace(' ', '_')}_on_{hit['obstacle']}.npz"
        np.savez_compressed(
          file, qpos=self.states[0][frames, env], mocap_pos=self.states[1][frames, env],
          mocap_quat=self.states[2][frames, env], dt=every * self.dt, candidate_id=-1, success=False,
          stage=name, reason=f"{hit['part']} on {hit['obstacle']} after {hit['seconds']:.1f} s",
        )  # fmt: skip
        recording_video(self.scene, np.load(file, allow_pickle=False), file.parent / MODEL_FILE, file.with_suffix(".mp4"))
    view.close()
    save_image(folder / "hits.png", montage(images, 4))


def sentence(hit: dict) -> str:
  gap = hit["planned_gap_mm"]
  if gap is None:
    cause = "not a pair the plan was measured for"
  elif hit["planned_touch"]:
    cause = f"the plan already touched there, {-gap:.1f} mm deep"
  else:
    more = "more than " if gap >= CUTOFF_M * 1e3 - 1e-6 else ""
    cause = f"the plan kept {more}{gap:.1f} mm there, the TCP was {hit['off_path_mm']:.1f} mm off its path"
  return (
    f"{hit['part']} on {hit['obstacle']}, {hit['force_n']:.1f} N, overlap {hit['overlap_mm']:.1f} mm, "
    f"{hit['seconds']:.1f} s into a motion of {hit['motion_seconds']:.1f} s; {cause}"
  )


__all__ = [
  "CUTOFF_M", "CollisionReport", "Gap", "Motion", "RealShapes", "TracedExecutor", "distance_to_path", "path_gaps", "sentence",
]
