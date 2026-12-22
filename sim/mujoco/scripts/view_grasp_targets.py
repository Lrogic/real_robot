"""Check and show the desired grasps of ``task.grasp_compatibility`` before training
(plain mujoco + numpy: no mjlab, no torch, no GPU).

  python scripts/view_grasp_targets.py --scene SCENE.yaml --tasks T1.yaml T2.yaml ...
      [--png grasp_targets.png] [--physics] [--viewer NAME]
  python scripts/view_grasp_targets.py --scene SCENE.yaml --sweep-pitch FRONT.yaml
      [--pitch-max-deg 30 --pitch-step-deg 2.5]

For each task (its enabled ``grasp_compatibility`` block, labelled by the file name) and every
cell of a grid over the object reset region (disk centre and its 4 edge points x size scales
0.9 / 1.0 / 1.1), the desired TCP pose is put in the world as training defines it: the object's
symmetric copy closest to its nominal orientation in the scene, the target position times the size scale. Then:

- **IK:** damped least squares on the arm joints from several seeds. A cell passes if the TCP
  reaches the pose (1 mm, 1 deg) with every arm joint inside the embodiment's soft limits
  (``soft_joint_pos_limit_factor`` of each range, which the ``joint_pos_limits`` penalty uses).
- **Collisions** with the gripper open at the pose: the deepest robot-table and robot-object
  penetration (negative = clearance).
- **Fingers:** for each finger tip, whether it is inside the object's (cup's) wall radius at
  the tip's height, so a rim pinch has one finger in and one out; and the free opening left
  around the object across the closing axis.
- **--physics:** with the gripper open at the pose and the object at rest, the gripper closes
  through its position actuator over ``action.gripper_goal_time_s``, then the arm lifts the TCP
  3 cm with its position actuators following interpolated IK joint targets. Reported: the
  closure on the object, the grasp test of training (``is_grasped``: both fingers pushed with
  ``grasp_min_force`` within ``grasp_max_angle_deg`` of their outward axis, closure at most
  ``grasp_max_closure``), the object's lift, and its slip and tilt relative to the TCP.
  A sanity check that the targets and thresholds are physically achievable, not an evaluation.

``--sweep-pitch FRONT.yaml`` repeats the IK and table checks for that task with its target
quaternion replaced by a downward pitch Ry(theta) (theta = 0, step, ... max) and prints the
smallest theta at which every cell passes.

The PNG shows each target at the reset centre, scale 1, gripper closed to the object; the
viewer (``--viewer NAME``) the same pose interactively.

Robot models: the WXAI base embodiments (constants below mirror ``embodiments/``).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import struct
import sys
import time
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WXAI_XML_DIR = ROOT / "assets" / "robots" / "trossen_wxai_base" / "wxai"
EMBODIMENT_XML = {
  "trossen_wxai_base": "wxai_base.xml",
  "trossen_wxai_base_real": "wxai_base_real_robot.xml",
  "trossen_wxai_base_real_friction": "wxai_base_real_robot_friction.xml",
  "trossen_wxai_base_real_friction_grip": "wxai_base_real_robot_friction_grip.xml",
}
ELLIPTIC = {"trossen_wxai_base_real_friction_grip"}  # impratio 10, elliptic cones
ARM_JOINTS = tuple(f"joint_{i}" for i in range(6))
GRIPPER_JOINTS = ("left_carriage_joint", "right_carriage_joint")
GRIPPER_ACTUATOR = "left_gripper"
FINGER_BODIES = ("carriage_left", "carriage_right")
FINGER_OUTWARD = (np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]))
TCP_SITE = "ee_site"
GRIPPER_OPEN, GRIPPER_CLOSED = 0.040, 0.0
SOFT_FACTOR = 0.85
READY = {"joint_0": 0.0, "joint_1": 1.38, "joint_2": 1.04, "joint_3": -1.26, "joint_4": 0.0, "joint_5": 0.0}
TIP_X = (-0.0146, 0.0)  # finger tip boxes along the TCP's x (approach) axis, from the TCP
LIFT_M = 0.03


def _load_config_module():
  """tabletop_sim.scene.config by path (needs only pyyaml; the package import pulls in mjlab)."""
  path = ROOT / "src" / "tabletop_sim" / "scene" / "config.py"
  spec = importlib.util.spec_from_file_location("_tabletop_scene_config", path)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


# Quaternion helpers, (w, x, y, z).


def qmul(a, b):
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


def qinv(q):
  return np.array([q[0], -q[1], -q[2], -q[3]]) / np.dot(q, q)


def qrot(q, v):
  out = np.zeros(3)
  mujoco.mju_rotVecQuat(out, np.asarray(v, float), np.asarray(q, float))
  return out


def qaxis(axis, angle):
  out = np.zeros(4)
  mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), angle)
  return out


def qunique(q):
  q = np.asarray(q, float) / np.linalg.norm(q)
  return -q if q[0] < 0 else q


def qangle(a, b):
  return 2.0 * math.acos(min(1.0, abs(float(np.dot(qunique(a), qunique(b))))))


BOX = [np.array(q) for q in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1.0))]


def closest_symmetric(goal, current, symmetry):
  """numpy copy of ``symmetry.closest_symmetric_quat`` for one pair."""
  if symmetry == "spin_z":
    r = qmul(qinv(goal), current)
    t = np.array([r[0], 0.0, 0.0, r[3]])
    n = np.linalg.norm(t)
    t = t / n if n > 1e-6 else np.array([1.0, 0, 0, 0])
    return qunique(qmul(goal, t))
  syms = BOX if symmetry == "box" else BOX[:1]
  cands = [qmul(goal, s) for s in syms]
  return qunique(min(cands, key=lambda c: qangle(c, current)))


def compat_reward(c, tcp_pos_b, tcp_quat_b, obj_pos_b, obj_quat_b, scale):
  rc = closest_symmetric(obj_quat_b, np.array(c.canonical_quat), c.symmetry)
  p_rel = qrot(qinv(rc), tcp_pos_b - obj_pos_b)
  q_rel = qmul(qinv(rc), tcp_quat_b)
  e_p = float(np.linalg.norm(p_rel - scale * np.array(c.target_position)))
  e_r = qangle(q_rel, np.array(c.target_quaternion))
  f = c.fine_fraction
  rp = 1 - f * math.tanh(c.fine_position_scale * e_p) - (1 - f) * math.tanh(c.coarse_position_scale * e_p)
  rr = 1 - f * math.tanh(c.fine_rotation_scale * e_r) - (1 - f) * math.tanh(c.coarse_rotation_scale * e_r)
  return c.position_weight * rp + c.rotation_weight * rr + c.joint_weight * rp * rr, e_p, e_r


# Model.


@dataclass
class World:
  model: mujoco.MjModel
  data: mujoco.MjData
  arm_qpos: np.ndarray
  arm_dof: np.ndarray
  arm_act: np.ndarray
  lo: np.ndarray
  hi: np.ndarray
  soft_lo: np.ndarray
  soft_hi: np.ndarray
  grip_qpos: np.ndarray
  grip_act: int
  site: int
  obj_body: int
  obj_qpos: int
  obj_geoms: set
  robot_geoms: set
  table_geoms: set
  finger_geoms: tuple
  base_pos: np.ndarray
  base_quat: np.ndarray
  rest_z: float


def build_world(scene, scale: float) -> World:
  emb = scene.robot.embodiment
  if emb not in EMBODIMENT_XML:
    raise SystemExit(f"view_grasp_targets.py knows the WXAI base embodiments only, not {emb!r}")
  spec = mujoco.MjSpec.from_file(str(WXAI_XML_DIR / EMBODIMENT_XML[emb]))
  spec.option.timestep = 0.002
  if emb in ELLIPTIC:
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
  base = spec.body("base_link")
  base.pos = list(scene.robot.base_pose[:3])
  base.quat = list(scene.robot.base_pose[3:])

  obj = scene.manipulated
  for o in scene.objects:
    if o is obj or o.dynamic:
      continue
    if o.primitive != "box":
      raise SystemExit(f"static object {o.name!r}: only boxes are supported here")
    b = spec.worldbody.add_body(name=o.name, pos=list(o.initial_poses[0][:3]), quat=list(o.initial_poses[0][3:]))
    kw = {"solref": list(o.solref)} if o.solref else {}
    b.add_geom(name=o.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in o.size],
               rgba=list(o.color), friction=list(o.friction), **kw)

  # The object as scene/builder.py::object_spec builds a size variant of a mesh object.
  if obj.primitive != "mesh" or not (obj.collision_asset_path or obj.collision_asset_paths):
    raise SystemExit("the manipulated object must be a mesh with collision parts")
  paths = obj.collision_asset_paths or (obj.collision_asset_path,)
  sc = [k * scale for k in obj.scale]
  body = spec.worldbody.add_body(name=obj.name, pos=list(obj.initial_poses[0][:3]))
  body.add_freejoint(name=f"{obj.name}_joint")
  spec.add_mesh(name="obj_visual", file=str(obj.asset_path), scale=sc)
  # Appearance as builder._mesh_visual_kwargs: a texture replaces the flat color.
  look = {"rgba": list(obj.color)}
  if obj.texture_path is not None:
    spec.add_texture(name="obj_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(obj.texture_path))
    mat = spec.add_material(name="obj_mat")
    mat.rgba = [1.0, 1.0, 1.0, 1.0]
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "obj_tex"
    look = {"material": "obj_mat"}
  body.add_geom(name="obj_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj_visual",
                contype=0, conaffinity=0, group=2, density=0.0, **look)
  density = obj.density
  if obj.mass is not None:
    unit = sum(_mesh_volume(p, obj.scale) for p in paths)
    density = obj.mass / unit
  kw = {"solref": list(obj.solref)} if obj.solref else {}
  for i, p in enumerate(paths):
    spec.add_mesh(name=f"obj_col_{i:02d}", file=str(p), scale=sc)
    body.add_geom(name=f"obj_col_{i:02d}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_col_{i:02d}",
                  group=3, rgba=[0.3, 0.6, 0.9, 0.5], friction=list(obj.friction), density=density, **kw)
  model = spec.compile()
  data = mujoco.MjData(model)

  jid = [model.joint(j).id for j in ARM_JOINTS]
  rng = model.jnt_range[jid]
  mid, half = rng.mean(1), (rng[:, 1] - rng[:, 0]) / 2
  obj_body = model.body(obj.name).id
  robot_root = model.body("base_link").id
  robot_bodies = {b for b in range(model.nbody) if _is_descendant(model, b, robot_root)}
  geoms_of = lambda bodies: {g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies and model.geom_contype[g] | model.geom_conaffinity[g]}  # noqa: E731
  fingers = tuple(geoms_of({model.body(b).id}) for b in FINGER_BODIES)
  table = scene.support_surface.object if scene.support_surface else None
  w = World(
    model, data,
    arm_qpos=model.jnt_qposadr[jid], arm_dof=model.jnt_dofadr[jid],
    arm_act=np.array([model.actuator(j).id for j in ARM_JOINTS]),
    lo=rng[:, 0], hi=rng[:, 1], soft_lo=mid - SOFT_FACTOR * half, soft_hi=mid + SOFT_FACTOR * half,
    grip_qpos=model.jnt_qposadr[[model.joint(j).id for j in GRIPPER_JOINTS]],
    grip_act=model.actuator(GRIPPER_ACTUATOR).id,
    site=model.site(TCP_SITE).id, obj_body=obj_body,
    obj_qpos=model.jnt_qposadr[model.body_jntadr[obj_body]],
    obj_geoms=geoms_of({obj_body}), robot_geoms=geoms_of(robot_bodies),
    table_geoms=geoms_of({model.body(table).id}) if table else set(),
    finger_geoms=fingers,
    base_pos=np.array(scene.robot.base_pose[:3]), base_quat=np.array(scene.robot.base_pose[3:]),
    rest_z=scene.support_height() - _lowest_collision_z(model, obj_body),
  )
  return w


def _mesh_volume(path, scale) -> float:
  s = mujoco.MjSpec()
  s.add_mesh(name="m", file=str(path), scale=list(scale))
  b = s.worldbody.add_body(name="b")
  b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", density=1.0)
  m = s.compile()
  return float(m.body_mass[1])


def _is_descendant(model, b, root) -> bool:
  while b != 0:
    if b == root:
      return True
    b = model.body_parentid[b]
  return False


def _lowest_collision_z(model, body) -> float:
  lowest = math.inf
  for g in range(model.ngeom):
    if model.geom_bodyid[g] != body or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not model.geom_contype[g]:
      continue
    mid = model.geom_dataid[g]
    v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    lowest = min(lowest, float((v @ rot.reshape(3, 3).T + model.geom_pos[g])[:, 2].min()))
  return lowest


# Poses.


def place_object(w: World, xy, yaw):
  d = w.data
  q = qaxis([0, 0, 1], yaw)
  d.qpos[w.obj_qpos : w.obj_qpos + 7] = [xy[0], xy[1], w.rest_z, *q]
  d.qvel[:] = 0


def target_world(w: World, c, scale):
  """The desired TCP pose in the world for the object's current pose."""
  d = w.data
  mujoco.mj_forward(w.model, d)
  p_o, q_o = d.xpos[w.obj_body].copy(), d.xquat[w.obj_body].copy()
  # Base frame, as training computes it.
  p_ob = qrot(qinv(w.base_quat), p_o - w.base_pos)
  q_ob = qmul(qinv(w.base_quat), q_o)
  rc = closest_symmetric(q_ob, np.array(c.canonical_quat), c.symmetry)
  p_b = p_ob + qrot(rc, scale * np.array(c.target_position))
  q_b = qmul(rc, np.array(c.target_quaternion))
  return w.base_pos + qrot(w.base_quat, p_b), qunique(qmul(w.base_quat, q_b))


def tcp_pose(w: World):
  d = w.data
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, d.site_xmat[w.site])
  return d.site_xpos[w.site].copy(), qunique(q)


def solve_ik(w: World, pos, quat, seed, iters=400, damping=0.02):
  """DLS IK on the arm joints (hard limits clamped). Returns (q, pos_err, rot_err)."""
  m, d = w.model, w.data
  q = np.array(seed, float)
  jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
  for _ in range(iters):
    d.qpos[w.arm_qpos] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    p, qc = tcp_pose(w)
    e_p = pos - p
    e_r = np.zeros(3)
    mujoco.mju_subQuat(e_r, quat, qc)
    e_r = qrot(qc, e_r)  # mju_subQuat gives the rotation in qc's frame; Jacobian is world
    if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
      break
    mujoco.mj_jacSite(m, d, jp, jr, w.site)
    j = np.vstack([jp[:, w.arm_dof], jr[:, w.arm_dof]])
    e = np.concatenate([e_p, e_r])
    dq = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(6), e)
    dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
    q = np.clip(q + dq, w.lo, w.hi)
  d.qpos[w.arm_qpos] = q
  mujoco.mj_kinematics(w.model, d)
  p, qc = tcp_pose(w)
  return q, float(np.linalg.norm(pos - p)), qangle(qc, quat)


def best_ik(w: World, pos, quat):
  """Over a few seeds: the converged solution with the largest soft-limit margin, else the
  closest one. Returns (q, pos_err, rot_err, soft_margin_rad)."""
  rel = qrot(qinv(w.base_quat), pos - w.base_pos)
  yaw = math.atan2(rel[1], rel[0])
  ready = np.array([READY[j] for j in ARM_JOINTS])
  seeds = []
  for j3 in (-1.26, -0.6, 0.0, 0.6):
    for j5 in (0.0, math.pi / 2, -math.pi / 2):
      s = ready.copy()
      s[0], s[3], s[5] = yaw, j3, j5
      seeds.append(s)
  best = None
  for s in seeds:
    q, ep, er = solve_ik(w, pos, quat, s)
    margin = float(np.min(np.minimum(q - w.soft_lo, w.soft_hi - q)))
    ok = ep < 1e-3 and er < math.radians(1.0)
    key = (ok, margin if ok else -(ep + er))
    if best is None or key > best[0]:
      best = (key, q, ep, er, margin)
  return best[1:]


def set_gripper(w: World, width_per_side):
  w.data.qpos[w.grip_qpos] = width_per_side


def penetrations(w: World):
  """Deepest robot-table and robot-object contact distance (m, negative = penetration;
  +inf without contact) at the current pose."""
  m, d = w.model, w.data
  mujoco.mj_forward(m, d)
  table, objd = math.inf, math.inf
  for c in d.contact[: d.ncon]:
    g = {c.geom1, c.geom2}
    if g & w.robot_geoms and g & w.table_geoms:
      table = min(table, c.dist)
    if g & w.robot_geoms and g & w.obj_geoms:
      objd = min(objd, c.dist)
  return table, objd


def finger_forces(w: World):
  """Object force on each finger (world, N), as the grasp contact sensors report it."""
  m, d = w.model, w.data
  out = [np.zeros(3), np.zeros(3)]
  f6 = np.zeros(6)
  for i, c in enumerate(d.contact[: d.ncon]):
    for k, fg in enumerate(w.finger_geoms):
      if c.geom1 in fg and c.geom2 in w.obj_geoms:
        sign = -1.0  # frame normal points from geom1 (finger) to geom2: force on geom2
      elif c.geom2 in fg and c.geom1 in w.obj_geoms:
        sign = 1.0
      else:
        continue
      mujoco.mj_contactForce(m, d, i, f6)
      frame = c.frame.reshape(3, 3)
      out[k] += sign * (frame.T @ f6[:3])
  return out


def closure(w: World) -> float:
  q = w.data.qpos[w.grip_qpos]
  opening = ((q[0] + q[1]) * 0.5 - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
  return 1.0 - min(max(opening, 0.0), 1.0)


def is_grasped(w: World, task) -> tuple[bool, list]:
  forces = finger_forces(w)
  ok = []
  for k, f in enumerate(forces):
    rot = w.data.xmat[w.model.body(FINGER_BODIES[k]).id].reshape(3, 3)
    axis = rot @ FINGER_OUTWARD[k]
    mag = float(np.linalg.norm(f))
    cos = float(f @ axis) / max(mag, 1e-9)
    ok.append(mag >= task.grasp_min_force and cos >= math.cos(math.radians(task.grasp_max_angle_deg)))
  return all(ok) and closure(w) <= task.grasp_max_closure, [round(float(np.linalg.norm(f)), 1) for f in forces]


def finger_tips(w: World, tcp_p, tcp_q, scale, obj_xy):
  """Per finger (left, right) with the gripper open: (radius from the object's axis at the
  tip, wall radius there). The 'wall radius' is the object's collision outer radius measured
  by a ray at the tip's height and azimuth."""
  out = []
  for side in (1.0, -1.0):
    tip = tcp_p + qrot(tcp_q, [0.5 * (TIP_X[0] + TIP_X[1]), side * GRIPPER_OPEN, 0.0])
    r = math.hypot(tip[0] - obj_xy[0], tip[1] - obj_xy[1])
    out.append(r)
  return out


def wall_radius(w: World, obj_xy, z, azimuth):
  """Outer and inner collision radius of the object at height z and azimuth (ray casts)."""
  m, d = w.model, w.data
  u = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
  o = np.array([obj_xy[0], obj_xy[1], z])
  gid = np.zeros(1, np.int32)
  geomgroup = np.array([0, 0, 0, 1, 0, 0], np.uint8)
  din = mujoco.mj_ray(m, d, o + 0.2 * u, -u, geomgroup, 1, -1, gid)
  dout = mujoco.mj_ray(m, d, o, u, geomgroup, 1, -1, gid)
  return (0.2 - din if din >= 0 else math.nan), (dout if dout >= 0 else math.nan)


# Checks.


def reset_cells(dr_radius, center_xy):
  cx, cy = center_xy
  pts = [(cx, cy), (cx + dr_radius, cy), (cx - dr_radius, cy), (cx, cy + dr_radius), (cx, cy - dr_radius)]
  return pts


SCALES = (0.9, 1.0, 1.1)


def ik_check(scene, task, c, quiet=False):
  rows = []
  for s in SCALES:
    w = build_world(scene, s)
    center = scene.manipulated.initial_poses[0][:2]
    for xy in reset_cells(scene.manipulated.pose_randomization.xy_radius, center):
      place_object(w, xy, 0.0)
      p, q = target_world(w, c, s)
      qs, ep, er, margin = best_ik(w, p, q)
      w.data.qpos[w.arm_qpos] = qs
      set_gripper(w, GRIPPER_OPEN)
      table, objd = penetrations(w)
      ok = ep < 1e-3 and er < math.radians(1) and margin >= 0 and table > 0
      rows.append(dict(scale=s, xy=xy, pos_mm=ep * 1e3, rot_deg=math.degrees(er), margin_deg=math.degrees(margin),
                       table_mm=table * 1e3, obj_mm=objd * 1e3, ok=ok, q=qs))
  if not quiet:
    for r in rows:
      rel = (r["xy"][0] - scene.manipulated.initial_poses[0][0], r["xy"][1] - scene.manipulated.initial_poses[0][1])
      print(f"    s {r['scale']:.1f} dxy ({rel[0]:+.2f},{rel[1]:+.2f}): ik err {r['pos_mm']:.2f} mm "
            f"{r['rot_deg']:.2f} deg, soft-limit margin {r['margin_deg']:+.1f} deg, "
            f"table {_fmt(r['table_mm'])}, object {_fmt(r['obj_mm'])}  {'ok' if r['ok'] else 'FAIL'}")
  return rows


def _fmt(mm):
  return "none" if math.isinf(mm) else f"{mm:+.1f} mm"


def physics_check(scene, task, c, yaw=math.radians(45.0)):
  rows = []
  goal_s = task.action.gripper_goal_time_s
  for s in SCALES:
    w = build_world(scene, s)
    m, d = w.model, w.data
    center = scene.manipulated.initial_poses[0][:2]
    for xy in reset_cells(scene.manipulated.pose_randomization.xy_radius, center):
      mujoco.mj_resetData(m, d)
      place_object(w, xy, yaw)
      p, q = target_world(w, c, s)
      qs, ep, er, margin = best_ik(w, p, q)
      d.qpos[w.arm_qpos] = qs
      set_gripper(w, GRIPPER_OPEN)
      place_object(w, xy, yaw)
      d.ctrl[w.arm_act] = qs
      d.ctrl[w.grip_act] = GRIPPER_OPEN
      mujoco.mj_forward(m, d)
      _run(w, 0.3)
      obj0 = d.xpos[w.obj_body].copy()
      _close_gripper(w, goal_s)
      grasped0, f0 = is_grasped(w, task)
      clo = closure(w)
      tcp_p0, tcp_q0 = tcp_pose(w)
      rel0 = _obj_in_tcp(w, tcp_p0, tcp_q0)
      objq0 = d.xquat[w.obj_body].copy()
      # Lift 3 cm: joint targets interpolated to the IK solution of the raised pose.
      q_lift, *_ = best_ik_from(w, tcp_p0 + [0, 0, LIFT_M], tcp_q0, d.qpos[w.arm_qpos].copy())
      q_start = d.qpos[w.arm_qpos].copy()
      _restore_after_ik(w)
      n = round(1.0 / m.opt.timestep)
      for i in range(n):
        d.ctrl[w.arm_act] = q_start + (q_lift - q_start) * (i + 1) / n
        mujoco.mj_step(m, d)
      _run(w, 0.5)
      grasped1, f1 = is_grasped(w, task)
      tcp_p1, tcp_q1 = tcp_pose(w)
      rel1 = _obj_in_tcp(w, tcp_p1, tcp_q1)
      lift = float(d.xpos[w.obj_body][2] - obj0[2])
      tilt = math.degrees(qangle(d.xquat[w.obj_body], objq0))
      rows.append(dict(scale=s, xy=xy, closure=clo, grasped_closed=grasped0, forces=f0, grasped_lifted=grasped1,
                       forces_lifted=f1, lift_mm=lift * 1e3, slip_mm=float(np.linalg.norm(rel1 - rel0)) * 1e3,
                       tilt_deg=tilt))
  for r in rows:
    rel = (r["xy"][0] - scene.manipulated.initial_poses[0][0], r["xy"][1] - scene.manipulated.initial_poses[0][1])
    print(f"    s {r['scale']:.1f} dxy ({rel[0]:+.2f},{rel[1]:+.2f}): closure {r['closure']:.4f} "
          f"(gap {2 * (1 - r['closure']) * GRIPPER_OPEN * 1e3:.2f} mm), finger forces {r['forces']} N, "
          f"grasped {r['grasped_closed']} -> after lift {r['grasped_lifted']}, lift {r['lift_mm']:+.1f} mm, "
          f"slip {r['slip_mm']:.1f} mm, tilt {r['tilt_deg']:.1f} deg")
  return rows


def best_ik_from(w: World, pos, quat, seed):
  saved = w.data.qpos.copy()
  q, ep, er = solve_ik(w, pos, quat, seed)
  w._saved = saved  # type: ignore[attr-defined]
  return q, ep, er


def _restore_after_ik(w: World):
  w.data.qpos[:] = w._saved  # type: ignore[attr-defined]
  mujoco.mj_forward(w.model, w.data)


def _obj_in_tcp(w: World, tcp_p, tcp_q):
  return qrot(qinv(tcp_q), w.data.xpos[w.obj_body] - tcp_p)


def _run(w: World, seconds):
  for _ in range(round(seconds / w.model.opt.timestep)):
    mujoco.mj_step(w.model, w.data)


# Visual.


def pose_for_display(scene, c, goal_time_s, settle_closed=True):
  """World at the reset centre, scale 1, TCP at the target, gripper closed on the object."""
  w = build_world(scene, 1.0)
  m, d = w.model, w.data
  center = scene.manipulated.initial_poses[0][:2]
  place_object(w, center, 0.0)
  p, q = target_world(w, c, 1.0)
  qs, *_ = best_ik(w, p, q)
  d.qpos[w.arm_qpos] = qs
  set_gripper(w, GRIPPER_OPEN)
  place_object(w, center, 0.0)
  d.ctrl[w.arm_act] = qs
  d.ctrl[w.grip_act] = GRIPPER_OPEN
  mujoco.mj_forward(m, d)
  _run(w, 0.3)
  if settle_closed:
    _close_gripper(w, goal_time_s)
  return w


def _close_gripper(w: World, goal_time_s: float):
  """The binary gripper's close as trained: the target moves over ``goal_time_s``, then holds."""
  m, d = w.model, w.data
  steps = max(1, round(goal_time_s / m.opt.timestep))
  for i in range(steps):
    d.ctrl[w.grip_act] = GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) * (i + 1) / steps
    mujoco.mj_step(m, d)
  d.ctrl[w.grip_act] = GRIPPER_CLOSED
  _run(w, 0.4)


# Camera viewing directions for the PNG, in the robot base frame: from the robot's left side,
# and from the far side looking back at the robot, both from above.
VIEW_DIRECTIONS = (np.array([0.0, -1.0, -0.55]), np.array([-1.0, 0.0, -0.75]))


def render_png(scene, items, goal_time_s, path: Path, size=(400, 400)):
  """One row per target, the same two cameras in every row (``VIEW_DIRECTIONS``): from the
  robot's left side (the robot on the image's right) and from the far side looking back at the
  robot (the robot at the top, its left on the image's right). The object is drawn translucent so a
  finger inside it shows."""
  h, wdt = size
  rows = []
  for _label, c in items:
    w = pose_for_display(scene, c, goal_time_s)
    m, d = w.model, w.data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, wdt)
    m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    g = m.geom("obj_visual").id
    if m.geom_matid[g] >= 0:
      m.mat_rgba[m.geom_matid[g], 3] = 0.45
    else:
      m.geom_rgba[g, 3] = 0.45
    # The same two cameras for every target, so the grasps compare directly. Directions are
    # in the robot base frame (x away from the robot, y to its left).
    look = d.xpos[w.obj_body] + qrot(w.base_quat, [0.0, 0.0, 0.03])
    views = []
    for direction in VIEW_DIRECTIONS:
      u = qrot(w.base_quat, direction)
      u = u / np.linalg.norm(u)  # the camera looks along u
      cam = mujoco.MjvCamera()
      cam.lookat[:] = look
      cam.distance = 0.30
      cam.azimuth = math.degrees(math.atan2(u[1], u[0]))
      cam.elevation = math.degrees(math.asin(max(-1.0, min(1.0, u[2]))))
      opt = mujoco.MjvOption()
      opt.geomgroup[3] = 0
      with mujoco.Renderer(m, h, wdt) as r:
        r.update_scene(d, cam, opt)
        views.append(r.render().copy())
    row = np.concatenate(views, axis=1)
    row[-2:] = 255
    rows.append(row)
  _write_png(path, np.concatenate(rows, axis=0))
  print(f"wrote {path}")


def _write_png(path: Path, rgb: np.ndarray):
  h, w, _ = rgb.shape
  raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))
  def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
  png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
  png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
  path.write_bytes(png)


def view(scene, task, c):
  import mujoco.viewer

  w = pose_for_display(scene, c, task.action.gripper_goal_time_s)
  with mujoco.viewer.launch_passive(w.model, w.data) as v:
    while v.is_running():
      v.sync()
      time.sleep(0.02)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--scene", required=True, type=Path)
  ap.add_argument("--tasks", nargs="*", type=Path, default=[])
  ap.add_argument("--png", type=Path, default=None)
  ap.add_argument("--physics", action="store_true")
  ap.add_argument("--viewer", default=None, help="task file stem to show in the viewer")
  ap.add_argument("--sweep-pitch", type=Path, default=None)
  ap.add_argument("--pitch-max-deg", type=float, default=30.0)
  ap.add_argument("--pitch-step-deg", type=float, default=2.5)
  args = ap.parse_args()

  cfg = _load_config_module()
  scene = cfg.load_scene_config(args.scene)

  def target_of(task):
    """The resolved block plus the scene's symmetry and nominal orientation (base frame)."""
    c = task.grasp_compatibility.resolve_target(scene.manipulated_object)
    nominal = qunique(qmul(qinv(np.array(scene.robot.base_pose[3:])), scene.manipulated.nominal_pose[3:]))
    fields = {f.name: getattr(c, f.name) for f in dataclasses.fields(c)}
    return Target(**fields, symmetry=scene.manipulated.symmetry, canonical_quat=tuple(nominal))

  Target = dataclasses.make_dataclass(
    "Target", [f.name for f in dataclasses.fields(cfg.GraspCompatibilityConfig)] + ["symmetry", "canonical_quat"],
    frozen=True,
  )
  if args.sweep_pitch:
    task = cfg.load_grasp_configs(args.scene, args.sweep_pitch)[1]
    c0 = target_of(task)
    found = None
    theta = 0.0
    while theta <= args.pitch_max_deg + 1e-9:
      c = replace(c0, target_quaternion=tuple(qaxis([0, 1, 0], math.radians(theta))))
      rows = ik_check(scene, task, c, quiet=True)
      worst_margin = min(r["margin_deg"] for r in rows)
      worst_table = min(r["table_mm"] for r in rows)
      n_ok = sum(r["ok"] for r in rows)
      print(f"  pitch {theta:5.1f} deg: {n_ok}/{len(rows)} cells pass, worst soft-limit margin {worst_margin:+.1f} deg, "
            f"closest table {_fmt(worst_table)}")
      if found is None and n_ok == len(rows):
        found = theta
      theta += args.pitch_step_deg
    print(f"smallest pitch with every cell passing: {found} deg" if found is not None else "no pitch passes")
    return

  items = []
  for t in args.tasks:
    task = cfg.load_grasp_configs(args.scene, t)[1]
    if not task.grasp_compatibility.enabled:
      print(f"{t.name}: grasp_compatibility disabled, skipped")
      continue
    c = target_of(task)
    items.append((t.stem, c, task))
  for name, c, task in items:
    print(f"{name}: target {c.target_position} m, q {tuple(round(v, 4) for v in c.target_quaternion)}, "
          f"symmetry {c.symmetry}; grasp_max_closure {task.grasp_max_closure}")
    print("  IK / collisions (gripper open):")
    rows = ik_check(scene, task, c)
    print(f"  -> {sum(r['ok'] for r in rows)}/{len(rows)} cells pass")
    # Finger placement at the reset centre, scale 1.
    w = build_world(scene, 1.0)
    center = scene.manipulated.initial_poses[0][:2]
    place_object(w, center, 0.0)
    p, q = target_world(w, c, 1.0)
    tips = finger_tips(w, p, q, 1.0, center)
    zt = p[2] + qrot(q, [0.5 * (TIP_X[0] + TIP_X[1]), 0, 0])[2]
    outer, inner = wall_radius(w, center, zt, math.atan2(p[1] - center[1], p[0] - center[0]))
    tcp_r = math.hypot(p[0] - center[0], p[1] - center[1])
    print(f"  fingers open: tip radii from the axis {tips[0] * 1e3:.1f} / {tips[1] * 1e3:.1f} mm; TCP at r "
          f"{tcp_r * 1e3:.1f} mm; wall at the tips' height: inner {inner * 1e3:.1f}, outer {outer * 1e3:.1f} mm")
    if args.physics:
      print("  physics (close, then lift 3 cm):")
      physics_check(scene, task, c)
  if args.png and items:
    render_png(scene, [(n, c) for n, c, _ in items], items[0][2].action.gripper_goal_time_s, args.png)
    print("  rows, top to bottom (left: from the robot's left side, robot on the right; right: from the far side, robot at the top): " + ", ".join(n for n, _, _ in items))
  if args.viewer:
    match = [x for x in items if x[0] == args.viewer]
    if not match:
      raise SystemExit(f"--viewer {args.viewer!r} is not one of {[n for n, _, _ in items]}")
    view(scene, match[0][2], match[0][1])


if __name__ == "__main__":
  main()
