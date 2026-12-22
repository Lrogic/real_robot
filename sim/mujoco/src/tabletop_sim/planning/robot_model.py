"""The arm as the planner needs it, read from the embodiment's MuJoCo model: the joint chain
(batched forward kinematics), collision spheres per link, the gripper's shape in the TCP frame,
and the URDF and robot config cuRobo is given.

The two fingers are fixed links of that URDF, at the closed position. cuRobo keeps collision
spheres per problem, so the planner moves the finger spheres to each problem's own opening
instead of needing one robot model per opening.
"""

from __future__ import annotations

import functools
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply,
  quat_from_angle_axis,
  quat_inv,
  quat_mul,
  quat_unique,
)
from tabletop_sim.embodiments import EmbodimentCfg
from tabletop_sim.embodiments.base import load_spec
from tabletop_sim.planning.config import PlannerConfig
from tabletop_sim.planning.geometry import ConvexPart, geom_part, pack_spheres
from tabletop_sim.scene.validation import pose_matrix

BASE_LINK, TCP_LINK, HELD_LINK = "base_link", "tcp", "attached_object"
FINGER_LINKS = ("finger_left", "finger_right")
ARM_SPHERES_FILE = Path(__file__).resolve().parents[3] / "configs" / "planning" / "arm_spheres.json"
SELF_COLLISION_BUFFER_M = 0.005
"""Added to every link's spheres in the solver's self-collision check: they are inscribed, so this
makes up for the corners they leave out."""
BASE_STANDS_M = 0.005
"""The base touches the table it stands on, which the solver would take for a collision in every
posture: its spheres are this much smaller for the scene (not for self-collision)."""


def parts_key(parts: Sequence[ConvexPart]) -> str:
  """Identifies a link's collision shapes, whatever the robot is called."""
  return hashlib.sha1(b"".join(np.round(p.vertices * 1e5).astype(np.int64).tobytes() for p in parts)).hexdigest()[:16]


def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """``T_a T_b`` of ``(..., 7)`` poses (x, y, z, qw, qx, qy, qz)."""
  a, b = torch.broadcast_tensors(a, b)
  pos = a[..., :3] + quat_apply(a[..., 3:], b[..., :3])
  return torch.cat((pos, quat_unique(quat_mul(a[..., 3:], b[..., 3:]))), -1)


def invert(a: torch.Tensor) -> torch.Tensor:
  q = quat_inv(a[..., 3:])
  return torch.cat((-quat_apply(q, a[..., :3]), quat_unique(q)), -1)


def _pose(T: np.ndarray) -> np.ndarray:
  q = np.empty(4)
  mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
  return np.concatenate((T[:3, 3], q if q[0] >= 0 else -q))


def _spheres_along(a: np.ndarray, b: np.ndarray, r: float) -> list[tuple[np.ndarray, float]]:
  n = max(1, int(np.ceil(np.linalg.norm(b - a) / r)))
  return [(a + (b - a) * (i / n), r) for i in range(n + 1)] if np.linalg.norm(b - a) > 1e-9 else [(a, r)]


def geom_spheres(
  model: mujoco.MjModel, g: int, T: np.ndarray, spacing: float = 1.5
) -> list[tuple[np.ndarray, float]]:
  """Spheres inside a compiled geom, in the frame ``T`` maps its body frame into. ``spacing``: of a
  box's, at most this many radii. Up to 2 they leave no more bare between them than at its corners."""
  kind, size = mujoco.mjtGeom(model.geom_type[g]), model.geom_size[g]
  if kind == mujoco.mjtGeom.mjGEOM_MESH:
    packed = pack_spheres((geom_part(model, g, T),), 12)
    return [(s[:3], float(s[3])) for s in packed if s[3] > 0]
  G = T @ pose_matrix((*model.geom_pos[g], *model.geom_quat[g]))
  at = lambda p: G[:3, :3] @ np.asarray(p, dtype=float) + G[:3, 3]  # noqa: E731
  if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
    return [(at((0, 0, 0)), float(size[0]))]
  if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
    return _spheres_along(at((0, 0, -size[1])), at((0, 0, size[1])), float(size[0]))
  if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
    # The caps stay inside the ends; a disc flatter than its radius gets one sphere of its height.
    r = float(min(size[0], size[1]))
    if size[1] < size[0]:
      return [(at((0, 0, 0)), r)]
    return _spheres_along(at((0, 0, r - size[1])), at((0, 0, size[1] - r)), r)
  if kind == mujoco.mjtGeom.mjGEOM_BOX:
    r = float(size.min())
    axes = []
    for h in size:
      n = max(1, int(np.ceil(2 * (h - r) / (spacing * r) - 1e-6)) + 1) if h - r > 1e-6 else 1
      axes.append(np.linspace(-(h - r), h - r, n))
    return [(at(p), r) for p in np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)]
  raise ValueError(f"unsupported collision geom type {kind}")


@dataclass(frozen=True)
class GripperGeometry:
  """The gripper in the TCP frame. The TCP's x axis is the approach direction."""

  fingers: tuple[tuple[ConvexPart, ...], tuple[ConvexPart, ...]]
  """(left, right) collision parts with the gripper closed."""
  slide: tuple[np.ndarray, np.ndarray]
  """(left, right) displacement of each finger per metre of its carriage."""
  palm: tuple[ConvexPart, ...]
  """Collision parts of the link that carries the fingers."""
  pad_x: tuple[float, float]
  """Extent of the fingertip pads along the approach axis, and across the fingers."""
  pad_z: tuple[float, float]
  pad_y: tuple[float, float]
  """(left, right) coordinate of the pads' inner faces along the closing axis, closed."""


class RobotModel:
  def __init__(self, emb: EmbodimentCfg, finger_spheres: int | None = None, arm_spheres: str = "rule"):
    self.emb = emb
    self.mj = m = load_spec(emb).compile()
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)  # noqa: E731
    joint = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
    self.joint_names = emb.arm_joint_names
    ids = [joint(n) for n in emb.arm_joint_names]
    bodies = [int(m.jnt_bodyid[j]) for j in ids]
    if any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or np.abs(m.jnt_pos[j]).max() > 1e-9 for j in ids):
      raise ValueError(f"{emb.name}: planning needs hinge arm joints at their body's origin")
    self.link_names = (BASE_LINK, *(name(b) for b in bodies))
    if BASE_LINK in self.link_names[1:]:
      raise ValueError(f"{emb.name}: a moving link is called {BASE_LINK!r}")
    rest = np.array(m.qpos0)
    data = mujoco.MjData(m)
    data.qpos[:] = rest
    mujoco.mj_kinematics(m, data)
    T = lambda b: pose_matrix((*data.xpos[b], *data.xquat[b]))  # noqa: E731
    parents = [np.eye(4), *(T(b) for b in bodies[:-1])]
    self.offsets = np.stack([_pose(np.linalg.inv(P) @ T(b)) for P, b in zip(parents, bodies, strict=True)])
    """``(6, 7)`` pose of each link in the one before, at joint zero."""
    self.axes = np.stack([m.jnt_axis[j] for j in ids])
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, emb.tcp_site)
    tcp = np.eye(4)
    tcp[:3, 3], tcp[:3, :3] = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    # mj_kinematics also fills the sites. The TCP must ride on the last arm link.
    self.tcp_offset = _pose(np.linalg.inv(T(bodies[-1])) @ tcp)
    self.position_limits = np.stack([m.jnt_range[j] for j in ids])
    mid, half = self.position_limits.mean(1), np.ptp(self.position_limits, axis=1) / 2
    f = emb.soft_joint_pos_limit_factor
    self.soft_limits = np.stack((mid - f * half, mid + f * half), axis=1)
    """The planner stays inside these: the policies are penalized outside them."""
    missing = [n for n in self.joint_names if n not in emb.joint_velocity_limits]
    if missing:
      raise ValueError(f"{emb.name}: joint_velocity_limits lacks {missing}")
    self.velocity_limits = np.array([emb.joint_velocity_limits[n] for n in self.joint_names])
    self.ready = np.array([emb.ready_joint_pos[n] for n in self.joint_names])

    # Which link every body rides on: walk up to a carriage or an arm joint's body.
    carriages = [int(m.jnt_bodyid[joint(n)]) for n in emb.gripper_joint_names]
    owner = dict(zip(bodies, self.link_names[1:], strict=True)) | dict(zip(carriages, FINGER_LINKS, strict=True))

    def link_of(b: int) -> str:
      while b and b not in owner:
        b = int(m.body_parentid[b])
      return owner.get(b, BASE_LINK)

    frame = {BASE_LINK: np.eye(4), **{n: T(b) for n, b in zip(self.link_names[1:], bodies, strict=True)}}
    frame |= {n: T(bodies[-1]) for n in FINGER_LINKS}
    self.finger_axes = np.stack([
      np.linalg.inv(T(bodies[-1]))[:3, :3] @ T(b)[:3, :3] @ m.jnt_axis[joint(n)]
      for b, n in zip(carriages, emb.gripper_joint_names, strict=True)
    ])
    """(left, right) carriage slide directions in the last link's frame."""
    self.parts: dict[str, list[ConvexPart]] = {n: [] for n in (*self.link_names, *FINGER_LINKS)}
    spheres: dict[str, list] = {n: [] for n in self.parts}
    for g in range(m.ngeom):
      if not (m.geom_contype[g] or m.geom_conaffinity[g]):
        continue
      b = int(m.geom_bodyid[g])
      link = link_of(b)
      inside = np.linalg.inv(frame[link]) @ T(b)
      self.parts[link].append(geom_part(m, g, inside))
      # The fingers' parts are thin, which makes many small spheres.
      spheres[link] += geom_spheres(m, g, inside, 2.0 if link in FINGER_LINKS else 1.5)
    self.spheres = {n: np.array([[*c, r] for c, r in s]) for n, s in spheres.items() if s}
    if arm_spheres == "curobo":
      fitted = json.loads(ARM_SPHERES_FILE.read_text(encoding="utf-8"))
      for n in self.fitted_links:
        key = parts_key(self.parts[n])
        if key not in fitted:
          raise ValueError(f"{ARM_SPHERES_FILE.name} has no fit of {emb.name}'s {n}: run scripts/fit_arm_spheres.py")
        self.spheres[n] = np.array(fitted[key]["spheres"])
    if finger_spheres is not None:
      for n in FINGER_LINKS:
        # Not grown past the finger: a grasp needs it right beside the object.
        packed = pack_spheres(tuple(self.parts[n]), finger_spheres, max_growth=0.0)
        self.spheres[n] = packed[packed[:, 3] > 0]
    """``(S, 4)`` collision spheres per link, in its frame. The fingers' are in the last arm link's
    frame with the gripper closed."""

  @property
  def fitted_links(self) -> list[str]:
    """The links whose spheres cuRobo can fit."""
    return [n for n in self.link_names if n != BASE_LINK and self.parts[n]]

  # Gripper.

  @functools.cached_property
  def gripper(self) -> GripperGeometry:
    T = np.linalg.inv(pose_matrix(tuple(self.tcp_offset)))

    def move(p: ConvexPart) -> ConvexPart:
      n = p.planes[:, :3] @ T[:3, :3].T
      return ConvexPart(
        p.vertices @ T[:3, :3].T + T[:3, 3], p.faces, np.column_stack((n, p.planes[:, 3] - n @ T[:3, 3]))
      )

    fingers = tuple(tuple(move(p) for p in self.parts[n]) for n in FINGER_LINKS)
    slide = tuple(T[:3, :3] @ a for a in self.finger_axes)
    if not (slide[0][1] > 0.999 and slide[1][1] < -0.999):
      raise ValueError(f"{self.emb.name}: the fingers must close along the TCP's y axis (left at +y)")
    # The pad of a finger: its part that reaches farthest along the approach axis.
    pads = [max(parts, key=lambda p: p.vertices[:, 0].max()).vertices for parts in fingers]
    return GripperGeometry(
      fingers=fingers,  # type: ignore[arg-type]
      slide=slide,  # type: ignore[arg-type]
      palm=tuple(move(p) for p in self.parts[self.link_names[-1]]),
      pad_x=(max(p[:, 0].min() for p in pads), min(p[:, 0].max() for p in pads)),
      pad_z=(max(p[:, 2].min() for p in pads), min(p[:, 2].max() for p in pads)),
      pad_y=(float(pads[0][:, 1].min()), float(pads[1][:, 1].max())),
    )

  def finger_shift(self, carriage: torch.Tensor) -> torch.Tensor:
    """``(N, 2, 3)`` displacement of the (left, right) finger links at ``(N,)`` carriage positions."""
    axes = torch.tensor(self.finger_axes, dtype=carriage.dtype, device=carriage.device)
    return carriage[:, None, None] * axes

  # Kinematics.

  def link_poses(self, q: torch.Tensor) -> torch.Tensor:
    """``(N, 7, 7)`` poses of ``link_names`` in the base frame at ``(N, 6)`` joint angles."""
    pose = torch.zeros(len(q), 7, device=q.device, dtype=q.dtype)
    pose[:, 3] = 1.0
    offsets, axes = (torch.as_tensor(a, device=q.device, dtype=q.dtype) for a in (self.offsets, self.axes))
    out = [pose]
    for i in range(q.shape[1]):
      turn = torch.zeros_like(pose)
      turn[:, 3:] = quat_from_angle_axis(q[:, i], axes[i].expand(len(q), 3))
      pose = compose(compose(pose, offsets[i]), turn)
      out.append(pose)
    return torch.stack(out, 1)

  def tcp_pose(self, q: torch.Tensor) -> torch.Tensor:
    return compose(self.link_poses(q)[:, -1], torch.as_tensor(self.tcp_offset, device=q.device, dtype=q.dtype))

  def jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(TCP pose, ``(N, 6, 6)`` base-frame Jacobian: linear rows, then angular)."""
    links = self.link_poses(q)
    tcp = compose(links[:, -1], torch.as_tensor(self.tcp_offset, device=q.device, dtype=q.dtype))
    axes = torch.as_tensor(self.axes, device=q.device, dtype=q.dtype).expand(len(q), -1, 3)
    z = quat_apply(links[:, 1:, 3:], axes)
    linear = torch.cross(z, tcp[:, None, :3] - links[:, 1:, :3], dim=-1)
    return tcp, torch.cat((linear, z), -1).transpose(1, 2)

  def refine_ik(
    self, target: torch.Tensor, q: torch.Tensor, iterations: int = 30, damping: float = 1e-3
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Damped Newton steps from ``q`` onto ``(N, 7)`` TCP targets. Returns the joints and the
    position (m) and rotation (rad) error left. It knows no collisions or limits: it follows a
    path that starts at ``q``, and does not replace the planner's IK."""
    eye = torch.eye(6, device=q.device, dtype=q.dtype)
    for _ in range(iterations):
      tcp, jac = self.jacobian(q)
      e = pose_error(tcp, target)
      step = torch.linalg.solve(jac.transpose(1, 2) @ jac + damping**2 * eye, jac.transpose(1, 2) @ e[..., None])
      q = q + step[..., 0].clamp(-0.3, 0.3)
    e = pose_error(self.tcp_pose(q), target)
    return q, e[:, :3].norm(dim=-1), e[:, 3:].norm(dim=-1)

  # cuRobo.

  @functools.cached_property
  def self_collision_ignore(self) -> dict[str, list[str]]:
    """Link pairs left out of the self-collision check: neighbours, the gripper's own links, and
    pairs whose spheres overlap at the ready pose or in most postures (a modelling overlap), with
    the solver's ``SELF_COLLISION_BUFFER_M`` around each."""
    rng = np.random.default_rng(0)
    q = rng.uniform(self.soft_limits[:, 0], self.soft_limits[:, 1], (400, len(self.ready)))
    q = torch.tensor(np.concatenate((self.ready[None], q)), dtype=torch.float)
    overlap = {pair: d.numpy() < 2 * SELF_COLLISION_BUFFER_M for pair, d in self.link_distances(q).items()}
    chain = [*self.link_names]
    out: dict[str, list[str]] = {}
    for (a, b), hit in overlap.items():
      neighbours = a in chain and b in chain and abs(chain.index(a) - chain.index(b)) == 1
      gripper = {a, b} <= {*FINGER_LINKS, chain[-1]}
      if neighbours or gripper or hit[0] or hit.mean() > 0.5:
        out.setdefault(a, []).append(b)
    # The held object touches the fingers, and can reach back to the gripper body.
    out[HELD_LINK] = [*FINGER_LINKS, chain[-1]]
    return out

  def sphere_centers(self, q: torch.Tensor, carriage: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """``(N, S, 3)`` base-frame sphere centres per link."""
    links = self.link_poses(q)
    shift = self.finger_shift(carriage if carriage is not None else torch.zeros(len(q), device=q.device, dtype=q.dtype))
    out = {}
    for name, s in self.spheres.items():
      local = torch.as_tensor(s[:, :3], device=q.device, dtype=q.dtype).expand(len(q), -1, 3)
      k = self.link_names.index(name) if name in self.link_names else len(self.link_names) - 1
      if name in FINGER_LINKS:
        local = local + shift[:, FINGER_LINKS.index(name), None]
      out[name] = links[:, k, None, :3] + quat_apply(links[:, k, None, 3:].expand(-1, local.shape[1], 4), local)
    return out

  def link_distances(self, q: torch.Tensor) -> dict[tuple[str, str], torch.Tensor]:
    """``(N,)`` smallest gap between the spheres of every two links."""
    centers = self.sphere_centers(q)
    names = list(centers)
    out = {}
    for i, a in enumerate(names):
      for b in names[i + 1 :]:
        r = self.spheres[a][:, None, 3] + self.spheres[b][None, :, 3]
        gap = torch.cdist(centers[a], centers[b]) - torch.as_tensor(r, device=q.device, dtype=q.dtype)
        out[a, b] = gap.flatten(1).amin(1)
    return out

  def urdf(self) -> str:
    robot = ET.Element("robot", name=self.emb.name)

    def link(name: str) -> None:
      ET.SubElement(robot, "link", name=name)

    def joint(name: str, kind: str, parent: str, child: str, pose: np.ndarray, axis=None, limits=None) -> None:
      j = ET.SubElement(robot, "joint", name=name, type=kind)
      R = pose_matrix(tuple(pose))[:3, :3]
      rpy = (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]))
      text = lambda v: " ".join(f"{x:.12g}" for x in v)  # noqa: E731
      ET.SubElement(j, "origin", xyz=text(pose[:3]), rpy=text(rpy))
      ET.SubElement(j, "parent", link=parent)
      ET.SubElement(j, "child", link=child)
      if axis is not None:
        ET.SubElement(j, "axis", xyz=text(axis))
        lo, hi, velocity = limits
        # effort: required by the format, not used (planning runs without inverse dynamics).
        ET.SubElement(j, "limit", lower=f"{lo:.9g}", upper=f"{hi:.9g}", velocity=f"{velocity:.9g}", effort="100")

    link(BASE_LINK)
    for i, name in enumerate(self.joint_names):
      link(self.link_names[i + 1])
      joint(
        name, "revolute", self.link_names[i], self.link_names[i + 1], self.offsets[i], self.axes[i],
        (*self.soft_limits[i], self.velocity_limits[i]),
      )
    same = np.array([0, 0, 0, 1.0, 0, 0, 0])
    for name, pose in ((TCP_LINK, self.tcp_offset), *((f, same) for f in FINGER_LINKS)):
      link(name)
      joint(f"{name}_joint", "fixed", self.link_names[-1], name, pose)
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode")

  def curobo_config(self, cfg: PlannerConfig, held_spheres: int, urdf_path: Path) -> dict:
    """The robot part of ``MotionPlannerCfg.create``, with room for ``held_spheres`` spheres of a
    carried object. Writes the URDF to ``urdf_path``."""
    urdf_path.write_text(self.urdf(), encoding="utf-8")
    links = [n for n in (*self.link_names, *FINGER_LINKS) if n in self.spheres]
    n = len(self.joint_names)
    margins = {name: cfg.collision_margin_m for name in links if name not in FINGER_LINKS}
    margins[BASE_LINK] = -BASE_STANDS_M
    return {
      "robot_cfg": {
        "kinematics": {
          "format_version": 2.0,
          "urdf_path": str(urdf_path.resolve()),
          "asset_root_path": str(urdf_path.resolve().parent),
          "base_link": BASE_LINK,
          "tool_frames": [TCP_LINK],
          "collision_link_names": [*links, HELD_LINK],
          "collision_spheres": {
            name: [{"center": [float(v) for v in s[:3]], "radius": float(s[3])} for s in self.spheres[name]]
            for name in links
          },
          "collision_sphere_buffer": margins,
          "extra_collision_spheres": {HELD_LINK: held_spheres},
          "extra_links": {
            HELD_LINK: {
              "link_name": HELD_LINK,
              "parent_link_name": TCP_LINK,
              "joint_name": "attach_joint",
              "joint_type": "FIXED",
              "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
            }
          },
          "self_collision_ignore": self.self_collision_ignore,
          # cuRobo (this commit) checks self-collision with the spheres as grown by
          # collision_sphere_buffer, plus this. The clearance from the scene is not wanted there.
          "self_collision_buffer": {name: SELF_COLLISION_BUFFER_M - margins.get(name, 0.0) for name in links},
          "cspace": {
            "joint_names": list(self.joint_names),
            "default_joint_position": [float(v) for v in self.ready],
            "cspace_distance_weight": [1.0] * n,
            "null_space_weight": [1.0] * n,
            "max_acceleration": cfg.max_acceleration,
            "max_jerk": cfg.max_jerk,
            "velocity_scale": cfg.velocity_scale,
            "acceleration_scale": cfg.acceleration_scale,
          },
        }
      }
    }


def pose_error(current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """``(N, 6)`` position error and base-frame rotation vector from ``current`` to ``target``."""
  turn = quat_unique(quat_mul(target[:, 3:], quat_inv(current[:, 3:])))
  return torch.cat((target[:, :3] - current[:, :3], axis_angle_from_quat(turn)), -1)


@functools.lru_cache(maxsize=8)
def _robot_model(name: str, finger_spheres: int | None, arm_spheres: str) -> RobotModel:
  from tabletop_sim.embodiments import get_embodiment

  return RobotModel(get_embodiment(name), finger_spheres, arm_spheres)


def robot_model(emb: EmbodimentCfg, finger_spheres: int | None = None, arm_spheres: str = "rule") -> RobotModel:
  return _robot_model(emb.name, finger_spheres, arm_spheres)
