"""The motion planning interface shared by grasp discovery and release start generation.

A :class:`MotionPlanner` answers N independent problems at once, each with its own collision world.
Everything is in the robot base frame; poses are ``(N, 7)`` ``[x, y, z, qw, qx, qy, qz]``::

  planner.update_world(World(...))          where the objects are, their size, the gripper opening
  planner.attach_object(tcp_to_object)      the manipulated object becomes part of the gripper
  planner.solve_ik(tcp_pose)
  planner.plan_to_tcp_pose(start, tcp_pose)
  planner.plan_to_object_pose(start, object_pose)
  planner.validate_trajectory(positions)
  planner.detach_object()

It plans geometry only: contact, friction, slipping and dropping are the simulation's. It knows no
tasks. :class:`~tabletop_sim.planning.curobo_planner.CuroboPlanner` is the implementation; this
module holds what does not depend on the solver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from tabletop_sim.embodiments import EmbodimentCfg, get_embodiment
from tabletop_sim.planning.config import PlannerConfig
from tabletop_sim.planning.geometry import ConvexPart, ObjectGeometry, object_parts, pack_spheres
from tabletop_sim.planning.robot_model import FINGER_LINKS, RobotModel, compose, invert, robot_model
from tabletop_sim.scene.config import SceneConfig

OK, START, IK, PATH = "", "start_invalid", "ik", "path"
"""Why a plan failed: the start is outside the joint limits, no collision-free joint solution at the
goal, or no path to it."""
START_LIMIT_SLACK_RAD = 0.05
"""A start this far outside the planner's joint limits is planned from the limit."""
CONTACT_CLEARANCE_M = 0.001


@dataclass
class World:
  """Object poses in the robot base frame, per problem."""

  object_poses: dict[str, torch.Tensor]
  """``(N, 7)`` for every object of the scene."""
  scale: torch.Tensor
  """``(N,)`` size factor of the manipulated object."""
  carriage: torch.Tensor
  """``(N,)`` position of each gripper carriage (half the finger gap) (m)."""

  def __len__(self) -> int:
    return len(self.scale)

  def __getitem__(self, ids: torch.Tensor) -> World:
    return World({k: v[ids] for k, v in self.object_poses.items()}, self.scale[ids], self.carriage[ids])


@dataclass
class IkResult:
  success: torch.Tensor
  """``(N,)``"""
  joints: torch.Tensor
  """``(N, 6)``; meaningless where it failed."""


@dataclass
class Plan:
  """Joint trajectories sampled every ``dt`` seconds, at rest at both ends."""

  success: torch.Tensor
  """``(N,)``"""
  positions: torch.Tensor
  """``(N, T, 6)``, in the embodiment's joint order; the last position repeats after ``steps``."""
  steps: torch.Tensor
  """``(N,)`` samples of each trajectory."""
  dt: float
  reason: np.ndarray
  """``(N,)`` strings, one of the module's failure reasons."""

  @property
  def duration(self) -> torch.Tensor:
    return (self.steps - 1).clamp_min(0) * self.dt


class MotionPlanner(ABC):
  def __init__(self, scene: SceneConfig, cfg: PlannerConfig, device: str):
    self.scene = scene
    self.cfg = cfg
    self.device = device
    self.emb: EmbodimentCfg = get_embodiment(scene.robot.embodiment)
    self.robot: RobotModel = robot_model(self.emb, cfg.finger_spheres, cfg.arm_spheres)
    self.object_name = scene.manipulated_object
    self.parts: dict[str, tuple[ConvexPart, ...]] = {o.name: object_parts(o) for o in scene.objects if o.collides}
    self.geometry = {n: ObjectGeometry(p, device) for n, p in self.parts.items()}
    self.limits = torch.tensor(self.robot.soft_limits, dtype=torch.float, device=device)
    self.ready = torch.tensor(self.robot.ready, dtype=torch.float, device=device)
    self._held_spheres = torch.tensor(
      pack_spheres(self.parts[self.object_name], cfg.held_object_spheres), dtype=torch.float, device=device
    )
    self.world: World | None = None
    self.tcp_to_object: torch.Tensor | None = None
    """``(N, 7)`` pose of the carried object in the TCP frame; None when nothing is carried."""
    self.margin = 0.0
    """Extra clearance (m) of the arm, the fingers and the carried object while one is carried."""

  # World.

  def update_world(self, world: World) -> None:
    missing = {o.name for o in self.scene.objects} ^ set(world.object_poses)
    if missing:
      raise ValueError(f"the world must have a pose for exactly the scene's objects; differs in {sorted(missing)}")
    self.world = world
    self.detach_object()

  def attach_object(self, tcp_to_object: torch.Tensor, margin: float = 0.0) -> None:
    """The object moves with the gripper from now on. It, the fingers and the arm stay ``margin`` (m)
    clear of the scene. Where they are closer than that at the start of a motion, the margin gives way
    (``gripper_spheres``, ``arm_spheres``)."""
    assert self.world is not None
    if len(tcp_to_object) != len(self.world):
      raise ValueError(f"{len(tcp_to_object)} grasps for {len(self.world)} worlds")
    self.tcp_to_object, self.margin = tcp_to_object, margin

  def detach_object(self) -> None:
    self.tcp_to_object, self.margin = None, 0.0

  @property
  def _obstacles(self) -> list[str]:
    return [n for n in self.parts if self.tcp_to_object is None or n != self.object_name]

  def _object_scale(self, name: str) -> torch.Tensor | None:
    assert self.world is not None
    return self.world.scale if name == self.object_name else None

  def world_distance(self, points: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``(n, M)`` signed distance of ``(n, M, 3)`` base-frame points of problems ``ids`` to the
    nearest obstacle (see ``ObjectGeometry.signed_distance``)."""
    assert self.world is not None
    out = torch.full(points.shape[:2], torch.inf, device=self.device)
    for name in self._obstacles:
      pose = self.world.object_poses[name][ids]
      quat = pose[:, None, 3:].expand(-1, points.shape[1], 4)
      local = quat_apply_inverse(quat, points - pose[:, None, :3])
      scale = self._object_scale(name)
      out = torch.minimum(out, self.geometry[name].signed_distance(local, None if scale is None else scale[ids]))
    return out

  def held_spheres(self, ids: torch.Tensor) -> torch.Tensor | None:
    """``(n, S, 4)`` spheres of the carried object in the TCP frame, its margin included."""
    if self.tcp_to_object is None:
      return None
    assert self.world is not None
    pose, scale = self.tcp_to_object[ids], self.world.scale[ids]
    s = self._held_spheres
    centers = s[None, :, :3] * scale[:, None, None]
    centers = pose[:, None, :3] + quat_apply(pose[:, None, 3:].expand(-1, len(s), 4), centers)
    radius = torch.where(s[:, 3] > 0, s[:, 3], 0) * scale[:, None] + self.margin
    radius = torch.where(s[:, 3] > 0, radius, s[:, 3])
    return torch.cat((centers, radius[..., None]), -1)

  def gripper_spheres(self, ids: torch.Tensor, start: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Spheres of the parts that differ between problems: the two fingers at each problem's opening
    (in the last arm link's frame) and the carried object (in the TCP frame).

    With a ``start``, a sphere that touches an obstacle there shrinks until it does not: a held
    object starts its lift on the table, which must neither make the start invalid nor turn off
    the check against that obstacle."""
    assert self.world is not None
    shift = self.robot.finger_shift(self.world.carriage[ids])
    out = {}
    for k, name in enumerate(FINGER_LINKS):
      s = torch.tensor(self.robot.spheres[name], dtype=torch.float, device=self.device).expand(len(ids), -1, 4).clone()
      s[..., :3] += shift[:, k, None]
      s[..., 3] += self.margin
      out[name] = s
    held = self.held_spheres(ids)
    if held is not None:
      out["held"] = held
    if start is None:
      return out
    link = self.robot.link_poses(start)[:, -1]
    tcp = self.robot.tcp_pose(start)
    for name, s in out.items():
      frame = tcp if name == "held" else link
      centers = frame[:, None, :3] + quat_apply(frame[:, None, 3:].expand(-1, s.shape[1], 4), s[..., :3])
      room = self.world_distance(centers, ids) - CONTACT_CLEARANCE_M
      radius = torch.minimum(s[..., 3], room)
      s[..., 3] = torch.where(radius > 2e-4, radius, -100.0)
    return out

  def arm_spheres(self, ids: torch.Tensor, start: torch.Tensor | None, always: float = 0.0) -> dict[str, torch.Tensor]:
    """``(n, S, 4)`` spheres of the moving arm links in their own frames, grown by the margin, or by
    ``always`` (m) if that is more. With a ``start``, those that are closer to an obstacle there keep
    only the distance they have, but no less than ``always``."""
    links = None if start is None else self.robot.link_poses(start)
    out = {}
    for k, name in enumerate(self.robot.link_names[1:], 1):
      if name not in self.robot.spheres:
        continue
      s = torch.tensor(self.robot.spheres[name], dtype=torch.float, device=self.device).expand(len(ids), -1, 4).clone()
      least, radius = s[..., 3] + always, s[..., 3] + max(self.margin, always)
      if links is not None and self.margin > always:
        centers = links[:, k, None, :3] + quat_apply(links[:, k, None, 3:].expand(-1, s.shape[1], 4), s[..., :3])
        room = self.world_distance(centers, ids) - CONTACT_CLEARANCE_M
        radius = torch.maximum(least, torch.minimum(radius, room))
      s[..., 3] = radius
      out[name] = s
    return out

  # Queries.

  def solve_ik(
    self, tcp_pose: torch.Tensor, seed: torch.Tensor | None = None, active: torch.Tensor | None = None
  ) -> IkResult:
    """Collision-free joint solutions within the joint limits. ``seed``: configurations to stay
    close to (the ready pose by default). Problems outside ``active`` are skipped (no success)."""
    seed = self.ready.expand(len(tcp_pose), -1) if seed is None else seed
    success = torch.zeros(len(tcp_pose), dtype=torch.bool, device=self.device)
    joints = seed.clone()
    everything = torch.arange(len(tcp_pose), device=self.device)
    for ids in self._chunks(everything if active is None else everything[active]):
      success[ids], joints[ids] = self._solve_ik(ids, tcp_pose[ids], seed[ids])
    return IkResult(success, joints)

  def plan_to_tcp_pose(
    self, start: torch.Tensor, tcp_pose: torch.Tensor, active: torch.Tensor | None = None
  ) -> Plan:
    """Collision-free trajectories from rest at ``start`` to rest at ``tcp_pose``. Problems outside
    ``active`` are not attempted (no success, and they stay at their start)."""
    n = len(start)
    assert self.world is not None and len(self.world) == n
    todo = torch.ones(n, dtype=torch.bool, device=self.device) if active is None else active.clone()
    lo, hi = self.limits[:, 0], self.limits[:, 1]
    clamped = start.clamp(lo, hi)
    bad_start = ((clamped - start).abs() > START_LIMIT_SLACK_RAD).any(-1) & todo
    success, reason, solved, steps = self._plan_all(clamped, tcp_pose, todo & ~bad_start)
    reason[bad_start.cpu().numpy()] = START
    longest = max((len(p) for p in solved.values()), default=1)
    positions = start[:, None].repeat(1, longest, 1)
    for i, path in solved.items():
      positions[i, : len(path)], positions[i, len(path) :] = path, path[-1]
    return Plan(success, positions, steps, self.cfg.interpolation_dt_s, reason)

  def plan_to_object_pose(
    self, start: torch.Tensor, object_pose: torch.Tensor, active: torch.Tensor | None = None
  ) -> Plan:
    """:meth:`plan_to_tcp_pose` for the TCP pose that puts the carried object at ``object_pose``."""
    if self.tcp_to_object is None:
      raise RuntimeError("plan_to_object_pose needs attach_object first")
    return self.plan_to_tcp_pose(start, compose(object_pose, invert(self.tcp_to_object)), active)

  def validate_trajectory(
    self, positions: torch.Tensor, dt: float | None = None, full_speed: bool = False
  ) -> torch.Tensor:
    """``(N,)``: whether ``(N, T, 6)`` joint paths keep to the joint limits, to the velocity and
    acceleration limits when sampled every ``dt`` (``full_speed``: the arm's own, not the share of
    them plans use), and clear of the world and of the arm itself.
    What touches at the start of a path may go on doing so (``gripper_spheres``).
    Computed from the robot and object geometry, not by the solver; slightly strict beside edges."""
    n, t, dof = positions.shape
    slack = 1e-4
    ok = ((positions >= self.limits[:, 0] - slack) & (positions <= self.limits[:, 1] + slack)).flatten(1).all(1)
    if dt is not None and t > 2:
      v = positions.diff(dim=1) / dt
      a = v.diff(dim=1) / dt
      speed = 1.0 if full_speed else self.cfg.velocity_scale
      force = 1.0 if full_speed else self.cfg.acceleration_scale
      top = torch.tensor(self.robot.velocity_limits, dtype=torch.float, device=self.device) * speed
      ok &= (v.abs() <= top * 1.01).flatten(1).all(1)
      ok &= (a.abs() <= self.cfg.max_acceleration * force * 1.05).flatten(1).all(1)
    rows = torch.arange(n, device=self.device)
    # A single posture is no start to move away from: nothing gives way there.
    start = positions[:, 0] if t > 1 else None
    special, arm = self.gripper_spheres(rows, start), self.arm_spheres(rows, start)
    ignore = self.robot.self_collision_ignore
    last = self.robot.link_names[-1]
    for k in range(t):
      q = positions[:, k]
      links, tcp = self.robot.link_poses(q), self.robot.tcp_pose(q)
      spheres: dict[str, torch.Tensor] = {}
      for name in (*self.robot.link_names, *special):
        if name in special:
          frame, s = (tcp if name == "held" else links[:, -1]), special[name]
        elif name in arm:
          frame, s = links[:, self.robot.link_names.index(name)], arm[name]
        elif name in self.robot.spheres:
          frame = links[:, self.robot.link_names.index(name)]
          s = torch.tensor(self.robot.spheres[name], dtype=torch.float, device=self.device).expand(n, -1, 4)
        else:
          continue
        c = frame[:, None, :3] + quat_apply(frame[:, None, 3:].expand(-1, s.shape[1], 4), s[..., :3])
        spheres[name] = torch.cat((c, s[..., 3:]), -1)
        if name != self.robot.link_names[0]:
          ok &= (self.world_distance(c, rows) > s[..., 3]).all(1)
      names = list(spheres)
      for i, a_name in enumerate(names):
        for b_name in names[i + 1 :]:
          pair = {a_name, b_name}
          if "held" in pair and pair & {*FINGER_LINKS, last}:
            continue
          if b_name in ignore.get(a_name, ()) or a_name in ignore.get(b_name, ()):
            continue
          a, b = spheres[a_name], spheres[b_name]
          # The margin is a distance from the scene, not of the arm from itself.
          both = self.margin * ((a_name != self.robot.link_names[0]) + (b_name != self.robot.link_names[0]))
          gap = torch.cdist(a[..., :3], b[..., :3]) - a[..., 3, None] - b[..., None, :, 3] + both
          ok &= (gap > 0).flatten(1).all(1)
    return ok

  # The solver.

  def _chunks(self, ids: torch.Tensor):
    return ids.split(self.cfg.batch_size) if len(ids) else ()

  @abstractmethod
  def _solve_ik(self, ids: torch.Tensor, tcp_pose: torch.Tensor, seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(success ``(n,)``, joints ``(n, 6)``) of at most ``batch_size`` problems ``ids``."""

  @abstractmethod
  def _plan_all(
    self, start: torch.Tensor, tcp_pose: torch.Tensor, todo: torch.Tensor
  ) -> tuple[torch.Tensor, np.ndarray, dict[int, torch.Tensor], torch.Tensor]:
    """(success, reason, path ``(steps, 6)`` by solved problem, steps) for every problem."""

  def close(self) -> None:
    """Free the solver's resources."""


def make_planner(scene: SceneConfig, cfg: PlannerConfig, device: str) -> MotionPlanner:
  """The planner of ``cfg.backend``."""
  from tabletop_sim.planning.curobo_planner import CuroboPlanner

  return CuroboPlanner(scene, cfg, device)


__all__ = ["IK", "IkResult", "MotionPlanner", "OK", "PATH", "Plan", "START", "World", "make_planner"]
