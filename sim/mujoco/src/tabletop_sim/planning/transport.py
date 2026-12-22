"""Carrying a physically held object to a pose: the one transport used by grasp discovery, by its
lifts, and by the release start generator.

The planner works from the grasp as it is, not as it was meant: ``T_EO = T_WE^-1 T_WO``, measured
when the transport begins, places the carried object's collision geometry and the destination of
the TCP, ``T_WE_goal = T_WO_goal T_EO^-1``. In the simulation nothing but contact holds the object.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul, quat_unique
from tabletop_sim.planning.executor import MotionLog, TrajectoryExecutor
from tabletop_sim.planning.planner import IK, OK, MotionPlanner, Plan
from tabletop_sim.planning.robot_model import compose, invert
from tabletop_sim.planning.sim import PlanningSim
from tabletop_sim.tasks.common.mdp.symmetry import closest_symmetric_quat, rotation_angle, symmetry_quats

# Why a motion with a held object failed, after the planner's own reasons.
STATE, TRACKING, ROBOT_HIT, OBJECT_HIT = "invalid_state", "tracking", "robot_collision", "object_collision"
DROPPED, SLIPPED, ARRIVAL = "dropped", "slipped", "arrival"


@dataclass(frozen=True)
class Limits:
  """What a transport must satisfy at its end."""

  position_m: float
  """Object centre to destination."""
  rotation_rad: float
  slip_m: float
  """Motion of the object in the grip since the transport began."""
  slip_rad: float


@dataclass
class TransportResult:
  success: torch.Tensor
  """``(N,)``"""
  reason: np.ndarray
  """``(N,)`` empty where it succeeded or was not attempted."""
  goal: torch.Tensor
  """``(N, 7)`` the destination that was planned to, base frame."""
  chosen: torch.Tensor
  """``(N,)`` its index among the acceptable ones."""
  grasp_before: torch.Tensor
  """``(N, 7)`` measured object pose in the TCP frame."""
  grasp_after: torch.Tensor
  position_error: torch.Tensor
  rotation_error: torch.Tensor
  """To ``goal`` (m, rad)."""
  slip_m: torch.Tensor
  slip_rad: torch.Tensor
  """Largest motion in the grip on the way."""
  plan: Plan
  log: MotionLog


def symmetric_goals(goal: torch.Tensor, current_quat: torch.Tensor, symmetry: str, count: int) -> torch.Tensor:
  """``(N, K, 7)`` equivalent destinations ``goal @ S``, the closest in orientation first."""
  if symmetry == "spin_z":
    # The closest turn, then turns spread evenly around, by distance from it.
    first = closest_symmetric_quat(goal[:, 3:], current_quat, symmetry)
    turns = sorted((2 * math.pi * k / count for k in range(count)), key=lambda a: min(a, 2 * math.pi - a))
    s = torch.tensor([[math.cos(a / 2), 0, 0, math.sin(a / 2)] for a in turns], device=goal.device, dtype=goal.dtype)
    quats = quat_mul(first[:, None].expand(-1, count, 4).reshape(-1, 4), s.repeat(len(goal), 1))
  else:
    s = symmetry_quats(symmetry, goal.device).to(goal.dtype)
    quats = quat_mul(goal[:, None, 3:].expand(-1, len(s), 4).reshape(-1, 4), s.repeat(len(goal), 1))
  quats = quat_unique(quats).reshape(len(goal), -1, 4)
  angle = rotation_angle(quats, current_quat[:, None].expand_as(quats))
  order = torch.argsort(angle, dim=1, stable=True)[:, :count]
  quats = quats.gather(1, order[..., None].expand(-1, -1, 4))
  return torch.cat((goal[:, None, :3].expand(-1, quats.shape[1], 3), quats), -1)


def nearby_goals(position: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
  """``(N, K, 7)`` poses at ``position`` for a destination that prescribes no orientation: ``quat``
  itself, then turned further and further from it (15 to 60 deg), tilted towards 8 directions or
  spun about the vertical. The arm's joint limits rarely let it keep the orientation while it
  rises: a gripper pointing straight down has to tilt."""
  turns = [(0.0, 0.0, 0.0)]
  for angle in (15.0, 30.0, 45.0, 60.0):
    for k in range(8):
      a = math.pi / 4 * k
      turns.append((math.radians(angle) * math.cos(a), math.radians(angle) * math.sin(a), 0.0))
    turns += [(0.0, 0.0, math.radians(angle)), (0.0, 0.0, -math.radians(angle))]
  v = torch.tensor(turns, device=quat.device, dtype=quat.dtype)
  angle = v.norm(dim=-1)
  turn = quat_from_angle_axis(angle, v / angle.clamp_min(1e-9)[:, None])
  n, k = len(quat), len(turns)
  quats = quat_mul(turn.repeat(n, 1), quat[:, None].expand(n, k, 4).reshape(-1, 4)).reshape(n, k, 4)
  return torch.cat((position[:, None].expand(n, k, 3), quat_unique(quats)), -1)


def relative_motion(before: torch.Tensor, now: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """How far (m, rad) an object pose in the TCP frame has moved."""
  return (now[:, :3] - before[:, :3]).norm(dim=-1), rotation_angle(now[:, 3:], before[:, 3:])


PLAN_ROUNDS = 3
"""Destinations of one problem that are planned to, among those with an IK solution."""


def plan_transport(
  planner: MotionPlanner, start: torch.Tensor, goals: torch.Tensor, active: torch.Tensor
) -> tuple[Plan, torch.Tensor]:
  """Plan to the first of the destinations ``(N, K, 7)`` that can be reached, for the object that
  is attached to the planner. Returns the plans and the index chosen for each problem."""
  n, k, _ = goals.shape
  assert planner.tcp_to_object is not None
  rows = torch.arange(n, device=start.device)
  if k == 1:
    return planner.plan_to_object_pose(start, goals[:, 0], active), torch.zeros_like(rows)
  to_tcp = invert(planner.tcp_to_object)
  following = torch.zeros_like(rows)  # The next destination to look at.
  chosen = torch.zeros_like(rows)
  best: Plan | None = None
  for _ in range(PLAN_ROUNDS):
    # An IK query costs far less than a plan that cannot succeed.
    left = active if best is None else active & ~best.success
    reached = torch.zeros(n, dtype=torch.bool, device=start.device)
    while True:
      look = left & ~reached & (following < k)
      if not bool(look.any()):
        break
      tcp = compose(goals[rows, following.clamp(max=k - 1)], to_tcp)
      ok = planner.solve_ik(tcp, seed=start, active=look).success
      chosen = torch.where(look & ok, following, chosen)
      reached |= look & ok
      following = torch.where(look, following + 1, following)
    if best is not None and not bool(reached.any()):
      break
    plan = planner.plan_to_object_pose(start, goals[rows, chosen], reached)
    if best is None:
      best = plan
      best.reason[(active & ~reached).cpu().numpy()] = IK
    else:
      best = merge_plans(best, plan, reached)
    if bool((best.success | ~active).all()):
      break
  assert best is not None
  return best, chosen


def merge_plans(a: Plan, b: Plan, use_b: torch.Tensor) -> Plan:
  """``b`` where ``use_b``, else ``a``."""
  t = max(a.positions.shape[1], b.positions.shape[1])
  grow = lambda p: torch.cat((p, p[:, -1:].expand(-1, t - p.shape[1], -1)), 1)  # noqa: E731
  return Plan(
    torch.where(use_b, b.success, a.success),
    torch.where(use_b[:, None, None], grow(b.positions), grow(a.positions)),
    torch.where(use_b, b.steps, a.steps),
    a.dt,
    np.where(use_b.cpu().numpy(), b.reason, a.reason),
  )


def transport_held_object(
  sim: PlanningSim,
  goal: torch.Tensor,
  planner: MotionPlanner,
  executor: TrajectoryExecutor,
  limits: Limits,
  symmetry: str | None = None,
  active: torch.Tensor | None = None,
  seen_object_pose: torch.Tensor | None = None,
  max_force: float | None = None,
  hold_steps: int = 0,
  margin: float = 0.0,
  finger_margin: float = 0.0,
) -> TransportResult:
  """Carry the object each active env holds to ``goal`` (``(N, 7)``, base frame) or an equivalent
  pose under ``symmetry`` (the object's own by default), and check physically that it got there,
  held all the way. A ``(N, K, 7)`` goal lists acceptable poses itself, the preferred one first.

  ``seen_object_pose``: where the planner thinks the object is; by default where it is. Success is
  always judged by the actual pose. ``hold_steps``: control steps at the end during which it must
  stay grasped and at the destination. ``margin`` and ``finger_margin``: clearance (m) the plan
  keeps around the object and the fingers."""
  n, dev = sim.num_envs, sim.device
  active = torch.ones(n, dtype=torch.bool, device=dev) if active is None else active
  symmetry = sim.scene.manipulated.symmetry if symmetry is None else symmetry
  max_force = executor.cfg.collision_force_n if max_force is None else max_force
  sim.refresh()

  # The grasp as it is, and as the planner sees it.
  object_pose, tcp = sim.object_pose, sim.tcp_pose
  before = compose(invert(tcp), object_pose)
  seen = object_pose if seen_object_pose is None else seen_object_pose
  if goal.dim() == 3:
    goals = goal
  else:
    goals = symmetric_goals(goal, seen[:, 3:], symmetry, planner.cfg.symmetry_attempts)

  planner.update_world(sim.world(seen, sim.carriage))
  planner.attach_object(compose(invert(tcp), seen), margin, finger_margin)
  start = sim.arm_joints
  plan, chosen = plan_transport(planner, start, goals, active)
  planner.detach_object()
  goal = goals[torch.arange(n, device=dev), chosen]

  slip_m, slip_rad = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
  held = torch.ones(n, dtype=torch.bool, device=dev)

  def watch(_: int) -> None:
    now = compose(invert(sim.tcp_pose), sim.object_pose)
    d, angle = relative_motion(before, now)
    slip_m.copy_(torch.maximum(slip_m, d))
    slip_rad.copy_(torch.maximum(slip_rad, angle))

  log = executor.follow_plan(plan, after_step=watch)
  held &= sim.grasped
  arrived = torch.ones(n, dtype=torch.bool, device=dev)

  def errors() -> tuple[torch.Tensor, torch.Tensor]:
    now = sim.object_pose
    return (now[:, :3] - goal[:, :3]).norm(dim=-1), rotation_angle(now[:, 3:], goal[:, 3:])

  def check() -> None:
    p, r = errors()
    arrived.logical_and_((p <= limits.position_m) & (r <= limits.rotation_rad))

  def watch_hold(k: int) -> None:
    watch(k)
    check()
    held.logical_and_(sim.grasped)

  if hold_steps:
    log = log.merged(executor.hold(hold_steps * sim.step_dt, after_step=watch_hold))
  else:
    check()
  position_error, rotation_error = errors()

  reason = plan.reason.copy()
  for bad, why in (
    (~log.finite, STATE),
    (log.tracking_error > executor.cfg.tracking_tolerance_rad, TRACKING),
    (log.robot_force > max_force, ROBOT_HIT),
    (~held, DROPPED),
    (log.object_force > max_force, OBJECT_HIT),
    ((slip_m > limits.slip_m) | (slip_rad > limits.slip_rad), SLIPPED),
    (~arrived, ARRIVAL),
  ):
    reason[(plan.success & bad).cpu().numpy() & (reason == OK)] = why
  success = active & plan.success & torch.tensor(reason == OK, device=dev)
  reason[~active.cpu().numpy()] = OK
  after = compose(invert(sim.tcp_pose), sim.object_pose)
  return TransportResult(
    success, reason, goal, chosen, before, after, position_error, rotation_error, slip_m, slip_rad, plan, log
  )
