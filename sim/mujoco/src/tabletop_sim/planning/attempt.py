"""One physical try of a grasp, batched over the envs of a :class:`PlanningSim`: approach with the
gripper at the candidate's opening, close, lift, optionally shake, transport.

The arm only ever follows planned joint trajectories; the grasp task supplies the closure time, the
grasp detection, the lift goal and its threshold. What the planner may know: the size of the object,
the poses of the other objects, and the object's pose as perceived. What it may not: the error of
that perception, friction, actuator gains and joint friction.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul
from tabletop_sim.planning.config import DisturbanceConfig, PlanningConfig
from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.planner import OK, MotionPlanner, Plan
from tabletop_sim.planning.robot_model import compose, invert
from tabletop_sim.planning.sim import PlanningSim, Trials
from tabletop_sim.planning.transport import (
  DROPPED,
  ROBOT_HIT,
  SLIPPED,
  STATE,
  TRACKING,
  Limits,
  nearby_goals,
  relative_motion,
  transport_held_object,
)
from tabletop_sim.scene.release_config import GoalsConfig

NOT_GRASPED, INVALID_SHAKE = "not_grasped", "invalid_disturbance"
STAGES = ("approach", "grasp", "lift", "disturbance", "transport")


@dataclass
class Shakes:
  """Disturbance motions, one row per trial and ``R`` alternatives each (the later ones are for
  when an earlier one is infeasible)."""

  direction: torch.Tensor
  """``(M, R, 3)`` unit vectors, base frame."""
  axis: torch.Tensor
  amplitude: torch.Tensor
  """``(M, R, 2)`` translation (m), rotation (rad)."""
  frequency: torch.Tensor
  """``(M, R, 2)`` Hz."""

  def __getitem__(self, rows: torch.Tensor) -> Shakes:
    return Shakes(self.direction[rows], self.axis[rows], self.amplitude[rows], self.frequency[rows])

  @classmethod
  def sample(cls, cfg: DisturbanceConfig, count: int, seed: int, device: str) -> Shakes:
    g = torch.Generator().manual_seed(seed)
    r = 1 + cfg.max_resamples
    unit = lambda: torch.nn.functional.normalize(torch.randn(count, r, 3, generator=g), dim=-1)  # noqa: E731

    def uniform(a: tuple[float, float], b: tuple[float, float]) -> torch.Tensor:
      lo, hi = torch.tensor([a[0], b[0]]), torch.tensor([a[1], b[1]])
      return lo + (hi - lo) * torch.rand(count, r, 2, generator=g)

    angle = tuple(math.radians(v) for v in cfg.rotation_amplitude_deg)
    out = (unit(), unit(), uniform(cfg.translation_amplitude_m, angle), uniform(cfg.frequency_hz, cfg.frequency_hz))
    return cls(*(v.to(device) for v in out))

  def tcp_path(self, start: torch.Tensor, k: int, t: torch.Tensor, duration: float) -> torch.Tensor:
    """``(M, T, 7)`` TCP poses of alternative ``k`` around ``start``, which it leaves and returns to
    smoothly."""
    ramp = min(0.5, duration / 4)
    rise = (torch.minimum(t, duration - t) / ramp).clamp(0, 1)
    envelope = rise**3 * (10 - 15 * rise + 6 * rise**2)
    wave = envelope[None, :, None] * torch.sin(2 * math.pi * self.frequency[:, k, None] * t[None, :, None])
    move = self.amplitude[:, k, None] * wave
    m, steps = len(start), len(t)
    pos = start[:, None, :3] + move[..., :1] * self.direction[:, k, None]
    turn = quat_from_angle_axis(move[..., 1].reshape(-1), self.axis[:, k, None].expand(m, steps, 3).reshape(-1, 3))
    quat = quat_mul(turn, start[:, None, 3:].expand(m, steps, 4).reshape(-1, 4)).reshape(m, steps, 4)
    return torch.cat((pos, quat), -1)


@dataclass
class AttemptResult:
  """Per env."""

  success: torch.Tensor
  """Grasped, lifted, held and transported."""
  stage: np.ndarray
  """Name of the stage that failed, empty on success (and for idle envs)."""
  reason: np.ndarray
  valid: torch.Tensor
  """False where the disturbance had no feasible motion: neither a success nor a failure."""
  data: dict[str, torch.Tensor] = field(default_factory=dict)
  """Measurements; NaN for stages not reached."""


MEASUREMENTS = {
  "approach_planned": 1, "grasped": 1, "lift_planned": 1, "lifted": 1, "transport_planned": 1, "transported": 1,
  "gap_closed_m": 1, "achieved_grasp": 7, "grasp_shift_m": 1, "grasp_shift_rad": 1, "slip_m": 1, "slip_rad": 1,
  "shake_slip_m": 1, "shake_slip_rad": 1, "shake_residual_m": 1, "shake_residual_rad": 1,
  "position_error_m": 1, "rotation_error_rad": 1, "robot_force_n": 1,
}  # fmt: skip
"""Name and width. ``achieved_grasp``: TCP pose in the object frame right after closing, to compare with
the candidate; ``grasp_shift``: its distance from it. ``slip``: largest motion in the grip from the
closed grasp's lift on, the disturbance's apart."""


class GraspAttempts:
  def __init__(
    self, sim: PlanningSim, planner: MotionPlanner, executor: TrajectoryExecutor, cfg: PlanningConfig, goals: GoalsConfig,
    progress: Callable[[str], None] | None = None,
  ):
    """``progress`` is told what the attempts do next and how many are still in."""
    self.progress = progress
    self.sim, self.planner, self.executor, self.cfg = sim, planner, executor, cfg
    self.transport_goal = goals.require_transport_goal()
    ev, tol = cfg.grasp_evaluation, goals.transport_goal_tolerance
    slip = (ev.max_relative_slip_m, math.radians(ev.max_relative_rotation_deg))
    self.lift_limits = Limits(sim.task.lift_threshold, math.pi, *slip)
    self.transport_limits = Limits(tol.position_m, math.radians(tol.rotation_deg), *slip)

  def run(
    self,
    grasps: torch.Tensor,
    openings: torch.Tensor,
    trials: Trials,
    active: torch.Tensor | None = None,
    shakes: Shakes | None = None,
    approach: Plan | None = None,
    shake_only: torch.Tensor | None = None,
  ) -> AttemptResult:
    """``grasps``: ``(N, 7)`` TCP poses in the object frame (nominal size); ``openings``: ``(N,)``
    total finger gap (m). Row k runs in env k from row k of ``trials``. ``approach``: plans made
    before for these starts (from the ready pose). ``shake_only``, for recordings: the envs that
    ``shakes`` are for (all by default). The others wait, and so does one whose shake is not
    possible: it goes on without, where a test's attempt would end."""
    sim, planner, executor, cfg = self.sim, self.planner, self.executor, self.cfg
    n, dev = sim.num_envs, sim.device
    alive = torch.ones(n, dtype=torch.bool, device=dev) if active is None else active.clone()
    active = alive.clone()
    stage, reason = np.full(n, OK, dtype=object), np.full(n, OK, dtype=object)
    data = {k: torch.full((n, w) if w > 1 else (n,), torch.nan, device=dev) for k, w in MEASUREMENTS.items()}
    valid = torch.ones(n, dtype=torch.bool, device=dev)
    max_force = executor.cfg.collision_force_n

    def note(name: str, value: torch.Tensor, where: torch.Tensor) -> None:
      data[name][where] = value[where].float()

    def fail(where: torch.Tensor, at: str, why: str | np.ndarray) -> None:
      nonlocal alive
      hit = (alive & where).cpu().numpy()
      stage[hit] = at
      reason[hit] = why if isinstance(why, str) else why[hit]
      alive = alive & ~where

    def tell(doing: str) -> None:
      if self.progress is not None:
        self.progress(f"{doing}, {int(alive.sum())} of {int(active.sum())} still in")

    # Approach, with the gripper already at its opening.
    tell("approaching")
    sim.start(trials)
    executor.reset()
    executor.command_gripper(torch.where(active, openings / 2, sim.carriage))
    executor.hold(sim.task.action.gripper_goal_time_s)
    if approach is None:
      seen = sim.perceived(sim.object_pose, 0)
      planner.update_world(sim.world(seen, openings / 2))
      approach = planner.plan_to_tcp_pose(sim.arm_joints, sim.grasp_pose(seen, grasps), alive)
    plan = approach
    note("approach_planned", plan.success, alive)
    fail(~plan.success, "approach", plan.reason)
    log = executor.follow_plan(plan)
    fail(~log.finite, "approach", STATE)
    fail(log.tracking_error > executor.cfg.tracking_tolerance_rad, "approach", TRACKING)
    fail(log.robot_force > max_force, "approach", ROBOT_HIT)

    # Close.
    tell("closing")
    executor.command_gripper(sim.emb.gripper_closed, alive)
    log = executor.hold(sim.task.action.gripper_goal_time_s + cfg.grasp_evaluation.close_settle_s)
    grasped = sim.grasped
    note("grasped", grasped, alive)
    note("gap_closed_m", 2 * sim.carriage, alive)
    achieved = compose(invert(sim.object_pose), sim.tcp_pose)
    note("achieved_grasp", achieved, alive)
    # Compared with the intended grasp on the object as it is: a perception error is part of it.
    intended = compose(invert(sim.object_pose), sim.grasp_pose(sim.object_pose, grasps))
    shift = relative_motion(intended, achieved)
    note("grasp_shift_m", shift[0], alive)
    note("grasp_shift_rad", shift[1], alive)
    fail(~log.finite, "grasp", STATE)
    fail(log.robot_force > max_force, "grasp", ROBOT_HIT)
    fail(~grasped, "grasp", NOT_GRASPED)

    # Lift to the grasp task's goal. That is a position: the object keeps its orientation, or turns
    # as little as the arm can manage.
    tell("lifting")
    seen = sim.perceived(sim.object_pose, 1)
    lift = transport_held_object(
      sim, nearby_goals(sim.lift_goal, seen[:, 3:]), planner, executor, self.lift_limits, None, alive, seen,
      hold_steps=cfg.grasp_evaluation.stable_hold_steps,
    )
    note("lift_planned", lift.plan.success, alive)
    note("lifted", lift.success, alive)
    slip_m, slip_rad = lift.slip_m, lift.slip_rad
    done = alive & lift.plan.success
    fail(~lift.success, "lift", lift.reason)

    if shakes is not None:
      tell("shaking")
      who = alive if shake_only is None else alive & shake_only
      feasible, shaken, why, measured = self._shake(shakes, who)
      for name, value in measured.items():
        note(name, value, who & feasible)
      if shake_only is not None:
        who = who & feasible
      valid &= feasible | ~who
      fail(who & ~feasible, "disturbance", INVALID_SHAKE)
      fail(who & ~shaken, "disturbance", why)

    tell("carrying")
    seen = sim.perceived(sim.object_pose, 2)
    moved = transport_held_object(
      sim, sim.goal_pose(self.transport_goal), planner, executor, self.transport_limits, None, alive, seen,
      margin=cfg.planner.carrying_margin_m,
    )
    note("transport_planned", moved.plan.success, alive)
    note("transported", moved.success, alive)
    note("position_error_m", moved.position_error, alive & moved.plan.success)
    note("rotation_error_rad", moved.rotation_error, alive & moved.plan.success)
    slip_m = torch.where(alive, torch.maximum(slip_m, moved.slip_m), slip_m)
    slip_rad = torch.where(alive, torch.maximum(slip_rad, moved.slip_rad), slip_rad)
    note("slip_m", slip_m, done)
    note("slip_rad", slip_rad, done)
    note("robot_force_n", torch.maximum(lift.log.robot_force, moved.log.robot_force), done)
    fail(~moved.success, "transport", moved.reason)
    return AttemptResult(alive & active, stage, reason, valid, data)

  def _shake(
    self, shakes: Shakes, active: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, torch.Tensor]]:
    """(had a feasible motion, held through it, reason, measurements)."""
    sim, cfg, dist = self.sim, self.cfg, self.cfg.robustness.disturbance
    n, dev = sim.num_envs, sim.device
    sim.refresh()
    path, feasible = shake_paths(self.planner, sim, shakes, dist, active)
    before = compose(invert(sim.tcp_pose), sim.object_pose)
    slip_m, slip_rad = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    held = torch.ones(n, dtype=torch.bool, device=dev)

    def watch(_: int) -> None:
      d, angle = relative_motion(before, compose(invert(sim.tcp_pose), sim.object_pose))
      slip_m.copy_(torch.maximum(slip_m, d))
      slip_rad.copy_(torch.maximum(slip_rad, angle))

    steps = torch.where(feasible, path.shape[1], 1)
    log = self.executor.follow(path, steps, cfg.planner.interpolation_dt_s, dist.settle_s, after_step=watch)
    held &= sim.grasped
    residual = relative_motion(before, compose(invert(sim.tcp_pose), sim.object_pose))
    ev = cfg.grasp_evaluation
    why = np.full(n, OK, dtype=object)
    for bad, name in (
      (~log.finite, STATE),
      (log.tracking_error > self.executor.cfg.tracking_tolerance_rad, TRACKING),
      (~held, DROPPED),
      (log.robot_force > self.executor.cfg.collision_force_n, ROBOT_HIT),
      ((slip_m > ev.max_relative_slip_m) | (slip_rad > math.radians(ev.max_relative_rotation_deg)), SLIPPED),
    ):
      why[bad.cpu().numpy() & (why == OK)] = name
    measured = {
      "shake_slip_m": slip_m,
      "shake_slip_rad": slip_rad,
      "shake_residual_m": residual[0],
      "shake_residual_rad": residual[1],
    }
    return feasible, torch.tensor(why == OK, device=dev), why, measured


def shake_paths(
  planner: MotionPlanner, sim: PlanningSim, shakes: Shakes, dist: DisturbanceConfig, active: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(N, T, 6)`` joint paths of the first feasible alternative of every row, and which have one.
  Feasible: the TCP path has joint solutions within the joint limits and the velocity and
  acceleration limits, and touches nothing."""
  dt = planner.cfg.interpolation_dt_s
  t = torch.linspace(0, dist.duration_s, max(3, round(dist.duration_s / dt) + 1), device=sim.device)
  start = sim.arm_joints
  tcp = sim.robot.tcp_pose(start)
  planner.update_world(sim.world(sim.object_pose, sim.carriage))
  planner.attach_object(compose(invert(tcp), sim.object_pose))
  out = start[:, None].repeat(1, len(t), 1)
  found = torch.zeros(len(start), dtype=torch.bool, device=sim.device)
  for k in range(shakes.direction.shape[1]):
    if bool((found | ~active).all()):
      break
    target = shakes.tcp_path(tcp, k, t, dist.duration_s)
    path, ok, q = [], torch.ones_like(found), start
    for i in range(len(t)):
      q, p_err, r_err = sim.robot.refine_ik(target[:, i], q, iterations=4)
      ok &= (p_err < 1e-3) & (r_err < 1e-2)
      path.append(q)
    joints = torch.stack(path, 1)
    joints = torch.where(joints.isfinite(), joints, start[:, None])
    ok &= planner.validate_trajectory(joints, dt, full_speed=True)
    use = ok & ~found & active
    out[use] = joints[use]
    found |= use
  planner.detach_object()
  return out, found


__all__ = ["AttemptResult", "GraspAttempts", "MEASUREMENTS", "STAGES", "Shakes", "shake_paths"]
