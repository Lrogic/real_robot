"""TEST ONLY: a small CPU planner behind the MotionPlanner interface, so that everything around the
planner (executor, transport, grasp attempts, start generation) can be tested physically on a
machine without CUDA. It tries straight joint-space motions, then ones through random via points,
and keeps those that ``validate_trajectory`` accepts. It is no substitute for cuRobo: nothing
outside the tests can select it."""

import math

import numpy as np
import torch

from tabletop_sim.planning.planner import IK, OK, PATH, MotionPlanner


class JointSpacePlanner(MotionPlanner):
  seeds, via_points = 12, 24

  def __init__(self, scene, cfg, device="cpu"):
    super().__init__(scene, cfg, device)
    self.rng = torch.Generator().manual_seed(0)
    self.top = torch.tensor(self.robot.velocity_limits, dtype=torch.float) * cfg.velocity_scale

  def _valid(self, ids, positions, dt=None):
    """validate_trajectory for a part ``ids`` of the problems (repeats allowed)."""
    world, held = self.world, self.tcp_to_object
    try:
      self.world, self.tcp_to_object = world[ids], None if held is None else held[ids]
      return self.validate_trajectory(positions, dt)
    finally:
      self.world, self.tcp_to_object = world, held

  def _solve_ik(self, ids, tcp_pose, seed):
    n, k = len(ids), self.seeds
    lo, hi = self.limits[:, 0], self.limits[:, 1]
    q = lo + (hi - lo) * torch.rand(n, k, 6, generator=self.rng)
    q[:, 0] = seed
    q, p, r = self.robot.refine_ik(tcp_pose[:, None].expand(n, k, 7).reshape(-1, 7), q.reshape(-1, 6), iterations=40)
    q = torch.remainder(q + math.pi, 2 * math.pi) - math.pi
    q = torch.where(q < lo, q + 2 * math.pi, q)
    ok = (p < 1e-3) & (r < 1e-2) & ((q >= lo) & (q <= hi)).all(-1)
    rows = ids[:, None].expand(n, k).reshape(-1)
    if bool(ok.any()):
      # Nothing shrinks here: a goal must be clear with the spheres at full size.
      ok[ok.clone()] = self._valid(rows[ok], q[ok][:, None])
    q, ok = q.reshape(n, k, 6), ok.reshape(n, k)
    distance = (q - seed[:, None]).abs().amax(-1) + torch.where(ok, 0.0, 1e6)
    best = distance.argmin(1)
    return ok.any(1), q[torch.arange(n), best]

  def _plan_all(self, start, tcp_pose, todo):
    n, dt = len(start), self.cfg.interpolation_dt_s
    success, reason = torch.zeros(n, dtype=torch.bool), np.full(n, OK, dtype=object)
    steps, solved = torch.ones(n, dtype=torch.long), {}
    ids = todo.nonzero().squeeze(-1)
    if len(ids) == 0:
      return success, reason, solved, steps
    reached, goal = self._solve_ik(ids, tcp_pose[ids], start[ids])
    reason[ids.numpy()] = np.where(reached.numpy(), PATH, IK)
    for i, q in zip(ids[reached].tolist(), goal[reached], strict=True):
      lo, hi = torch.minimum(start[i], q) - 0.5, torch.maximum(start[i], q) + 0.5
      via = lo + (hi - lo) * torch.rand(self.via_points, 6, generator=self.rng)
      via = via.clamp(self.limits[:, 0], self.limits[:, 1])
      for v in (None, *via.split(8)):
        path = self._path(start[i], q, v, dt)
        ok = self._valid(torch.full((len(path),), i), path[:, ::3])
        # Every third sample to choose, then all of them.
        clear = (k for k in ok.nonzero().squeeze(-1).tolist() if self._valid(torch.tensor([i]), path[k : k + 1])[0])
        k = next(clear, None)
        if k is not None:
          solved[i], steps[i], success[i], reason[i] = path[k], len(path[k]), True, OK
          break
    return success, reason, solved, steps

  def _path(self, a, b, via, dt):
    """``(V, T, 6)`` smooth motions from rest to rest, through each via point."""
    bend = torch.zeros(1, 6) if via is None else via - (a + b) / 2
    travel = ((b - a).abs() + 2 * bend.abs()) / self.top
    t = max(float(travel.max()) * 2.0, math.sqrt(float(travel.max()) * 2), 0.2)
    for _ in range(2):  # The second time at the measured top speed.
      s = torch.linspace(0, 1, math.ceil(t / dt) + 1)[None, :, None]
      s = s**3 * (10 - 15 * s + 6 * s**2)
      path = a + (b - a) * s + bend[:, None] * torch.sin(math.pi * s) ** 2
      t *= max(1.0, 1.02 * float((path.diff(dim=1).abs().amax((0, 1)) / dt / self.top).max()))
    return path
