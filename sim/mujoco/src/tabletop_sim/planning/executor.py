"""Runs planned joint trajectories on the simulated arm, through the same position actuators the
policies command.

Each physics step the executor writes joint position targets (``set_joint_position_target``, minus
the encoder bias, after the task's command delay), exactly where the policy's action terms write
theirs: no inverse kinematics, and no joint is ever set. Actuator gains, force limits, friction and
their randomization act as usual. The gripper follows the driver's timed move.

Taking over from a policy, the difference between the last commanded target and the trajectory
fades out, so the command does not jump. Once the trajectory has ended, the target goes a little
past the final position, in proportion to the remaining error: joint friction would otherwise let
the arm creep up to it only slowly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from tabletop_sim.planning.config import ExecutionConfig
from tabletop_sim.planning.planner import Plan
from tabletop_sim.planning.sim import PlanningSim
from tabletop_sim.tasks.common.env_cfg import ARM_ACTION_NAME, GRIPPER_ACTION_NAME
from tabletop_sim.tasks.common.mdp.actions import timed_move


@dataclass
class MotionLog:
  """What happened during one motion, per env."""

  tracking_error: torch.Tensor
  """Largest joint error (rad) against the trajectory."""
  robot_force: torch.Tensor
  """Largest force (N) between the robot and the support surface or a reference object."""
  object_force: torch.Tensor
  """The same between the manipulated object and the reference objects."""
  support_force: torch.Tensor
  """The same between the manipulated object and the support surface."""
  finite: torch.Tensor
  """The simulation state stayed finite."""

  def merged(self, later: MotionLog) -> MotionLog:
    names = ("tracking_error", "robot_force", "object_force", "support_force")
    return MotionLog(
      *(torch.maximum(getattr(self, n), getattr(later, n)) for n in names), self.finite & later.finite
    )


def _smooth(x: torch.Tensor) -> torch.Tensor:
  return x * x * (3 - 2 * x)


class TrajectoryExecutor:
  def __init__(self, sim: PlanningSim, cfg: ExecutionConfig):
    self.sim, self.cfg = sim, cfg
    env = sim.env
    self._robot = env.scene["robot"]
    find = lambda names: torch.tensor(  # noqa: E731
      self._robot.find_joints(names, preserve_order=True)[0], device=sim.device
    )
    self._arm_ids = find(sim.emb.arm_joint_names)
    self._grip_ids = find((sim.emb.gripper_actuator_joint,))
    self._goal_time = sim.task.action.gripper_goal_time_s
    self._delay = sim.task.command_delay_substeps
    self._dt = env.physics_dt
    self._every = 1 if cfg.command_hz is None else max(1, round(1 / (cfg.command_hz * self._dt)))
    """Physics steps between new arm targets."""
    n, dev = sim.num_envs, sim.device
    self._target = torch.zeros(n, 6, device=dev)
    self._reference = torch.zeros(n, 6, device=dev)
    self._pending = torch.zeros(max(self._delay, 1), n, 6, device=dev)
    self._grip_start = torch.zeros(n, 1, device=dev)
    self._grip_goal = torch.zeros(n, 1, device=dev)
    self._grip_elapsed = torch.zeros(n, 1, device=dev)
    self.observers: list[Callable[[], None]] = []
    """Called after every control step (recording)."""
    self.physics_observers: list[Callable[[], None]] = []
    """Called after every physics step, before derived quantities are refreshed."""

  # Whose command it is.

  def reset(self) -> None:
    """After ``sim.start``: hold the arm and gripper where they are."""
    q = self._robot.data.joint_pos
    self._target[:] = q[:, self._arm_ids]
    self._reference[:] = self._target
    self._pending[:] = self._target
    self._grip_start[:] = q[:, self._grip_ids]
    self._grip_goal[:] = self._grip_start
    self._grip_elapsed[:] = math.inf

  def take_over(self) -> None:
    """Continue from the policy's last commands: arm targets, a gripper move under way, and
    commands still in the delay line."""
    manager = self.sim.env.action_manager
    arm, grip = manager.get_term(ARM_ACTION_NAME), manager.get_term(GRIPPER_ACTION_NAME)
    data = self._robot.data
    commanded = (data.joint_pos_target + data.encoder_bias)[:, self._arm_ids]
    self._target[:] = commanded
    if self._delay:
      # The term's ring buffer, oldest first; its newest entry is the last command given.
      order = [(arm._delay_at + k) % self._delay for k in range(self._delay)]
      self._pending[:] = arm._delayed[order]
      self._target[:] = self._pending[-1]
    self._reference[:] = data.joint_pos[:, self._arm_ids]
    self._grip_goal[:] = grip._target
    self._grip_start[:] = grip._move_start
    self._grip_elapsed[:] = grip._move_substeps[:, None] * self._dt if grip._timed else math.inf

  def hand_back(self) -> None:
    """Leave the policy's action terms where this executor's commands are, so that its next action
    continues from the current TCP pose without restarting the gripper's squeeze."""
    env = self.sim.env
    self.sim.refresh()
    env.action_manager.reset(torch.arange(env.num_envs, device=env.device))
    grip = env.action_manager.get_term(GRIPPER_ACTION_NAME)
    grip._target[:] = self._grip_goal
    grip._move_start[:] = self._grip_start
    elapsed = torch.where(torch.isinf(self._grip_elapsed), 1.0e6, self._grip_elapsed)
    grip._move_substeps[:] = (elapsed[:, 0] / self._dt).round().long()
    grip._fresh[:] = False

  def command_gripper(self, carriage: torch.Tensor | float, active: torch.Tensor | None = None) -> None:
    """Start a timed move of the gripper to a carriage position (m; 0 closed). Any position is
    allowed here; the policies' binary command knows only open and closed."""
    goal = torch.as_tensor(carriage, dtype=torch.float, device=self.sim.device).expand(self.sim.num_envs)[:, None]
    changed = goal != self._grip_goal
    if active is not None:
      changed &= active[:, None]
    now = self._robot.data.joint_pos[:, self._grip_ids]
    self._grip_start[:] = torch.where(changed, now, self._grip_start)
    self._grip_goal[:] = torch.where(changed, goal, self._grip_goal)
    self._grip_elapsed[:] = torch.where(changed, 0.0, self._grip_elapsed)

  # Motion.

  def _gripper_target(self) -> torch.Tensor:
    if self._goal_time <= 0.001:
      return self._grip_goal
    self._grip_elapsed += self._dt
    return timed_move(self._grip_start, self._grip_goal, self._grip_elapsed.clamp(max=1e6), self._goal_time)

  def follow(
    self, positions: torch.Tensor, steps: torch.Tensor, dt: float, settle_s: float | None = None,
    after_step: Callable[[int], None] | None = None,
  ) -> MotionLog:
    """Follow ``(N, T, 6)`` positions sampled every ``dt``, each env for its own ``steps``, then
    hold until the longest is done and has settled. ``after_step(k)`` runs after control step k,
    with the state refreshed."""
    sim, env, cfg = self.sim, self.sim.env, self.cfg
    n = sim.num_envs
    settle = cfg.settle_s if settle_s is None else settle_s
    duration = float((steps - 1).clamp_min(0).max()) * dt + settle
    control_steps = max(1, math.ceil(duration / sim.step_dt - 1e-6))
    log = MotionLog(*(torch.zeros(n, device=sim.device) for _ in range(4)), torch.ones(n, dtype=torch.bool, device=sim.device))
    rows = torch.arange(n, device=sim.device)
    support = (sim.support_name,) if sim.support_name is not None else ()
    last = (steps - 1).clamp_min(0)

    offset = self._target - positions[:, 0]
    k = 0
    for control_step in range(control_steps):
      for _ in range(env.cfg.decimation):
        if k % self._every == 0:
          s = torch.minimum(torch.full_like(last, k, dtype=torch.float) * self._dt / dt, last.float())
          i = s.floor().long()
          j = torch.minimum(i + 1, last)
          a = positions[rows, i]
          self._reference[:] = a + (positions[rows, j] - a) * (s - i)[:, None]
          q = self._robot.data.joint_pos[:, self._arm_ids]
          # Not on the way: there, the error is mostly the servo's lag.
          rested = ((k * self._dt - last * dt) / max(cfg.blend_s, 1e-6)).clamp(0, 1)[:, None]
          settle_by = cfg.settle_gain * _smooth(rested) * (self._reference - q)
          settle_by = settle_by.clamp(-cfg.settle_limit_rad, cfg.settle_limit_rad)
          passed = torch.tensor(min(1.0, k * self._dt / max(cfg.blend_s, 1e-6)), device=sim.device)
          self._target[:] = self._reference + settle_by + offset * (1 - _smooth(passed))
        self._step_physics()
        k += 1
      q = self._robot.data.joint_pos[:, self._arm_ids]
      log.tracking_error = torch.maximum(log.tracking_error, (q - self._reference).abs().amax(-1))
      log.robot_force = torch.maximum(log.robot_force, sim.robot_contact())
      log.object_force = torch.maximum(log.object_force, sim.object_contact(sim.reference_names))
      log.support_force = torch.maximum(log.support_force, sim.object_contact(support))
      log.finite &= sim.finite
      if after_step is not None:
        sim.refresh()
        after_step(control_step)
      for observer in self.observers:
        observer()
    sim.refresh()
    return log

  def _step_physics(self) -> None:
    env = self.sim.env
    command = self._target
    if self._delay:
      command = self._pending[0].clone()
      self._pending = torch.cat((self._pending[1:], self._target[None]))
    bias = self._robot.data.encoder_bias
    self._robot.set_joint_position_target(command - bias[:, self._arm_ids], joint_ids=self._arm_ids)
    self._robot.set_joint_position_target(
      self._gripper_target() - bias[:, self._grip_ids], joint_ids=self._grip_ids
    )
    env.scene.write_data_to_sim()
    env.sim.step()
    env.scene.update(dt=self._dt)
    for observer in self.physics_observers:
      observer()

  def follow_plan(self, plan: Plan, **kwargs) -> MotionLog:
    return self.follow(plan.positions, plan.steps, plan.dt, **kwargs)

  def hold(self, seconds: float, after_step: Callable[[int], None] | None = None) -> MotionLog:
    """Stay at the end of the last motion."""
    ones = torch.ones(self.sim.num_envs, dtype=torch.long, device=self.sim.device)
    return self.follow(self._reference[:, None].clone(), ones, 1.0, settle_s=seconds, after_step=after_step)
