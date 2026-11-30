"""The release gripper action: grasp's ``GripperAction``, but every episode
starts with the gripper already commanded closed, as it is when release takes
over from transport on the real arm.

Without this, an episode's first command would count as fresh. With a timed
gripper (``goal_time_s`` > 0) that restarts the closing move from the measured
carriage position, so the squeeze on the held object would drop to nearly zero
for the first steps.

With ``latch_open`` the first open command is final for the episode: every later
command is read as open, so there is one release decision per episode and the
opening scores (stillness, closeness) are those of that decision.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from tabletop_sim.tasks.grasp.mdp.actions import GripperAction, GripperActionCfg
from tabletop_sim.tasks.grasp.mdp import curriculum
from tabletop_sim.tasks.release.mdp import placement
from tabletop_sim.tasks.grasp.mdp.task_state import stillness_from_speeds

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HeldGripperActionCfg(GripperActionCfg):
  stillness_object: str | None = None
  """When set, record the lowest stillness of that object over the steps whose command
  switches to open (``HeldGripperAction.release_stillness``)."""
  stillness_speed_scale: float = 11.0
  stillness_spin_scale: float = 0.5
  closeness_command: str | None = None
  """When set (with ``stillness_object``), also score each opening by the object's closeness
  to that command's goal (``ReleaseGoalCommand``): 1 - tanh(pos_scale * d_pos + rot_scale * d_rot),
  ``place``'s kernel."""
  closeness_pos_scale: float = 30.0
  closeness_rot_scale: float = 2.0
  stillness_by_difficulty: bool = False
  """Score = closeness x (1 - d x (1 - stillness)), d the episode's curriculum difficulty."""
  latch_open: bool = False
  """Binary mode: once a command opens the gripper, it stays open for the rest of the episode."""

  def build(self, env: ManagerBasedRlEnv) -> HeldGripperAction:
    if self.mode not in ("binary", "absolute", "delta"):
      raise ValueError(f"Unknown gripper mode {self.mode!r}")
    if self.latch_open and self.mode != "binary":
      raise ValueError("latch_open needs the binary gripper mode")
    return HeldGripperAction(self, env)

  @classmethod
  def from_grasp(cls, cfg: GripperActionCfg, **extra) -> HeldGripperActionCfg:
    return cls(**{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}, **extra)


class HeldGripperAction(GripperAction):
  """Reset leaves the target at ``closed_pos`` with no move in progress and
  marks the command as already given, so a first "close" keeps squeezing and
  a first "open" counts as a switch.

  With ``stillness_object`` set, every step whose command switches to open is
  scored when the command is processed (the state the policy acted on):
  stillness (blended in by curriculum difficulty with ``stillness_by_difficulty``),
  times closeness to the goal with ``closeness_command``. Per
  env, ``release_quality`` keeps the lowest score over the episode's openings
  (the reward uses it); ``release_stillness`` and ``release_closeness`` keep the
  lowest of each factor, for logging. All are 1 at the start of an episode.
  Keeping the minimum means one hurried or misplaced opening caps the episode:
  closing and reopening well later does not undo it."""

  cfg: HeldGripperActionCfg

  def __init__(self, cfg: HeldGripperActionCfg, env):
    super().__init__(cfg, env)
    self.release_stillness = torch.ones(self.num_envs, device=self.device)
    self.release_closeness = torch.ones(self.num_envs, device=self.device)
    self.release_quality = torch.ones(self.num_envs, device=self.device)
    self._stillness_object = env.scene[cfg.stillness_object] if cfg.stillness_object else None
    self._env = env
    self.latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    """latch_open: the gripper was commanded open this episode, so it stays open."""

  def process_actions(self, actions: torch.Tensor) -> None:
    if self.cfg.latch_open:
      actions = torch.where(self.latched[:, None], torch.ones_like(actions), actions)
    super().process_actions(actions)
    if self.cfg.latch_open:
      middle = 0.5 * (self.cfg.open_pos + self.cfg.closed_pos)
      self.latched |= (self._target[:, 0] - middle) * (self.cfg.open_pos - self.cfg.closed_pos) > 0
    if self._stillness_object is None:
      return
    middle = 0.5 * (self.cfg.open_pos + self.cfg.closed_pos)
    toward_open = (self._target[:, 0] - middle) * (self.cfg.open_pos - self.cfg.closed_pos) > 0
    opened = self.switched & toward_open
    if opened.any():
      data = self._stillness_object.data
      lin = torch.linalg.norm(data.root_link_lin_vel_w, dim=-1)
      ang = torch.linalg.norm(data.root_link_ang_vel_w, dim=-1)
      s = stillness_from_speeds(lin, ang, self.cfg.stillness_speed_scale, self.cfg.stillness_spin_scale)
      c = torch.ones_like(s)
      if self.cfg.closeness_command is not None:
        goal = self._env.command_manager.get_term(self.cfg.closeness_command)
        d_pos = torch.linalg.norm(data.root_link_pos_w - goal.goal_pos, dim=-1)  # type: ignore[attr-defined]
        d_rot = placement.symmetric_rotation_distance(goal.goal_quat, data.root_link_quat_w, goal.cfg.symmetry)  # type: ignore[attr-defined]
        c = 1.0 - torch.tanh(self.cfg.closeness_pos_scale * d_pos + self.cfg.closeness_rot_scale * d_rot)
      s_term = s
      if self.cfg.stillness_by_difficulty:
        d = curriculum.episode_difficulty(self._env)
        s_term = 1.0 - d * (1.0 - s)
      for buf, v in ((self.release_stillness, s), (self.release_closeness, c), (self.release_quality, s_term * c)):
        buf[:] = torch.where(opened, torch.minimum(v, buf), buf)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self._target[ids] = self.cfg.closed_pos
    self._move_start[ids] = self.cfg.closed_pos
    self._move_substeps[ids] = torch.iinfo(torch.long).max // 2
    self._fresh[ids] = False
    if hasattr(self, "latched"):
      self.latched[ids] = False
    if hasattr(self, "release_stillness"):
      self.release_stillness[ids] = 1.0
      self.release_closeness[ids] = 1.0
      self.release_quality[ids] = 1.0
