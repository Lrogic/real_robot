"""What an option is, and the base of the two trained-policy options (grasp, release).

An option has a start condition (start() returns why it cannot start, or None once started),
then runs one tick at a time (tick() returns an OptionStep), and ends with SUCCESS or FAILURE.
The session runs one option at a time (options/sequence.py) and sends each step's target
through the command gate. stepped() tells the option that the target was sent (or would have
been, in shadow mode): episodes count sent steps, so holds do not use up an episode.

An option's success check must pass on success_ticks consecutive ticks with a usable pose
(SuccessStreak): an untrusted tick neither counts nor breaks the streak, a failing check
resets it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..actions import EeTarget, ee_delta_target
from ..object_pose import ObjectPose
from ..robot_state import RobotState
from ..symmetry import SymmetryChoice
from ..trust import Trust

RUNNING, SUCCESS, FAILURE = "running", "success", "failure"


@dataclass
class TickContext:
    """What a tick knows before an option acts."""
    robot: Optional[RobotState]
    T_raw: Optional[np.ndarray]           # FP original-mesh pose of the block, base frame
    choice: Optional[SymmetryChoice]      # its symmetry-corrected pose
    reference: Optional[str]              # what the choice was made against
    trust: Trust
    frame_number: int
    now: float                            # monotonic time of the tick
    T_compose: Optional[np.ndarray]       # TCP the actions are composed on (sim IK: model TCP)
    pose: ObjectPose
    T_base_goal: Optional[np.ndarray] = None   # the release goal, when picked
    last_target: Optional[EeTarget] = None     # the last target sent this sequence (shadow: would-be sent)

    @property
    def T_obj(self) -> Optional[np.ndarray]:
        return None if self.choice is None else self.choice.T

    @property
    def pose_usable(self) -> bool:
        return self.T_obj is not None and self.trust is not Trust.UNTRUSTED


@dataclass
class OptionStep:
    status: str = RUNNING
    reason: Optional[str] = None
    step: Optional[int] = None                 # 0-based step within the option
    target: Optional[EeTarget] = None          # None: nothing to send this tick
    action_error: Optional[str] = None         # the gate holds on it
    raw_action: Optional[np.ndarray] = None
    obs: Optional[np.ndarray] = None
    terms: Dict[str, np.ndarray] = field(default_factory=dict)
    goal: Optional[np.ndarray] = None          # goal position to draw, base frame
    goal_from: Optional[np.ndarray] = None     # where the goal marker's line starts
    record: dict = field(default_factory=dict)  # option-specific log fields


class Option:
    name = "option"
    control_hz: float = 20.0      # the rate this option ticks at (a policy: its task's control_hz)

    def start(self, ctx: TickContext) -> Optional[str]:
        raise NotImplementedError

    def tick(self, ctx: TickContext) -> OptionStep:
        raise NotImplementedError

    def stepped(self, target: EeTarget) -> None:
        pass

    def start_info(self) -> dict:
        """Extra fields of the option_start event."""
        return {}

    def describe(self) -> dict:
        return {"name": self.name}

    def status_line(self) -> Optional[str]:
        return None


class SuccessStreak:
    """Counts consecutive passing success checks; done once `needed` in a row have passed."""

    def __init__(self, needed: int):
        if needed < 1:
            raise ValueError("success_ticks must be >= 1")
        self.needed, self.count = int(needed), 0

    def reset(self) -> None:
        self.count = 0

    def update(self, ok: bool) -> bool:
        self.count = self.count + 1 if ok else 0
        return self.count >= self.needed


class PolicyOption(Option):
    """A trained policy: observe() builds the actor vector, the actor gives a raw action and
    ee_delta_target makes it the TCP goal, as in the sim's relative IK action. Every tick with a
    usable pose (verified or unverified_ok) checks success first; SUCCESS once it has passed on
    cfg.success_ticks such ticks in a row, without waiting for the episode to end. FAILURE when
    the task's episode_steps sent steps are used up without a success."""

    def __init__(self, cfg, actor, action_scale: float):
        self.cfg, self.actor, self.action_scale = cfg, actor, action_scale
        self.control_hz = float(cfg.control_hz)
        self.step = 0
        self.streak = SuccessStreak(cfg.success_ticks)
        self._last_check: Optional[str] = None

    # Subclasses: observe -> (terms, vector or None); succeeded -> (ok, reason).
    def on_start(self, ctx: TickContext) -> Optional[str]:
        return None

    def observe(self, ctx: TickContext):
        raise NotImplementedError

    def succeeded(self, ctx: TickContext):
        raise NotImplementedError

    def goal_marker(self):
        return None, None

    def start(self, ctx: TickContext) -> Optional[str]:
        if not ctx.pose_usable:
            return "waiting for a trusted object pose"
        problem = self.on_start(ctx)
        if problem is None:
            self.step, self._last_check = 0, None
            self.streak.reset()
        return problem

    def tick(self, ctx: TickContext) -> OptionStep:
        goal, goal_from = self.goal_marker()
        out = OptionStep(step=self.step, goal=goal, goal_from=goal_from)
        if ctx.pose_usable:
            ok, self._last_check = self.succeeded(ctx)
            done = self.streak.update(ok)
            out.record = {"success_check": bool(ok), "success_streak": self.streak.count, "check": self._last_check}
            if done:
                out.status, out.reason = SUCCESS, f"{self._last_check} ({self.streak.needed} ticks in a row)"
                return out
        if self.step >= self.cfg.episode_steps:
            out.status = FAILURE
            out.reason = f"no success in {self.cfg.episode_steps} steps (last check: {self._last_check or 'none'})"
            return out
        terms, vector = self.observe(ctx)
        out.terms, out.obs = terms, vector
        if vector is None or ctx.robot is None or ctx.T_compose is None:
            out.action_error = "no robot state" if ctx.robot is None else "no observation (object pose missing)"
            return out
        out.raw_action = self.actor(vector)
        try:
            out.target = ee_delta_target(ctx.T_compose, out.raw_action, pos_scale=self.cfg.ee_pos_scale,
                                         rot_scale=self.cfg.ee_rot_scale, gripper_open=self.cfg.gripper_open,
                                         gripper_closed=self.cfg.gripper_closed, action_scale=self.action_scale)
        except ValueError as error:
            out.action_error = str(error)
        return out

    def stepped(self, target: EeTarget) -> None:
        self.step += 1

    def status_line(self) -> Optional[str]:
        streak = f", success {self.streak.count}/{self.streak.needed}" if self.streak.count else ""
        return f"{self.name} step {min(self.step, self.cfg.episode_steps)}/{self.cfg.episode_steps}{streak}"
