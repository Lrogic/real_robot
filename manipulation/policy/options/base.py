"""What an option is, and the base of the two trained-policy options (grasp, release).

An option has a start condition (start() returns why it cannot start, or None once started),
then runs one tick at a time (tick() returns an OptionStep), and ends with SUCCESS or FAILURE.
The session runs one option at a time (options/sequence.py) and sends each step's target
through the command gate. stepped() tells the option that the target was sent (or would have
been, in shadow mode): episodes count sent steps, so holds do not use up an episode.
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


class PolicyOption(Option):
    """A trained policy: observe() builds the actor vector, the actor gives a raw action and
    ee_delta_target makes it the TCP goal, as in the sim's relative IK action. After the
    task's episode_steps sent steps the option stops acting (the arm holds its last goal) and
    evaluates on the first tick whose pose is not untrusted (verified or unverified_ok); if
    the pose stays untrusted for eval_timeout_s, it fails."""

    def __init__(self, cfg, actor, action_scale: float):
        self.cfg, self.actor, self.action_scale = cfg, actor, action_scale
        self.step = 0
        self._eval_since: Optional[float] = None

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
            self.step, self._eval_since = 0, None
        return problem

    def tick(self, ctx: TickContext) -> OptionStep:
        goal, goal_from = self.goal_marker()
        if self.step >= self.cfg.episode_steps:
            return self._evaluate(ctx, goal, goal_from)
        terms, vector = self.observe(ctx)
        out = OptionStep(step=self.step, terms=terms, obs=vector, goal=goal, goal_from=goal_from)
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

    def _evaluate(self, ctx: TickContext, goal, goal_from) -> OptionStep:
        out = OptionStep(step=self.step, goal=goal, goal_from=goal_from)
        if not ctx.pose_usable:
            if self._eval_since is None:
                self._eval_since = ctx.now
            if ctx.now - self._eval_since > self.cfg.eval_timeout_s:
                out.status = FAILURE
                out.reason = f"object pose untrusted for {self.cfg.eval_timeout_s:g} s after the episode"
            else:
                out.reason = "episode done: waiting for a trusted pose to evaluate"
            return out
        ok, reason = self.succeeded(ctx)
        out.status, out.reason = (SUCCESS if ok else FAILURE), reason
        return out

    def status_line(self) -> Optional[str]:
        return f"{self.name} step {min(self.step, self.cfg.episode_steps)}/{self.cfg.episode_steps}"
