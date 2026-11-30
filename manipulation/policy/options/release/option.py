"""The release option: set the held block at the release goal, open and back away.

Start: a trusted block pose, the robot state, a release goal (options/goal.py), and the block
in the task's start region of the goal (ReleaseConfig.start_problem). The
gripper is already commanded closed, as the sim's HeldGripperAction starts. SUCCESS (checked
every tick, success_ticks in a row; PolicyOption) when the block is within release_pos_tol and
release_rot_tol_deg of the box-symmetric goal closest to it, the measured gripper is open
(closure <= release_max_closure) and the TCP has moved clear_distance_m, in the block's frame,
from where it held the block at the start. FAILURE: episode_steps sent steps without a success.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...symmetry import rotation_angle
from ..base import PolicyOption, TickContext
from .config import ReleaseConfig
from .observations import RELEASE_TERMS, build_release_obs, closest_goal, release_terms


class ReleaseOption(PolicyOption):
    name = "release"
    cfg: ReleaseConfig

    def __init__(self, cfg: ReleaseConfig, actor, action_scale: float, layout=RELEASE_TERMS):
        super().__init__(cfg, actor, action_scale)
        self.layout = layout
        self.last_action = np.zeros(6)       # the previous sent step's clipped arm action
        self.T_goal: Optional[np.ndarray] = None
        self._start_from: Optional[np.ndarray] = None
        self._p_obj_tcp: Optional[np.ndarray] = None    # the TCP in the block frame at the start

    def on_start(self, ctx: TickContext) -> Optional[str]:
        if ctx.T_base_goal is None:
            return "no release goal"
        if ctx.robot is None:
            return "no robot state"
        problem = self.cfg.start_problem(ctx.T_obj, ctx.pose.closest(ctx.T_base_goal, ctx.T_obj[:3, :3]).T)
        if problem is not None:
            return problem
        self.T_goal = np.asarray(ctx.T_base_goal, dtype=np.float64)
        self._start_from = ctx.T_obj[:3, 3].copy()
        self._p_obj_tcp = self._tcp_in_block(ctx)
        self.last_action = np.zeros(6)
        return None

    @staticmethod
    def _tcp_in_block(ctx: TickContext) -> np.ndarray:
        T = ctx.T_obj
        return T[:3, :3].T @ (ctx.robot.T_base_tcp[:3, 3] - T[:3, 3])

    def start_info(self) -> dict:
        return {"T_base_goal": self.T_goal.tolist()}

    def goal_marker(self):
        return (None if self.T_goal is None else self.T_goal[:3, 3]), self._start_from

    def observe(self, ctx: TickContext):
        r = ctx.robot
        kwargs = {}
        if r is not None:
            kwargs = {"arm_q": r.arm_q, "arm_qd": r.arm_qd, "gripper_q": r.gripper_q, "gripper_qd": r.gripper_qd,
                      "T_base_tcp": r.T_base_tcp}
        terms = release_terms(T_base_obj=ctx.T_obj, T_base_goal=self.T_goal, pose=ctx.pose,
                              gripper_open=self.cfg.gripper_open, gripper_closed=self.cfg.gripper_closed,
                              last_action=self.last_action, **kwargs)
        return terms, build_release_obs(terms, self.layout)

    def stepped(self, target) -> None:
        super().stepped(target)
        self.last_action = np.array(target.clipped, dtype=np.float64)

    def errors(self, T_obj: np.ndarray, pose):
        """(position error m, rotation error deg) of the block from the closest symmetric goal."""
        goal = closest_goal(self.T_goal, T_obj, pose)
        return float(np.linalg.norm(T_obj[:3, 3] - goal[:3, 3])), float(np.degrees(rotation_angle(T_obj[:3, :3],
                                                                                                 goal[:3, :3])))

    def succeeded(self, ctx: TickContext):
        d, angle = self.errors(ctx.T_obj, ctx.pose)
        placed = d <= self.cfg.pos_tol and angle <= self.cfg.rot_tol_deg
        text = (f"block {1000 * d:.1f} mm, {angle:.1f} deg from the goal (tolerances "
                f"{1000 * self.cfg.pos_tol:.0f} mm, {self.cfg.rot_tol_deg:g} deg)")
        if ctx.robot is None:
            return False, f"{text}; no robot state"
        closure = self.cfg.closure(ctx.robot.gripper_q)
        clear = float(np.linalg.norm(self._tcp_in_block(ctx) - self._p_obj_tcp))
        is_open, is_clear = closure <= self.cfg.max_closure, clear >= self.cfg.clear_distance_m
        text += (f", gripper closure {closure:.2f} ({'open' if is_open else 'closed'}, open at "
                 f"<= {self.cfg.max_closure:g}), TCP {1000 * clear:.0f} mm from its hold (clear at "
                 f"{1000 * self.cfg.clear_distance_m:.0f} mm)")
        return placed and is_open and is_clear, text
