"""The grasp option: reach, grasp and lift the block to target_lift_height, and hold it.

Start: a trusted block pose. The symmetry is picked against the training reset orientation
(ObjectPose.restart), and the lift goal is fixed at that pose's position + target_lift_height
along base z (PerceivedObjectPose captures the actor goal the same way). SUCCESS (checked every
tick, success_ticks in a row; PolicyOption) when the block is within lift_threshold of the lift
goal. FAILURE: episode_steps sent steps without a success.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ... import observations as obs
from ...symmetry import BOX_SYMMETRY_NAMES
from ..base import PolicyOption, TickContext
from .config import GraspConfig


class GraspOption(PolicyOption):
    name = "grasp"
    cfg: GraspConfig

    def __init__(self, cfg: GraspConfig, actor, action_scale: float):
        super().__init__(cfg, actor, action_scale)
        self.initial: Optional[np.ndarray] = None
        self.goal: Optional[np.ndarray] = None
        self._start_info: dict = {}

    def on_start(self, ctx: TickContext) -> Optional[str]:
        choice = ctx.pose.restart(ctx.T_raw, ctx.frame_number)
        self.initial = choice.T
        self.goal = choice.T[:3, 3] + np.array([0.0, 0.0, self.cfg.target_lift_height])
        self._start_info = {"symmetry_index": choice.index, "symmetry": BOX_SYMMETRY_NAMES[choice.index],
                            "symmetry_angles_deg": np.degrees(choice.angles_rad).tolist(),
                            "T_base_object_raw": ctx.T_raw.tolist(), "T_base_object_initial": choice.T.tolist(),
                            "goal": self.goal.tolist()}
        return None

    def start_info(self) -> dict:
        return self._start_info

    def goal_marker(self):
        return self.goal, None if self.initial is None else self.initial[:3, 3]

    def observe(self, ctx: TickContext):
        r = ctx.robot
        kwargs = {}
        if r is not None:
            kwargs = {"arm_q": r.arm_q, "arm_qd": r.arm_qd, "T_base_tcp": r.T_base_tcp,
                      "carriage_q": obs.carriages_from_gripper(r.gripper_q),
                      "carriage_qd": obs.carriages_from_gripper(r.gripper_qd)}
        terms = obs.actor_terms(T_base_obj=ctx.T_obj, goal_pos=self.goal, gripper_open=self.cfg.gripper_open,
                                gripper_closed=self.cfg.gripper_closed, **kwargs)
        return terms, obs.build_actor_obs(terms, obs.GRASP_TERMS)

    def succeeded(self, ctx: TickContext):
        d = float(np.linalg.norm(ctx.T_obj[:3, 3] - self.goal))
        return (d <= self.cfg.lift_threshold,
                f"block {1000 * d:.0f} mm from the lift goal (threshold {1000 * self.cfg.lift_threshold:.0f} mm)")
