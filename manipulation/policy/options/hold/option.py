"""The hold option: keep the arm where the previous option left it, after release.

Start: a target was sent earlier in this sequence (ctx.last_target). The hold pose is that
target's TCP and gripper, fixed at the start. Every tick sends the same absolute TCP goal (with
T_base_start = the goal, so sim_ik.interpolate_goal has nothing to interpolate): with
ik_solver sim the training IK keeps re-solving toward it from the measured joints, so the arm
does not drift with sag as a measured-pose-plus-zero-delta goal would. It never ends: the
episode key (stop) or kill ends it. No config: there is nothing to set.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...actions import EeTarget
from ..base import Option, OptionStep, TickContext


class HoldOption(Option):
    name = "hold"

    def __init__(self, control_hz: float = 20.0):
        self.control_hz = float(control_hz)
        self.target: Optional[EeTarget] = None
        self.step = 0

    def start(self, ctx: TickContext) -> Optional[str]:
        if ctx.last_target is None:
            return "nothing was commanded yet to hold"
        last = ctx.last_target
        T = np.array(last.T_base_target, dtype=np.float64)
        self.target = EeTarget(T_base_target=T, T_base_start=T.copy(), gripper=float(last.gripper),
                               gripper_open=bool(last.gripper_open), clipped=np.zeros(6),
                               delta_pos=np.zeros(3), delta_rotvec=np.zeros(3))
        self.step = 0
        return None

    def start_info(self) -> dict:
        return {"T_base_tcp_hold": self.target.T_base_target.tolist(), "gripper": self.target.gripper}

    def tick(self, ctx: TickContext) -> OptionStep:
        return OptionStep(step=self.step, target=self.target, goal=self.target.T_base_target[:3, 3])

    def stepped(self, target: EeTarget) -> None:
        self.step += 1

    def status_line(self) -> Optional[str]:
        return f"hold ({'gripper open' if self.target is not None and self.target.gripper_open else 'gripper closed'})"
