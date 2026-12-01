"""The transport option: carry the grasped object to where the release policy starts.

Start: a trusted object pose, the robot state and a release goal. The object's pose in the TCP
frame is measured once (T_tcp_obj); the goal's symmetric copy closest to the held object's
orientation is the one to place (the release's goal_symmetry). Where the object is left depends
on the release task's start.arrival (ReleaseConfig.transport_object_target): ball_cap, that goal
raised by hover_height_m; offset, the goal moved by the task's start.offset_m in the anchor frame
(e.g. past the end of a ruler a roll is then slid onto). The final TCP is that object pose @
inv(T_tcp_obj). The TCP goes through four waypoints: up to the carrying height, a turn in place
to the final orientation, across at that height, and down to the final TCP (offset: up only
lift_height_m, then the turn while rising to the carrying height; and the goal's anchor must be in
the trained yaw range, ReleaseConfig.anchor_problem). The carrying height
is lift_height_m above the goal (ball_cap: the object lift_height_m - hover_height_m above its
final pose), or carry_extra_m above the final pose (offset: 0 crosses at the final height, so
there is no descent; raise it when the way across passes over the relative objects). The gripper
stays closed.

Each tick moves the commanded TCP toward the current waypoint by at most max_speed_m_s and
max_rot_speed_deg_s times the step time. The command starts at the measured TCP and then
follows the last sent command, so a sagging arm cannot stall it; it moves on to the next
waypoint once the measured TCP is within the via tolerances. SUCCESS: the last waypoint is
commanded, the measured TCP is within the final tolerances or has settled (moved less than
settle_m over settle_s: the joints can stop a few mm short under friction), and the block is
in the region the release policy starts from (start_region, the release task's start), on
success_ticks ticks in a row with a usable pose (an untrusted tick neither counts nor breaks
the run). FAILURE:
timeout_s, or the block moved max_slip_m from its place in the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import deque
from typing import Callable, List, Optional

import numpy as np
import yaml

from ...actions import EeTarget, matrix_to_rotvec
from ...observations import make_T, rotvec_to_matrix
from ...symmetry import rotation_angle
from ..base import FAILURE, SUCCESS, Option, OptionStep, SuccessStreak, TickContext

WAYPOINT_NAMES = ("lift", "turn", "across", "down")


@dataclass(frozen=True)
class TransportConfig:
    path: Path
    lift_height_m: float
    hover_height_m: float
    carry_extra_m: float
    max_speed_m_s: float
    max_rot_speed_deg_s: float
    via_pos_tol_m: float
    via_rot_tol_deg: float
    final_pos_tol_m: float
    final_rot_tol_deg: float
    timeout_s: float
    max_slip_m: float
    settle_s: float
    settle_m: float
    success_ticks: int

    @classmethod
    def load(cls, path: Path) -> "TransportConfig":
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text())
        names = [n for n in cls.__dataclass_fields__ if n != "path"]
        unknown, missing = set(raw) - set(names), set(names) - set(raw)
        if unknown or missing:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
        cfg = cls(path=path, **{n: (int if n == "success_ticks" else float)(raw[n]) for n in names})
        at_least_zero = ("hover_height_m", "carry_extra_m")
        if any(getattr(cfg, n) <= 0 for n in names if n not in at_least_zero) or any(
                getattr(cfg, n) < 0 for n in at_least_zero):
            raise ValueError(f"{path}: every value must be > 0 ({', '.join(at_least_zero)} >= 0)")
        if cfg.lift_height_m < cfg.hover_height_m:
            raise ValueError(f"{path}: lift_height_m must be >= hover_height_m")
        return cfg


def step_toward(T_from: np.ndarray, T_to: np.ndarray, max_dp: float, max_dr: float):
    """(T, dp, drotvec, reached): T_from moved toward T_to by at most max_dp m and max_dr rad."""
    dp = T_to[:3, 3] - T_from[:3, 3]
    dr = matrix_to_rotvec(T_to[:3, :3] @ T_from[:3, :3].T)
    n, a = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
    reached = n <= max_dp and a <= max_dr
    if reached:
        return np.array(T_to, dtype=np.float64), dp, dr, True
    if n > max_dp:
        dp = dp * (max_dp / n)
    if a > max_dr:
        dr = dr * (max_dr / a)
    return make_T(rotvec_to_matrix(dr) @ T_from[:3, :3], T_from[:3, 3] + dp), dp, dr, reached


def waypoints(T_tcp: np.ndarray, T_tcp_final: np.ndarray, rise: float,
              lift_first: Optional[float] = None) -> List[np.ndarray]:
    """lift, turn, across, down. rise: how far the final TCP is below the carrying height.
    lift_first None: lift straight up to the carrying height, then turn in place. lift_first h:
    lift straight up by h only, then turn to the final orientation while rising the rest of the
    way (as the release start generator does: raising a TCP that points down runs joint_3 into
    its soft limit about 0.19 m up, while one turning toward horizontal can go higher)."""
    if lift_first is None:
        z_high = max(T_tcp[2, 3], T_tcp_final[2, 3] + rise)
        lift = T_tcp.copy()
        lift[2, 3] = z_high
        turn = make_T(T_tcp_final[:3, :3], lift[:3, 3])
    else:
        lift = T_tcp.copy()
        lift[2, 3] += lift_first
        z_high = max(lift[2, 3], T_tcp_final[2, 3] + rise)
        turn = make_T(T_tcp_final[:3, :3], [lift[0, 3], lift[1, 3], z_high])
    across = T_tcp_final.copy()
    across[2, 3] = z_high
    return [lift, turn, across, T_tcp_final.copy()]


class TransportOption(Option):
    name = "transport"

    def __init__(self, cfg: TransportConfig, step_time_s: float, gripper_closed: float,
                 start_region: Optional[Callable] = None, control_hz: float = 20.0, release=None):
        """start_region(T_obj, T_goal) -> None, or why the object is not where the next option starts.
        step_time_s: one tick's motion time at control_hz (the session passes the grasp rate's).
        release: the ReleaseConfig whose goal_symmetry and start.arrival say which goal copy to
        place and where to leave the object; None: the tracked object's symmetry and hover."""
        self.cfg, self.step_time_s, self.gripper_closed = cfg, step_time_s, gripper_closed
        self.release = release
        self.control_hz = float(control_hz)
        self.start_region = start_region
        self.streak = SuccessStreak(cfg.success_ticks)
        self._recent: deque = deque()
        self._goal: Optional[np.ndarray] = None
        self.waypoints: List[np.ndarray] = []
        self.index = 0
        self.T_cmd: Optional[np.ndarray] = None
        self.T_tcp_obj: Optional[np.ndarray] = None
        self.T_obj_final: Optional[np.ndarray] = None
        self._started_at = 0.0

    def start(self, ctx: TickContext) -> Optional[str]:
        if ctx.T_base_goal is None:
            return "no release goal"
        if ctx.robot is None or ctx.T_compose is None:
            return "no robot state"
        if not ctx.pose_usable:
            return "waiting for a trusted object pose"
        T_tcp, T_obj = ctx.T_compose, ctx.T_obj
        self.T_tcp_obj = np.linalg.inv(T_tcp) @ T_obj
        rise, lift_first = self.cfg.lift_height_m - self.cfg.hover_height_m, None
        if self.release is None:
            self._goal = ctx.pose.closest(ctx.T_base_goal, T_obj[:3, :3]).T
            self.T_obj_final = self._goal.copy()
            self.T_obj_final[2, 3] += self.cfg.hover_height_m
        else:
            problem = self.release.anchor_problem(ctx.T_base_goal)
            if problem is not None:
                return problem
            self._goal = self.release.goal_for(ctx.T_base_goal, T_obj, ctx.pose)
            try:
                self.T_obj_final = self.release.transport_object_target(self._goal, self.cfg.hover_height_m)
            except ValueError as error:
                return f"no transport target: {error}"
            if self.release.arrival == "offset":
                rise, lift_first = self.cfg.carry_extra_m, self.cfg.lift_height_m
        T_tcp_final = self.T_obj_final @ np.linalg.inv(self.T_tcp_obj)
        self.waypoints = waypoints(T_tcp, T_tcp_final, rise, lift_first)
        self.index, self.T_cmd, self._started_at = 0, T_tcp.copy(), ctx.now
        self._recent.clear()
        self.streak.reset()
        return None

    def start_info(self) -> dict:
        return {"T_tcp_object": self.T_tcp_obj.tolist(), "T_base_object_final": self.T_obj_final.tolist(),
                "waypoints": [w.tolist() for w in self.waypoints]}

    def _settled(self, now: float, p: np.ndarray) -> bool:
        """The measured TCP moved less than settle_m over the last settle_s."""
        self._recent.append((now, p.copy()))
        while len(self._recent) > 1 and now - self._recent[1][0] >= self.cfg.settle_s:
            self._recent.popleft()
        span = now - self._recent[0][0]
        return span >= self.cfg.settle_s and max(float(np.linalg.norm(q - p)) for _, q in self._recent) < self.cfg.settle_m

    def _errors(self, T_tcp: np.ndarray, T_way: np.ndarray):
        return (float(np.linalg.norm(T_tcp[:3, 3] - T_way[:3, 3])),
                float(np.degrees(rotation_angle(T_tcp[:3, :3], T_way[:3, :3]))))

    def tick(self, ctx: TickContext) -> OptionStep:
        out = OptionStep(step=self.index, goal=self.T_obj_final[:3, 3], goal_from=None)
        if ctx.robot is None or ctx.T_compose is None:
            out.action_error = "no robot state"
            return out
        T_tcp = ctx.T_compose
        last = self.index == len(self.waypoints) - 1
        d, angle = self._errors(T_tcp, self.waypoints[self.index])
        out.record = {"waypoint": WAYPOINT_NAMES[self.index], "waypoint_pos_err_m": d, "waypoint_rot_err_deg": angle}
        if ctx.pose_usable:
            slip = float(np.linalg.norm((np.linalg.inv(T_tcp) @ ctx.T_obj)[:3, 3] - self.T_tcp_obj[:3, 3]))
            out.record["slip_m"] = slip
            if slip > self.cfg.max_slip_m:
                out.status, out.reason = FAILURE, f"block moved {1000 * slip:.0f} mm in the gripper"
                return out
        settled = self._settled(ctx.now, T_tcp[:3, 3])
        cmd_at_waypoint = np.allclose(self.T_cmd, self.waypoints[self.index], atol=1e-9)
        if cmd_at_waypoint and last:
            near = d <= self.cfg.final_pos_tol_m and angle <= self.cfg.final_rot_tol_deg
            if not ctx.pose_usable:
                out.reason = "at the end, but the object pose is untrusted"
            else:
                problem = None if self.start_region is None else self.start_region(ctx.T_obj, self._goal)
                if not (near or settled):
                    problem = problem or "the TCP is still moving"
                if self.streak.update(problem is None):
                    out.status = SUCCESS
                    out.reason = (f"{'at' if near else 'settled near'} the hover pose ({1000 * d:.1f} mm, "
                                  f"{angle:.1f} deg); block where release starts ({self.streak.needed} ticks in a row)")
                    return out
                out.reason = f"at the end, but {problem}" if problem else "at the end"
                out.record["success_streak"] = self.streak.count
        elif cmd_at_waypoint:
            if d <= self.cfg.via_pos_tol_m and angle <= self.cfg.via_rot_tol_deg:
                self.index += 1
                out.step = self.index
                out.record["waypoint"] = WAYPOINT_NAMES[self.index]
        if ctx.now - self._started_at > self.cfg.timeout_s:
            out.status = FAILURE
            out.reason = f"not at the hover pose after {self.cfg.timeout_s:g} s (at {WAYPOINT_NAMES[self.index]})"
            return out
        T_next, dp, dr, _ = step_toward(self.T_cmd, self.waypoints[self.index],
                                        self.cfg.max_speed_m_s * self.step_time_s,
                                        np.radians(self.cfg.max_rot_speed_deg_s) * self.step_time_s)
        out.target = EeTarget(T_base_target=T_next, T_base_start=self.T_cmd.copy(), gripper=self.gripper_closed,
                              gripper_open=False, clipped=np.zeros(6), delta_pos=dp, delta_rotvec=dr)
        return out

    def stepped(self, target: EeTarget) -> None:
        self.T_cmd = target.T_base_target.copy()

    def describe(self) -> dict:
        return {"name": self.name, "config": str(self.cfg.path)}

    def status_line(self) -> Optional[str]:
        if not self.waypoints:
            return None
        return f"transport {WAYPOINT_NAMES[self.index]} ({self.index + 1}/{len(self.waypoints)})"
