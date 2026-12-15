"""The way back to the ready pose after a sequence: lift, turn the base, then the rest of the joints.

A plain ready move interpolates every joint at once. From a release beside a box (the tape on the
ruler), the arm then sweeps out and down through the released object on its way to the front of
the robot (tape_release5 knocked the roll off; the TCP passes 2 to 4 cm from the roll's centre in
the other tape runs). With a release config's reset section the ready move from a stopped
sequence goes in stages, each a joint move started when the previous one has arrived:

  lift   the TCP straight up by lift_m, keeping its orientation (the training IK, iterated to
         convergence offline from the measured joints)
  turn   joint_0 alone to the ready pose's (turn_base_first), at the lifted height
  ready  every joint to the ready pose, and the gripper to its ready opening

The gripper keeps its target until the last stage. The lift and turn take their largest joint
change over joint_speed_rad_s, at least min_move_time_s; the last stage takes the plain ready
move's control.ready_move_time_s.

plan() computes the stages. StagedReadyMove carries them out across the session's ticks: plan(),
then send() for the first stage, then advance() every tick, which sends the next stage once the
current one has arrived (every joint within arrive_tolerance_rad) or timed out (stage_timeout_s
after its move time). The session only reports: a failed send raises StageSendError, and the
plan comes back as the "ready_path" log event.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .actions import matrix_to_rotvec

LIFT_ITERATIONS = 400
LIFT_POS_TOL_M = 0.01      # the solved lift must reach its goal this closely...
LIFT_ROT_TOL_DEG = 3.0     # ...and keep the orientation, or the lift is skipped
LIFT_MAX_JOINT_RAD = 1.0   # a lift needing more than this on any joint is not a straight-up move: skipped


@dataclass(frozen=True)
class ResetPath:
    """A release config's reset section."""
    lift_m: float = 0.08
    turn_base_first: bool = True
    joint_speed_rad_s: float = 0.4
    min_move_time_s: float = 1.0
    arrive_tolerance_rad: float = 0.03   # a stage has arrived when every joint is this close
    stage_timeout_s: float = 2.0         # or this long after its move time (joint friction can stop it short)

    KEYS = ("lift_m", "turn_base_first", "joint_speed_rad_s", "min_move_time_s", "arrive_tolerance_rad",
            "stage_timeout_s")

    @classmethod
    def from_raw(cls, raw: Optional[dict], where) -> Optional["ResetPath"]:
        """None (no reset section, or null): the plain ready move."""
        if raw is None:
            return None
        unknown = set(raw) - set(cls.KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown reset keys {sorted(unknown)}; expected {list(cls.KEYS)}")
        defaults = cls()
        path = cls(lift_m=float(raw.get("lift_m", defaults.lift_m)),
                   turn_base_first=bool(raw.get("turn_base_first", defaults.turn_base_first)),
                   joint_speed_rad_s=float(raw.get("joint_speed_rad_s", defaults.joint_speed_rad_s)),
                   min_move_time_s=float(raw.get("min_move_time_s", defaults.min_move_time_s)),
                   arrive_tolerance_rad=float(raw.get("arrive_tolerance_rad", defaults.arrive_tolerance_rad)),
                   stage_timeout_s=float(raw.get("stage_timeout_s", defaults.stage_timeout_s)))
        if path.lift_m < 0 or path.joint_speed_rad_s <= 0 or path.min_move_time_s <= 0 \
                or path.arrive_tolerance_rad <= 0 or path.stage_timeout_s < 0:
            raise ValueError(f"{where}: reset needs lift_m >= 0, joint_speed_rad_s, min_move_time_s and "
                             f"arrive_tolerance_rad > 0, stage_timeout_s >= 0")
        return path

    def move_time(self, q_from, q_to) -> float:
        return max(self.min_move_time_s,
                   float(np.max(np.abs(np.asarray(q_to) - np.asarray(q_from)))) / self.joint_speed_rad_s)


@dataclass
class Stage:
    name: str
    joints: np.ndarray
    move_time_s: float
    final: bool = False     # the ready pose itself: the gripper goes to its ready opening too


def solve_lift(ik, q0, lift_m: float) -> Tuple[Optional[np.ndarray], str]:
    """(joints with the TCP lift_m straight above its pose at q0, note) or (None, why not)."""
    q0 = np.asarray(q0, dtype=np.float64)
    T0 = ik.fk(q0)
    goal = T0.copy()
    goal[2, 3] += lift_m
    ik.set_goal(goal)
    q = q0.copy()
    for _ in range(LIFT_ITERATIONS):
        q, _ = ik.solve(q)
    T = ik.fk(q)
    pos_err = float(np.linalg.norm(T[:3, 3] - goal[:3, 3]))
    rot_err = float(np.degrees(np.linalg.norm(matrix_to_rotvec(T[:3, :3] @ goal[:3, :3].T))))
    dq = float(np.max(np.abs(q - q0)))
    if pos_err > LIFT_POS_TOL_M or rot_err > LIFT_ROT_TOL_DEG:
        return None, (f"lift skipped: {1000 * lift_m:.0f} mm up is out of reach "
                      f"({1000 * pos_err:.0f} mm, {rot_err:.1f} deg short)")
    if dq > LIFT_MAX_JOINT_RAD:
        return None, f"lift skipped: it needs {dq:.2f} rad on one joint"
    return q, f"lift {1000 * lift_m:.0f} mm to TCP z {T[2, 3]:.3f} m"


def plan(ik, q0, ready, path: ResetPath, ready_move_time_s: float) -> Tuple[List[Stage], List[str]]:
    """The stages from measured joints q0 to the ready joints, and notes on what was left out.

    ik: a DifferentialIK of its own (solving moves its goal and data)."""
    q0, ready = np.asarray(q0, dtype=np.float64), np.asarray(ready, dtype=np.float64)
    stages: List[Stage] = []
    notes: List[str] = []
    q = q0
    if path.lift_m > 0:
        lifted, note = solve_lift(ik, q, path.lift_m)
        notes.append(note)
        if lifted is not None:
            stages.append(Stage("lift", lifted, path.move_time(q, lifted)))
            q = lifted
    if path.turn_base_first and abs(q[0] - ready[0]) > path.arrive_tolerance_rad:
        turned = q.copy()
        turned[0] = ready[0]
        stages.append(Stage("turn", turned, path.move_time(q, turned)))
        q = turned
    stages.append(Stage("ready", ready.copy(), float(ready_move_time_s), final=True))
    return stages, notes


class StageSendError(RuntimeError):
    """The arm refused a stage's joint move; the staged move is cancelled."""

    def __init__(self, stage: str, error: Exception):
        super().__init__(f"ready move ({stage}) failed: {error!r}")
        self.stage, self.error = stage, error


class StagedReadyMove:
    """A staged ready move carried out across ticks (see the module docstring).

    ik: a DifferentialIK of its own for planning (the IK loop's is not touched)."""

    def __init__(self, path: ResetPath, ik, ready_joints, ready_gripper: float, ready_move_time_s: float,
                 clock: Callable[[], float] = time.monotonic):
        self.path, self.ik = path, ik
        self.ready_joints = np.asarray(ready_joints, dtype=np.float64)
        self.ready_gripper, self.ready_move_time_s = ready_gripper, ready_move_time_s
        self.clock = clock
        self.stages: List[Stage] = []      # the current stage first
        self.sent_at = 0.0
        self._message: Optional[str] = None

    @property
    def pending(self) -> bool:
        """True while the last stage has not been sent."""
        return bool(self.stages) and not self.stages[0].final

    def cancel(self) -> None:
        self.stages = []

    def plan(self, q0) -> dict:
        """Plan from measured joints q0; returns the plan as a "ready_path" log event."""
        q0 = np.asarray(q0, dtype=np.float64)
        self.stages, notes = plan(self.ik, q0, self.ready_joints, self.path, self.ready_move_time_s)
        return {"event": "ready_path", "stages": [s.name for s in self.stages], "notes": notes,
                "from_joints": q0.tolist(), "joints": {s.name: s.joints.tolist() for s in self.stages},
                "move_time_s": {s.name: round(s.move_time_s, 2) for s in self.stages}}

    def send(self, arm) -> None:
        """Send the current stage; the gripper keeps its target until the last."""
        stage = self.stages[0]
        try:
            arm.move_to_ready(stage.joints, self.ready_gripper if stage.final else None, stage.move_time_s)
        except Exception as error:
            self.stages = []
            raise StageSendError(stage.name, error) from error
        self.sent_at = self.clock()
        self._message = f"moving to the ready pose: {stage.name} ({stage.move_time_s:.1f} s)"

    def advance(self, arm, arm_q) -> bool:
        """One tick: once the current stage has arrived or timed out, send the next. arm_q: the
        measured joints (None if unread). True if the tick went to an intermediate stage (waiting
        for it, or sending the next stage, the last one included); False once the last stage is out,
        from the tick after it was sent."""
        if not self.pending:
            return False
        stage = self.stages[0]
        if arm_q is None and not arm.dry_run:
            return True
        arrived = (arm.dry_run
                   or float(np.max(np.abs(np.asarray(arm_q) - stage.joints))) <= self.path.arrive_tolerance_rad
                   or self.clock() - self.sent_at > stage.move_time_s + self.path.stage_timeout_s)
        if arrived:
            self.stages.pop(0)
            self.send(arm)
        return True

    def take_message(self) -> Optional[str]:
        """The status line of a stage sent since the last call, once."""
        message, self._message = self._message, None
        return message
