"""Hooks that run the skills inside pipeline.tracking_loop.track_live (--manipulation grasp | sequence).

The session runs a sequence of options (options/sequence.py), one at a time: --manipulation
grasp runs [grasp]; --manipulation sequence runs [grasp, transport, release, hold], each
starting when the previous one succeeds (with --sequence-safe, on the ready key). Success is
checked every tick and needs success_ticks passing ticks in a row, so an option can end before
its episode does. A failure, or the last option's success, stops the arm at its measured pose;
hold never ends (it keeps the last target until the episode key or kill).

Each tracking-loop iteration calls before_recovery() after FoundationPose, then
after_recovery() after SAM recovery. The tick runs in before_recovery(), so a SAM request or
re-registration on that frame (which blocks the loop) cannot age the frame the tick observes; a
tick that falls due during one runs late, on the next frame. after_recovery() takes the frame's
SAM verdict into the pose trust, so a tick uses the trust left by the previous frame: a tick on
a SAM frame acts before that frame's verdict, and its logged trust is the previous frame's.
At each tick one robot-state read and the tracked block's original-mesh pose in the base
frame, T_base_object = T_base_camera @ center_pose @ to_origin, symmetry-corrected
(object_pose.py), go to the active option, which returns a TCP goal; the controller decides
whether the arm gets it (controller.py has the states). control.mode in the config, or
--policy-control, picks shadow / step / slow / full. control.ik_solver picks how a goal is
sent: the driver's Cartesian IK, or the training IK at sim_ik.inner_hz (ik_arm.py); with the
latter the goal is composed on the robot model's TCP at the measured joints, as in the sim.

In the tracking window:
    click    with --pick-goal, before the sequence is armed: the block, placed at the release goal
    Enter    --pick-goal: the block is back at its start after the goal was clicked
    s        move to the ready pose and arm the sequence (shadow: arm it in place); after a
             stopped sequence, in stages if the release config has a reset section (ready_path.py);
             while commanding: stop at the current pose and end the sequence
    r        start sending commands; after a tracking hold for any reason other than an
             untrusted pose (that one resumes on its own at a SAM match), resume once trusted;
             --sequence-safe: start the next option after one succeeded
    n        step mode: send one policy step
    k        KILL: arm and gripper to gravity compensation until restart
    q / Esc  quit (the arm goes to gravity compensation, then idle after the prompt)
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from calibration.transforms import inv_T

from ..common.drawing import draw_point_marker, draw_tool, fmt_vec
from . import controller as ctl
from . import observations as obs
from .actions import in_workspace
from .actor import PolicyActor
from .arm import DryRunPolicyArm, PolicyArm, ready_error
from .config import ArmConfig, jsonable
from .ik import DifferentialIK
from .ik_arm import SimIkPolicyArm
from .object_pose import ObjectPose
from .options.base import RUNNING, OptionStep, PolicyOption, TickContext
from .options.goal import ReleaseGoal
from .options.grasp.config import GraspConfig
from .options.grasp.option import GraspOption
from .options.sequence import ACTIVE, IDLE, PENDING, OptionSequence
from .policy_log import LOG_FILE, PolicyLog, format_summary
from .ready_path import StagedReadyMove, StageSendError
from .robot_state import resolve_robot_identity
from .trust import Trust, TrustTracker

TCP_COLOR, GOAL_COLOR, MESSAGE_COLOR = (0, 255, 0), (255, 0, 255), (255, 220, 0)
TARGET_COLOR = (0, 255, 255)
TRUST_COLORS = {Trust.VERIFIED: (0, 255, 0), Trust.UNVERIFIED_OK: (235, 235, 235), Trust.UNTRUSTED: (255, 60, 60)}
STATE_COLORS = {ctl.RUNNING: (0, 255, 0), ctl.HOLD_STALE: (255, 220, 0), ctl.HOLD_TRACKING: (255, 60, 60),
                ctl.KILLED: (255, 60, 60), ctl.AWAIT_NEXT: (255, 220, 0)}
AXIS_COLORS = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
STRIP_LINE = 18
PRINTED_EVENTS = {"episode_armed", "episode_start", "episode_end", "episode_cancelled", "option_start",
                  "option_end", "reregistration", "recovery_disabled", "robot_error", "tracking_resumed",
                  "control", "command_error", "kill", "ready_path"}
MODES = ("grasp", "sequence")


class TickSchedule:
    """Deadlines period apart. A late tick keeps the phase; one more than a period late re-anchors."""

    def __init__(self, hz: float):
        self.period = 1.0 / hz
        self.next_due: Optional[float] = None

    def set_period(self, period: float) -> None:
        """A new rate from the last tick on: the next tick is one new period after it."""
        if self.next_due is not None and abs(period - self.period) > 1e-12:
            self.next_due += period - self.period
        self.period = period

    def due(self, now: float):
        """(due, overrun) for a loop iteration at monotonic time now."""
        if self.next_due is None:
            self.next_due = now
        if now < self.next_due:
            return False, False
        overrun = now - self.next_due > self.period
        self.next_due = now + self.period if overrun else self.next_due + self.period
        return True, overrun


def _file_digest(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _pose7(T) -> Optional[list]:
    return None if T is None else obs.pose7(T).tolist()


def _list(value) -> Optional[list]:
    return None if value is None else np.asarray(value).tolist()


class PolicySession:
    def __init__(self, cfg: ArmConfig, control: ctl.Controller, grasp: GraspConfig, sequence: OptionSequence,
                 T_base_camera: np.ndarray, arm, recovery, log: PolicyLog, save_path: Path, stats_every_s: float,
                 ik: Optional[DifferentialIK] = None, goal: Optional[ReleaseGoal] = None):
        self.cfg, self.control, self.grasp, self.sequence, self.goal = cfg, control, grasp, sequence, goal
        self.X, self.X_inv = T_base_camera, inv_T(T_base_camera)
        self.arm, self.recovery, self.log = arm, recovery, log
        self.ik = ik
        self.save_path = save_path
        self.stats_every_s = stats_every_s
        self.pose = ObjectPose(grasp.box_center, grasp.T_base_initial[:3, :3], grasp.symmetry)
        self.trust = TrustTracker()
        self.schedule = TickSchedule(1.0 / self.control.tick_period_s)
        self.keys = {"episode": ord(cfg.episode_key), "ready": ord(cfg.control.ready_key),
                     "kill": ord(cfg.control.kill_key), "step": ord(cfg.control.step_key)}
        self.message = ""
        self._index: Optional[int] = None
        self._rec_index: Optional[int] = None
        self._object_name: Optional[str] = None
        self._K = None
        self._tracker = None
        self._ctx: Optional[TickContext] = None
        self._last_target = None          # the last target sent (or shadow would-be sent) this sequence
        self._step: Optional[OptionStep] = None
        self._robot = None
        self._decision: Optional[ctl.Decision] = None
        self._ready_error = None
        # The release config's reset section: the ready move from a stopped sequence goes in stages
        # (ready_path.py), planned on an IK of its own (the IK loop's is not touched).
        reset = next((o.cfg.reset for o in sequence.options if o.name == "release"), None)
        self._ready_move: Optional[StagedReadyMove] = None
        if reset is not None:
            k = cfg.sim_ik
            self._ready_move = StagedReadyMove(reset, DifferentialIK(k.model, k.site, k.params, cfg.ready_joint_pos),
                                               cfg.ready_joint_pos, cfg.ready_gripper, cfg.control.ready_move_time_s)
        self._last_robot_error: Optional[str] = None
        self._robot_errors = 0
        self._last_update_at: Optional[float] = None
        self._last_captured_at: Optional[float] = None
        self._frame_gap: Optional[float] = None
        self._last_print_at = time.monotonic()
        self._closed = False
        # Called with (record, tick_at) after every tick's log line (e.g. the sim monitor's client).
        self.tick_listeners: List = []

    # ----- lifecycle --------------------------------------------------------------------

    def start(self, info: dict) -> None:
        self.log.event("start", **info)
        print(__doc__)
        c, k = self.cfg.control, self.cfg.sim_ik
        ramp = (", interpolated from the start TCP over one step" if k.interpolate_goal else "")
        goals = (f"goals tracked by the training IK at {k.inner_hz:g} Hz (training {1.0 / self.grasp.sim_dt:g} Hz), "
                 f"joint goal time {1000 * k.goal_time_s:g} ms{ramp}" if self.ik is not None
                 else "Cartesian goals over one step" if c.driver_goal_time_s is None
                 else f"goals over {1000 * c.driver_goal_time_s:.0f} ms")
        safe = " (safe: the ready key starts each next option)" if self.sequence.safe else ""
        rates = ", ".join(f"{o.name} {o.control_hz:g} Hz" for o in self.sequence.options)
        slow = f" (slow: each / {c.slow_time_dilation:g})" if c.mode == "slow" else ""
        print(f"Options {' -> '.join(self.sequence.names)}{safe}; control mode {c.mode.upper()}, ticks at "
              f"{rates}{slow}, {goals}. "
              f"Logging: {self.log.path if self.log.enabled else 'off (--manipulation-logging)'}")
        if self.goal is not None:
            print(f"[policy] {self.goal.message}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._end_sequence("tracking stopped")
        print(f"[policy overall] {self.log.stats_line()}")
        self.log.event("stop", ticks=self.log.ticks, overall_rate_hz=self.log.overall_rate(),
                       overruns=self.log.overruns, control_state=self.control.state)
        self.log.close()

    # ----- hooks called by track_live ---------------------------------------------------

    def on_mouse(self, event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self.goal is None or self._tracker is None or self._K is None:
            return
        if self.goal.ready or self._index is None:
            return
        if self.sequence.phase != IDLE:
            return
        self.goal.click(x, y, self._tracker.objects[self._index], self._K, self.X,
                        self.trust.state is not Trust.UNTRUSTED)
        self.message = self.goal.message

    def before_recovery(self, tracker, K: np.ndarray, timing) -> None:
        """The tick, after FoundationPose and before SAM recovery on this frame, so a SAM request
        or re-registration cannot age the frame it observes. Trust is what after_recovery() left
        after the previous frame's recovery."""
        now = time.monotonic()
        update_interval = None if self._last_update_at is None else now - self._last_update_at
        self._last_update_at = now
        if timing.captured_at:
            if self._last_captured_at is not None:
                self._frame_gap = timing.captured_at - self._last_captured_at
            self._last_captured_at = timing.captured_at
        self._K, self._tracker = K, tracker
        if self._index is None:
            self._resolve_object(tracker)

        due, overrun = self.schedule.due(now)
        if not due:
            return
        T_raw = self._T_base_object(tracker)
        trust = self.trust.state
        tick_at = time.monotonic()
        frame_age = tick_at - timing.captured_at if timing.captured_at else None
        robot, robot_read_s = None, None
        try:
            robot = self.arm.read()
            robot_read_s = None if robot is None else robot.read_at - tick_at
        except Exception as error:  # a failed read must not end the tracking loop
            self._robot_error(error, timing.frame_number)
        if self.arm.killed and self.control.state != ctl.KILLED:  # the IK loop killed the arm
            self._kill(self.arm.kill_reason)
        self._check_ready(robot)

        choice, reference = self.pose.correct(T_raw)
        ctx = TickContext(robot=robot, T_raw=T_raw, choice=choice, reference=reference, trust=trust,
                          frame_number=timing.frame_number, now=tick_at,
                          T_compose=self._compose_tcp(robot), pose=self.pose,
                          T_base_goal=self.goal.T_base_goal if self.goal is not None and self.goal.ready else None,
                          last_target=self._last_target)
        option = self.sequence.current if self.sequence.phase != IDLE else None
        step, events = self.sequence.tick(ctx)
        self._sync_rate()      # an option started on this tick sends its first step at its own rate
        for event in events:
            self._emit(event, frame_number=timing.frame_number)
        if step is not None and step.status != RUNNING:
            self._option_ended(option.name, step)
        if self.sequence.phase == ACTIVE and self.control.state == ctl.AWAIT_GO and not self.message:
            self.message = f"{self.sequence.current.name} active: '{self.cfg.control.ready_key}' starts it"

        target = None if step is None else step.target
        action_error = None if step is None else step.action_error
        decision = self.control.tick(ctl.Gate(
            trust=trust, frame_age_s=frame_age, action_error=action_error,
            in_workspace=None if target is None else in_workspace(
                target.T_base_target[:3, 3], self.cfg.workspace_min, self.cfg.workspace_max)))
        sent, gripper_sent, send_error = False, False, None
        if decision.send and target is not None:
            try:
                goal_time = self.control.goal_time_s if self.ik is None else self.control.step_time_s
                self.arm.send_tcp(target.T_base_target, goal_time, target.T_base_start)
                gripper_sent = self.arm.set_gripper(target.gripper, self.cfg.control.gripper_goal_time_s)
                sent = True
            except Exception as error:
                send_error = repr(error)
                self.control.report_send_error(send_error)
                self._emit({"event": "command_error", "error": send_error}, frame_number=timing.frame_number)
        reached_send = target is not None and (sent or (self.control.shadow and self.control.state == ctl.RUNNING))
        if reached_send:
            self.sequence.stepped(target)
            self._last_target = target
        self._emit_control(timing.frame_number)
        build_s = time.monotonic() - tick_at
        self._ctx, self._step, self._robot, self._decision = ctx, step, robot, decision

        s = step or OptionStep()
        record = {
            "frame_number": timing.frame_number, "camera_timestamp_ms": timing.camera_timestamp_ms,
            "update_interval_s": update_interval, "frame_gap_s": self._frame_gap, "robot_read_s": robot_read_s,
            "phase": self.sequence.phase, "episode": self.sequence.episode if option is not None else None,
            "option": None if option is None else option.name, "step": s.step, "object": self._object_name,
            "option_status": None if step is None else s.status, "option_reason": s.reason,
            "trust": trust, "last_sam_match_frame": self.trust.last_match_frame,
            "last_trusted_frame": self.pose.last_trusted_frame,
            "object_pose_raw": _pose7(T_raw), "object_pose_corrected": _pose7(ctx.T_obj),
            "T_base_object_raw": _list(T_raw),
            "symmetry_index": None if ctx.choice is None else ctx.choice.index,
            "symmetry": None if ctx.choice is None else self.pose.names[ctx.choice.index],
            "symmetry_angles_deg": None if ctx.choice is None else np.degrees(ctx.choice.angles_rad).tolist(),
            "symmetry_reference": ctx.reference,
            "goal": _list(s.goal),
            "terms": {name: value.tolist() for name, value in s.terms.items()},
            "obs": _list(s.obs),
            "option_record": s.record,
            "robot": None if robot is None else robot.to_json(),
            "control_mode": self.control.mode, "control_state": self.control.state,
            "tick_hz": 1.0 / self.control.tick_period_s,   # the rate to the next tick (the next option's at a switch)
            "action_raw": _list(s.raw_action),
            "action_clipped": None if target is None else target.clipped.tolist(),
            "target_tcp": _pose7(None if target is None else target.T_base_target),
            "gripper_target": None if target is None else target.gripper,
            "goal_time_s": self.cfg.sim_ik.goal_time_s if self.ik is not None else self.control.goal_time_s,
            "sent": sent, "gripper_sent": gripper_sent,
            "hold_reason": decision.reason, "send_error": send_error,
            "sim_ik": self.arm.drain_stats() if isinstance(self.arm, SimIkPolicyArm) else None,
        }
        # Summaries start at the ready key and keep the holds, so stale frames stay in frame_age_s.
        in_summary = option is not None and self.control.state in ctl.CONTROL_STATES
        self.log.tick(record, tick_at, build_s, frame_age, overrun, in_summary, reached_send)
        for listener in self.tick_listeners:
            listener(record, tick_at)
        if tick_at - self._last_print_at >= self.stats_every_s:
            print(f"[policy recent] {self.log.stats_line()} | {self._sequence_state()}, trust {trust.value}, "
                  f"control {self.control.state}")
            self._last_print_at = tick_at

    def after_recovery(self, tracker, K: np.ndarray, timing) -> None:
        """After recovery on this frame: its SAM verdict or re-registration sets the trust the next
        tick uses, and a verified frame's pose becomes the symmetry reference."""
        trust, events = self.trust.observe(self.recovery, self._rec_index, timing.frame_number)
        for event in events:
            self._emit(event, frame_number=timing.frame_number)
        if trust is Trust.VERIFIED:
            T_raw = self._T_base_object(tracker)
            if T_raw is not None:
                self.pose.note_verified(T_raw, timing.frame_number)

    def on_key(self, key: int) -> bool:
        """Handle a key; return True to quit."""
        if key in (ord("q"), 27):
            return True
        if self.goal is not None and self.goal.key(key):
            self.message = self.goal.message
        elif key == self.keys["kill"]:
            self._kill("kill key")
        elif key == self.keys["episode"]:
            self._episode_key()
        elif key == self.keys["ready"]:
            self._ready_key()
        elif key == self.keys["step"]:
            self.message = self.control.press_step() or ""
        self._emit_control()
        return False

    def draw(self, rgb: np.ndarray) -> np.ndarray:
        """Markers on the image only; the text is in draw_strip, below the image."""
        vis = rgb.copy()
        K, ctx, step = self._K, self._ctx, self._step
        if K is not None:
            if self._robot is not None:
                draw_tool(vis, self.X_inv, self._robot.T_base_tcp, TCP_COLOR, K)
            if step is not None and step.target is not None:
                draw_tool(vis, self.X_inv, step.target.T_base_target, TARGET_COLOR, K)
            if ctx is not None and ctx.T_obj is not None:
                self._draw_axes(vis, ctx.T_obj, K)
            if self.goal is not None and self.goal.T_base_goal is not None:
                self._draw_axes(vis, self.goal.T_base_goal, K, length=0.02)
            if step is not None and step.goal is not None:
                draw_point_marker(vis, self.X_inv, step.goal, GOAL_COLOR, K, from_base=step.goal_from)
        return vis

    def draw_strip(self, width: int) -> np.ndarray:
        """Status as a strip under the image (tracking_loop stacks it below recovery's)."""
        ctx, step, c = self._ctx, self._step, self.control
        rate = self.log.recent_rate()
        dry = " DRY RUN" if self.arm.dry_run else ""
        control = c.state
        if self._decision is not None and self._decision.reason and c.state in ctl.CONTROL_STATES:
            control += f" ({self._decision.reason})"
        elif c.state == ctl.AWAIT_NEXT and self.sequence.waiting:
            control += f" ({self.sequence.waiting})"
        if c.state == ctl.MOVING and self._ready_error is not None:
            control += (f" (joint err {np.degrees(self._ready_error[0]):.1f} deg, "
                        f"gripper {1000 * self._ready_error[1]:.1f} mm)")
        lines = [(f"POLICY {c.mode.upper()}{dry} | {control} | ep {self.sequence.episode} {self._sequence_state()} | "
                  f"{'-' if rate is None else f'{rate:.1f}'}/{1.0 / c.tick_period_s:g} Hz",
                  STATE_COLORS.get(c.state, (235, 235, 235)))]
        if ctx is not None:
            sym = "-" if ctx.choice is None else self.pose.names[ctx.choice.index]
            line = f"{self._object_name} trust {ctx.trust.value} | symmetry {sym}"
            terms = {} if step is None else step.terms
            if "gripper_width" in terms:
                line += f" | gripper closure {terms['gripper_width'][0]:.2f}"
            lines.append((line, TRUST_COLORS[ctx.trust]))
            tcp_to_obj = terms.get("tcp_to_obj_pos", terms.get("tcp_to_obj_pose"))
            if tcp_to_obj is not None:
                line = f"tcp to obj {fmt_vec(tcp_to_obj[:3])} m"
                obj_to_goal = terms.get("obj_to_goal_pos", terms.get("obj_to_goal_pose"))
                if obj_to_goal is not None:
                    line += f" | obj to goal {fmt_vec(obj_to_goal[:3])} m"
                lines.append((line, TCP_COLOR))
        if step is not None and step.target is not None:
            t = step.target
            grip = "OPEN" if t.gripper_open else "CLOSE"
            if step.raw_action is not None:
                grip += f" {step.raw_action[6]:+.2f}"
            lines.append((f"dp {fmt_vec(1000 * t.delta_pos)} mm | dr {fmt_vec(np.degrees(t.delta_rotvec))} "
                          f"deg | {grip}", TARGET_COLOR))
        if self.goal is not None and not self.goal.ready:
            lines.append((self.goal.message, MESSAGE_COLOR))
        if self.message:
            lines.append((self.message, MESSAGE_COLOR))
        k = self.cfg.control
        lines.append((f"{self.cfg.episode_key} ready/stop  {k.ready_key} go  {k.step_key} step  {k.kill_key} KILL  "
                      "q quit | TCP green, target cyan, goal magenta", (160, 160, 160)))
        strip = np.full((8 + STRIP_LINE * len(lines), width, 3), 20, dtype=np.uint8)
        for i, (text, color) in enumerate(lines):
            cv2.putText(strip, text, (8, 18 + STRIP_LINE * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        cv2.LINE_AA)
        return strip

    # ----- sequence and control -----------------------------------------------------------

    def _sequence_state(self) -> str:
        seq = self.sequence
        if seq.phase == IDLE:
            return "idle"
        option = seq.current
        detail = option.status_line() if seq.phase == ACTIVE else None
        return f"{seq.phase} {detail or option.name}"

    def _compose_tcp(self, robot) -> Optional[np.ndarray]:
        """The TCP the actions are composed on: the model's at the measured joints with the sim IK."""
        if robot is None:
            return None
        return robot.T_base_tcp if self.ik is None else self.ik.fk(robot.arm_q)

    def _option_ended(self, name: str, step: OptionStep) -> None:
        if self.sequence.phase == PENDING:
            nxt = self.sequence.current.name
            self.control.option_done(name, nxt, wait=self.sequence.safe)
            self.message = (f"{name} succeeded: '{self.cfg.control.ready_key}' starts {nxt}" if self.sequence.safe
                            else f"{name} succeeded; starting {nxt}")
            return
        done = f"{name} {step.status}: {step.reason}"
        self._stop_at_current_pose()
        self.control.finish(done)
        self._end_sequence(done)
        self.message = f"{done}; '{self.cfg.episode_key}' moves to the ready pose for a new sequence"

    def _ready_key(self) -> None:
        if self.sequence.phase == PENDING and self.control.state == ctl.AWAIT_NEXT:
            if self._ctx is None:
                return
            problem, events = self.sequence.try_start(self._ctx)
            self._sync_rate()
            for event in events:
                self._emit(event)
            if problem is not None:
                self.message = f"{self.sequence.current.name} cannot start: {problem}"
                return
        problem = self.control.press_go(self.sequence.phase == ACTIVE, self.trust.state)
        self.message = problem or ""

    def _end_sequence(self, reason: str) -> None:
        for event in self.sequence.end(reason):
            self._emit(event)
        self._sync_rate()

    def _sync_rate(self) -> None:
        """Tick at the current option's rate (the first option's while idle)."""
        option = self.sequence.current if self.sequence.phase != IDLE else self.sequence.options[0]
        if abs(1.0 / option.control_hz - self.control.control_period_s) > 1e-12:
            self.control.set_control_hz(option.control_hz)
            self._emit({"event": "control_rate", "option": option.name, "control_hz": option.control_hz,
                        "tick_hz": 1.0 / self.control.tick_period_s})
        self.schedule.set_period(self.control.tick_period_s)

    def _episode_key(self) -> None:
        if self.control.state in (ctl.GRAVITY, ctl.HOLDING) and self.goal is not None and not self.goal.ready:
            self.message = f"set the release goal first: {self.goal.message}"
            return
        from_holding = self.control.state == ctl.HOLDING
        do = self.control.press_episode()
        if self._ready_move is not None:
            self._ready_move.cancel()
        if do == ctl.DO_READY:
            self._end_sequence("ready move")
            if from_holding and self._ready_move is not None and not self.arm.dry_run and self._start_staged_ready():
                return
            try:
                self.arm.move_to_ready(self.cfg.ready_joint_pos, self.cfg.ready_gripper,
                                       self.cfg.control.ready_move_time_s)
                self.message = "moving to the ready pose"
            except Exception as error:
                self._emit({"event": "command_error", "error": repr(error), "during": "ready move"})
                self._kill(f"ready move failed: {error!r}")
        elif do == ctl.DO_ARM:
            self._arm_sequence()
            self.message = "armed (shadow): waiting for a trusted object pose"
        elif do == ctl.DO_STOP:
            self._stop_at_current_pose()
            self._end_sequence("key")
            self.message = f"stopped; '{self.cfg.episode_key}' moves to the ready pose for a new sequence"
        elif do == ctl.DO_NOTHING and self.control.state == ctl.KILLED:
            self.message = "arm was killed; restart to command it again"

    def _arm_sequence(self) -> None:
        self.pose.reset()
        self._last_target = None
        self._emit(self.sequence.arm())

    def _start_staged_ready(self) -> bool:
        """Plan the staged ready move from the measured joints and send its first stage; False (the
        plain move) if the joints cannot be read."""
        try:
            robot = self.arm.read()
        except Exception as error:
            print(f"[policy] staged ready move skipped (no robot state: {error!r})")
            return False
        if robot is None:
            return False
        self._emit(self._ready_move.plan(robot.arm_q))
        self._ready_move_call(lambda: self._ready_move.send(self.arm))
        return True

    def _ready_move_call(self, call) -> bool:
        """A StagedReadyMove call: shows a newly sent stage, and kills the arm when a send fails.
        Returns the call's result (True after a failure: nothing more to do this tick)."""
        try:
            result = call()
        except StageSendError as error:
            self._emit({"event": "command_error", "error": repr(error.error), "during": f"ready move ({error.stage})"})
            self._kill(str(error))
            return True
        self.message = self._ready_move.take_message() or self.message
        return result

    def _check_ready(self, robot) -> None:
        if self.control.state != ctl.MOVING:
            self._ready_error = None
            if self._ready_move is not None:
                self._ready_move.cancel()
            return
        if self._ready_move is not None and self._ready_move_call(
                lambda: self._ready_move.advance(self.arm, None if robot is None else robot.arm_q)):
            return
        if self.arm.dry_run:
            reached = True
        elif robot is None:
            return
        else:
            self._ready_error = ready_error(robot, self.cfg.ready_joint_pos, self.cfg.ready_gripper)
            reached = (self._ready_error[0] <= self.cfg.control.ready_tolerance_rad
                       and self._ready_error[1] <= self.cfg.control.ready_gripper_tolerance)
        if reached:
            self.control.ready_reached()
            self._arm_sequence()
            self.message = "at the ready pose: waiting for a trusted object pose"
            self._ready_error = None

    def _stop_at_current_pose(self) -> None:
        if self.control.shadow:
            return
        try:
            robot = self.arm.read()
            if robot is not None:
                self.arm.hold_at(robot.arm_q, self.cfg.control.stop_goal_time_s)
        except Exception as error:
            self._emit({"event": "command_error", "error": repr(error), "during": "stop"})
            self._kill(f"stop failed: {error!r}")

    def _robot_error(self, error: Exception, frame_number: int) -> None:
        """A failed read usually means the controller faulted (and went idle): kill, which clears the
        error and restores gravity compensation. Repeats of the same error are logged, not printed."""
        text = repr(error)
        repeat = text == self._last_robot_error
        self._last_robot_error = text
        self._robot_errors += 1
        if repeat:
            self.log.event("robot_error", error=text, frame_number=frame_number, repeat=self._robot_errors)
            return
        self._emit({"event": "robot_error", "error": text}, frame_number=frame_number)
        lines = str(error).splitlines()
        self._kill(f"driver error: {lines[0][:120] if lines else type(error).__name__}")

    def _kill(self, reason: str) -> None:
        if self.control.state == ctl.KILLED:
            return
        self.arm.kill(reason)
        self.control.kill(reason)
        self._emit({"event": "kill", "reason": reason})
        self._end_sequence("killed")
        self.message = "KILLED: gravity compensation; restart to command the arm again"

    def _emit_control(self, frame_number: Optional[int] = None) -> None:
        for event in self.control.drain_events():
            extra = {} if frame_number is None else {"frame_number": frame_number}
            self._emit(event, **extra)

    # ----- helpers ----------------------------------------------------------------------

    def _T_base_object(self, tracker) -> Optional[np.ndarray]:
        tracked = tracker.objects[self._index]
        return None if tracked.center_pose is None else self.X @ tracked.center_pose @ tracked.to_origin

    def _draw_axes(self, vis, T_base_obj, K, length=0.03) -> None:
        from pipeline.drawing import project_point

        T_cam = self.X_inv @ T_base_obj
        origin = project_point(T_cam[:3, 3], K)
        if origin is None:
            return
        for axis, color in enumerate(AXIS_COLORS):
            tip = project_point(T_cam[:3, 3] + T_cam[:3, axis] * length, K)
            if tip is not None:
                cv2.line(vis, origin, tip, color, 2, cv2.LINE_AA)

    def _resolve_object(self, tracker) -> None:
        """The tracked object: the grasp config's tracked_name, else the one whose mesh is the grasp scene's."""
        from pipeline.run_folder import load_run

        meshes = {o.name: o.mesh_path for o in load_run(self.save_path).objects}
        names = [t.name for t in tracker.objects]
        want = _file_digest(self.grasp.mesh_path)
        tracked_name = self.grasp.tracked_name
        if tracked_name is not None:
            if tracked_name not in names:
                raise ValueError(f"{self.grasp.path}: object.tracked_name {tracked_name!r} is not tracked; "
                                 f"tracked: {names}")
            name = tracked_name
        else:
            matches = [n for n in names if meshes.get(n) is not None and _file_digest(meshes[n]) == want]
            if len(matches) != 1:
                raise ValueError(f"{len(matches)} tracked objects use the scene mesh {self.grasp.mesh_path} "
                                 f"(tracked: { {n: str(meshes.get(n)) for n in names} }); "
                                 f"set object.tracked_name in {self.grasp.path}")
            name = matches[0]
        same_mesh = meshes.get(name) is not None and _file_digest(meshes[name]) == want
        if not same_mesh:
            print(f"WARNING: {name} tracks {meshes.get(name)}, not the training mesh {self.grasp.mesh_path}; "
                  "its mesh frame may differ from the simulated object's")
        self._index = names.index(name)
        rec_names = [s.name for s in self.recovery.states]
        self._rec_index = rec_names.index(name)
        self._object_name = name
        self.log.event("object", name=name, mesh=str(meshes.get(name)), same_mesh_as_training=same_mesh,
                       to_origin=tracker.objects[self._index].to_origin.tolist())
        print(f"Policy observations use {name} ({meshes.get(name)})")

    def _emit(self, event: dict, **extra) -> None:
        data = {k: v for k, v in event.items() if k != "event"}
        data.update(extra)
        if event["event"] == "episode_start":
            self.message = ""
        if event["event"] == "episode_end":
            data["summary"] = self.log.end_episode()
        self.log.event(event["event"], **data)
        if event["event"] in PRINTED_EVENTS:
            brief = {k: v for k, v in data.items()
                     if not k.startswith("T_") and k not in ("symmetry_angles_deg", "summary", "waypoints")}
            print(f"[policy] {event['event']} {json.dumps(brief, default=str)}")
        if "summary" in data:
            print(f"[policy episode {data['episode']}] {format_summary(data['summary'])}")


# ----- construction -----------------------------------------------------------------------


def _load_actor(cfg, terms, name: str) -> PolicyActor:
    if cfg.checkpoint is None:
        raise ValueError(f"{cfg.path}: policy.checkpoint is not set")
    actor = PolicyActor.load(cfg.checkpoint, cfg, terms)
    actor(actor.obs_mean)  # first numpy call is slow; keep it off the first tick
    print(f"{name} policy {cfg.checkpoint} (iteration {actor.info.get('iteration')}) matches its scene and task.")
    return actor


def _warn_interpolation(actor: PolicyActor, arm_cfg: ArmConfig, name: str) -> None:
    trained, used = actor.info["trained_interpolate_goal"], arm_cfg.sim_ik.interpolate_goal
    if trained != used:
        print(f"WARNING: the {name} policy was trained {'with' if trained else 'without'} goal interpolation, but "
              f"sim_ik.interpolate_goal is {str(used).lower()}"
              + ("" if arm_cfg.control.ik_solver == "sim" else " (control.ik_solver: driver cannot interpolate)")
              + ".")


def build_options(cfg: ArmConfig, grasp_cfg: GraspConfig, mode: str, control: ctl.Controller, save_path: Path,
                  pick_goal: bool = False):
    """(options, release goal or None, their descriptions, actor infos) for a mode."""
    if mode not in MODES:
        raise ValueError(f"unknown manipulation mode {mode!r}; expected one of {MODES}")
    grasp_actor = _load_actor(grasp_cfg, obs.GRASP_TERMS, "grasp")
    _warn_interpolation(grasp_actor, cfg, "grasp")
    options: List = [GraspOption(grasp_cfg, grasp_actor, cfg.control.action_scale)]
    described = {"grasp": grasp_cfg.describe()}
    actors = {"grasp": grasp_actor.info}
    goal = None
    if mode == "sequence":
        from .options.release.config import ReleaseConfig
        from .options.release.observations import release_layout
        from .options.release.option import ReleaseOption
        from .options.hold.option import HoldOption
        from .options.transport.option import TransportConfig, TransportOption

        for name in ("transport", "release"):
            if name not in cfg.options:
                raise ValueError(f"{cfg.path}: options.{name} is not set")
        release_cfg = ReleaseConfig.load(cfg)
        release_cfg.check_matches(grasp_cfg)
        if release_cfg.mesh_path != grasp_cfg.mesh_path:
            raise ValueError(f"{release_cfg.path}: the release moves {release_cfg.mesh_path}, but the grasp "
                             f"({grasp_cfg.path}) picks up {grasp_cfg.mesh_path}")
        if release_cfg.checkpoint is None:
            raise ValueError(f"{release_cfg.path}: policy.checkpoint is not set")
        release_terms = release_layout(release_cfg.checkpoint)
        release_actor = _load_actor(release_cfg, release_terms, "release")
        _warn_interpolation(release_actor, cfg, "release")
        transport_cfg = TransportConfig.load(cfg.options["transport"])
        # Transport and hold have no trained rate: they tick at grasp's.
        base_hz = grasp_cfg.control_hz
        options += [TransportOption(transport_cfg, control.step_time_s, cfg.gripper_closed, release_cfg.start_problem,
                                    control_hz=base_hz, release=release_cfg),
                    ReleaseOption(release_cfg, release_actor, cfg.control.action_scale, release_terms),
                    HoldOption(control_hz=base_hz)]
        described.update(transport=jsonable(transport_cfg), release=release_cfg.describe(), hold={"name": "hold"})
        actors["release"] = {**release_actor.info, "terms": [n for n, _ in release_terms]}
        goal = ReleaseGoal(Path(save_path) / cfg.goal_file, pick_goal)
    rates = {o.name: o.control_hz for o in options}
    if len(set(rates.values())) > 1:
        print("WARNING: the options run at different control rates: "
              + ", ".join(f"{n} {hz:g} Hz" for n, hz in rates.items())
              + ". The tick rate, step time and goal time switch when each option starts.")
    # Each policy option scales its actions by its own task's ee_pos_scale / ee_rot_scale.
    scales = {o.name: (o.cfg.ee_pos_scale, o.cfg.ee_rot_scale) for o in options if isinstance(o, PolicyOption)}
    if len(set(scales.values())) > 1:
        print("WARNING: the policy options have different action scales: "
              + ", ".join(f"{n} {1000 * p:g} mm / {r:g} rad" for n, (p, r) in scales.items())
              + ". Each option uses its own when it runs.")
    return options, goal, described, actors


@contextmanager
def policy_session(args, recovery, camera):
    """Load the configs and policies, connect the arm (unless dry run), yield a started PolicySession.

    args.manipulation: grasp | sequence. camera: the held camera arm's CameraPose (vision
    pipeline/robot_arm/camera_arm.py)."""
    if recovery is None:
        raise ValueError(f"--manipulation {args.manipulation} requires --recovery")
    cfg = ArmConfig.load(args.manipulation_config).with_mode(getattr(args, "policy_control", None))
    grasp_cfg = GraspConfig.load(cfg)
    control = ctl.Controller.from_config(cfg, grasp_cfg.control_hz)
    options, goal, described, actors = build_options(
        cfg, grasp_cfg, args.manipulation, control, args.save_path, bool(getattr(args, "pick_goal", False)))
    sequence = OptionSequence(options, safe=bool(getattr(args, "sequence_safe", False)))
    cal_path, cal, X = camera.calibration, camera.manipulator_calibration_json(), camera.T_base_camera
    print(f"Camera {camera.mode}: T_base_camera from {cal_path}; camera at {np.round(X[:3, 3], 3)} m in the base frame.")
    ik = None
    if cfg.control.ik_solver == "sim":
        k = cfg.sim_ik
        ik = DifferentialIK(k.model, k.site, k.params, cfg.ready_joint_pos)
        print(f"Training IK on {k.model} ({k.site}), {k.inner_hz:g} Hz, joint goal time {k.goal_time_s:g} s.")
    if args.manipulation_dry_run:
        arm = DryRunPolicyArm()
    elif ik is not None:
        arm = SimIkPolicyArm(resolve_robot_identity(cfg.robot, cal, args.calibration_config),
                             cfg.control.gripper_limit_margin_m, ik, cfg.sim_ik.inner_hz, cfg.sim_ik.goal_time_s,
                             cfg.sim_ik.interpolate_goal)
    else:
        arm = PolicyArm(resolve_robot_identity(cfg.robot, cal, args.calibration_config),
                        cfg.control.gripper_limit_margin_m)
    log = PolicyLog(args.save_path / LOG_FILE if args.manipulation_logging else None, cfg.logging.summary_fields)
    try:
        with arm:
            session = PolicySession(cfg, control, grasp_cfg, sequence, X, arm, recovery, log, args.save_path,
                                    args.stats_every, ik, goal)
            session.start({"mode": args.manipulation, "safe": sequence.safe, "config": cfg.describe(),
                           "options": described, "calibration": str(cal_path), "T_base_camera": X.tolist(),
                           "camera": camera.to_json(), "robot": arm.info, "dry_run": bool(args.manipulation_dry_run),
                           "policies": actors,
                           "release_goal": None if goal is None or goal.T_base_goal is None
                           else goal.T_base_goal.tolist()})
            try:
                yield session
            finally:
                session.close()
    finally:
        log.close()
