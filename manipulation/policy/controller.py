"""Control state machine and command gate of the policy session. Pure logic: the session does
the arm calls each transition asks for.

  gravity          startup; arm and gripper in gravity compensation, never commanded
  moving_to_ready  episode key: position mode, joint move to the training ready pose
  await_go         at the ready pose, sequence armed / an option active; ready key starts commands
  running          one command per policy tick (shadow: computed and logged, not sent)
  await_next       --sequence-safe: an option succeeded and the next waits for the ready key;
                   nothing is sent, so the arm holds the last goal
  hold_stale       frame too old at the tick; resumes on its own
  hold_tracking    object pose untrusted (any SAM verdict other than a match, re-registration),
                   no observation or action, target outside the workspace, or a driver error.
                   A hold for an untrusted pose resumes on its own at the first tick whose pose
                   is trusted again (a SAM match); the other holds resume on the ready key, and
                   only with a trusted pose
  holding          the sequence ended (finish(): last option succeeded, or one failed) or the
                   episode key while commanding: stopped at the measured pose; the episode key
                   moves to the ready pose again
  killed           kill key: gravity compensation until restart

In shadow mode the arm is never moved: the episode key arms the episode directly and stopping
returns to gravity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .trust import Trust

GRAVITY, MOVING, AWAIT_GO, RUNNING = "gravity", "moving_to_ready", "await_go", "running"
HOLD_STALE, HOLD_TRACKING, HOLDING, KILLED = "hold_stale", "hold_tracking", "holding", "killed"
AWAIT_NEXT = "await_next"
CONTROL_STATES = (RUNNING, HOLD_STALE, HOLD_TRACKING)
EPISODE_STATES = (MOVING, AWAIT_GO, AWAIT_NEXT, *CONTROL_STATES)

UNTRUSTED_REASON = "object pose untrusted (SAM)"

# press_episode() results
DO_READY, DO_ARM, DO_STOP, DO_NOTHING = "ready", "arm", "stop", "nothing"


@dataclass
class Gate:
    """What a policy tick knows before sending its command."""
    trust: Trust
    frame_age_s: Optional[float]
    action_error: Optional[str] = None      # no observation, non-finite action, ...
    in_workspace: Optional[bool] = None     # of the commanded TCP; None when there is no target


@dataclass
class Decision:
    send: bool
    reason: Optional[str] = None            # why nothing is sent this tick


@dataclass
class Controller:
    mode: str
    control_period_s: float
    slow_time_dilation: int
    step_goal_time_s: float
    max_frame_age_s: float
    keys: dict
    # full / slow Cartesian goal time override (control.driver_goal_time_s); None = one tick.
    driver_goal_time_s: Optional[float] = None
    state: str = GRAVITY
    hold_reason: Optional[str] = None
    step_pending: bool = False
    events: List[dict] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg, control_hz: float) -> "Controller":
        """cfg: the ArmConfig; control_hz: the skills' training control rate."""
        c = cfg.control
        return cls(mode=c.mode, control_period_s=1.0 / control_hz, slow_time_dilation=c.slow_time_dilation,
                   step_goal_time_s=c.step_goal_time_s, max_frame_age_s=c.max_frame_age_s,
                   keys={"episode": cfg.episode_key, **c.keys()},
                   driver_goal_time_s=c.driver_goal_time_s)

    # ----- timing -----------------------------------------------------------------------

    def set_control_hz(self, hz: float) -> None:
        """The active option's rate: tick period, step time and goal time follow it."""
        self.control_period_s = 1.0 / float(hz)

    @property
    def shadow(self) -> bool:
        return self.mode == "shadow"

    @property
    def tick_period_s(self) -> float:
        """Policy tick period: slow mode ticks slow_time_dilation times less often."""
        return self.control_period_s * (self.slow_time_dilation if self.mode == "slow" else 1)

    @property
    def goal_time_s(self) -> float:
        """Duration over which the driver interpolates one Cartesian goal."""
        if self.mode == "step":
            return self.step_goal_time_s
        if self.driver_goal_time_s is not None:
            return self.driver_goal_time_s
        return self.tick_period_s

    @property
    def step_time_s(self) -> float:
        """Duration of one policy step's motion: what the sim IK loop interpolates a goal over."""
        return self.step_goal_time_s if self.mode == "step" else self.tick_period_s

    # ----- keys -------------------------------------------------------------------------

    def press_episode(self) -> str:
        if self.state in (GRAVITY, HOLDING):
            if self.shadow:
                self._set(AWAIT_GO, "episode key (shadow: no ready move)")
                return DO_ARM
            self._set(MOVING, "episode key")
            return DO_READY
        if self.state in EPISODE_STATES:
            self._set(GRAVITY if self.shadow else HOLDING, "episode key")
            return DO_STOP
        return DO_NOTHING

    def ready_reached(self) -> None:
        if self.state == MOVING:
            self._set(AWAIT_GO, "at the ready pose")

    def press_go(self, episode_active: bool, trust: Trust) -> Optional[str]:
        """Start or resume commands; returns why not instead."""
        if self.state not in (AWAIT_GO, HOLD_TRACKING, AWAIT_NEXT):
            return f"'{self.keys['ready']}' does nothing while {self.state}"
        if not episode_active:
            return "waiting for a trusted object pose to start the option"
        if trust is Trust.UNTRUSTED:
            return "object pose untrusted: wait for a SAM match"
        self.step_pending = False
        self._set(RUNNING, "ready key")
        return None

    def press_step(self) -> Optional[str]:
        if self.mode != "step":
            return f"'{self.keys['step']}' only works in step mode (mode {self.mode})"
        if self.state != RUNNING:
            return f"'{self.keys['step']}' needs running (now {self.state})"
        self.step_pending = True
        return None

    def option_done(self, done: str, next_name: str, wait: bool) -> None:
        """An option succeeded and next_name follows. wait (--sequence-safe): hold until the
        ready key; otherwise keep the state, and the next option starts on its own."""
        if wait and self.state in (AWAIT_GO, *CONTROL_STATES):
            self._set(AWAIT_NEXT, f"{done} succeeded: '{self.keys['ready']}' starts {next_name}")

    def finish(self, reason: str) -> None:
        """The sequence ended: stop commanding (the session stops the arm at its measured pose)."""
        if self.state in EPISODE_STATES:
            self._set(GRAVITY if self.shadow else HOLDING, reason)

    def kill(self, reason: str) -> None:
        if self.state != KILLED:
            self._set(KILLED, reason)

    # ----- per tick ---------------------------------------------------------------------

    def tick(self, gate: Gate) -> Decision:
        if self.state not in CONTROL_STATES:
            return Decision(False, None)
        if self.state == HOLD_TRACKING:
            if self.hold_reason != UNTRUSTED_REASON or gate.trust is Trust.UNTRUSTED:
                return Decision(False, self.hold_reason)
            # Held only for an untrusted pose, and a SAM match has restored trust: resume, and
            # gate this tick like any running one.
            self.step_pending = False
            self._set(RUNNING, "object pose trusted again")
        reason = self._latched_reason(gate)
        if reason is not None:
            self._set(HOLD_TRACKING, reason)
            return Decision(False, reason)
        reason = self._stale_reason(gate)
        if reason is not None:
            if self.state != HOLD_STALE or reason != self.hold_reason:
                self._set(HOLD_STALE, reason)
            return Decision(False, reason)
        if self.state != RUNNING:
            self._set(RUNNING, "frames fresh again")
        if self.shadow:
            return Decision(False, "shadow mode")
        if self.mode == "step":
            if not self.step_pending:
                return Decision(False, f"step mode: press '{self.keys['step']}'")
            self.step_pending = False
        return Decision(True, None)

    def report_send_error(self, error: str) -> None:
        self._set(HOLD_TRACKING, f"driver: {error}")

    # ----- helpers ----------------------------------------------------------------------

    def _latched_reason(self, gate: Gate) -> Optional[str]:
        if gate.trust is Trust.UNTRUSTED:
            return UNTRUSTED_REASON
        if gate.action_error is not None:
            return gate.action_error
        if gate.in_workspace is False:
            return "target TCP outside the workspace"
        return None

    def _stale_reason(self, gate: Gate) -> Optional[str]:
        if gate.frame_age_s is not None and gate.frame_age_s > self.max_frame_age_s:
            return f"frame age {1000 * gate.frame_age_s:.0f} ms > {1000 * self.max_frame_age_s:.0f} ms"
        return None

    def _set(self, state: str, reason: str) -> None:
        self.events.append({"event": "control", "from": self.state, "to": state, "reason": reason})
        self.state = state
        self.hold_reason = reason if state in (HOLD_STALE, HOLD_TRACKING) else None

    def drain_events(self) -> List[dict]:
        events, self.events = self.events, []
        return events
