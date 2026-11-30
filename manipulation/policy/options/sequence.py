"""Runs a list of options one at a time (--manipulation grasp: [grasp]; sequence: [grasp,
transport, release, hold]).

  idle     -> arm()                      -> armed (the episode key, at the ready pose)
  armed    -> the first option starts    -> active (its start condition holds on a tick)
  active   -> SUCCESS, another follows   -> pending
  pending  -> the next option starts     -> active: on the next tick on its own, or with
              --sequence-safe on the ready key (start_pending)
  active   -> FAILURE, or the last SUCCESS; any phase -> end() -> idle

Only an active option ticks. The session turns the outcomes into controller transitions
(Controller.option_done / finish). Events: episode_armed, episode_start (the first option
starts), option_start, option_end, episode_end / episode_cancelled.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .base import RUNNING, SUCCESS, Option, OptionStep, TickContext

IDLE, ARMED, ACTIVE, PENDING = "idle", "armed", "active", "pending"


class OptionSequence:
    def __init__(self, options: Sequence[Option], safe: bool = False):
        if not options:
            raise ValueError("a sequence needs at least one option")
        self.options: List[Option] = list(options)
        self.safe = safe
        self.phase = IDLE
        self.index = 0
        self.episode = 0
        self.waiting: Optional[str] = None     # why the armed / pending option has not started

    @property
    def names(self) -> List[str]:
        return [o.name for o in self.options]

    @property
    def active(self) -> Optional[Option]:
        return self.options[self.index] if self.phase == ACTIVE else None

    @property
    def current(self) -> Option:
        return self.options[self.index]

    def arm(self) -> dict:
        self.phase, self.index, self.waiting = ARMED, 0, None
        return {"event": "episode_armed", "episode": self.episode + 1, "options": self.names}

    def end(self, reason: str) -> List[dict]:
        if self.phase == IDLE:
            return []
        kind = "episode_cancelled" if self.phase == ARMED else "episode_end"
        event = {"event": kind, "episode": self.episode + (kind == "episode_cancelled"), "reason": reason,
                 "phase": self.phase, "option": self.current.name}
        if self.phase == ACTIVE:
            event["steps"] = getattr(self.current, "step", None)
        self.phase, self.waiting = IDLE, None
        return [event]

    def try_start(self, ctx: TickContext) -> Tuple[Optional[str], List[dict]]:
        """Start the armed or pending option; (why not, events)."""
        option = self.current
        problem = option.start(ctx)
        self.waiting = problem
        if problem is not None:
            return problem, []
        events = []
        if self.index == 0:
            self.episode += 1
            events.append({"event": "episode_start", "episode": self.episode, "frame_number": ctx.frame_number,
                           "trust": ctx.trust.value, "options": self.names})
        self.phase = ACTIVE
        # The start may have moved the symmetry reference (grasp picks against training).
        ctx.choice, ctx.reference = ctx.pose.correct(ctx.T_raw)
        events.append({"event": "option_start", "option": option.name, "index": self.index,
                       "episode": self.episode, "frame_number": ctx.frame_number, **option.start_info()})
        return None, events

    def tick(self, ctx: TickContext) -> Tuple[Optional[OptionStep], List[dict]]:
        events: List[dict] = []
        if self.phase == ARMED or (self.phase == PENDING and not self.safe):
            _, events = self.try_start(ctx)
        if self.phase != ACTIVE:
            return None, events
        option = self.current
        step = option.tick(ctx)
        if step.status != RUNNING:
            events.append({"event": "option_end", "option": option.name, "index": self.index,
                           "episode": self.episode, "status": step.status, "reason": step.reason,
                           "frame_number": ctx.frame_number})
            if step.status == SUCCESS and self.index + 1 < len(self.options):
                self.index += 1
                self.phase = PENDING
        return step, events

    def stepped(self, target) -> None:
        if self.phase == ACTIVE:
            self.current.stepped(target)
