"""The real loop's side of the sim monitor (vision/run.sh --sim-monitor).

SimMonitorClient starts worker.py as a child process with the same Python and sends it every
policy tick (it registers on the session's tick listeners; a pipe write per tick, no simulation
in the real loop). The worker syncs at the configured rate and sends a result when its rollouts
are done. poll(), called by the tracking loop before FoundationPose, takes the new results: each
is written to <save-path>/sim_monitor.jsonl (the full result: sync state, per-instance outcomes,
timing) and as a short "sim_monitor" event to the policy log, and the newest is drawn in a strip
under the policy's. Display and logging only: nothing here touches the arm.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import SimMonitorConfig
from .worker import read_frame, write_frame

REPO = Path(__file__).resolve().parents[2]
LOG_FILE = "sim_monitor.jsonl"
STRIP_LINE = 18
GREEN, YELLOW, RED, GRAY = (0, 255, 0), (255, 220, 0), (255, 60, 60), (160, 160, 160)
ROBOT_KEYS = ("arm_q_rad", "arm_qd_rad_s", "gripper_q_m", "gripper_qd_m_s")
RECORD_KEYS = ("frame_number", "episode", "option", "phase", "step", "goal", "object_pose_corrected", "trust",
               "gripper_target", "sent")


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return str(value)


def compact_record(record: dict, tick_at: float) -> dict:
    """What the worker needs from a policy tick record."""
    out = {k: record.get(k) for k in RECORD_KEYS}
    robot = record.get("robot")
    out["robot"] = None if robot is None else {k: robot.get(k) for k in ROBOT_KEYS}
    out["tick_at"] = tick_at
    return out


class SimMonitorClient:
    def __init__(self, cfg: SimMonitorConfig, arm_config: Optional[Path], grasp_config: Optional[Path],
                 save_path: Optional[Path], policy_log=None, log_path: Optional[Path] = None):
        """Results are logged to log_path, else save_path/sim_monitor.jsonl, else nowhere."""
        self.cfg, self.policy_log = cfg, policy_log
        self.log_path = log_path or (None if save_path is None else Path(save_path) / LOG_FILE)
        self._log = None if self.log_path is None else open(self.log_path, "a")
        self.ready: Optional[dict] = None
        self.error: Optional[str] = None
        self.last: Optional[dict] = None
        self.results = 0
        self._closing = False
        self._last_printed_skip = object()
        self._inbox: "queue.Queue[dict]" = queue.Queue()
        self._lock = threading.Lock()
        cmd = [sys.executable, "-m", "manipulation.sim_monitor.worker", "--config", str(cfg.path),
               "--rate-hz", repr(cfg.rate_hz)]
        if arm_config is not None:
            cmd += ["--arm-config", str(arm_config)]
        if grasp_config is not None:
            cmd += ["--grasp-config", str(grasp_config)]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
        self._write_log({"event": "start", "command": cmd, "config": cfg.describe()})
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(REPO), env=env,
                                     bufsize=0)
        self._reader = threading.Thread(target=self._read, name="sim-monitor-client", daemon=True)
        self._reader.start()
        print(f"[sim monitor] started worker pid {self.proc.pid} ({cfg.instances} instances on {cfg.workers} "
              f"workers, {cfg.rate_hz:g} Hz); log {self.log_path}")

    # ----- worker I/O ----------------------------------------------------------------------

    def _read(self) -> None:
        while True:
            try:
                msg = read_frame(self.proc.stdout)
            except Exception as error:  # a broken stream ends the reader, not the loop
                msg = {"type": "error", "message": f"reading the worker: {error!r}"}
                self._inbox.put(msg)
                return
            if msg is None:
                code = self.proc.poll()
                self._inbox.put({"type": "exited", "returncode": code})
                return
            self._inbox.put(msg)

    def _send(self, msg: dict) -> None:
        if self.error is not None or self.proc.poll() is not None:
            return
        try:
            with self._lock:
                write_frame(self.proc.stdin, msg)
        except (BrokenPipeError, OSError) as error:
            self.error = f"worker pipe closed ({error})"

    def on_tick(self, record: dict, tick_at: float) -> None:
        """A PolicySession tick listener."""
        self._send({"type": "tick", "record": compact_record(record, tick_at)})

    # ----- results -------------------------------------------------------------------------

    def poll(self) -> Optional[dict]:
        """Take the worker's new messages; returns the newest result, if any came in."""
        newest = None
        while True:
            try:
                msg = self._inbox.get_nowait()
            except queue.Empty:
                return newest
            kind = msg.get("type")
            received_at = time.monotonic()
            if kind == "ready":
                self.ready = msg
                print(f"[sim monitor] ready in {msg['startup_s']:.1f} s: {msg['object']}, checkpoint "
                      f"{msg['checkpoint']}")
                self._write_log({"event": "ready", **msg})
            elif kind == "exited" and self._closing:
                self._write_log({"event": "exited", **msg})
            elif kind in ("error", "exited"):
                text = msg.get("message") or f"worker exited (code {msg.get('returncode')})"
                if self.error is None:
                    self.error = text
                print(f"[sim monitor] {text}")
                if msg.get("traceback"):
                    print(msg["traceback"])
                self._write_log({"event": kind, **msg})
            elif kind == "result":
                msg["received_at"] = received_at
                msg["age_s"] = received_at - msg["tick_at"]
                self.last, newest = msg, msg
                self.results += 1
                self._write_log({"event": "result", **msg})
                summary = {k: msg.get(k) for k in ("episode", "step", "frame_number", "skip", "n", "n_success",
                                                   "success_rate", "horizon_s", "compute_s", "age_s")}
                if self.policy_log is not None:
                    self.policy_log.event("sim_monitor", **summary)
                self._print(msg)

    def _print(self, msg: dict) -> None:
        if msg.get("skip"):
            if msg["skip"] != self._last_printed_skip:
                print(f"[sim monitor] ep {msg.get('episode')} step {msg.get('step')}: skipped ({msg['skip']})")
            self._last_printed_skip = msg["skip"]
            return
        self._last_printed_skip = None
        print(f"[sim monitor] {self.describe(msg)}")

    @staticmethod
    def describe(msg: dict) -> str:
        if msg.get("skip"):
            return f"ep {msg.get('episode')} step {msg.get('step')}: skipped ({msg['skip']})"
        t = msg.get("median_time_to_success_s")
        when = f", median {t:.1f} s" if t is not None else ""
        return (f"ep {msg.get('episode')} step {msg.get('step')}: predicted success {100 * msg['success_rate']:.0f}% "
                f"({msg['n_success']}/{msg['n']}) within {msg['horizon_s']:.1f} s{when} | "
                f"compute {msg['compute_s']:.2f} s")

    def draw_strip(self, width: int) -> np.ndarray:
        import cv2  # only the vision env draws

        head = f"SIM MONITOR {self.cfg.rate_hz:g} Hz, {self.cfg.instances} instances"
        if self.error is not None:
            line, color = f"{head} | ERROR: {self.error}", RED
        elif self.ready is None:
            line, color = f"{head} | starting...", GRAY
        elif self.last is None:
            line, color = f"{head} | waiting for the first grasp tick", GRAY
        else:
            msg = self.last
            age = time.monotonic() - msg["tick_at"]
            line = f"{head} | {self.describe(msg)} | state {age:.1f} s old"
            if msg.get("skip"):
                color = GRAY
            else:
                rate = msg["success_rate"]
                color = GREEN if rate >= 0.8 else YELLOW if rate >= 0.5 else RED
        # Wrapped at the " | " separators to the window width (a part longer than a line stays whole).
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.45
        fits = lambda text: cv2.getTextSize(text, font, scale, 1)[0][0] <= width - 16
        lines = []
        for part in line.split(" | "):
            if lines and fits(f"{lines[-1]} | {part}"):
                lines[-1] = f"{lines[-1]} | {part}"
            else:
                lines.append(part)
        strip = np.full((8 + STRIP_LINE * len(lines), width, 3), 20, dtype=np.uint8)
        for i, text in enumerate(lines):
            cv2.putText(strip, text, (8, 18 + STRIP_LINE * i), font, scale, color, 1, cv2.LINE_AA)
        return strip

    # ----- lifecycle -----------------------------------------------------------------------

    def _write_log(self, record: dict) -> None:
        if self._log is None or self._log.closed:
            return
        self._log.write(json.dumps({"t": time.time(), "mono": time.monotonic(), **record}, default=_jsonable) + "\n")
        self._log.flush()

    def close(self) -> None:
        self._closing = True
        self._send({"type": "stop"})
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.poll()
        self._write_log({"event": "stop", "results": self.results})
        if self._log is not None:
            self._log.close()
        print(f"[sim monitor] stopped after {self.results} results")


def start_for_session(session, save_path: Optional[Path], config: Optional[Path] = None,
                      rate_hz: Optional[float] = None) -> SimMonitorClient:
    """A client for a running PolicySession, registered on its ticks."""
    cfg = SimMonitorConfig.load(config, rate_hz=rate_hz)
    client = SimMonitorClient(cfg, session.cfg.path, session.grasp.path, save_path, policy_log=session.log)
    session.tick_listeners.append(client.on_tick)
    return client
