"""The sim monitor process: started by client.py with the session's Python (vision env).

  python -m manipulation.sim_monitor.worker [--config C] [--arm-config A] [--grasp-config G] [--rate-hz R]

Protocol on stdin / stdout: length-prefixed pickles (4-byte big-endian length, then the pickle).
In: {"type": "tick", "record": {...}} for every real tick, {"type": "stop"}. Out: {"type": "ready"},
{"type": "error"} and one {"type": "result"} per sync. Anything printed goes to stderr (the
session's terminal), so the protocol's stdout stays clean.

A reader thread feeds every tick to the TickTracker (gripper move state, held) and keeps the
newest sync state. The main thread syncs at most rate_hz times per second: it takes the newest
state, runs one rollout per instance on a fork Pool of `workers` processes, and sends the result
as soon as it is done. A state that cannot be simulated (not in the grasp option, object held)
gives a result with "skip" set and no rollouts.
"""

from __future__ import annotations

import argparse
import os
import pickle
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

_HEADER = struct.Struct(">I")
_INSTANCES = []
_ACTOR = None
_META = None


def write_frame(stream, obj) -> None:
    """One message; loops because an unbuffered pipe may take part of it per write."""
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    data = memoryview(_HEADER.pack(len(payload)) + payload)
    while data:
        n = stream.write(data)
        data = data[n if n is not None else len(data):]
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    chunks, left = [], n
    while left:
        chunk = stream.read(left)
        if not chunk:
            break
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def read_frame(stream):
    """The next message, or None at end of stream."""
    header = _read_exact(stream, _HEADER.size)
    if len(header) < _HEADER.size:
        return None
    (n,) = _HEADER.unpack(header)
    data = _read_exact(stream, n)
    if len(data) < n:
        return None
    return pickle.loads(data)


def _job(args):
    """One instance's sync and rollout (runs in a pool worker)."""
    i, state, xy, seed, horizon, table_fix = args
    inst = _INSTANCES[i]
    rng = np.random.default_rng(seed)
    placed = inst.sync(state, xy, rng, table_fix)
    out = inst.rollout(_ACTOR, horizon, _META["lift_threshold"], _META["success_ticks"])
    return {"instance": i, "xy_offset_m": list(map(float, xy)), **placed, **out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--arm-config", type=Path, default=None)
    ap.add_argument("--grasp-config", type=Path, default=None)
    ap.add_argument("--rate-hz", type=float, default=None)
    args = ap.parse_args()
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                       # prints (here and in the pool) go to stderr
    proto_in = sys.stdin.buffer
    out_lock = threading.Lock()

    def send(obj):
        with out_lock:
            write_frame(proto_out, obj)

    global _ACTOR, _META
    try:
        import multiprocessing as mp

        from .config import SimMonitorConfig, model_dir
        from .rollout import MonitorModel, TickTracker

        started = time.monotonic()
        cfg = SimMonitorConfig.load(args.config, rate_hz=args.rate_hz)
        from ..policy.config import ArmConfig
        from ..policy.options.grasp.config import GraspConfig

        object_name = GraspConfig.load(ArmConfig.load(args.arm_config), args.grasp_config).object_name
        mm = MonitorModel(model_dir(cfg, object_name), args.arm_config, args.grasp_config)
        _ACTOR, _META = mm.actor, mm.meta
        _INSTANCES.extend(mm.instance(cfg.dr_difficulty) for _ in range(cfg.instances))
        tracker = TickTracker(mm, cfg.held_finger_distance_m)
        pool = mp.get_context("fork").Pool(cfg.workers)   # before any thread starts
    except Exception as error:
        send({"type": "error", "message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        return 1
    hz = _META["control_hz"]
    horizon_cap = int(round(cfg.horizon_s * hz))
    send({"type": "ready", "startup_s": time.monotonic() - started, "config": cfg.describe(),
          "object": object_name, "checkpoint": _META["checkpoint"], "export": str(mm.dir),
          "control_hz": hz, "pid": os.getpid()})

    cond = threading.Condition()
    shared = {"state": None, "seq": 0, "stop": False}

    def reader():
        while True:
            msg = read_frame(proto_in)
            if msg is None or msg.get("type") == "stop":
                break
            if msg.get("type") == "tick":
                try:
                    state = tracker.feed(msg["record"])
                except Exception as error:
                    send({"type": "error", "message": f"tick: {type(error).__name__}: {error}",
                          "traceback": traceback.format_exc()})
                    continue
                with cond:
                    shared["state"], shared["seq"] = state, shared["seq"] + 1
                    cond.notify()
        with cond:
            shared["stop"] = True
            cond.notify()

    threading.Thread(target=reader, name="sim-monitor-reader", daemon=True).start()
    rng = np.random.default_rng()
    period, next_at, last_seq = 1.0 / cfg.rate_hz, 0.0, 0
    try:
        while True:
            with cond:
                while not shared["stop"] and (shared["seq"] == last_seq or time.monotonic() < next_at):
                    cond.wait(timeout=max(0.005, min(0.05, next_at - time.monotonic())))
                if shared["stop"]:
                    break
                state, last_seq = shared["state"], shared["seq"]
            started_at = time.monotonic()
            next_at = started_at + period
            result = {"type": "result", **{k: state.get(k) for k in
                      ("episode", "option", "step", "frame_number", "tick_at", "trust", "skip", "finger_distance_m")},
                      "started_at": started_at}
            if state["skip"] is None:
                horizon = max(1, min(state["steps_left"], horizon_cap))
                xy = rng.uniform(-cfg.xy_jitter_m, cfg.xy_jitter_m, (cfg.instances, 2))
                seeds = rng.integers(0, 2 ** 62, cfg.instances)
                jobs = [(i, state, xy[i], int(seeds[i]), horizon, cfg.table_fix) for i in range(cfg.instances)]
                runs = pool.map(_job, jobs, chunksize=1)
                ok = [r["success"] for r in runs]
                steps_ok = [r["steps"] for r in runs if r["success"]]
                result.update(
                    n=len(runs), n_success=int(sum(ok)), success_rate=float(np.mean(ok)),
                    horizon_steps=horizon, horizon_s=horizon / hz, steps_left=state["steps_left"],
                    median_time_to_success_s=float(np.median(steps_ok)) / hz if steps_ok else None,
                    table_overlap_m=max(r["table_overlap_m"] for r in runs),
                    instances=runs,
                    synced={k: state[k] for k in ("arm_q", "gripper_q", "object_pose", "goal", "fresh", "g_target",
                                                  "g_start", "g_sub")})
            result["finished_at"] = time.monotonic()
            result["compute_s"] = result["finished_at"] - started_at
            send(result)
    finally:
        pool.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
