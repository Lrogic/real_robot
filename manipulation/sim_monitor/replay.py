"""Feed a saved run's policy ticks through the sim monitor (client and worker) without the arm.

  python -m manipulation.sim_monitor.replay RUN_DIR [--episodes 7 8] [--speed 1] [--grasp-config ...]
      [--config ...] [--rate-hz R] [--out FILE]

Runs in the vision env (or wxai_mjlab), from real_robot/. The tick records of RUN_DIR/policy_log.jsonl
(--manipulation-logging) are sent to a SimMonitorClient at their logged spacing divided by --speed;
their tick times keep the logged spacing (the gripper move state depends on it). Results are polled
as the real loop polls them, printed, and written to --out (default RUN_DIR/sim_monitor_replay.jsonl).
The run must have used the grasp checkpoint the export was made for.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .client import SimMonitorClient
from .config import SimMonitorConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--episodes", type=int, nargs="*", default=None, help="default: every episode")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--rate-hz", type=float, default=None)
    ap.add_argument("--manipulation-config", type=Path, default=None)
    ap.add_argument("--grasp-config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rows = [json.loads(line) for line in (args.run / "policy_log.jsonl").open()]
    ticks = [r for r in rows if r.get("event") is None and "tick" in r
             and (args.episodes is None or r.get("episode") in args.episodes)]
    if not ticks:
        raise SystemExit(f"no ticks for episodes {args.episodes} in {args.run}")
    cfg = SimMonitorConfig.load(args.config, rate_hz=args.rate_hz)
    out = args.out or args.run / "sim_monitor_replay.jsonl"
    if out.exists():
        out.unlink()
    client = SimMonitorClient(cfg, args.manipulation_config, args.grasp_config, None, log_path=out)
    try:
        while client.ready is None and client.error is None:
            client.poll()
            time.sleep(0.05)
        if client.error is not None:
            return 1
        t0_log, t0 = ticks[0]["mono"], time.monotonic()
        for rec in ticks:
            due = t0 + (rec["mono"] - t0_log) / args.speed
            while time.monotonic() < due:
                client.poll()
                time.sleep(0.002)
            client.on_tick(rec, t0 + (rec["mono"] - t0_log))
        end = time.monotonic() + 1.0 / cfg.rate_hz + 3.0
        while time.monotonic() < end:     # the last sync
            client.poll()
            time.sleep(0.02)
    finally:
        client.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
