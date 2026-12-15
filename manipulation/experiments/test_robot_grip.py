"""Open and close the manipulator's gripper from the keyboard exactly as the deployed policy does.

The arm stays in gravity compensation (guide it by hand); only the gripper is in position mode.
Each open/close is the policy's command: manipulation.policy.arm.PolicyArm.set_gripper, one
non-blocking set_gripper_position sent once per change, over control.gripper_goal_time_s, to
embodiment.gripper_open / gripper_closed kept control.gripper_limit_margin_m inside the driver's
gripper limits. The values are read from manipulation/policy/config.yaml, so this follows the
deployment. The policy sets no gripper gains or effort limits, so the squeeze is the driver's
position-mode default, as in deployment. Use it to see whether a fragile object survives the grip.

Keys (in this terminal):
  space  toggle open / close
  o / c  open / close
  k      kill: gripper back to gravity compensation (limp), no more commands
  q      quit (the gripper goes limp, then you are asked to support the arm before it idles)

The status line shows the gripper position (driver coordinate, half the jaw gap), the jaw gap,
velocity, effort and the peak closing effort since the last command.

Dry run unless --execute: prints the settings and exits without connecting.

Launch from the fp_robot environment:

  conda activate fp_robot
  python real_robot/manipulation/experiments/test_robot_grip.py --execute
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
import tty
from pathlib import Path

import yaml

REAL_ROBOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REAL_ROBOT))
sys.path.insert(0, str(REAL_ROBOT / "vision"))

from manipulation.policy.arm import PolicyArm  # noqa: E402
from manipulation.policy.robot_state import resolve_robot_identity  # noqa: E402

POLICY_CONFIG = REAL_ROBOT / "manipulation" / "policy" / "config.yaml"
STATUS_PERIOD_S = 0.1


def load_settings(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    control, emb = cfg["control"], cfg["embodiment"]
    return {
        "robot": cfg.get("robot") or {},
        "gripper_open": float(emb["gripper_open"]),
        "gripper_closed": float(emb["gripper_closed"]),
        "goal_time_s": float(control.get("gripper_goal_time_s", 0.5)),
        "limit_margin_m": float(control.get("gripper_limit_margin_m", 0.002)),
    }


def gripper_to_position_mode(arm: PolicyArm, goal_time_s: float) -> float:
    """Gripper to position mode holding where it is; the arm stays in gravity compensation."""
    import trossen_arm

    with arm.lock:
        q = float(arm.driver.get_gripper_position())
        arm.driver.set_gripper_mode(trossen_arm.Mode.position)
        arm.driver.set_gripper_position(arm._gripper_goal(q), goal_time_s, False)
        arm.position_mode = True  # lets PolicyArm.set_gripper send; nothing here sends arm goals
        arm.gripper_target = None
    return q


def read_gripper(arm: PolicyArm) -> tuple[float, float, float]:
    with arm.lock:
        d = arm.driver
        return float(d.get_gripper_position()), float(d.get_gripper_velocity()), float(d.get_gripper_effort())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="connect and command the gripper")
    ap.add_argument("--config", type=Path, default=POLICY_CONFIG, help="policy config to take the gripper settings from")
    args = ap.parse_args()

    s = load_settings(args.config)
    identity = resolve_robot_identity(s["robot"], {})
    print(f"Policy config: {args.config}")
    print(f"Manipulator: {identity['ip']} ({identity['model']}, {identity['end_effector']})")
    print(f"Gripper (as deployed): open {s['gripper_open']:.4f} m, closed {s['gripper_closed']:.4f} m, "
          f"goal time {s['goal_time_s']:.2f} s, kept {s['limit_margin_m'] * 1000:.1f} mm inside the driver limits; "
          "position mode, driver default gains")
    if not args.execute:
        print("Dry run: pass --execute to connect.")
        return

    with PolicyArm(identity, s["limit_margin_m"]) as arm:
        lo, hi = arm.gripper_range
        print(f"Driver gripper command range: [{lo:.4f}, {hi:.4f}] m -> close sends "
              f"{arm._gripper_goal(s['gripper_closed']):.4f}, open sends {arm._gripper_goal(s['gripper_open']):.4f}")
        q0 = gripper_to_position_mode(arm, s["goal_time_s"])
        is_open = q0 > 0.5 * (s["gripper_open"] + s["gripper_closed"])
        print(f"Gripper in position mode at {q0 * 1000:.1f} mm; arm in gravity compensation.")
        print("space toggle | o open | c close | k kill (limp) | q quit\n")

        peak_close_n = 0.0
        last_cmd = "none"
        t_cmd = None
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            next_status = 0.0
            while True:
                if select.select([sys.stdin], [], [], 0.02)[0]:
                    key = sys.stdin.read(1).lower()
                    want = None
                    if key == " ":
                        want = not is_open
                    elif key == "o":
                        want = True
                    elif key == "c":
                        want = False
                    elif key == "k":
                        arm.kill("k pressed")
                        break
                    elif key == "q":
                        break
                    if want is not None and not arm.killed:
                        target = s["gripper_open"] if want else s["gripper_closed"]
                        sent = arm.set_gripper(target, s["goal_time_s"])
                        is_open = want
                        if sent:
                            last_cmd = "OPEN" if want else "CLOSE"
                            peak_close_n, t_cmd = 0.0, time.monotonic()
                            print(f"\n{last_cmd} sent: target {arm._gripper_goal(target):.4f} m "
                                  f"over {s['goal_time_s']:.2f} s")
                now = time.monotonic()
                if now >= next_status:
                    next_status = now + STATUS_PERIOD_S
                    q, qd, eff = read_gripper(arm)
                    peak_close_n = max(peak_close_n, -eff)  # closing effort is negative
                    since = f"{now - t_cmd:5.1f} s" if t_cmd is not None else "   - "
                    sys.stdout.write(f"\r[{last_cmd:5s} {since}] pos {q * 1000:6.2f} mm  gap {2 * q * 1000:6.2f} mm  "
                                     f"vel {qd * 1000:+7.1f} mm/s  effort {eff:+7.2f} N  "
                                     f"peak close {peak_close_n:6.2f} N   ")
                    sys.stdout.flush()
        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            print()
        # PolicyArm.__exit__: gripper and arm to gravity compensation, then the support prompt and idle.


if __name__ == "__main__":
    main()
