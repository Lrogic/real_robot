"""Why do planned transports touch the scene? Carries the object to the transport goal many times and
says for every collision what touched what, how hard, how deep, and whether the plan already touched.

  python scripts/check_transport.py --output results/check_transport --variant now
  python scripts/check_transport.py --output results/check_transport --variant fingers
  python scripts/check_transport.py --output results/check_transport --variant fingers_arm
  python scripts/check_transport.py --output results/check_transport --variant fingers_slow
  python scripts/check_transport.py --output results/check_transport --report

Variants: ``now`` (no clearance for the fingers), ``fingers`` (5 mm for them), ``fingers_arm`` (also
cuRobo's own spheres for the arm) and ``fingers_slow`` (as ``fingers``, at half the speed: does the arm
hit less when it lags its path less?). Every variant runs the same grasps, object placements and physics:
the grasps that worked in the discovery run --grasps, and the fixed grasp of the tests, --trials
random starts each. Distances are measured between MuJoCo's collision shapes (planning/contacts.py),
not the planner's spheres. Writes <variant>.json, and to <variant>/ a picture of each collision
(hits.png) and videos of up to --videos of them. Needs an NVIDIA GPU and cuRobo.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tabletop_sim.planning.attempt import GraspAttempts
from tabletop_sim.planning.config import DEFAULT_PLANNING, load_planning_config
from tabletop_sim.planning.contacts import CollisionReport, TracedExecutor, sentence
from tabletop_sim.planning.planner import make_planner
from tabletop_sim.planning.sim import PlanningSim
from tabletop_sim.planning.transport import OBJECT_HIT, ROBOT_HIT
from tabletop_sim.scene.config import ObjectSizeVariantsConfig, load_grasp_configs
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

VARIANTS = {
  "now": {"planner.finger_margin_m": 0.0, "planner.arm_spheres": "rule"},
  "fingers": {"planner.finger_margin_m": 0.005, "planner.arm_spheres": "rule"},
  "fingers_arm": {"planner.finger_margin_m": 0.005, "planner.arm_spheres": "curobo"},
  # The same motion at half the speed has a quarter of the acceleration and takes twice as long.
  "fingers_slow": {
    "planner.finger_margin_m": 0.005, "planner.arm_spheres": "rule",
    "planner.velocity_scale": 0.25, "planner.acceleration_scale": 0.125, "planner.max_motion_s": 20.0,
  },
}  # fmt: skip
TITLES = {"now": "A as now", "fingers": "B finger clearance", "fingers_arm": "C and cuRobo's arm spheres", "fingers_slow": "D as B, half speed"}
FIXED = ("fixed", [-0.0254, -0.01857, 0.01896, 0.80018, 0.16494, 0.33631, -0.4684], 0.046)
"""The grasp of tests/test_planning_sim.py (tape)."""


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--variant", choices=VARIANTS)
  p.add_argument("--report", action="store_true", help="compare the variants that have run")
  p.add_argument("--scene", type=Path, default=CONFIGS_DIR / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml")
  p.add_argument("--grasp-task", type=Path, default=CONFIGS_DIR / "grasp/tasks/tape/grasp_tape_10hz.yaml")
  p.add_argument("--release-task", type=Path, default=CONFIGS_DIR / "release/tasks/tape/release_tape.yaml")
  p.add_argument("--grasps", type=Path, help="folder of a discovery run")
  p.add_argument("--trials", type=int, default=12, help="random starts per grasp")
  p.add_argument("--videos", type=int, default=12)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  return p.parse_args()


def load_grasps(folder: Path | None) -> list[tuple[str, list[float], float]]:
  out = [FIXED]
  if folder is not None:
    for g in json.loads((folder / "ranked_grasps.json").read_text(encoding="utf-8")):
      if g["metrics"]["nominal_success"]:
        pose = [*g["target_position"], *g["target_quaternion"]]
        out.append((str(g["candidate_id"]), pose, g["initial_gripper_opening_m"]))
  return out


def sphere_cuts(planner, joints: torch.Tensor) -> dict[str, np.ndarray]:
  """Largest cut (mm) of a sphere of the fingers and of the object because it was too close to
  something at the start ``joints`` of a plan (``gripper_spheres``), per problem."""
  out: dict[str, np.ndarray] = {}
  rows = torch.arange(len(joints), device=planner.device)
  full, cut = planner.gripper_spheres(rows, None), planner.gripper_spheres(rows, joints)
  for name, s in full.items():
    kept = cut[name][..., 3].clamp_min(0)
    out[name] = ((s[..., 3].clamp_min(0) - kept).amax(-1) * 1e3).cpu().numpy()
  return out


def run(args: argparse.Namespace, make=make_planner) -> dict:
  scene, task = load_grasp_configs(args.scene, args.grasp_task)
  release = load_release_task_config(args.release_task)
  cfg = load_planning_config(DEFAULT_PLANNING).with_overrides(VARIANTS[args.variant])
  # One size, the one the shapes are measured with.
  dr = replace(task.domain_randomization, object_size_variants=ObjectSizeVariantsConfig(enabled=False))
  task = replace(task, domain_randomization=dr)
  grasps = load_grasps(args.grasps)
  n = len(grasps) * args.trials
  (args.output / f"{args.variant}.json").unlink(missing_ok=True)  # Never compare with an older run.
  t0 = time.perf_counter()
  planner = make(scene, cfg.planner, args.device)
  sim = PlanningSim(scene, task, n, args.device, args.seed, randomize=True)
  executor = TracedExecutor(sim, cfg.execution)
  print(f"ready after {time.perf_counter() - t0:.0f} s: {len(grasps)} grasps x {args.trials} starts", flush=True)

  which = torch.arange(n, device=sim.device) // args.trials
  start = torch.arange(n, device=sim.device) % args.trials
  trials = sim.sample_trials(n, args.seed, poses=True, perception=False)[start]
  poses = torch.tensor([g[1] for g in grasps], device=sim.device)[which]
  openings = torch.tensor([g[2] for g in grasps], device=sim.device)[which]

  # What the transport's plan started from (the approach and the lift come before it).
  cuts: dict[str, np.ndarray] = {}
  plan_to_object = planner.plan_to_object_pose

  def watched(joints, *rest, **kwargs):
    if planner.held_margin > 0:
      cuts.update(sphere_cuts(planner, joints))
    return plan_to_object(joints, *rest, **kwargs)

  planner.plan_to_object_pose = watched
  t0 = time.perf_counter()
  result = GraspAttempts(sim, planner, executor, cfg, release.goals).run(poses, openings, trials)
  print(f"simulated in {time.perf_counter() - t0:.0f} s", flush=True)

  t0 = time.perf_counter()
  found = CollisionReport(scene, executor)
  rows = []
  for e in range(n):
    if math.isnan(float(result.data["transport_planned"][e])):
      continue
    row = {
      "grasp": grasps[int(which[e])][0], "start": int(start[e]), "env": e,
      "stage": str(result.stage[e]), "reason": str(result.reason[e]),
      "planned": bool(result.data["transport_planned"][e]), "success": bool(result.success[e]),
    }  # fmt: skip
    if row["planned"]:
      row |= found.describe(executor.motions[-1], e)
      row["sphere_cut_mm"] = {name: float(v[e]) for name, v in cuts.items()}
    rows.append(row)
  print(f"measured {len(rows)} transports in {time.perf_counter() - t0:.0f} s", flush=True)
  out = {"variant": args.variant, "settings": VARIANTS[args.variant], "attempts": n, "transports": rows}
  args.output.mkdir(parents=True, exist_ok=True)
  (args.output / f"{args.variant}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
  hits = [(f"grasp_{r['grasp']}_start_{r['start']}", executor.motions[-1], r["env"], r["hit"]) for r in rows if "hit" in r]
  found.save(args.output / args.variant, hits, args.videos)
  planner.close()
  sim.close()
  return out


def outcome(row: dict | None) -> str:
  if row is None:
    return "not lifted"
  if row["success"]:
    return "arrived"
  if not row["planned"]:
    return f"no plan ({row['reason']})"
  return row["reason"] + (f" ({row['hit']['part']})" if "hit" in row else "")


def report(folder: Path) -> str:
  runs = {v: json.loads((folder / f"{v}.json").read_text(encoding="utf-8")) for v in VARIANTS if (folder / f"{v}.json").is_file()}
  if not runs:
    raise SystemExit(f"no results in {folder}")
  lines = [f"{'':44s}" + "".join(f"{TITLES[v]:>30s}" for v in runs)]

  def row(name: str, value) -> None:
    lines.append(f"{name:44s}" + "".join(f"{value(r):>30s}" for r in runs.values()))

  sent = lambda r: [t for t in r["transports"] if t["planned"]]  # noqa: E731
  share = lambda k, n: f"{k} ({k / n:.0%})" if n else "0"  # noqa: E731
  row("attempts", lambda r: str(r["attempts"]))
  row("lifted", lambda r: str(len(r["transports"])))
  row("transport planned", lambda r: share(len(sent(r)), len(r["transports"])))
  row("arrived, of the planned", lambda r: share(sum(t["success"] for t in sent(r)), len(sent(r))))
  row("failed: the robot touched", lambda r: share(sum(t["reason"] == ROBOT_HIT for t in sent(r)), len(sent(r))))
  row("failed: the object touched", lambda r: share(sum(t["reason"] == OBJECT_HIT for t in sent(r)), len(sent(r))))
  row("failed: anything else", lambda r: share(sum(not t["success"] and t["reason"] not in (ROBOT_HIT, OBJECT_HIT) for t in sent(r)), len(sent(r))))
  row("plans that touch by the real shapes", lambda r: share(sum(t["plan_closest"]["mm"] <= 0 for t in sent(r)), len(sent(r))))
  row("median closest distance of the plans (mm)", lambda r: f"{np.median([t['plan_closest']['mm'] for t in sent(r)]):.1f}" if sent(r) else "-")
  row("contacts where the plan already touched", lambda r: share(sum(t["hit"]["planned_touch"] for t in sent(r) if "hit" in t), sum("hit" in t for t in sent(r))))
  row("furthest off the plan, median and worst (mm)", lambda r: "{:.1f}, {:.1f}".format(*np.percentile([t["off_path_mm"] for t in sent(r)], [50, 100])) if sent(r) else "-")
  row("transports with a sphere cut at the start", lambda r: str(sum(max(t["sphere_cut_mm"].values(), default=0) > 0.1 for t in sent(r))))
  for v, r in runs.items():
    hits = [t for t in sent(r) if "hit" in t]
    lines += ["", f"{TITLES[v]}: {len(hits)} contacts above the limit"]
    pairs = Counter((t["hit"]["part"], t["hit"]["obstacle"]) for t in hits)
    lines += [f"  {k:3d} x {part} on {what}" for (part, what), k in pairs.most_common()]
    lines += [f"  grasp {t['grasp']} start {t['start']}: {sentence(t['hit'])}" for t in hits]
  if len(runs) > 1:
    first, *others = runs
    at = {v: {(t["grasp"], t["start"]): t for t in r["transports"]} for v, r in runs.items()}
    lines += ["", f"The same starts that hit something in '{TITLES[first]}'"]
    for key, t in at[first].items():
      if "hit" in t:
        lines.append(f"  grasp {key[0]} start {key[1]}: {outcome(t)} -> " + " -> ".join(outcome(at[v].get(key)) for v in others))
  return "\n".join(lines)


def main() -> None:
  args = parse_args()
  if args.variant is None and not args.report:
    raise SystemExit("give --variant or --report")
  if args.variant is not None:
    run(args)
  if args.report:
    text = report(args.output)
    (args.output / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
  main()
