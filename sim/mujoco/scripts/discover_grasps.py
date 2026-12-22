"""Find the most reliable grasp of a scene's manipulated object for a downstream release task.

  python scripts/discover_grasps.py \\
      --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \\
      --grasp-task configs/grasp/tasks/tape/grasp_tape_10hz.yaml \\
      --release-task configs/release/tasks/tape/release_tape.yaml \\
      --output results/tape_hang [--num-envs 1024] [--candidates N] [--debug]

Needs cuRobo V2 on an NVIDIA GPU (docs/grasp_planning.md). Samples grasps from the mesh, plans and
simulates them, tests the working ones under noise, randomization and shaking, and writes to
--output: best_grasp.yaml (a grasp task's grasp_compatibility.target_file), ranked_grasps.json,
trial_results.npz, summary.json, resolved_configs/ and visualizations/ (scripts/visualize_grasps.py
renders them). An interrupted run continues when started again with the same settings.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from tabletop_sim.planning.config import DEFAULT_PLANNING, load_planning_config
from tabletop_sim.planning.discovery import Discovery, format_table
from tabletop_sim.scene.config import load_grasp_configs
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.scene.validation import validate_layout

OWN_FILES = ("best_grasp.yaml", "ranked_grasps.json", "trial_results.npz", "summary.json")
OWN_FOLDERS = ("stages", "resolved_configs", "visualizations")
DEBUG = {
  "grasp_sampling.num_candidates": 2000,
  "robustness.perception_trials": 4,
  "robustness.workspace_trials": 6,
  "robustness.combined_trials": 8,
  "robustness.max_candidates": 8,
  "robustness.finalists": 2,
  "robustness.finalist_trials": 8,
  "robustness.disturbance.trials": 4,
}


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--scene", type=Path, required=True)
  p.add_argument("--grasp-task", type=Path, required=True)
  p.add_argument("--release-task", type=Path, required=True)
  p.add_argument("--planning", type=Path, default=DEFAULT_PLANNING)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--num-envs", type=int, help="simulated together (default 1024; 64 with --debug)")
  p.add_argument("--candidates", type=int, help="overrides grasp_sampling.num_candidates")
  p.add_argument("--batch-size", type=int, help="overrides planner.batch_size (GPU memory)")
  p.add_argument("--seed", type=int)
  p.add_argument("--debug", action="store_true", help="a small run: few candidates and trials")
  p.add_argument("--restart", action="store_true", help="discard what --output holds of an earlier run")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  scene, task = load_grasp_configs(args.scene, args.grasp_task)
  release = load_release_task_config(args.release_task)
  sizes = task.domain_randomization.object_size_variants
  validate_layout(scene, max(sizes.scales) if sizes.enabled else 1.0)
  cfg = load_planning_config(args.planning)
  if args.debug:
    cfg = cfg.with_overrides(DEBUG)
  cfg = cfg.with_overrides({
    "grasp_sampling.num_candidates": args.candidates, "planner.batch_size": args.batch_size, "seed": args.seed,
  })  # fmt: skip
  if args.restart:
    for name in OWN_FILES:
      (args.output / name).unlink(missing_ok=True)
    for name in OWN_FOLDERS:
      if (args.output / name).is_dir():
        shutil.rmtree(args.output / name)
  num_envs = args.num_envs or (64 if args.debug else 1024)
  search = Discovery(
    scene, task, release, cfg, args.output, args.device, num_envs, log=lambda m: print(m, flush=True),
    files={"scene": args.scene, "grasp_task": args.grasp_task, "release_task": args.release_task},
  )  # fmt: skip
  try:
    summary = search.run()
  finally:
    search.close()
  print("\n" + format_table(summary["funnel"]))
  if summary["nominal_failures"]:
    print("\nNominal failures\n" + format_table(summary["nominal_failures"]))
  print("\nThroughput\n" + format_table({
    k: f"{v['count']} in {v['seconds']:.0f} s ({v['count'] / max(v['seconds'], 1e-9):.1f}/s)"
    for k, v in summary["timing"].items()
  }))  # fmt: skip
  if summary["status"] != "selected":
    sys.exit(f"\nNo grasp selected: {summary['status']}")
  print(f"\nSelected grasp: {args.output / 'best_grasp.yaml'}")


if __name__ == "__main__":
  main()
