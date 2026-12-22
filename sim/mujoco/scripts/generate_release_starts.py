"""Generate the start states a release task trains from.

  python scripts/generate_release_starts.py \\
      --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \\
      --task configs/release/tasks/tape/release_tape.yaml \\
      --grasp-checkpoint logs/rsl_rl/<experiment>/<run>/model_N.pt \\
      [--grasp-task TASK.yaml] [--num-rows N] [--num-envs N] [--debug]

Needs cuRobo V2 on an NVIDIA GPU (docs/grasp_planning.md). The trained grasp policy picks the
object up in the complete scene, the planner carries it to a perturbed transport goal, and the
simulated state is saved (tabletop_sim/planning/release_starts.py). The dataset goes to the task's
start.dataset. The grasp task defaults to the one saved with the checkpoint. An interrupted run
continues when started again with the same settings.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from tabletop_sim.planning.config import DEFAULT_PLANNING, load_planning_config
from tabletop_sim.planning.discovery import format_table
from tabletop_sim.planning.release_starts import StartGenerator, load_policy
from tabletop_sim.scene.config import ConfigError, grasp_configs_from_dicts, load_scene_config, load_task_config, read_config
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.scene.validation import validate_layout
from tabletop_sim.tasks.release import starts


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--scene", type=Path, required=True)
  p.add_argument("--task", type=Path, required=True, help="the release task")
  p.add_argument("--grasp-checkpoint", type=Path, required=True)
  p.add_argument("--grasp-task", type=Path, help="default: params/task.json of the checkpoint's run")
  p.add_argument("--planning", type=Path, default=DEFAULT_PLANNING)
  p.add_argument("--output", type=Path, help="default: the task's start.dataset")
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--num-rows", type=int)
  p.add_argument("--num-envs", type=int)
  p.add_argument("--max-waves", type=int)
  p.add_argument("--batch-size", type=int, help="overrides planner.batch_size (GPU memory)")
  p.add_argument("--seed", type=int)
  p.add_argument("--debug", action="store_true", help="a small dataset: 256 rows from 64 envs")
  p.add_argument("--restart", action="store_true", help="discard the unfinished run")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  scene = load_scene_config(args.scene)
  release = load_release_task_config(args.task)
  output = (args.output or release.start.dataset).resolve()
  params = args.grasp_checkpoint.resolve().parent / "params"
  if args.grasp_task is not None:
    grasp_task = load_task_config(args.grasp_task)
  elif (params / "task.json").is_file() and (params / "scene.json").is_file():
    trained, grasp_task = grasp_configs_from_dicts(
      read_config(params / "scene.json"), read_config(params / "task.json"), args.scene.resolve().parent
    )
    if trained.manipulated_object != scene.manipulated_object or trained.robot != scene.robot:
      raise ConfigError(
        f"the policy was trained on {trained.manipulated_object!r} with robot {trained.robot}; "
        f"{args.scene} has {scene.manipulated_object!r} and {scene.robot}"
      )
  else:
    raise ConfigError(f"{params} has no task.json and scene.json: give --grasp-task")
  sizes = release.domain_randomization.object_size_variants
  validate_layout(scene, max(sizes.scales) if sizes.enabled else 1.0)
  cfg = load_planning_config(args.planning)
  if args.debug:
    cfg = cfg.with_overrides({"release_start_generation.num_rows": 256, "release_start_generation.num_envs": 64})
  cfg = cfg.with_overrides({
    "release_start_generation.num_rows": args.num_rows, "release_start_generation.num_envs": args.num_envs,
    "release_start_generation.max_waves": args.max_waves, "planner.batch_size": args.batch_size, "seed": args.seed,
  })  # fmt: skip
  if sizes.enabled and cfg.release_start_generation.num_envs < len(sizes.scales):
    raise ConfigError(f"--num-envs must be at least {len(sizes.scales)}, one per object size of the release task")
  parts = output.with_suffix(".parts")
  if args.restart and parts.is_dir():
    shutil.rmtree(parts)
  source = {
    "grasp_checkpoint": args.grasp_checkpoint.as_posix(), "grasp_checkpoint_sha256": starts.file_sha256(args.grasp_checkpoint),
    "action": str(grasp_task.action), "timing": str(grasp_task.timing),
  }  # fmt: skip
  make = StartGenerator(
    scene, grasp_task, release, cfg, output, args.device, lambda sim: load_policy(sim, args.grasp_checkpoint), source,
    log=lambda m: print(m, flush=True),
  )
  try:
    summary = make.run()
  finally:
    make.close()
  print("\n" + format_table(summary["ends"]))
  print("\n" + format_table({k: f"{v:.0f} s" for k, v in summary["seconds"].items()}))
  if not summary["complete"]:
    sys.exit(f"\nNo dataset written: {summary['problem']}. The waves so far are in {parts}")
  shutil.rmtree(parts)
  print(f"\n{summary['rows']} start states: {output}")


if __name__ == "__main__":
  main()
