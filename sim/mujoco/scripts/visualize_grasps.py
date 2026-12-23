"""Pictures and videos of a grasp discovery run, or of a release start dataset.

  python scripts/visualize_grasps.py RUN [collision] [candidates] [top] [failures] [videos]
  python scripts/visualize_grasps.py RUN replay --candidate ID [--test combined --trial 3]
  python scripts/visualize_grasps.py RUN starts --dataset data/release_starts/tape_wxai.pt [--seed 0]

RUN is discover_grasps.py's --output folder; the results go to RUN/visualizations. Without a list,
everything but replay and starts is made. Needs no GPU, except for replay: the final's trials were
recorded, any other trial is planned and simulated again with cuRobo.

  collision   the planner's geometry: convex parts of the objects (green), spheres of the robot
              (orange), the fingers (blue) and the carried object
  candidates  grasps sampled (grey), feasible with a plan (blue), and working (green)
  top         the arm at the best grasps
  failures    where the nominal attempts failed, one of each kind
  videos      the recorded attempts: the best ones shaken after the lift, one failure of each kind, and
              every trial of the final that the winner failed, as it happened there
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tabletop_sim.planning.config import PlanningConfig
from tabletop_sim.planning.geometry import object_parts, pack_spheres
from tabletop_sim.planning.recording import MODEL_FILE, TRIES, failed_tries, load_try
from tabletop_sim.planning.rendering import (
  BLUE, GREEN, GREY, ORANGE, SceneRenderer, label, montage, recording_video, save_image,
)  # fmt: skip
from tabletop_sim.planning.robot_model import compose, robot_model
from tabletop_sim.planning.sampling import sample_candidates
from tabletop_sim.scene.config import SceneConfig, load_scene_config, load_task_config
from tabletop_sim.scene.release_config import load_release_task_config

VIEWS = ("collision", "candidates", "top", "failures", "videos")


class Run:
  def __init__(self, folder: Path):
    self.folder, self.out = folder, folder / "visualizations"
    configs = folder / "resolved_configs"
    self.scene: SceneConfig = load_scene_config(configs / "scene.yaml")
    self.nominal = torch.tensor(self.scene.manipulated.nominal_pose, dtype=torch.float)
    self.planning = load_planning(configs / "planning.yaml")

  def plans(self) -> dict:
    return torch.load(self.folder / "stages" / "plans.pt", map_location="cpu", weights_only=False)

  def outcomes(self) -> np.lib.npyio.NpzFile:
    return np.load(self.folder / "trial_results.npz", allow_pickle=False)

  def ranked(self) -> list[dict]:
    return json.loads((self.folder / "ranked_grasps.json").read_text(encoding="utf-8"))


def load_planning(path: Path) -> PlanningConfig:
  from tabletop_sim.planning.config import load_planning_config

  return load_planning_config(path)


def collision(run: Run) -> None:
  view = SceneRenderer(run.scene, 900, 700)
  view.look_at(run.nominal[:3].numpy() + [0, 0, 0.05], 0.9)
  parts = {o.name: (object_parts(o), torch.tensor(o.nominal_pose, dtype=torch.float)) for o in run.scene.objects}

  def draw(v: SceneRenderer) -> None:
    for shapes, pose in parts.values():
      for p in shapes:
        v.convex_part(p, pose, GREEN)
    v.robot_spheres(v.robot.ready, 0.02)

  def carried(v: SceneRenderer) -> None:
    spheres = pack_spheres(parts[run.scene.manipulated_object][0], run.planning.planner.held_object_spheres)
    for x, y, z, r in spheres:
      if r > 0:
        p = compose(run.nominal[None], torch.tensor([[x, y, z, 1, 0, 0, 0]], dtype=torch.float))[0, :3]
        v.sphere(p.numpy(), r, ORANGE)

  images = [label(view.frame(), "scene"), label(view.frame(draw), "planner: convex parts and robot spheres")]
  view.look_at(run.nominal[:3].numpy(), 0.3)
  images.append(label(view.frame(lambda v: [v.convex_part(p, run.nominal, GREEN) for p in parts[run.scene.manipulated_object][0]]), "convex parts"))  # fmt: skip
  images.append(label(view.frame(carried), "the object as carried"))
  save_image(run.out / "collision.png", montage(images, 2))
  view.close()


def candidates(run: Run) -> None:
  view = SceneRenderer(run.scene, 700, 600)
  view.set_arm(view.robot.ready, 0.02)
  everything = sample_candidates(run.scene, robot_model(view.emb), run.planning.grasp_sampling, run.planning.seed)
  planned = run.plans()["candidates"]
  data = run.outcomes()
  worked = planned[torch.from_numpy(np.flatnonzero(data["nominal/outcome"] == 1))]
  images = []
  for name, c, color in (("sampled", everything, GREY), ("reachable, with a plan", planned, BLUE), ("working", worked, GREEN)):
    pick = torch.linspace(0, len(c) - 1, min(len(c), 150)).long() if len(c) else torch.zeros(0, dtype=torch.long)
    world = compose(run.nominal.expand(len(pick), 7), c.grasps[pick])

    def draw(v: SceneRenderer, world=world, gaps=c.openings[pick], color=color) -> None:
      for pose, gap in zip(world, gaps.tolist(), strict=True):
        v.gripper_glyph(pose, gap, color)

    for azimuth in (140.0, 230.0):
      view.look_at(run.nominal[:3].numpy(), 0.5, azimuth)
      images.append(label(view.frame(draw), f"{name}: {len(c)}" + (f" ({len(pick)} shown)" if len(pick) < len(c) else "")))
  save_image(run.out / "candidates.png", montage(images, 2))
  view.close()


def at_grasp(run: Run, rows: list[int], texts: list[str], file: str) -> None:
  """The arm at the end of the approach of candidates ``rows``."""
  if not rows:
    print(f"nothing to show in {file}")
    return
  plans = run.plans()
  view = SceneRenderer(run.scene, 560, 480)
  images = []
  for r, text in zip(rows, texts, strict=True):
    c = plans["candidates"]
    pose = compose(run.nominal[None], c.grasps[r : r + 1])[0]
    path = plans["paths"][r]
    view.set_arm(path[-1].numpy(), float(c.openings[r]) / 2)
    tcp = compose(view.base.expand(len(path), 7), view.robot.tcp_pose(path.float()))[:, :3].numpy()
    view.look_at(run.nominal[:3].numpy(), 0.45)

    def draw(v: SceneRenderer, pose=pose, gap=float(c.openings[r]), tcp=tcp) -> None:
      v.gripper_glyph(pose, gap, GREEN)
      v.path(tcp[::3], BLUE)

    images.append(label(view.frame(draw), text))
  save_image(run.out / file, montage(images, 3))
  view.close()


def top(run: Run, count: int = 9) -> None:
  ids = run.plans()["candidates"].ids.tolist()
  entries = run.ranked()[:count]
  texts = []
  for e in entries:
    m = e["metrics"]
    rates = [f"{k.removesuffix('_success_rate')} {'not possible' if v is None else f'{v:.0%}'}" for k, v in m.items() if k.endswith("_success_rate")]
    texts.append(f"{e['candidate_id']}\n" + "\n".join(rates))
  at_grasp(run, [ids.index(e["candidate_id"]) for e in entries], texts, "top_grasps.png")


def failures(run: Run) -> None:
  data = run.outcomes()
  kinds: dict[str, list[int]] = {}
  for r in np.flatnonzero(data["nominal/outcome"] == 0):
    kinds.setdefault(f"{data['nominal/stage'][r]}: {data['nominal/reason'][r]}", []).append(int(r))
  kinds = dict(sorted(kinds.items(), key=lambda kv: -len(kv[1])))
  at_grasp(run, [v[0] for v in kinds.values()], [f"{k} ({len(v)})" for k, v in kinds.items()], "failures.png")


def video(run: Run, data, folder: Path, name: str) -> None:
  file = run.out / "videos" / f"{name}.mp4"
  recording_video(run.scene, data, folder / MODEL_FILE, file)
  print(file)


def final_try(run: Run, candidate: int, trial: int) -> bool:
  """The video of a trial of the final, as it happened. False if the run did not record it."""
  folder = run.folder / TRIES
  data = load_try(folder, candidate, trial)
  if data is None:
    return False
  end = "worked" if data["success"] else f"{data['stage']}_{data['reason']}"
  video(run, data, folder, f"{candidate}_final_{trial}_{end}")
  return True


def videos(run: Run) -> None:
  for path in (*sorted((run.out / "recordings").glob("*.npz")), *sorted((run.out / "replays").glob("*.npz"))):
    video(run, np.load(path, allow_pickle=False), path.parent, path.stem)
  best = run.folder / "best_grasp.yaml"
  if best.is_file():
    winner = yaml.safe_load(best.read_text(encoding="utf-8"))["candidate_id"]
    for trial in failed_tries(run.folder / TRIES, winner):
      final_try(run, winner, trial)


def replay(run: Run, args: argparse.Namespace) -> None:
  if args.test == "final" and final_try(run, args.candidate, args.trial):
    return
  from tabletop_sim.planning.discovery import Discovery

  configs = run.folder / "resolved_configs"
  search = Discovery(
    run.scene, load_task_config(configs / "grasp_task.yaml"), load_release_task_config(configs / "release_task.yaml"),
    run.planning, run.folder, args.device, args.num_envs,
  )  # fmt: skip
  try:
    recording = search.replay(args.candidate, args.test, args.trial)
  finally:
    search.close()
  video(run, np.load(recording, allow_pickle=False), recording.parent, recording.stem)


def starts(run: Run, args: argparse.Namespace) -> None:
  data = torch.load(args.dataset, map_location="cpu", weights_only=False)
  n = len(data["variant_scale"])
  view = SceneRenderer(run.scene, 560, 480)
  joints = [data["joint_names"].index(j) for j in (*view.emb.arm_joint_names, view.emb.gripper_joint_names[0])]
  images = []
  for r in np.random.default_rng(args.seed).permutation(n)[:9]:
    q = data["robot_joint_pos"][r][joints].numpy()
    view.set_arm(q[:6], float(q[6]))
    view.place(run.scene.manipulated_object, data["object_root_state"][r][:7])
    for k, name in enumerate(data["support_names"]):
      view.place(name, data["support_root_state"][r][k][:7])
    goal, sent = data["goal_pose"][r], data["transport_goal_pose"][r]
    view.look_at(goal[:3].numpy(), 0.8)

    def draw(v: SceneRenderer, goal=goal, sent=sent) -> None:
      v.sphere(goal[:3].numpy(), 0.008, GREEN)
      v.sphere(sent[:3].numpy(), 0.006, BLUE)

    images.append(label(view.frame(draw), f"row {r}, size {data['variant_scale'][r]:.2f}\ngreen: release goal, blue: transport goal"))
  save_image(run.out / "release_starts.png", montage(images, 3))
  view.close()


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("run", type=Path)
  p.add_argument("what", nargs="*", metavar="view", help=f"{', '.join(VIEWS)}, replay or starts")
  p.add_argument("--candidate", type=int, help="replay: candidate_id")
  p.add_argument("--test", default="nominal", choices=("nominal", "perception", "workspace", "disturbance", "combined", "final"))
  p.add_argument("--trial", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--num-envs", type=int, default=32)
  p.add_argument("--dataset", type=Path, help="starts: the release start dataset")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  unknown = set(args.what) - {*VIEWS, "replay", "starts"}
  if unknown:
    p.error(f"unknown view {sorted(unknown)}")
  if "replay" in args.what and args.candidate is None:
    p.error("replay needs --candidate")
  if "starts" in args.what and args.dataset is None:
    p.error("starts needs --dataset")
  if not (args.run / "resolved_configs").is_dir():
    p.error(f"{args.run} is not a run of discover_grasps.py")
  finished = (args.run / "trial_results.npz").is_file()
  if not finished and set(args.what or VIEWS) - {"collision", "starts"}:
    p.error(f"{args.run} has not finished: run discover_grasps.py again to continue it (possible now: collision)")
  run = Run(args.run)
  for what in args.what or VIEWS:
    if what == "replay":
      replay(run, args)
    elif what == "starts":
      starts(run, args)
    else:
      globals()[what](run)
  print(f"written to {run.out}")


if __name__ == "__main__":
  main()
