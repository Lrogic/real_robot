"""Check the cuRobo planner on this machine before a long run (NVIDIA GPU; about 5 minutes).

  python scripts/check_planner.py [--scene SCENE.yaml] [--release-task TASK.yaml] [--batch-size N] [--memory] [--output DIR]

Compares cuRobo's forward kinematics with MuJoCo's, solves reachable and unreachable goals, checks
the planned trajectories against MuJoCo's own collision shapes, carries the object to the transport
goal, and reports the throughput, where the time goes and the GPU memory (--memory: held by which
lines of cuRobo). Exits with 1 if a check fails.

Writes to --output: paths.npz with every planned path (the arm's joints, how many samples of each row
count, and what each problem was), and touches.json with every path that touches the scene by MuJoCo's
shapes: what, where, how deep, and how far the planner's own spheres of that part were from the scene
there. If that is at least what cuRobo had to keep, the spheres leave a piece of the part out; if it is
less, cuRobo accepted a path that its own spheres do not allow.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply

from tabletop_sim.planning.config import load_planning_config
from tabletop_sim.planning.contacts import FINGER_NAMES, PLAN_STRIDE, RealShapes, path_gaps
from tabletop_sim.planning.curobo_scenes import difference
from tabletop_sim.planning.planner import IK, MotionPlanner, World, make_planner
from tabletop_sim.planning.rendering import SceneRenderer
from tabletop_sim.planning.robot_model import FINGER_LINKS, TCP_LINK, RobotModel, compose, invert, pose_error
from tabletop_sim.planning.transport import plan_transport, symmetric_goals
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.scene.validation import pose_matrix
from tabletop_sim.tasks.common.mdp.symmetry import goal_in_world

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FINGER_BODIES = dict(zip(("carriage_left", "carriage_right"), FINGER_LINKS))
failures: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
  print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
  if not ok:
    failures.append(name)


def mujoco_tcp(robot: RobotModel, q: np.ndarray) -> np.ndarray:
  """TCP poses in the robot base frame from MuJoCo's own kinematics of the compiled model."""
  model, data = robot.mj, mujoco.MjData(robot.mj)
  adr = [model.joint(n).qposadr[0] for n in robot.joint_names]
  site = model.site(robot.emb.tcp_site).id
  out = []
  for row in q:
    data.qpos[adr] = row
    mujoco.mj_kinematics(model, data)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    out.append([*data.site_xpos[site], *quat])
  return np.array(out)


def sphere_clearance(planner: MotionPlanner, world: World, q: np.ndarray, part: str) -> float:
  """How far (m) the planner's spheres of a ``part`` (``Gap.part``) are from the scene at posture ``q``,
  without any margin. ``world`` holds one problem."""
  # Set and put back by hand: update_world would let go of the carried object.
  before = planner.world, planner.margin
  planner.world, planner.margin = world, 0.0
  ids = torch.zeros(1, dtype=torch.long, device=planner.device)
  row = torch.tensor(q, dtype=torch.float, device=planner.device)[None]
  link = {v: k for k, v in FINGER_NAMES.items()}.get(part, part)
  links = planner.robot.link_poses(row)
  if link in FINGER_BODIES:
    frame, s = links[:, -1], planner.gripper_spheres(ids, None)[FINGER_BODIES[link]]
  elif link in planner.robot.link_names:
    frame, s = links[:, planner.robot.link_names.index(link)], planner.arm_spheres(ids, None)[link]
  else:
    frame, s = planner.robot.tcp_pose(row), planner.gripper_spheres(ids, None)["held"]
  centers = frame[:, None, :3] + quat_apply(frame[:, None, 3:].expand(-1, s.shape[1], 4), s[..., :3])
  clear = (planner.world_distance(centers, ids) - s[..., 3])[s[..., 3] > 0].min().item()
  planner.world, planner.margin = before
  return clear


def explain(planner: MotionPlanner, world: World, touches: list[tuple[int, int, object]], paths: list[np.ndarray], what: str) -> list[dict]:
  """For touches.json: every touching path, and whether the planner's spheres could show the contact."""
  out = []
  for i, k, gap in touches:
    clear = sphere_clearance(planner, world, paths[i][k], gap.part)
    arm = gap.part in planner.robot.link_names or gap.part == FINGER_NAMES["link_6"]
    asked = max(planner.margin, planner.cfg.collision_margin_m if arm else 0.0)
    out.append({
      "check": what, "path": i, "sample": k, "of_samples": len(paths[i]), "part": gap.part, "obstacle": gap.obstacle,
      "deep_mm": round(-gap.distance * 1e3, 2), "spheres_clear_mm": round(clear * 1e3, 2), "asked_mm": round(asked * 1e3, 2),
      "spheres_miss_it": clear >= asked - 5e-4, "point": gap.point, "joints": paths[i][k].tolist(),
    })  # fmt: skip
  if out:
    missed = sum(t["spheres_miss_it"] for t in out)
    print(f"      {missed} of {len(out)}: the spheres leave that piece out; {len(out) - missed}: cuRobo accepted what its spheres do not allow")
  for t in sorted(out, key=lambda t: -t["deep_mm"])[:20]:
    print(f"      path {t['path']}, sample {t['sample']} of {t['of_samples']}: {t['part']} {t['deep_mm']} mm into {t['obstacle']}; "
          f"its spheres {t['spheres_clear_mm']} mm clear, {t['asked_mm']} asked")  # fmt: skip
  return out


def real_touches(shapes: RealShapes, paths: list[np.ndarray], held: list | None = None) -> tuple[list[tuple[int, int, object]], str]:
  """The joint paths that touch the scene by MuJoCo's collision shapes: which, at which sample, and the
  deepest gap; and that in words. Contacts of the arm with itself are not looked at."""
  touches = []
  for i, path in enumerate(paths):
    k, gap = min(path_gaps(shapes, path, None if held is None else held[i]), key=lambda x: x[1].distance)
    if gap.distance < 0:
      touches.append((i, k, gap))
  worst = [gap for _, _, gap in touches]
  names = Counter(f"{g.part} on {g.obstacle}" for g in worst)
  deepest = max((-g.distance for g in worst), default=0.0) * 1e3
  return touches, f"{len(worst)} of {len(paths)} touch, by {deepest:.1f} mm at most {dict(names) if names else ''}"


def memory_by_line(snapshot: dict) -> tuple[Counter[str], Counter[str]]:
  """Bytes held now, and at the fullest moment of the recorded history, by the innermost lines of
  cuRobo and of this package that asked for them."""

  def where(entry: dict) -> str:
    frames = [f for f in entry.get("frames", []) if "curobo" in f["filename"] or "tabletop_sim" in f["filename"]]
    names = [f"{f['filename'].replace(chr(92), '/').split('/')[-1]}:{f['line']} {f['name']}" for f in frames[:4]]
    return " < ".join(names) or "unknown"

  now: Counter[str] = Counter()
  for segment in snapshot["segments"]:
    for block in segment["blocks"]:
      if block["state"] == "active_allocated":
        now[where(block)] += block["size"]
  # Backwards from now, because the oldest events may be missing.
  events = [e for t in snapshot.get("device_traces", []) for e in t if e["action"] in ("alloc", "free_completed")]
  total = fullest = sum(now.values())
  at = len(events)
  for k in range(len(events) - 1, -1, -1):
    total += events[k]["size"] * (1 if events[k]["action"] == "free_completed" else -1)
    if total > fullest:
      fullest, at = total, k
  # A free is recorded with the lines that freed it: look up who had asked for that address.
  asked: dict[int, str] = {}
  peak = Counter(now)
  for k, e in enumerate(events):
    if e["action"] == "alloc":
      asked[e["addr"]] = where(e)
    if k >= at:
      peak[asked.get(e["addr"], "unknown")] += e["size"] * (1 if e["action"] == "free_completed" else -1)
  return now, peak


def report_memory(top: int = 15) -> None:
  try:
    now, peak = memory_by_line(torch.cuda.memory._snapshot())
  except Exception as error:  # Private functions of torch: never worth losing the check for.
    print(f"no memory report: {error!r}")
    return
  for title, held in (("now", now), ("at the fullest moment", peak)):
    print(f"\nGPU memory {title}: {sum(held.values()) / 2**30:.2f} GiB, by who asked for it")
    for where, size in held.most_common(top):
      print(f"  {size / 2**30:6.2f} GiB  {where}")


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--scene", type=Path, default=CONFIGS / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml")
  p.add_argument("--release-task", type=Path, default=CONFIGS / "release/tasks/tape/release_tape.yaml")
  p.add_argument("--batch-size", type=int, help="overrides planner.batch_size")
  p.add_argument("--problems", type=int, default=256)
  p.add_argument("--output", type=Path, default=Path("results/check_planner"))
  p.add_argument("--memory", action="store_true", help="list what holds the GPU memory")
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  dev = args.device
  scene, release = load_scene_config(args.scene), load_release_task_config(args.release_task)
  cfg = load_planning_config().with_overrides({"planner.batch_size": args.batch_size}).planner
  args.batch_size = cfg.batch_size
  if args.memory:
    torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="python", max_entries=200_000)
  t0 = time.perf_counter()
  planner = make_planner(scene, cfg, dev)
  print(f"planner ready after {time.perf_counter() - t0:.0f} s")
  if args.memory:
    report_memory()
    torch.cuda.memory._record_memory_history(enabled=None)
  view = SceneRenderer(scene, 64, 64)  # Every object at its nominal pose.
  mujoco.mj_forward(view.model, view.data)
  shapes = RealShapes(scene, view.model)
  shapes.set_state(view.data.qpos, view.data.mocap_pos, view.data.mocap_quat)
  view.close()
  robot, n = planner.robot, args.problems
  g = torch.Generator().manual_seed(0)
  lo, hi = planner.limits[:, 0], planner.limits[:, 1]
  random_q = lambda k: lo + (hi - lo) * torch.rand(k, 6, generator=g).to(dev)  # noqa: E731

  # Scenes: the fast way of moving the obstacles against cuRobo's own loading, for new places and sizes.
  if hasattr(planner, "scenes"):
    names, m, worst = [o.name for o in scene.objects if o.name in planner.parts], args.batch_size, (0.0, "")
    spent = {"moved": 0.0, "rebuilt": 0.0}
    for k in range(6):
      here = names if k % 2 else [x for x in names if x != scene.manipulated_object]  # Held every other time.
      shift = torch.cat((0.05 * torch.randn(m, len(here), 3, generator=g), torch.randn(m, len(here), 4, generator=g)), -1).to(dev)
      shift[..., 3:] = torch.nn.functional.normalize(shift[..., 3:], dim=-1)
      nominal = torch.tensor([scene.object(x).nominal_pose for x in here], dtype=torch.float, device=dev)
      poses, sizes = compose(nominal.expand(m, -1, -1), shift), torch.tensor([1.0, 0.9, 1.1], device=dev)[torch.arange(m, device=dev) % 3]
      planner.scenes.move(here, poses, sizes)  # The first use of a size loads its meshes: not timed.
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      planner.scenes.move(here, poses, sizes)
      torch.cuda.synchronize()
      t1 = time.perf_counter()
      moved = planner.scenes.contents()
      t2 = time.perf_counter()
      for lane in range(m):
        planner.scenes.rebuild(lane, here, {x: poses[lane, j].double().cpu().numpy() for j, x in enumerate(here)}, float(sizes[lane]))
      torch.cuda.synchronize()
      spent["moved"] += t1 - t0
      spent["rebuilt"] += time.perf_counter() - t2
      worst = max(worst, difference(moved, planner.scenes.contents()))
    check("moved scenes equal rebuilt ones", worst[0] < 1e-5,
          f"largest difference {worst[0]:.1e} ({worst[1]}); {1e3 * spent['moved'] / 6:.1f} ms for {m} scenes, rebuilt {1e3 * spent['rebuilt'] / 6:.0f} ms")  # fmt: skip

  # Forward kinematics: cuRobo, ours and MuJoCo.
  from curobo.types import JointState

  q = random_q(args.batch_size)
  state = JointState.from_position(q[:, planner._to_curobo].contiguous(), joint_names=planner._names)
  pose = planner._planner.compute_kinematics(state).tool_poses.get_link_pose(TCP_LINK)
  theirs = torch.cat((pose.position.reshape(-1, 3), pose.quaternion.reshape(-1, 4)), -1)
  truth = torch.tensor(mujoco_tcp(robot, q.cpu().numpy()), dtype=torch.float, device=dev)
  for name, value in (("cuRobo", theirs), ("robot model", robot.tcp_pose(q))):
    e = pose_error(value, truth)
    d, a = e[:, :3].norm(dim=-1).max().item(), torch.rad2deg(e[:, 3:].norm(dim=-1)).max().item()
    check(f"FK of {name} against MuJoCo", d < 1e-4 and a < 0.05, f"largest error {d * 1e3:.4f} mm, {a:.4f} deg")

  fixed = lambda v, k: torch.tensor(v, dtype=torch.float, device=dev).expand(k, 7)  # noqa: E731

  def nominal_world(k: int, carriage: float) -> World:
    base = invert(fixed(scene.robot.base_pose, k))
    poses = {o.name: compose(base, fixed(o.nominal_pose, k)) for o in scene.objects}
    return World(poses, torch.ones(k, device=dev), torch.full((k,), carriage, device=dev))

  carriage = 0.02
  # The mildest goal: where the arm already is. If this fails, cuRobo sees a collision that is not there.
  planner.update_world(nominal_world(1, carriage))
  at_ready = robot.tcp_pose(planner.ready[None])
  check("IK of the ready pose", bool(planner.solve_ik(at_ready).success.all()), "the arm's own rest posture")
  # Goals made from random collision-free postures, so a solution is known to exist.
  pool = random_q(40 * n)
  free = []
  for ids in torch.arange(len(pool), device=dev).split(1024):
    planner.update_world(nominal_world(len(ids), carriage))
    free.append(planner.validate_trajectory(pool[ids, None]))
  free = torch.cat(free)
  pool = pool[free][:n]
  k = len(pool)
  check("collision-free postures to aim for", k == n, f"{int(free.sum())} of {40 * n} random postures are free")
  goals = robot.tcp_pose(pool)
  planner.update_world(nominal_world(k, carriage))
  ik = planner.solve_ik(goals)
  t0 = time.perf_counter()
  planner.solve_ik(goals)
  seconds = time.perf_counter() - t0
  e = pose_error(robot.tcp_pose(ik.joints), goals)[ik.success]
  check("IK of reachable goals", ik.success.float().mean().item() > 0.9,
        f"{int(ik.success.sum())} of {k}, {k / seconds:.0f}/s, largest error {e[:, :3].norm(dim=-1).max() * 1e3:.2f} mm")  # fmt: skip
  shapes.set_arm(robot.ready, carriage)
  found = ik.joints[ik.success].cpu().numpy().astype(float)
  saved, touching = {"ik_joints": found, "ik_goals": goals[ik.success].cpu().numpy(), "joint_names": np.array(robot.joint_names)}, []
  postures = list(found[:, None])
  touches, detail = real_touches(shapes, postures)
  check("IK solutions touch nothing in MuJoCo", len(touches) <= 0.03 * len(found), detail)
  touching += explain(planner, nominal_world(1, carriage), touches, postures, "ik")

  start = planner.ready.expand(k, -1)
  t0 = time.perf_counter()
  plan = planner.plan_to_tcp_pose(start, goals)
  seconds = time.perf_counter() - t0
  check("plans from the ready pose", plan.success.float().mean().item() > 0.8,
        f"{int(plan.success.sum())} of {k}, {k / seconds:.1f}/s, mean duration "
        f"{plan.duration[plan.success].mean():.2f} s, failures {dict(Counter(plan.reason[plan.reason != '']))}")  # fmt: skip
  rows = plan.success.nonzero().squeeze(-1).tolist()
  paths = [plan.positions[i, : int(plan.steps[i])].cpu().numpy().astype(float)[::PLAN_STRIDE] for i in rows]
  touches, detail = real_touches(shapes, paths)
  check("planned paths touch nothing in MuJoCo", len(touches) <= 0.05 * len(paths), detail)
  touching += explain(planner, nominal_world(1, carriage), touches, paths, "path")
  saved |= {"path_joints": plan.positions[rows].cpu().numpy(), "path_samples": plan.steps[rows].cpu().numpy(),
            "path_goals": goals[rows].cpu().numpy(), "path_carriage": carriage, "dt": plan.dt}  # fmt: skip
  v = plan.positions.diff(dim=1).abs().amax((0, 1)) / plan.dt
  top = torch.tensor(robot.velocity_limits, device=dev) * cfg.velocity_scale
  check("planned speeds", bool((v <= 1.02 * top).all()), f"{[round(x, 2) for x in v.tolist()]} of {[round(x, 2) for x in top.tolist()]} rad/s")
  jump = (plan.positions[:, 0] - start).abs().max().item()
  check("plans start where the arm is", jump < 1e-3, f"{jump:.1e} rad")

  # Goals that cannot be reached: far away, and inside the table.
  bad = goals.clone()
  bad[::2, 0] += 2.0
  bad[1::2, :3] = torch.tensor([0.4, 0.0, -0.1], device=dev)
  plan = planner.plan_to_tcp_pose(start, bad)
  check("unreachable goals are refused", not bool(plan.success.any()) and (plan.reason == IK).all(),
        f"{int(plan.success.sum())} of {k} accepted")  # fmt: skip

  # Carrying: the object held in front of the fingertips goes to the transport goal.
  obj, ref, goal = scene.manipulated, scene.reference, release.goals.require_transport_goal()
  assert ref is not None
  m = min(n, 2 * args.batch_size)
  pos, quat = goal_in_world(fixed(ref.nominal_pose, m)[:, :3], fixed(ref.nominal_pose, m)[:, 3:], fixed(ref.nominal_pose, m)[:, 3:],
                            ref.symmetry, fixed(goal, m)[:, :3], fixed(goal, m)[:, 3:])  # fmt: skip
  target = compose(invert(fixed(scene.robot.base_pose, m)), torch.cat((pos, quat), -1))
  # Any grasp whose TCP is reachable at the goal will do: take them from free postures there.
  turn = torch.nn.functional.normalize(torch.randn(m, 4, generator=g), dim=-1).to(dev)
  offset = torch.tensor([[0.03, 0.0, 0.0]], device=dev).expand(m, 3)
  held = torch.cat((offset, turn), -1)
  world = nominal_world(m, 0.01)
  planner.update_world(world)
  lifted = start[:m].clone()
  planner.attach_object(held, cfg.carrying_margin_m)
  goals_k = symmetric_goals(target, compose(robot.tcp_pose(lifted), held)[:, 3:], obj.symmetry, cfg.symmetry_attempts)
  t0 = time.perf_counter()
  plan, chosen = plan_transport(planner, lifted, goals_k, torch.ones(m, dtype=torch.bool, device=dev))
  seconds = time.perf_counter() - t0
  found = plan.success
  print(f"      carrying with random grasps: {int(found.sum())} of {m} plans, {m / seconds:.1f}/s, {plan.reason[(~found).cpu().numpy()][:5]}")
  check("some transports are found", bool(found.any()), f"{int(found.sum())} of {m}")
  if bool(found.any()):
    shapes.set_arm(robot.ready, 0.01)
    rows = found.nonzero().squeeze(-1).tolist()
    paths = [plan.positions[i, : int(plan.steps[i])].cpu().numpy().astype(float)[::PLAN_STRIDE] for i in rows]
    in_tcp = [(T[:3, 3], T[:3, :3]) for T in (pose_matrix(tuple(held[i].tolist())) for i in rows)]
    touches, detail = real_touches(shapes, paths, in_tcp)
    check("carrying touches nothing in MuJoCo", len(touches) <= 0.05 * len(paths), detail)
    for t in touches:  # One at a time: each holds the object differently.
      planner.tcp_to_object = held[rows[t[0]]][None]
      touching += explain(planner, nominal_world(1, 0.01), [t], paths, "carry")
    saved |= {"carry_joints": plan.positions[rows].cpu().numpy(), "carry_samples": plan.steps[rows].cpu().numpy(),
              "carry_tcp_to_object": held[rows].cpu().numpy(), "carry_carriage": 0.01}  # fmt: skip
    end = compose(robot.tcp_pose(plan.positions[:, -1]), held)
    e = pose_error(end, goals_k[torch.arange(m, device=dev), chosen])[found]
    check("carried objects arrive", e[:, :3].norm(dim=-1).max().item() < 0.006, f"largest error {e[:, :3].norm(dim=-1).max() * 1e3:.2f} mm")
  args.output.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.output / "paths.npz", **saved)
  (args.output / "touches.json").write_text(json.dumps({"arm_spheres": cfg.arm_spheres, "touches": touching}, indent=1), encoding="utf-8")
  print(f"saved every path to {args.output}")
  spent, count = planner.seconds, planner.problems
  print(f"\ntime: loading worlds {spent['world']:.1f} s, IK {spent['ik']:.1f} s for {count['ik']} goals, "
        f"planning {spent['plan']:.1f} s for {count['plan']} goals")  # fmt: skip
  free_bytes, total_bytes = torch.cuda.mem_get_info()
  print(f"\nbatch size {args.batch_size}: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (torch), "
        f"{(total_bytes - free_bytes) / 2**30:.1f} of {total_bytes / 2**30:.1f} GiB taken on the GPU")  # fmt: skip
  planner.close()
  if failures:
    sys.exit(f"{len(failures)} checks failed: {', '.join(failures)}")
  print("all checks passed")


if __name__ == "__main__":
  main()
