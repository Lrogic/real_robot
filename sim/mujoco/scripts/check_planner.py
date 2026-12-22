"""Check the cuRobo planner on this machine before a long run (NVIDIA GPU; about 5 minutes).

  python scripts/check_planner.py [--scene SCENE.yaml] [--release-task TASK.yaml] [--batch-size N]

Compares cuRobo's forward kinematics with MuJoCo's, solves reachable and unreachable goals, checks
every planned trajectory against the scene's exact collision geometry (independent of cuRobo),
carries the object to the transport goal, and reports the throughput. Exits with 1 if a check fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from tabletop_sim.planning.config import load_planning_config
from tabletop_sim.planning.planner import IK, World, make_planner
from tabletop_sim.planning.robot_model import TCP_LINK, RobotModel, compose, invert, pose_error
from tabletop_sim.planning.transport import plan_transport, symmetric_goals
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.tasks.common.mdp.symmetry import goal_in_world

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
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


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--scene", type=Path, default=CONFIGS / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml")
  p.add_argument("--release-task", type=Path, default=CONFIGS / "release/tasks/tape/release_tape.yaml")
  p.add_argument("--batch-size", type=int, help="overrides planner.batch_size")
  p.add_argument("--problems", type=int, default=256)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  dev = args.device
  scene, release = load_scene_config(args.scene), load_release_task_config(args.release_task)
  cfg = load_planning_config().with_overrides({"planner.batch_size": args.batch_size}).planner
  args.batch_size = cfg.batch_size
  t0 = time.perf_counter()
  planner = make_planner(scene, cfg, dev)
  print(f"planner ready after {time.perf_counter() - t0:.0f} s")
  robot, n = planner.robot, args.problems
  g = torch.Generator().manual_seed(0)
  lo, hi = planner.limits[:, 0], planner.limits[:, 1]
  random_q = lambda k: lo + (hi - lo) * torch.rand(k, 6, generator=g).to(dev)  # noqa: E731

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
  planner.update_world(nominal_world(40 * n, carriage))
  pool = random_q(40 * n)
  free = planner.validate_trajectory(pool[:, None])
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
  valid = planner.validate_trajectory(ik.joints[:, None])[ik.success]
  check("IK solutions are free by the exact geometry", valid.float().mean().item() > 0.97, f"{int(valid.sum())} of {len(valid)}")

  start = planner.ready.expand(k, -1)
  t0 = time.perf_counter()
  plan = planner.plan_to_tcp_pose(start, goals)
  seconds = time.perf_counter() - t0
  check("plans from the ready pose", plan.success.float().mean().item() > 0.8,
        f"{int(plan.success.sum())} of {k}, {k / seconds:.1f}/s, mean duration "
        f"{plan.duration[plan.success].mean():.2f} s, failures {dict(Counter(plan.reason[plan.reason != '']))}")  # fmt: skip
  valid = planner.validate_trajectory(plan.positions)[plan.success]
  check("planned paths are free by the exact geometry", valid.float().mean().item() > 0.95, f"{int(valid.sum())} of {len(valid)}")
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
  planner.attach_object(held, cfg.held_object_margin_m)
  goals_k = symmetric_goals(target, compose(robot.tcp_pose(lifted), held)[:, 3:], obj.symmetry, cfg.symmetry_attempts)
  t0 = time.perf_counter()
  plan, chosen = plan_transport(planner, lifted, goals_k, torch.ones(m, dtype=torch.bool, device=dev))
  seconds = time.perf_counter() - t0
  found = plan.success
  print(f"      carrying with random grasps: {int(found.sum())} of {m} plans, {m / seconds:.1f}/s, {plan.reason[(~found).cpu().numpy()][:5]}")
  check("some transports are found", bool(found.any()), f"{int(found.sum())} of {m}")
  if bool(found.any()):
    planner.attach_object(held)  # Judged without the margin.
    valid = planner.validate_trajectory(plan.positions)[found]
    check("carried objects clear the scene by the exact geometry", valid.float().mean().item() > 0.95, f"{int(valid.sum())} of {len(valid)}")
    end = compose(robot.tcp_pose(plan.positions[:, -1]), held)
    e = pose_error(end, goals_k[torch.arange(m, device=dev), chosen])[found]
    check("carried objects arrive", e[:, :3].norm(dim=-1).max().item() < 0.006, f"largest error {e[:, :3].norm(dim=-1).max() * 1e3:.2f} mm")
  free_bytes, total_bytes = torch.cuda.mem_get_info()
  print(f"\nbatch size {args.batch_size}: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (torch), "
        f"{(total_bytes - free_bytes) / 2**30:.1f} of {total_bytes / 2**30:.1f} GiB taken on the GPU")  # fmt: skip
  planner.close()
  if failures:
    sys.exit(f"{len(failures)} checks failed: {', '.join(failures)}")
  print("all checks passed")


if __name__ == "__main__":
  main()
