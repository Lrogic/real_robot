"""Start states for release training: the trained grasp policy picks the object up, the shared
transport carries it to a perturbed transport goal, and the physical state there is saved.

One wave runs every env in step:

  reset      the complete scene, placed and randomized as for training, with the release task's
             physics ranges and size variants
  policy     the grasp policy, through its own action interface, until every env holds its object
             steadily or the grasp task's episode is over
  transport  ``goal_attempts`` perturbed destinations are drawn before planning; the first one
             with a plan is taken (``transport.py``)
  settle     a random number of control steps (``settle_steps_range``)
  check      still held, not slipped, at the requested destination, nothing hit or knocked over

The perturbation only moves the destination. The release goal that is saved is the scene's own.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul, quat_unique
from tabletop_sim.planning.config import PlanningConfig
from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.planner import MotionPlanner, make_planner
from tabletop_sim.planning.robot_model import compose, invert
from tabletop_sim.planning.sim import PlanningSim, check_reference, release_physics
from tabletop_sim.planning.transport import (
  ARRIVAL,
  DROPPED,
  SLIPPED,
  STATE,
  Limits,
  relative_motion,
  symmetric_goals,
  transport_held_object,
)
from tabletop_sim.scene.config import SceneConfig, TaskConfig
from tabletop_sim.scene.release_config import ReleaseTaskConfig, TransportGoalNoiseConfig
from tabletop_sim.tasks.common.mdp import physics_state
from tabletop_sim.tasks.common.mdp.perception import clipped_gaussian
from tabletop_sim.tasks.common.mdp.symmetry import adjusted_quat, rotation_angle
from tabletop_sim.tasks.release import starts

Policy = Callable[[Any], torch.Tensor]
"""Observations (the env's groups) to actions."""

GRASP_FAILED, MOVED_REFERENCE = "not held at the end", "reference_moved"
REFERENCE_MOVED_M, REFERENCE_TURNED_RAD = 0.005, math.radians(3.0)
"""A reference object displaced further than this since the reset spoils the start."""


def perturbed_goals(
  goal: tuple[float, ...], noise: TransportGoalNoiseConfig, count: int, attempts: int, generator: torch.Generator
) -> torch.Tensor:
  """``(count, attempts, 7)`` transport goals in the reference frame: the position moves along the
  frame's axes, the rotation turns the object about its own origin."""
  z = torch.randn(count, attempts, 6, generator=generator)
  base = torch.tensor(goal, dtype=torch.float)
  shift = clipped_gaussian(z[..., :3], torch.tensor(noise.position_std_m), noise.clip_sigma)
  turn = clipped_gaussian(z[..., 3:], torch.deg2rad(torch.tensor(noise.rotation_std_deg)), noise.clip_sigma)
  turn = turn.reshape(-1, 3)
  angle = turn.norm(dim=-1)
  q = quat_from_angle_axis(angle, turn / angle.clamp_min(1e-9)[:, None])
  quat = quat_unique(quat_mul(q, base[3:].expand(len(q), 4))).reshape(count, attempts, 4)
  return torch.cat((base[:3] + shift, quat), -1)


def load_policy(sim: PlanningSim, checkpoint: Path) -> Policy:
  """A grasp checkpoint's deterministic policy for this simulation's observations."""
  from dataclasses import asdict

  from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
  from tabletop_sim.tasks.grasp.rl_cfg import grasp_ppo_runner_cfg

  agent = grasp_ppo_runner_cfg()
  env = RslRlVecEnvWrapper(sim.env, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device=sim.device)
  try:
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=sim.device)
  except RuntimeError as error:
    raise ValueError(
      f"{checkpoint} does not fit the grasp task's observations and network (an older layout?): {error}"
    ) from error
  policy = runner.get_inference_policy(device=sim.device)

  def act(obs: Any) -> torch.Tensor:
    with torch.inference_mode():
      action = policy(TensorDict(obs, batch_size=[sim.num_envs]))
    clip = agent.clip_actions
    return (action if clip is None else action.clamp(-clip, clip)).clone()

  return act


class StartGenerator:
  def __init__(
    self,
    scene: SceneConfig,
    grasp_task: TaskConfig,
    release_task: ReleaseTaskConfig,
    cfg: PlanningConfig,
    output: Path,
    device: str,
    make_policy: Callable[[PlanningSim], Policy],
    source: dict[str, Any],
    planner_factory: Callable[..., MotionPlanner] = make_planner,
    log: Callable[[str], None] = print,
  ):
    """``source``: what identifies the grasp policy (saved, and compared when a run continues)."""
    check_reference(scene)
    self.transport_goal = release_task.goals.require_transport_goal()
    self.scene, self.release, self.cfg = scene, release_task, cfg
    self.output, self.device, self.log, self.source = output, device, log, source
    opts = cfg.release_start_generation
    self.grasp_task = release_physics(grasp_task, release_task.domain_randomization)
    self.sim = PlanningSim(scene, self.grasp_task, opts.num_envs, device, cfg.seed, randomize=True)
    self.executor = TrajectoryExecutor(self.sim, cfg.execution)
    self.planner = planner_factory(scene, cfg.planner, device)
    self.policy = make_policy(self.sim)
    tol, ev = release_task.goals.transport_goal_tolerance, cfg.grasp_evaluation
    self.limits = Limits(
      tol.position_m, math.radians(tol.rotation_deg), ev.max_relative_slip_m, math.radians(ev.max_relative_rotation_deg)
    )
    self.parts = output.with_suffix(".parts")
    self.seconds = {"grasp policy": 0.0, "planning and transport": 0.0}

  def close(self) -> None:
    self.sim.close()
    self.planner.close()

  # Continuing.

  def _key(self) -> dict[str, Any]:
    from tabletop_sim.planning.discovery import plain

    planning = plain(self.cfg)
    for name in ("grasp_sampling", "robustness"):
      planning.pop(name)
    # How many rows are wanted does not change the ones there are.
    for name in ("num_rows", "max_waves"):
      planning["release_start_generation"].pop(name)
    key = {**starts.generation_key(self.release, self.scene), "source": self.source, "planning": planning}
    return json.loads(json.dumps(key))

  def _open_parts(self) -> list[Path]:
    key_file = self.parts / "key.json"
    if key_file.is_file():
      if json.loads(key_file.read_text(encoding="utf-8")) != self._key():
        raise ValueError(f"{self.parts} holds a run with other settings; use --restart to discard it")
    else:
      self.parts.mkdir(parents=True, exist_ok=True)
      key_file.write_text(json.dumps(self._key()), encoding="utf-8")
    return sorted(self.parts.glob("wave_*.pt"))

  # One wave.

  def _grasp(self) -> torch.Tensor:
    """Run the policy. Returns which envs hold their object at the lift goal, steadily."""
    sim, env = self.sim, self.sim.env
    need = self.cfg.grasp_evaluation.stable_hold_steps
    streak = torch.zeros(sim.num_envs, dtype=torch.long, device=sim.device)
    broken = torch.zeros(sim.num_envs, dtype=torch.bool, device=sim.device)
    obs = env.obs_buf
    for _ in range(self.grasp_task.timing.episode_steps):
      obs, _, terminated, truncated, _ = env.step(self.policy(obs))
      failed = (terminated | truncated).nonzero().squeeze(-1)
      if len(failed):
        broken[failed] = True
        env.reset(env_ids=failed)
        obs = env.obs_buf
      near = (sim.object_pose[:, :3] - sim.lift_goal).norm(dim=-1) <= sim.task.lift_threshold
      streak = torch.where(sim.grasped & near & ~broken, streak + 1, 0)
      if bool(((streak >= need) | broken).all()):
        break
    return streak >= need

  def wave(self, seed: int) -> tuple[dict[str, torch.Tensor], Counter[str]]:
    """One batch of attempts. Returns the good rows and how every attempt ended."""
    sim, opts = self.sim, self.cfg.release_start_generation
    n, dev = sim.num_envs, sim.device
    generator = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    sim.free_reset(seed)
    initial = {m: sim.entity_pose(m) for m in sim.reference_names}
    held = self._grasp()
    sim.refresh()
    self.seconds["grasp policy"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    self.executor.take_over()
    local = perturbed_goals(
      self.transport_goal, self.release.start.transport_goal_noise, n, opts.goal_attempts, generator
    ).to(dev)
    symmetry, copies = sim.scene.manipulated.symmetry, self.planner.cfg.symmetry_attempts
    now = sim.object_pose[:, 3:]
    goals = torch.stack(
      [symmetric_goals(sim.goal_pose(local[:, a]), now, symmetry, copies) for a in range(opts.goal_attempts)], 1
    )
    per_attempt = goals.shape[2]
    moved = transport_held_object(
      sim, goals.flatten(1, 2), self.planner, self.executor, self.limits, active=held,
      margin=self.cfg.planner.held_object_margin_m, finger_margin=self.cfg.planner.finger_margin_m,
    )

    # Every env is saved after its own number of settling steps.
    lo, hi = self.release.start.settle_steps_range
    wait = torch.randint(lo, hi + 1, (n,), generator=generator).to(dev)
    rows, ok, why = self._state(moved.goal), torch.ones(n, dtype=torch.bool, device=dev), np.full(n, "", dtype=object)

    def judge(now: torch.Tensor) -> None:
      pose = sim.object_pose
      slip = relative_motion(moved.grasp_before, compose(invert(sim.tcp_pose), pose))
      away = (pose[:, :3] - moved.goal[:, :3]).norm(dim=-1), rotation_angle(pose[:, 3:], moved.goal[:, 3:])
      knocked = torch.zeros(n, dtype=torch.bool, device=dev)
      for name, before in initial.items():
        after = sim.entity_pose(name)
        knocked |= (after[:, :3] - before[:, :3]).norm(dim=-1) > REFERENCE_MOVED_M
        knocked |= rotation_angle(after[:, 3:], before[:, 3:]) > REFERENCE_TURNED_RAD
      for bad, name in (
        (~sim.finite, STATE),
        (~sim.grasped, DROPPED),
        ((slip[0] > self.limits.slip_m) | (slip[1] > self.limits.slip_rad), SLIPPED),
        ((away[0] > self.limits.position_m) | (away[1] > self.limits.rotation_rad), ARRIVAL),
        (knocked, MOVED_REFERENCE),
      ):
        why[(bad & now).cpu().numpy() & (why == "")] = name
        ok.logical_and_(~(bad & now))

    judge(wait == 0)

    def snapshot(k: int) -> None:
      now = wait == k + 1
      if bool(now.any()):
        state = self._state(moved.goal)
        for name, value in state.items():
          rows[name][now] = value[now]
        judge(now)

    if int(wait.max()):
      self.executor.hold(int(wait.max()) * sim.step_dt, after_step=snapshot)
    self.seconds["planning and transport"] += time.perf_counter() - t0

    ends: Counter[str] = Counter({"attempts": n})
    held_np, sent, good = held.cpu().numpy(), moved.success.cpu().numpy(), ok.cpu().numpy()
    ends["grasp policy: " + GRASP_FAILED] = int((~held_np).sum())
    for r in moved.reason[held_np & ~sent]:
      ends[("planning: " if r in ("ik", "path", "start_invalid") else "transport: ") + r] += 1
    for r in why[sent & ~good]:
      ends["settling: " + r] += 1
    use = moved.success & ok
    ends["saved"] = int(use.sum())
    ends["first destination"] = int((use & (moved.chosen < per_attempt)).sum())
    return {k: v[use].cpu() for k, v in rows.items()}, ends

  def _state(self, transport_goal: torch.Tensor) -> dict[str, torch.Tensor]:
    """The dataset's fields for every env, now."""
    sim, env = self.sim, self.sim.env
    robot = env.scene["robot"].data
    zero = torch.zeros(sim.num_envs, 6, device=sim.device)

    def root(name: str) -> torch.Tensor:
      entity = env.scene[name]
      velocity = zero if entity.is_fixed_base else entity.data.root_link_vel_w
      return torch.cat((sim.entity_pose(name), velocity), -1)

    ref = sim.scene.reference
    assert ref is not None
    frame = sim.reference_pose
    nominal = torch.tensor(ref.nominal_pose[3:], dtype=torch.float, device=sim.device).expand(sim.num_envs, 4)
    base = sim.base.expand(sim.num_envs, 7)
    return {
      "robot_joint_pos": robot.joint_pos.clone(),
      "robot_joint_vel": robot.joint_vel.clone(),
      "robot_joint_pos_target": robot.joint_pos_target.clone(),
      "object_root_state": root(sim.object_name),
      "support_root_state": torch.stack([root(m) for m in sim.reference_names], 1),
      "goal_pose": compose(base, sim.goal_pose(self.release.goals.release_goal_pose)),
      "reference_pose": torch.cat((frame[:, :3], adjusted_quat(frame[:, 3:], nominal, ref.symmetry)), -1),
      "transport_goal_pose": compose(base, transport_goal),
      "variant_scale": sim.scale.clone(),
      **physics_state.capture(env, sim.object_name),
    }

  # The dataset.

  def run(self) -> dict[str, Any]:
    """Waves until there are ``num_rows`` rows and some at every object size, or ``max_waves``."""
    opts = self.cfg.release_start_generation
    waves = self._open_parts()
    done = [torch.load(p, map_location="cpu", weights_only=False) for p in waves]
    if done:
      self.log(f"continuing after {len(done)} waves")
    sizes = set(self.sim.scale.cpu().tolist())
    ends: Counter[str] = sum((d["ends"] for d in done), Counter())
    rows = [d["rows"] for d in done]

    def missing() -> set[float]:
      return sizes - {float(s) for r in rows for s in r["variant_scale"].unique()}

    while len(done) < opts.max_waves:
      total = sum(len(r["variant_scale"]) for r in rows)
      if total >= opts.num_rows and not missing():
        break
      k = len(done)
      t0 = time.perf_counter()
      new, end = self.wave(self.cfg.seed + 1 + k)
      done.append({"rows": new, "ends": end})
      path = self.parts / f"wave_{k:04d}.pt"
      torch.save(done[-1], path.with_suffix(".tmp"))
      path.with_suffix(".tmp").replace(path)
      rows.append(new)
      ends += end
      self.log(
        f"wave {k}: {end['saved']} of {end['attempts']} saved, {total + end['saved']}/{opts.num_rows} rows "
        f"({end['saved'] / (time.perf_counter() - t0):.3g}/s)"
      )
      if ends["saved"] == 0 and len(done) >= min(5, opts.max_waves):
        break

    total = sum(len(r["variant_scale"]) for r in rows)
    summary = {"rows": min(total, opts.num_rows), "ends": dict(ends), "seconds": self.seconds, "complete": False}
    lacking = missing()
    if total < opts.num_rows or lacking:
      summary["problem"] = f"{total} of {opts.num_rows} rows" + (f", none at sizes {sorted(round(x, 3) for x in lacking)}" if lacking else "")
      return summary
    data = {k: torch.cat([r[k] for r in rows]) for k in starts.TENSOR_KEYS}
    data = {k: v[_balanced(data["variant_scale"], opts.num_rows)] for k, v in data.items()}
    sim = self.sim
    meta = {
      **starts.generation_key(self.release, self.scene),
      "variant_scales": sorted(round(s, 6) for s in sizes),
      "generator": {**self.source, "seed": self.cfg.seed, "waves": len(done), "ends": dict(ends)},
    }
    starts.save(self.output, data, sim.env.scene["robot"].joint_names, sim.reference_names, meta)
    summary["complete"] = True
    return summary


def _balanced(scale: torch.Tensor, count: int) -> torch.Tensor:
  """``count`` rows, taken in turn from every object size, so that no size runs short."""
  rank = torch.zeros(len(scale), dtype=torch.long)
  for s in scale.unique():
    at = (scale == s).nonzero().squeeze(-1)
    rank[at] = torch.arange(len(at))
  return torch.argsort(rank, stable=True)[:count].sort().values
