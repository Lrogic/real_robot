"""Offline grasp discovery: which TCP pose, relative to the object, most reliably grasps, lifts and
carries it to where the release policy takes over.

  sample       a grid of candidates over the object's mesh (``sampling.py``)
  geometry     the open gripper fits there with some of the object between the pads
  ik           a collision-free arm configuration exists (and, optionally, one at the transport goal)
  plan         a collision-free motion from the ready pose exists
  nominal      grasp, lift and transport work physically with everything at its nominal pose
  shortlist    of more than ``max_candidates`` that worked, those that moved the object least, while
               the fingers closed and in the grip, without near copies
  combined     success rates over a shared trial set: perception noise, object placement, sizes and
               physics together. Optionally, noise alone and placement alone before it, as filters
  final        the best few again, on combined trials of their own
  disturbance  the same few, shaken after the lift with everything nominal

The winner has the highest success rate in the final; of those too close to call, and not
clearly weaker when shaken, the one that moved the object least while closing. The rates count every
trial, failed grasps and plans included. The result is a grasp target for the grasp task's reward
(``grasp_compatibility.target_file``); the rates never enter training.

Every stage is saved under ``<output>/stages`` as it runs, and an interrupted run continues there.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from tabletop_sim.planning.attempt import MEASUREMENTS, STAGES, GraspAttempts, Shakes
from tabletop_sim.planning.config import PlanningConfig
from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.planner import MotionPlanner, Plan, World, make_planner
from tabletop_sim.planning.recording import Recorder
from tabletop_sim.planning.release_starts import balanced
from tabletop_sim.planning.robot_model import compose, invert
from tabletop_sim.planning.sampling import Candidates, GeometricFilter, grasp_grid, sample_candidates
from tabletop_sim.planning.sim import PlanningSim, Trials, check_reference
from tabletop_sim.planning.transport import symmetric_goals
from tabletop_sim.scene.config import SceneConfig, TaskConfig, read_config
from tabletop_sim.scene.release_config import ReleaseTaskConfig
from tabletop_sim.tasks.common.mdp.symmetry import goal_in_world, rotation_angle

UNTESTED, FAILED, SUCCEEDED, INVALID = -1, 0, 1, 2
"""Outcome codes of ``trial_results.npz``. INVALID: the disturbance had no feasible motion."""
PERCEPTION, WORKSPACE, DISTURBANCE, COMBINED, FINAL = "perception", "workspace", "disturbance", "combined", "final"
TESTS = (PERCEPTION, WORKSPACE, DISTURBANCE, COMBINED, FINAL)
WEAKER_SHARE = 0.3
"""A finalist that failed this share of the shakes more than the best one holds clearly worse."""
COPY_M, COPY_DEG = 0.005, 5.0
"""Grasps closer than this, with the same opening, are near copies."""
REPLAYS = 4
"""Failed trials of the winner's final that are simulated again and recorded, for the videos."""


def plain(value: Any) -> Any:
  """Dataclasses, paths and tuples as what JSON and YAML can hold."""
  if dataclasses.is_dataclass(value) and not isinstance(value, type):
    return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
  if isinstance(value, dict):
    return {str(k): plain(v) for k, v in value.items()}
  if isinstance(value, (tuple, list)):
    return [plain(v) for v in value]
  if isinstance(value, Path):
    return value.as_posix()
  return value


PATH_KEYS = ("asset_path", "collision_asset_path", "collision_asset_paths", "texture_path", "dataset", "target_file")


def moved(value: Any, old: Path, new: Path, key: str = "") -> Any:
  """Config file contents with their relative paths, which start at the folder ``old``, rewritten to
  start at ``new``."""
  if isinstance(value, dict):
    return {k: moved(v, old, new, k) for k, v in value.items()}
  if isinstance(value, list):
    return [moved(v, old, new, key) for v in value]
  if key in PATH_KEYS and isinstance(value, str):
    path = (old / value).resolve()
    try:
      return Path(os.path.relpath(path, new.resolve())).as_posix()
    except ValueError:  # Another drive.
      return path.as_posix()
  return value


class Discovery:
  def __init__(
    self,
    scene: SceneConfig,
    grasp_task: TaskConfig,
    release_task: ReleaseTaskConfig,
    cfg: PlanningConfig,
    output: Path,
    device: str = "cuda:0",
    num_envs: int = 1024,
    planner_factory: Callable[..., MotionPlanner] = make_planner,
    log: Callable[[str], None] = print,
    files: dict[str, Path] | None = None,
  ):
    """``files``: the scene, grasp_task and release_task files, to keep loadable copies of."""
    check_reference(scene)
    release_task.goals.require_transport_goal()
    self.scene, self.task, self.release, self.cfg = scene, grasp_task, release_task, cfg
    self.output, self.device, self.num_envs, self._print = output, device, num_envs, log
    self._started, self._stage = time.perf_counter(), ""
    self._pace: tuple[int, float, float] | None = None
    self._ahead: dict[str, int] = {}
    self._planner_factory = planner_factory
    self._files = files or {}
    self._planner: MotionPlanner | None = None
    self._sim: tuple[bool, PlanningSim, TrajectoryExecutor, GraspAttempts] | None = None
    self.stages = output / "stages"
    self.timing: dict[str, dict[str, float]] = {}
    self._work: dict[str, float] = {}
    self._resume_or_start()

  # Progress.

  def _stage_names(self) -> list[str]:
    rob = self.cfg.robustness
    names = {
      "shape check": True,
      "reach": True,
      "reach at the goal": self.cfg.grasp_evaluation.preliminary_transport_ik,
      "approach paths": True,
      "nominal": True,
      PERCEPTION: rob.perception_trials > 0,
      WORKSPACE: rob.workspace_trials > 0,
      COMBINED: True,
      FINAL: rob.finalist_trials > 0,
      DISTURBANCE: rob.disturbance.enabled,
      "recordings": True,
    }
    return [k for k, used in names.items() if used]

  def _enter(self, stage: str, what: str) -> None:
    self._stage = stage
    self.log(f"starting: {what}")

  def log(self, message: str) -> None:
    names = self._stage_names()
    if self._stage in names:
      label = {"nominal": "one full try", COMBINED: "round 1", FINAL: "round 2", DISTURBANCE: "shaking"}
      at = f"stage {names.index(self._stage) + 1} of {len(names)}: {label.get(self._stage, self._stage)}"
      message = f"[{at}, {(time.perf_counter() - self._started) / 60:.0f} min] {message}"
    self._print(message)

  def _measure_pace(self, count: int, seconds: float, planning: float) -> None:
    """A wave of ``count`` trials took ``seconds``, of which ``planning`` in the planner. Simulating
    takes the same however many envs are used; planning grows with the trials. The largest wave counts."""
    if self._pace is None or count >= self._pace[0]:
      self._pace = (count, max(seconds - planning, 0.0), planning / count)

  def _time_left(self, sizes: Counter, envs: Counter) -> float | None:
    """Rough seconds until the last trial, from the pace so far. ``sizes``, ``envs``: how many trials
    are left in this test, and envs there are, of each object size."""
    if self._pace is None:
      return None
    _, wave, trial = self._pace
    waves = max((math.ceil(n / envs[size]) for size, n in sizes.items()), default=0)
    trials = sum(sizes.values())
    for name, count in self._ahead.items():
      trials += count
      # The sizes of randomized trials never fit the envs exactly.
      waves += math.ceil(count / self.num_envs) + (name in (COMBINED, FINAL))
    return waves * wave + trials * trial

  # Infrastructure.

  def _resume_or_start(self) -> None:
    configs = {"scene": self.scene, "grasp_task": self.task, "release_task": self.release, "planning": self.cfg}
    configs = {k: plain(v) for k, v in configs.items()}
    # Training settings, and where files lie, do not change a result.
    key = json.loads(json.dumps(configs))
    key["grasp_task"].pop("grasp_compatibility")
    key["release_task"]["start"].pop("dataset")
    for o in key["scene"]["objects"]:
      if o["collides"]:
        o.pop("collides")  # Runs from before the option have no such key.
    key_file = self.stages / "key.json"
    if key_file.is_file():
      if json.loads(key_file.read_text(encoding="utf-8")) != key:
        raise ValueError(
          f"{self.output} holds a run with other settings; give another --output, or --restart to discard it"
        )
      self.log(f"continuing the run in {self.output}")
      if (self.stages / "timing.json").is_file():
        self.timing = json.loads((self.stages / "timing.json").read_text(encoding="utf-8"))
    self.stages.mkdir(parents=True, exist_ok=True)
    key_file.write_text(json.dumps(key), encoding="utf-8")
    folder = self.output / "resolved_configs"
    folder.mkdir(exist_ok=True)
    saved = {"planning": configs["planning"]}
    for name, path in self._files.items():
      saved[name] = moved(read_config(path), path.resolve().parent, folder)
    for name, data in saved.items():
      (folder / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

  @property
  def planner(self) -> MotionPlanner:
    if self._planner is None:
      self._planner = self._planner_factory(self.scene, self.cfg.planner, self.device)
    return self._planner

  def simulation(self, randomize: bool) -> tuple[PlanningSim, TrajectoryExecutor, GraspAttempts]:
    """The simulation with nominal or with randomized physics and sizes; one exists at a time."""
    if self._sim is None or self._sim[0] != randomize:
      if self._sim is not None:
        self._sim[1].close()
      self.log(f"building the simulation of {self.num_envs} robots, {'randomized' if randomize else 'nominal'}")
      sim = PlanningSim(
        self.scene, self.task, self.num_envs, self.device, self.cfg.seed, randomize, self.cfg.robustness.difficulty
      )
      executor = TrajectoryExecutor(sim, self.cfg.execution)
      attempts = GraspAttempts(sim, self.planner, executor, self.cfg, self.release.goals, self.log)
      self._sim = (randomize, sim, executor, attempts)
    return self._sim[1:]

  def close(self) -> None:
    if self._sim is not None:
      self._sim[1].close()
    if self._planner is not None:
      self._planner.close()

  def _load(self, name: str) -> dict | None:
    path = self.stages / f"{name}.pt"
    return torch.load(path, map_location="cpu", weights_only=False) if path.is_file() else None

  def _save(self, name: str, data: dict) -> None:
    path = self.stages / f"{name}.pt"
    # Whole or not at all: a job can be killed at any time.
    torch.save(data, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)

  def _timed(self, name: str, count: int, seconds: float) -> None:
    t = self.timing.setdefault(name, {"count": 0, "seconds": 0.0, "runs": 0})
    t["count"] += count
    t["seconds"] += seconds
    t["runs"] += 1
    for k, v in self._planner_work().items():
      t[k] = t.get(k, 0.0) + v
    # For the report of a run that is continued.
    (self.stages / "timing.json").write_text(json.dumps(self.timing), encoding="utf-8")

  def _planner_work(self) -> dict[str, float]:
    """What the planner did since the last call: seconds and problems by kind."""
    p = self._planner
    if p is None or not hasattr(p, "seconds"):
      return {}
    now = {f"{k}_seconds": v for k, v in p.seconds.items()} | {f"{k}_problems": float(v) for k, v in p.problems.items()}
    out = {k: v - self._work.get(k, 0.0) for k, v in now.items()}
    self._work = now
    return out

  # Stages 1 to 3.

  def _nominal_world(self, openings: torch.Tensor) -> World:
    n = len(openings)
    fixed = lambda pose: torch.tensor(pose, dtype=torch.float, device=self.device).expand(n, 7)  # noqa: E731
    to_base = invert(fixed(self.scene.robot.base_pose))
    poses = {o.name: compose(to_base, fixed(o.nominal_pose)) for o in self.scene.objects}
    return World(poses, torch.ones(n, device=self.device), openings / 2)

  def _nominal_transport_goal(self) -> torch.Tensor:
    ref, goal = self.scene.reference, self.release.goals.require_transport_goal()
    assert ref is not None
    t = lambda v: torch.tensor([v], dtype=torch.float, device=self.device)  # noqa: E731
    nominal, g = t(ref.nominal_pose), t(goal)
    pos, quat = goal_in_world(nominal[:, :3], nominal[:, 3:], nominal[:, 3:], ref.symmetry, g[:, :3], g[:, 3:])
    return compose(invert(t(self.scene.robot.base_pose)), torch.cat((pos, quat), -1))

  def find_plans(self) -> dict:
    """Candidates that are geometrically feasible, reachable, and have an approach motion."""
    done = self._load("plans")
    if done is not None:
      return done
    cfg = self.cfg
    robot = self.planner.robot
    everything = sample_candidates(self.scene, robot, cfg.grasp_sampling, cfg.seed)
    counts: dict[str, int] = {"sampled": len(everything)}
    self._enter("shape check", f"does the open gripper fit, {len(everything)} grasps")
    t0 = time.perf_counter()
    ok, dropped = GeometricFilter(self.scene, robot, cfg.grasp_evaluation, self.device)(everything)
    self._timed("geometric filter", len(everything), time.perf_counter() - t0)
    c = everything[ok].to(self.device)
    counts["fits"] = len(c)
    ids = {"sampled": everything.ids, "fits": c.ids.cpu()}
    self.log(f"geometry: {len(c)} of {len(everything)} fit; dropped {dropped}")

    planner = self.planner
    self._enter("reach", f"can the arm get there without a collision, {len(c)} grasps")
    t0 = time.perf_counter()
    world = self._nominal_world(c.openings)
    tcp = compose(world.object_poses[self.scene.manipulated_object], c.grasps)
    planner.update_world(world)
    reachable = planner.solve_ik(tcp).success if len(c) else torch.zeros(0, dtype=torch.bool, device=self.device)
    self._timed("IK", len(c), time.perf_counter() - t0)
    c, tcp = c[reachable], tcp[reachable]
    counts["feasible"], ids["reachable"] = len(c), c.ids.cpu()
    self.log(f"IK: {len(c)} reachable without collision")

    if cfg.grasp_evaluation.preliminary_transport_ik and len(c):
      self._enter("reach at the goal", f"can the arm hold the object at the transport goal, {len(c)} grasps")
      goal = self._nominal_transport_goal().expand(len(c), 7)
      # The object rides in the gripper: the planner's world without it, then attached.
      world = self._nominal_world(c.openings)
      planner.update_world(world)
      grasp = invert(c.grasps)
      planner.attach_object(grasp, cfg.planner.carrying_margin_m)
      now = world.object_poses[self.scene.manipulated_object][:, 3:]
      goals = symmetric_goals(goal, now, self.scene.manipulated.symmetry, cfg.planner.symmetry_attempts)
      can = torch.zeros(len(c), dtype=torch.bool, device=self.device)
      for k in range(goals.shape[1]):
        can |= planner.solve_ik(compose(goals[:, k], c.grasps)).success
      planner.detach_object()
      c, tcp = c[can], tcp[can]
      counts["transport_reachable"], ids["transport_reachable"] = len(c), c.ids.cpu()
      self.log(f"preliminary transport IK: {len(c)} left")

    plans, keep = [], []
    self._enter("approach paths", f"is there a path to the object, {len(c)} grasps")
    t0 = time.perf_counter()
    ready = planner.ready
    for part in torch.arange(len(c), device=self.device).split(8 * cfg.planner.batch_size):
      planner.update_world(self._nominal_world(c.openings[part]))
      plan = planner.plan_to_tcp_pose(ready.expand(len(part), -1), tcp[part])
      keep.append(part[plan.success])
      plans += [plan.positions[i, : int(plan.steps[i])].cpu() for i in plan.success.nonzero().squeeze(-1).tolist()]
      self.log(f"approach plans: {len(plans)} found for {int(part[-1]) + 1} of {len(c)}")
    self._timed("approach plans", len(c), time.perf_counter() - t0)
    c = c[torch.cat(keep)] if keep else c
    counts["planned"] = len(c)
    out = {"counts": counts, "dropped": dropped, "ids": ids, "candidates": c.to("cpu"), "paths": plans}
    self._save("plans", out)
    return out

  def _approach(self, paths: list[torch.Tensor], rows: torch.Tensor, n: int) -> Plan:
    """Stored approach paths as a plan of ``n`` problems; the ones past ``rows`` do not move."""
    ready = self.planner.ready
    longest = max(len(paths[r]) for r in rows.tolist())
    positions = ready.expand(n, longest, -1).clone()
    steps = torch.ones(n, dtype=torch.long, device=self.device)
    for k, r in enumerate(rows.tolist()):
      path = paths[r].to(self.device)
      positions[k, : len(path)], positions[k, len(path) :], steps[k] = path, path[-1], len(path)
    success = torch.arange(n, device=self.device) < len(rows)
    return Plan(success, positions, steps, self.cfg.planner.interpolation_dt_s, np.full(n, "", dtype=object))

  # Physical trials.

  def _run_jobs(
    self, name: str, randomize: bool, c: Candidates, trials: Trials, jobs: torch.Tensor,
    shakes: Shakes | None = None, paths: list[torch.Tensor] | None = None,
  ) -> dict[str, np.ndarray]:
    """Run ``jobs`` (candidate row, trial row), each once, in waves of ``num_envs``; an env only
    takes trials of its own object size. Saved after every wave under ``name``."""
    count = len(jobs)
    state = self._load(name)
    if state is None:
      state = {
        "jobs": jobs.numpy(),
        "outcome": np.full(count, UNTESTED, dtype=np.int8),
        "stage": np.full(count, "", dtype="<U16"),
        "reason": np.full(count, "", dtype="<U24"),
        **{k: np.full((count, w) if w > 1 else count, np.nan, dtype=np.float32) for k, w in MEASUREMENTS.items()},
      }
    if not np.array_equal(state["jobs"], jobs.numpy()):
      raise ValueError(f"{self.stages / name}.pt was made for other trials; use --restart")
    self._ahead.pop(name, None)
    if not (state["outcome"] == UNTESTED).any():
      self._enter(name, f"nothing, its {count} trials were done before")
      return state
    self._enter(name, f"{int((state['outcome'] == UNTESTED).sum())} trials of {len(jobs[:, 0].unique())} grasps")
    sim, _, attempts = self.simulation(randomize)
    n = sim.num_envs
    c = c.to(self.device)
    idle = sim.idle_trials()
    size_of = lambda scale: [round(float(v), 5) for v in scale]  # noqa: E731
    env_size, trial_size = size_of(sim.scale), size_of(trials.scale)
    while True:
      pending = np.flatnonzero(state["outcome"] == UNTESTED)
      if len(pending) == 0:
        break
      t0 = time.perf_counter()
      queues: dict[float, list[int]] = {}
      for j in pending[::-1]:
        queues.setdefault(trial_size[int(jobs[j, 1])], []).append(int(j))
      envs, mine = [], []
      for env, size in enumerate(env_size):
        if queues.get(size):
          envs.append(env)
          mine.append(queues[size].pop())
      if not mine:
        raise RuntimeError(f"no env has the object size of the trials left in {name}")
      e = torch.tensor(envs, device=self.device)
      cand, trial = (jobs[mine, k].to(self.device) for k in (0, 1))
      active = torch.zeros(n, dtype=torch.bool, device=self.device)
      active[e] = True
      row = torch.zeros(n, dtype=torch.long, device=self.device)
      row[e] = cand
      # Idle envs get a harmless start of their own size.
      both, source = Trials.cat([idle, trials]), torch.arange(n, device=self.device)
      source[e] = n + trial
      pick = torch.zeros(n, dtype=torch.long, device=self.device)
      pick[e] = trial
      result = attempts.run(
        c.grasps[row], c.openings[row], both[source], active,
        shakes=None if shakes is None else shakes[pick],
        approach=None if paths is None else self._approach(paths, row[: len(mine)], n),
      )
      envs_np = np.array(envs)
      success, valid = result.success.cpu().numpy()[envs_np], result.valid.cpu().numpy()[envs_np]
      state["outcome"][mine] = np.where(valid, success.astype(np.int8), INVALID)
      state["stage"][mine], state["reason"][mine] = result.stage[envs_np], result.reason[envs_np]
      for k, v in result.data.items():
        state[k][mine] = v.cpu().numpy()[envs_np]
      self._save(name, state)
      seconds = time.perf_counter() - t0
      before = self.timing.get(f"{name} trials", {}).copy()
      self._timed(f"{name} trials", len(mine), seconds)
      spent = {k: v - before.get(k, 0.0) for k, v in self.timing[f"{name} trials"].items() if k.endswith("_seconds")}
      split = ", ".join(f"{k[:-8]} {v:.0f} s" for k, v in spent.items())
      if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        split += f"; {(total - free) / 2**30:.1f} of {total / 2**30:.1f} GiB of the GPU taken"
      tested = state["outcome"] != UNTESTED
      left = ""
      if name in TESTS:
        self._measure_pace(len(mine), seconds, sum(spent.values()))
        sizes = Counter(trial_size[int(jobs[j, 1])] for j in np.flatnonzero(~tested))
        left = f"; roughly {self._time_left(sizes, Counter(env_size)) / 60:.0f} min of tests left"
      self.log(
        f"{name}: {int(tested.sum())}/{count} trials, {int((state['outcome'] == SUCCEEDED).sum())} succeeded "
        f"({len(mine)} in {seconds:.0f} s{f', of which {split}' if split else ''}){left}"
      )
    return state

  def nominal(self) -> tuple[Candidates, list[torch.Tensor], dict[str, np.ndarray]]:
    """Every planned candidate once, with nothing randomized."""
    found = self.find_plans()
    c: Candidates = found["candidates"]
    if len(c) == 0:
      return c, [], {}
    sim, _, _ = self.simulation(False)
    jobs = torch.stack((torch.arange(len(c)), torch.zeros(len(c), dtype=torch.long)), -1)
    return c, found["paths"], self._run_jobs("nominal", False, c, sim.nominal_trials(1), jobs, paths=found["paths"])

  # Robustness.

  def _trials(self, name: str, count: int) -> Trials:
    """The trial set of a test: the same for every candidate, and kept for a continued run."""
    stored = self._load(f"{name}_trials")
    if stored is None:
      randomize = name in (COMBINED, FINAL)
      sim, _, _ = self.simulation(randomize)
      seed = self.cfg.seed + 1000 * (1 + TESTS.index(name))
      if name == DISTURBANCE:
        trials = sim.nominal_trials(count)
      else:
        # The envs' sizes are spread evenly: trials that are too need the fewest waves.
        drawn = max(count, sim.num_envs) if randomize else count
        trials = sim.sample_trials(drawn, seed, poses=name != PERCEPTION, perception=name != WORKSPACE)
        if randomize:
          trials = trials[balanced(trials.scale.cpu(), count).to(self.device)]
      stored = {"trials": trials.state_dict(), "seed": seed}
      self._save(f"{name}_trials", stored)
    return Trials.from_state_dict(stored["trials"], self.device)

  def _test(self, name: str, c: Candidates, rows: np.ndarray, count: int) -> dict[str, np.ndarray]:
    """``count`` trials of candidates ``rows``. Returns arrays shaped (len(rows), count, ...)."""
    trials = self._trials(name, count)
    shakes = None
    if name == DISTURBANCE:
      seed = self.cfg.seed + 1000 * (1 + TESTS.index(name))
      shakes = Shakes.sample(self.cfg.robustness.disturbance, count, seed, self.device)
    jobs = torch.cartesian_prod(torch.from_numpy(rows), torch.arange(count)).reshape(-1, 2)
    out = self._run_jobs(name, name in (COMBINED, FINAL), c, trials, jobs, shakes)
    return {k: v.reshape(len(rows), count, *v.shape[1:]) for k, v in out.items() if k != "jobs"}

  def shortlist(self, c: Candidates, good: np.ndarray, nominal: dict[str, np.ndarray]) -> np.ndarray:
    """The nominal successes to test: all, or of too many the ones that moved the object least, while
    the fingers closed (``closing_weight``) and in the grip, without near copies of a better one."""
    count = self.cfg.robustness.max_candidates
    if len(good) <= count:
      return good
    moved = movement(nominal["grasp_shift_m"], nominal["grasp_shift_rad"])
    score = self.cfg.robustness.closing_weight * moved + movement(nominal["slip_m"], nominal["slip_rad"])
    chosen: list[int] = []
    for r in good[np.argsort(score[good], kind="stable")].tolist():
      if len(chosen) == count:
        break
      if chosen:
        g, others = c.grasps[r].expand(len(chosen), 7), c.grasps[chosen]
        near = (g[:, :3] - others[:, :3]).norm(dim=-1) < COPY_M
        near &= rotation_angle(g[:, 3:], others[:, 3:]) < math.radians(COPY_DEG)
        # The same pose with another opening copes differently with a perception error.
        if bool((near & torch.isclose(c.openings[r], c.openings[chosen])).any()):
          continue
      chosen.append(r)
    return np.sort(np.array(chosen))

  def run(self) -> dict[str, Any]:
    """The whole search. Returns the summary, also written to the output folder."""
    rob = self.cfg.robustness
    c, paths, nominal = self.nominal()
    results: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    good = np.flatnonzero(nominal["outcome"] == SUCCEEDED) if nominal else np.zeros(0, dtype=np.int64)
    tested = self.shortlist(c, good, nominal) if len(good) else good
    self.log(f"nominal: {len(good)} grasps work, {len(tested)} go on to the robustness tests")
    left = tested
    plan = [(PERCEPTION, rob.perception_trials), (WORKSPACE, rob.workspace_trials)]
    plan.append((COMBINED, rob.combined_trials))
    few = min(rob.finalists, len(tested))
    self._ahead = {name: count * len(tested) for name, count in plan if count}
    if few and rob.finalist_trials:
      self._ahead[FINAL] = few * rob.finalist_trials
    if few and rob.disturbance.enabled:
      self._ahead[DISTURBANCE] = few * rob.disturbance.trials
    for name, count in plan:
      if count == 0 or len(left) == 0:
        continue
      results[name] = (left, self._test(name, c, left, count))
      if name != COMBINED:
        left = left[success_rate(results[name][1]["outcome"])[0] >= rob.min_progress_rate]
        self.log(f"{name}: {len(left)} candidates left")

    best: int | None = None
    finalists = np.zeros(0, dtype=np.int64)
    if COMBINED in results:
      rows, combined = results[COMBINED]
      rate, _ = success_rate(combined["outcome"])
      finalists = rows[np.argsort(-rate, kind="stable")[: rob.finalists]]
      finalists = finalists[np.isin(finalists, rows[rate > 0])]
      if rob.finalist_trials and len(finalists):
        self.log(f"the best {len(finalists)} go to the final")
        # Trials the ranking has not seen: the best of many noisy scores is otherwise flattered.
        results[FINAL] = (finalists, self._test(FINAL, c, finalists, rob.finalist_trials))
      shaken = None
      if rob.disturbance.enabled and len(finalists):
        results[DISTURBANCE] = (finalists, self._test(DISTURBANCE, c, finalists, rob.disturbance.trials))
        shaken = results[DISTURBANCE][1]["outcome"]
      if len(finalists):
        rows, decisive = results.get(FINAL, results[COMBINED])
        at = [int(np.flatnonzero(rows == r)[0]) for r in finalists]
        best = choose(finalists, {k: v[at] for k, v in decisive.items()}, shaken)
    # First, so that a crash in what follows costs no results.
    summary = self._write(c, nominal, good, results, tested, finalists, best)
    self._enter("recordings", f"motions for the videos; the results are already in {self.output}")
    self._record(c, paths, nominal, good, finalists, best)
    if best is not None and FINAL in results:
      self._replay_failures(int(c.ids[best]), best, results[FINAL])
    return summary

  def _replay_failures(self, candidate_id: int, best: int, final: tuple[np.ndarray, dict[str, np.ndarray]]) -> None:
    """Record some failed trials of the winner, of as many kinds as there are."""
    rows, data = final
    k = int(np.flatnonzero(rows == best)[0])
    failed = np.flatnonzero(data["outcome"][k] == FAILED)
    kind = [f"{data['stage'][k][t]}: {data['reason'][k][t]}" for t in failed]
    turn = [kind[:i].count(v) for i, v in enumerate(kind)]
    for i in sorted(range(len(failed)), key=lambda i: turn[i])[:REPLAYS]:
      t = int(failed[i])
      if not (self.output / "visualizations" / "replays" / f"{candidate_id}_{FINAL}_{t}.npz").is_file():
        self.log(f"recording final trial {t} of {candidate_id} again ({kind[i]})")
        self.replay(candidate_id, FINAL, t)

  # Outputs.

  def _record(self, c, paths, nominal, good, finalists, best) -> None:
    """Simulate a few nominal attempts again and keep their states for ``visualize_grasps.py``: the
    finalists and other successes (shaken after the lift), and one failure of each kind (not shaken,
    or it would end there)."""
    folder = self.output / "visualizations" / "recordings"
    if not nominal or folder.is_dir():
      return
    rows: list[int] = [] if best is None else [best]
    rows += [int(r) for r in (*finalists, *good[:6]) if r not in rows]
    rows = list(dict.fromkeys(rows))
    shaken = len(rows)
    failed = np.flatnonzero(nominal["outcome"] == FAILED)
    kinds = [f"{s}_{r}" for s, r in zip(nominal["stage"][failed], nominal["reason"][failed], strict=True)]
    rows += [int(failed[kinds.index(k)]) for k in dict.fromkeys(kinds)]
    sim, executor, attempts = self.simulation(False)
    n = sim.num_envs
    shaken, rows = min(shaken, n), rows[:n]
    index = torch.zeros(n, dtype=torch.long)
    index[: len(rows)] = torch.tensor(rows)
    pick = c[index].to(self.device)
    active = torch.arange(n, device=self.device) < len(rows)
    shakes = Shakes.sample(self.cfg.robustness.disturbance, n, self.cfg.seed, self.device)
    if not self.cfg.robustness.disturbance.enabled:
      shakes = None
    with Recorder(sim, executor, torch.arange(len(rows), device=self.device)) as recorder:
      result = attempts.run(
        pick.grasps, pick.openings, sim.nominal_trials(n), active, shakes, self._approach(paths, index[: len(rows)], n),
        shake_only=torch.arange(n, device=self.device) < shaken,
      )
    names, info = [], []
    for k, r in enumerate(rows):
      kind = "best" if r == best else "good" if k < shaken else f"failed_{nominal['stage'][r]}_{nominal['reason'][r]}"
      names.append(f"{kind}_{int(c.ids[r])}")
      info.append({
        "candidate_id": int(c.ids[r]), "success": bool(result.success[k]), "stage": str(result.stage[k]),
        "reason": str(result.reason[k]), "grasp": c.grasps[r].numpy(), "opening": float(c.openings[r]),
      })  # fmt: skip
    recorder.save(folder, names, info)

  def replay(self, candidate_id: int, test: str, trial: int) -> Path:
    """Simulate one trial of a finished run again and record it. ``test``: ``nominal`` or one of
    ``TESTS``. The start and the planner's settings are the same; the planner's own randomness and
    the GPU's rounding are not, so a borderline trial can end differently."""
    c: Candidates = self.find_plans()["candidates"]
    at = (c.ids == candidate_id).nonzero().squeeze(-1)
    if len(at) == 0:
      raise ValueError(f"candidate {candidate_id} has no approach plan in this run")
    sim, executor, attempts = self.simulation(test in (COMBINED, FINAL))
    if test == "nominal":
      trials = sim.nominal_trials(trial + 1)
    else:
      stored = self._load(f"{test}_trials")
      if stored is None:
        raise ValueError(f"the run has no {test} trials")
      trials = Trials.from_state_dict(stored["trials"], self.device)
    if not 0 <= trial < len(trials):
      raise ValueError(f"the {test} test has trials 0 to {len(trials) - 1}")
    env = (sim.scale - trials.scale[trial]).abs().argmin()
    if abs(float(sim.scale[env] - trials.scale[trial])) > 1e-5:
      raise ValueError(f"no env has the trial's object size {float(trials.scale[trial]):g}: raise --num-envs")
    source = torch.arange(sim.num_envs, device=self.device)
    source[env] = sim.num_envs + trial
    active = torch.zeros(sim.num_envs, dtype=torch.bool, device=self.device)
    active[env] = True
    shakes = None
    if test == DISTURBANCE:
      dist, seed = self.cfg.robustness.disturbance, self.cfg.seed + 1000 * (1 + TESTS.index(test))
      shakes = Shakes.sample(dist, len(trials), seed, self.device)[torch.full_like(source, trial)]
    pick = c[at.expand(sim.num_envs)].to(self.device)
    with Recorder(sim, executor, env[None]) as recorder:
      result = attempts.run(
        pick.grasps, pick.openings, Trials.cat([sim.idle_trials(), trials])[source], active, shakes
      )
    e, name = int(env), f"{candidate_id}_{test}_{trial}"
    folder = self.output / "visualizations" / "replays"
    recorder.save(folder, [name], [{
      "candidate_id": candidate_id, "success": bool(result.success[e]), "stage": str(result.stage[e]),
      "reason": str(result.reason[e]), "grasp": c.grasps[at[0]].numpy(), "opening": float(c.openings[at[0]]),
    }])  # fmt: skip
    return folder / f"{name}.npz"

  def _by_setting(self, c: Candidates, good: np.ndarray, tested: np.ndarray, finalists: np.ndarray) -> dict[str, dict]:
    """How many candidates with each value of the grid came how far: shows which values matter, and
    whether the best sit at the edge of the grid."""
    grid, ids = grasp_grid(self.cfg.grasp_sampling), dict(self.find_plans().get("ids", {}))
    ids |= {"planned": c.ids, "worked": c.ids[good], "shortlist": c.ids[tested], "finalists": c.ids[finalists]}
    out: dict[str, dict] = {}
    for name, values in grid.items():
      for stage, rows in ids.items():
        for value, count in Counter(round(v, 4) for v in values[rows].tolist()).items():
          out.setdefault(name, {}).setdefault(str(value), {})[stage] = count
      out[name] = {k: out[name][k] for k in sorted(out[name], key=float)} if name in out else {}
    return out

  def _write(self, c, nominal, good, results, tested, finalists, best) -> dict[str, Any]:
    rob = self.cfg.robustness
    counts = dict(self.find_plans()["counts"])
    stable = int(np.nansum(nominal["lifted"])) if nominal else 0
    carried = int(np.nansum(nominal["transport_planned"])) if nominal else 0
    robust = results[COMBINED][0] if COMBINED in results else np.zeros(0, dtype=np.int64)
    funnel = {
      "Candidates sampled": counts["sampled"],
      "Geometrically feasible": counts["feasible"],
      "Grasp plans found": counts["planned"],
      "Stable grasps": stable,
      "Transport plans found": carried,
      "Successful transports": len(good),
      "Shortlisted": len(tested),
      "Finalists": len(finalists),
    }
    failures: dict[str, int] = {}
    if nominal:
      for s, r in zip(nominal["stage"], nominal["reason"], strict=True):
        if s:
          failures[f"{s}: {r}"] = failures.get(f"{s}: {r}", 0) + 1

    ranked = []
    in_test = sorted({int(r) for rows, _ in results.values() for r in rows})
    for r in in_test:
      ranked.append(self._entry(c, nominal, results, r))
    order = lambda e: (  # noqa: E731
      e["candidate_id"] != (int(c.ids[best]) if best is not None else None),
      not e["eligible"],
      -(e["metrics"].get("final_success_rate") or -1),
      -(e["metrics"].get("combined_success_rate") or -1),
    )
    ranked.sort(key=order)
    if best is not None:
      status = "selected"
    elif len(good) == 0:
      status = "no grasp completed the nominal grasp, lift and transport"
    elif len(robust) == 0:
      status = (
        f"no candidate passed the filters (at least {rob.min_progress_rate:g} of the perception and workspace trials)"
      )
    else:
      status = "no candidate succeeded in any combined trial"
    summary = {
      "status": status, "scene": self.scene.scene_name, "object": self.scene.manipulated_object, "funnel": funnel,
      "nominal_failures": dict(sorted(failures.items(), key=lambda kv: -kv[1])),
      "geometry_dropped": self.find_plans().get("dropped", {}),
      "test_failures": {k: failure_counts(d["stage"], d["reason"]) for k, (_, d) in results.items()},
      "by_setting": self._by_setting(c, good, tested, finalists), "timing": self.timing,
    }  # fmt: skip
    if torch.cuda.is_available():
      summary["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (self.output / "ranked_grasps.json").write_text(json.dumps(ranked, indent=2) + "\n", encoding="utf-8")
    arrays: dict[str, np.ndarray] = {
      "candidate_id": c.ids.numpy(), "grasp": c.grasps.numpy(), "opening_m": c.openings.numpy(),
      **{f"grid/{k}": v[c.ids].numpy() for k, v in grasp_grid(self.cfg.grasp_sampling).items()},
      **{f"nominal/{k}": v for k, v in nominal.items() if k != "jobs"},
    }  # fmt: skip
    for name, (rows, data) in results.items():
      arrays[f"{name}/candidate_row"] = rows
      arrays |= {f"{name}/{k}": v for k, v in data.items()}
    np.savez_compressed(self.output / "trial_results.npz", **arrays)  # type: ignore[arg-type]
    target = self.output / "best_grasp.yaml"
    if best is not None:
      entry = next(e for e in ranked if e["candidate_id"] == int(c.ids[best]))
      note = (
        "# Written by scripts/discover_grasps.py. The target is the intended TCP pose in the frame of the\n"
        "# object at size 1 (its symmetric copy closest to nominal): reference this file from a grasp\n"
        "# task's grasp_compatibility.target_file.\n"
      )
      data = {"object": self.scene.manipulated_object, "scene": self.scene.scene_name, **entry}
      data.pop("eligible")
      target.write_text(note + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    elif target.is_file():
      target.unlink()
    summary["report"] = describe_run(summary, ranked)
    (self.output / "report.txt").write_text(summary["report"] + "\n", encoding="utf-8")
    return summary

  def _entry(self, c: Candidates, nominal: dict, results: dict, r: int) -> dict[str, Any]:
    """One candidate's description and scores."""
    metrics: dict[str, Any] = {"nominal_success": bool(nominal["outcome"][r] == SUCCEEDED)}
    achieved: dict[str, Any] = {"nominal_position": rounded(nominal["achieved_grasp"][r, :3]),
                                "nominal_quaternion": rounded(nominal["achieved_grasp"][r, 3:]),
                                "nominal_shift_m": rounded(nominal["grasp_shift_m"][r]),
                                "nominal_shift_deg": rounded(np.degrees(nominal["grasp_shift_rad"][r])),
                                "gap_closed_m": rounded(nominal["gap_closed_m"][r])}  # fmt: skip
    eligible, failures = False, {}
    for name, (rows, data) in results.items():
      at = np.flatnonzero(rows == r)
      if len(at) == 0:
        continue
      k = int(at[0])
      rate, valid = success_rate(data["outcome"][k : k + 1])
      # No rate without a trial: none of its shakes was possible.
      metrics[f"{name}_success_rate"] = rounded(rate[0]) if valid[0] else None
      metrics[f"{name}_trials"] = int(valid[0])
      if name == DISTURBANCE:
        outcome = data["outcome"][k]
        kinds = {"passed": SUCCEEDED, "failed": FAILED, "not_possible": INVALID}
        metrics[name] = {what: int((outcome == v).sum()) for what, v in kinds.items()}
      failures[name] = failure_counts(data["stage"][k], data["reason"][k])
      if name == COMBINED:
        eligible = True  # Only candidates that passed the filters get here.
      if name in (COMBINED, FINAL) or (name == WORKSPACE and COMBINED not in results):
        won = data["outcome"][k] == SUCCEEDED
        if won.any():
          achieved |= {
            "mean_shift_m": rounded(np.nanmean(data["grasp_shift_m"][k][won])),
            "mean_shift_deg": rounded(np.degrees(np.nanmean(data["grasp_shift_rad"][k][won]))),
            "mean_slip_m": rounded(np.nanmean(data["slip_m"][k][won])),
            "mean_slip_deg": rounded(np.degrees(np.nanmean(data["slip_rad"][k][won]))),
          }
      if name == DISTURBANCE and np.isfinite(data["shake_slip_m"][k]).any():
        achieved["max_disturbance_slip_m"] = rounded(np.nanmax(data["shake_slip_m"][k]))
        achieved["max_disturbance_slip_deg"] = rounded(np.degrees(np.nanmax(data["shake_slip_rad"][k])))
    return {
      "candidate_id": int(c.ids[r]),
      "target_position": rounded(c.grasps[r, :3].numpy()),
      "target_quaternion": rounded(c.grasps[r, 3:].numpy()),
      "initial_gripper_opening_m": rounded(float(c.openings[r])),
      "grid": {k: rounded(float(v[c.ids[r]])) for k, v in grasp_grid(self.cfg.grasp_sampling).items()},
      "eligible": eligible,
      "metrics": metrics,
      "failures": failures,
      "achieved_grasp": achieved,
    }


def rounded(value: Any) -> Any:
  if isinstance(value, np.ndarray) and value.ndim:
    return [rounded(v) for v in value]
  value = float(value)
  return round(value, 6) if math.isfinite(value) else None


def success_rate(outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """(share of successes, number of valid trials) per row of outcome codes. Every trial counts but
  those whose disturbance was infeasible."""
  valid = ((outcome == SUCCEEDED) | (outcome == FAILED)).sum(1)
  return (outcome == SUCCEEDED).sum(1) / np.maximum(valid, 1), valid


def failure_counts(stage: np.ndarray, reason: np.ndarray) -> dict[str, int]:
  """How often every kind of failure ended a trial, most frequent first."""
  kinds = Counter(f"{s}: {r}" for s, r in zip(np.ravel(stage).tolist(), np.ravel(reason).tolist(), strict=True) if s)
  return dict(kinds.most_common())


def movement(distance_m: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
  """How far the object moved, with 1 deg counted as 1 mm."""
  return 1000 * distance_m + np.degrees(angle_rad)


def choose(rows: np.ndarray, data: dict[str, np.ndarray], shaken: np.ndarray | None = None) -> int | None:
  """The candidate with the highest success rate. Among those within one standard error of it, without
  the ones that failed clearly more often when ``shaken`` (outcomes of the same rows; shakes the arm
  could not perform are no failures), the one that moved the object least while closing: the target is
  the TCP pose before that, so moving the object costs the policy reward."""
  rate, valid = success_rate(data["outcome"])
  top = int(np.argmax(rate))
  if rate[top] == 0:
    return None
  # At least one trial's worth: the error of 100 out of 100 is not zero.
  n = max(int(valid[top]), 1)
  margin = max(math.sqrt(rate[top] * (1 - rate[top]) / n), 1 / n) + 1e-9
  close = np.flatnonzero(rate >= rate[top] - margin)
  if shaken is not None:
    lost = (shaken[close] == FAILED).sum(1)
    close = close[lost - lost.min() < WEAKER_SHARE * shaken.shape[1] - 1e-9]
  won = data["outcome"] == SUCCEEDED
  moved = movement(data["grasp_shift_m"], data["grasp_shift_rad"])
  return int(rows[close[int(np.argmin([np.nanmean(moved[k][won[k]]) if won[k].any() else math.inf for k in close]))]])


def format_table(rows: dict[str, Any]) -> str:
  width = max((len(k) for k in rows), default=0)
  return "\n".join(f"{k:<{width}}  {v}" for k, v in rows.items())


def describe_run(summary: dict[str, Any], ranked: list[dict[str, Any]]) -> str:
  """``report.txt``: the whole run on two pages."""
  out = [f"{summary['object']} in {summary['scene']}: {summary['status']}", "", format_table(summary["funnel"])]
  out += ["", "Dropped by the geometric test", format_table(summary["geometry_dropped"])]
  out += ["", "Failures of the nominal attempts", format_table(summary["nominal_failures"])]
  for name, kinds in summary["test_failures"].items():
    out += ["", f"Failures in the {name} trials", format_table(kinds)]

  out += ["", "How far the candidates came, by grid setting"]
  for name, values in summary["by_setting"].items():
    stages = list(dict.fromkeys(s for v in values.values() for s in v))
    out.append(f"{name:>14}" + "".join(f"{s:>20}" for s in stages))
    out += [f"{value:>14}" + "".join(f"{counts.get(s, 0):>20}" for s in stages) for value, counts in values.items()]

  percent = lambda v: "-" if v is None else f"{100 * v:.0f}%"  # noqa: E731
  length = lambda v: "-" if v is None else f"{1000 * v:.1f}"  # noqa: E731
  out += ["", "Tested grasps, best first. Shaken: trials passed/failed/not possible. Means of the successful trials: slip in"]
  out.append("the grip (mm), and how far the closing fingers pushed (mm) and turned (deg) the object")
  out.append(f"{'id':>7}{'azimuth':>9}{'elevation':>11}{'roll':>6}{'gap mm':>8}{'combined':>10}{'final':>7}{'shaken':>9}{'slip':>7}{'push':>7}{'turn':>6}  failures in the last test")
  shaken = lambda v: "-" if v is None else f"{v['passed']}/{v['failed']}/{v['not_possible']}"  # noqa: E731
  angle = lambda v: "-" if v is None else f"{v:.0f}"  # noqa: E731
  for e in ranked:
    m, a, g = e["metrics"], e["achieved_grasp"], e["grid"]
    last = e["failures"].get(FINAL, e["failures"].get(COMBINED, {}))
    out.append(
      f"{e['candidate_id']:>7}{g['azimuth_deg']:>9.0f}{g['elevation_deg']:>11.0f}{g['roll_deg']:>6.0f}{1000 * g['opening_m']:>8.0f}"
      f"{percent(m.get('combined_success_rate')):>10}{percent(m.get('final_success_rate')):>7}{shaken(m.get(DISTURBANCE)):>9}"
      f"{length(a.get('mean_slip_m')):>7}{length(a.get('mean_shift_m')):>7}{angle(a.get('mean_shift_deg')):>6}  " + ", ".join(f"{k} {v}" for k, v in last.items())
    )

  out += ["", "Time (s): in all, and in the planner for loading worlds, IK and planning"]
  out.append(f"{'stage':<22}{'done':>7}{'waves':>7}{'all':>7}{'world':>8}{'ik':>7}{'plan':>7}{'ik goals':>10}{'plans':>8}")
  for name, t in summary["timing"].items():
    cells = [t["count"], t["runs"], t["seconds"], *(t.get(k, 0.0) for k in ("world_seconds", "ik_seconds", "plan_seconds", "ik_problems", "plan_problems"))]
    out.append(f"{name:<22}" + "".join(f"{v:>{w}.0f}" for v, w in zip(cells, (7, 7, 7, 8, 7, 7, 10, 8), strict=True)))
  if "gpu_peak_gib" in summary:
    out.append(f"peak GPU memory of torch: {summary['gpu_peak_gib']} GiB")
  return "\n".join(out)


__all__ = ["Discovery", "STAGES", "choose", "format_table", "plain", "success_rate"]
