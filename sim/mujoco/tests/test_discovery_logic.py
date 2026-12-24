"""Scoring, selection and bookkeeping of the grasp discovery, and what is drawn at random. No physics."""

import json
import math
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
import torch
import yaml

from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning import attempt
from tabletop_sim.planning.attempt import MEASUREMENTS, Shakes
from tabletop_sim.planning.config import DisturbanceConfig, PlanningConfig
from tabletop_sim.planning.discovery import COMBINED, DISTURBANCE, FINAL, PERCEPTION, WORKSPACE, Discovery, choose, success_rate
from tabletop_sim.planning.recording import TRIES, failed_tries, load_try
from tabletop_sim.planning.release_starts import balanced, perturbed_goals
from tabletop_sim.planning.planner import Plan
from tabletop_sim.planning.robot_model import pose_error, robot_model
from tabletop_sim.planning.sampling import Candidates
from tabletop_sim.scene.config import GraspCompatibilityConfig, load_grasp_configs, load_scene_config
from tabletop_sim.scene.release_config import TransportGoalNoiseConfig, load_release_task_config
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

FILES = {
  "scene": CONFIGS_DIR / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml",
  "grasp_task": CONFIGS_DIR / "grasp/tasks/tape/grasp_tape_10hz.yaml",
  "release_task": CONFIGS_DIR / "release/tasks/tape/release_tape.yaml",
}


def test_every_failure_counts_and_infeasible_shakes_do_not():
  outcome = np.array([[1, 1, 0, 0], [1, 2, 2, 0], [2, 2, 2, 2]])
  rate, valid = success_rate(outcome)
  assert rate.tolist() == [0.5, 0.5, 0.0] and valid.tolist() == [4, 2, 0]


def _data(rates, pushes, n=100):
  outcome = np.stack([(np.arange(n) < r * n).astype(int) for r in rates])
  return {"outcome": outcome, "grasp_shift_m": np.repeat(np.array(pushes)[:, None], n, 1), "grasp_shift_rad": np.zeros((len(rates), n))}


def test_best_grasp_is_the_highest_rate_and_the_push_breaks_near_ties():
  rows = np.array([7, 8, 9])
  assert choose(rows, _data([0.6, 0.9, 0.7], [0.0, 0.005, 0.0])) == 8
  assert choose(rows, _data([0.6, 0.90, 0.89], [0.0, 0.005, 0.001])) == 9
  assert choose(rows, _data([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])) is None
  # A perfect score of 100 trials is not certain either.
  assert choose(rows, _data([1.0, 0.99, 0.9], [0.005, 0.001, 0.0])) == 8
  twisted = _data([0.90, 0.89, 0.6], [0.001, 0.005, 0.0])
  twisted["grasp_shift_rad"][0] = np.radians(40)  # A twist counts too.
  assert choose(rows, twisted) == 8


def test_shaking_only_rules_out_near_ties_that_hold_clearly_worse():
  rows, data = np.array([7, 8, 9]), _data([0.95, 0.94, 0.80], [0.001, 0.005, 0.0])
  shakes = lambda *passed: np.stack([(np.arange(10) < n).astype(int) for n in passed])  # noqa: E731
  assert choose(rows, data, shakes(7, 10, 10)) == 8  # Three fewer than the best.
  assert choose(rows, data, shakes(8, 10, 10)) == 7  # Two fewer can be luck: the least push.
  assert choose(rows, data, shakes(10, 0, 10)) == 7
  # Compared with the near ties only: 9 is out already. Shakes the arm could not perform do not count.
  assert choose(rows, data, shakes(6, 5, 10)) == 7
  assert choose(rows, data, np.array([[1] + [2] * 9, [1] * 10, [1] * 10])) == 7


class FakeDiscovery(Discovery):
  """The pipeline with success probabilities in place of planning and physics."""

  true_rates: dict

  def nominal(self):
    n = 6
    g = torch.nn.functional.normalize(torch.randn(n, 4, generator=torch.Generator().manual_seed(0)), dim=-1)
    c = Candidates(torch.arange(n) * 10, torch.cat((torch.rand(n, 3), g), -1), torch.full((n,), 0.046))
    self._save("plans", {"counts": {"sampled": 100, "feasible": 20, "planned": n}, "candidates": c, "paths": []})
    outcome = np.array([1, 1, 1, 1, 1, 0])
    return c, [], self._fill({"outcome": outcome, "stage": np.where(outcome, "", "lift"), "reason": np.where(outcome, "", "dropped")}, (n,))

  def _fill(self, out, shape):
    out |= {k: np.full((*shape, w) if w > 1 else shape, 0.001) for k, w in MEASUREMENTS.items()}
    return out

  def _test(self, name, c, rows, count):
    self.asked.append((name, rows.tolist(), count))
    outcome = np.stack([(np.arange(count) < self.true_rates[name][r] * count).astype(int) for r in rows])
    return self._fill({"outcome": outcome, "stage": np.where(outcome, "", "lift"), "reason": np.where(outcome, "", "slipped")}, outcome.shape)

  def _record(self, *_):
    pass


def _search(tmp_path, rates, **overrides):
  scene, task = load_grasp_configs(FILES["scene"], FILES["grasp_task"])
  cfg = PlanningConfig().with_overrides({"robustness.finalists": 2, "robustness.combined_trials": 100, **overrides})
  search = FakeDiscovery(scene, task, load_release_task_config(FILES["release_task"]), cfg, tmp_path, "cpu", files=FILES)
  search.true_rates, search.asked = rates, []
  return search


#                 candidate: 0     10    20    30    40
RATES = {
  PERCEPTION: [0.95, 1.00, 0.90, 1.00, 0.20],
  WORKSPACE: [0.90, 0.98, 0.86, 0.96, 1.00],
  DISTURBANCE: [1.00, 0.40, 0.95, 1.00, 1.00],
  COMBINED: [0.84, 0.88, 0.79, 0.91, 0.50],
  FINAL: [0.86, 0.89, 0.79, 0.90, 0.50],
}


def test_two_rounds_and_shaking_select_the_grasp(tmp_path):
  """Candidates 10 and 30 reach the final and are too close to call there; 10 does not hold when shaken."""
  search = _search(tmp_path, RATES)
  summary = search.run()
  assert summary["status"] == "selected"
  best = yaml.safe_load((tmp_path / "best_grasp.yaml").read_text(encoding="utf-8"))
  assert best["candidate_id"] == 30 and best["object"] == "tape"
  assert best["metrics"]["combined_success_rate"] == pytest.approx(0.91)
  assert best["metrics"]["final_success_rate"] == pytest.approx(0.90)
  assert search.asked == [(COMBINED, [0, 1, 2, 3, 4], 100), (FINAL, [3, 1], 100), (DISTURBANCE, [3, 1], 10)]
  ranked = json.loads((tmp_path / "ranked_grasps.json").read_text(encoding="utf-8"))
  assert [e["candidate_id"] for e in ranked] == [30, 10, 0, 20, 40]
  assert ranked[0]["failures"][FINAL] == {"lift: slipped": 10}
  assert summary["funnel"] == {
    "Candidates sampled": 100, "Geometrically feasible": 20, "Grasp plans found": 6, "Stable grasps": 0,
    "Transport plans found": 0, "Successful transports": 5, "Shortlisted": 5, "Finalists": 2,
  }  # fmt: skip
  with np.load(tmp_path / "trial_results.npz") as data:
    assert data["combined/outcome"].shape == (5, 100) and len(data["grid/azimuth_deg"]) == 6
  report = (tmp_path / "report.txt").read_text(encoding="utf-8")
  assert "lift: slipped" in report and "elevation_deg" in report


class EasyPlanner:
  """Reaches every second grasp and finds a path to every third of those."""

  def __init__(self, scene, *_):
    self.robot, self.ready = robot_model(get_embodiment(scene.robot.embodiment)), torch.zeros(1, 6)

  def update_world(self, world):
    self.count = len(world.scale)

  def solve_ik(self, tcp):
    return SimpleNamespace(success=torch.arange(len(tcp)) % 2 == 0)

  def plan_to_tcp_pose(self, start, tcp):
    n = len(tcp)
    ok = torch.arange(n) % 3 == 0
    return Plan(ok, torch.zeros(n, 4, 6), torch.full((n,), 4), 0.02, np.full(n, "", dtype=object))


def test_the_candidates_of_every_stage_are_kept_for_the_report(tmp_path):
  scene, task = load_grasp_configs(FILES["scene"], FILES["grasp_task"])
  cfg = PlanningConfig().with_overrides({"grasp_sampling.num_candidates": 1500})
  lines = []
  search = Discovery(
    scene, task, load_release_task_config(FILES["release_task"]), cfg, tmp_path, "cpu", planner_factory=EasyPlanner, log=lines.append
  )
  found = search.find_plans()
  ids, counts, c = found["ids"], found["counts"], found["candidates"]
  assert [len(ids[k]) for k in ("sampled", "fits", "reachable")] == [counts[k] for k in ("sampled", "fits", "feasible")]
  assert 0 < counts["planned"] == len(c) < counts["feasible"] < counts["fits"] < 1500
  none = np.zeros(0, dtype=np.int64)
  table = search._by_setting(c, none, none, none)["elevation_deg"]
  assert sum(row["sampled"] for row in table.values()) == 1500
  assert sum(row.get("planned", 0) for row in table.values()) == len(c)
  assert lines[0].startswith("[stage 1 of 8: shape check, 0 min] starting") and "[stage 3 of 8: approach paths" in lines[-1]


class _Trials:
  def __init__(self, scale):
    self.scale = scale

  def __getitem__(self, rows):
    return _Trials(self.scale[rows])

  @staticmethod
  def cat(parts):
    return _Trials(torch.cat([p.scale for p in parts]))


def test_every_trial_of_the_final_keeps_its_own_motion(tmp_path, monkeypatch):
  """Over several waves and object sizes, and with the size it had. The real trial loop, without physics."""
  n, sizes = 8, torch.tensor([0.9, 1.1]).repeat(4)
  xml = "<mujoco><worldbody><body mocap='true'><geom size='.1'/></body><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>"
  model = mujoco.MjModel.from_xml_string(xml)
  data = SimpleNamespace(qpos=torch.zeros(n, 7), mocap_pos=torch.zeros(n, 1, 3), mocap_quat=torch.ones(n, 1, 4))
  # Another mesh for each size; here the mesh number is the size in percent.
  fields = SimpleNamespace(
    geom_dataid=(sizes * 100).round().int()[:, None].repeat(1, 2), geom_pos=torch.zeros(1, 2, 3), geom_quat=torch.zeros(1, 2, 4)
  )
  origins = torch.arange(n)[:, None] * torch.tensor([10.0, 0, 0])
  env = SimpleNamespace(sim=SimpleNamespace(data=data, model=fields, mj_model=model), scene=SimpleNamespace(env_origins=origins))
  sim = SimpleNamespace(num_envs=n, scale=sizes, env=env, step_dt=0.1, idle_trials=lambda: _Trials(sizes))
  executor = SimpleNamespace(observers=[])

  def run(grasps, openings, trials, active, shakes, approach):
    for step in range(30):  # Moves for 10 steps: where to depends on the grasp and the trial.
      data.qpos[:, 0] = origins[:, 0] + grasps[:, 0] + min(step, 10) * trials.scale
      for observe in executor.observers:
        observe()
    ok = trials.scale < 1.0
    words = lambda w: np.where(ok, "", w).astype(object)  # noqa: E731
    values = {k: torch.zeros(n, w) if w > 1 else torch.zeros(n) for k, w in MEASUREMENTS.items()}
    return SimpleNamespace(success=ok, valid=torch.ones(n, dtype=torch.bool), stage=words("lift"), reason=words("slipped"), data=values)

  search = _search(tmp_path, RATES)
  search.num_envs = n
  monkeypatch.setattr("tabletop_sim.planning.discovery.Trials", _Trials)
  monkeypatch.setattr(search, "simulation", lambda _: (sim, executor, SimpleNamespace(run=run)))
  monkeypatch.setattr(search, "_planner", None)
  poses = torch.zeros(3, 7)
  poses[:, 0] = torch.tensor([0.1, 0.2, 0.3])
  c = Candidates(torch.tensor([50, 60, 70]), poses, torch.full((3,), 0.05))
  trials, jobs = _Trials(torch.tensor([0.9, 1.1, 1.1, 0.9, 1.1])), torch.cartesian_prod(torch.tensor([2, 0]), torch.arange(5))
  search._run_jobs(COMBINED, True, c, trials, jobs)
  assert not (tmp_path / TRIES).exists()  # Only the final's.
  search._run_jobs(FINAL, True, c, trials, jobs)
  assert len(list((tmp_path / TRIES).glob("*.npz"))) == 2 and executor.observers == []
  for candidate, x in ((70, 0.3), (50, 0.1)):
    assert failed_tries(tmp_path / TRIES, candidate) == [1, 2, 4]
    for t, scale in enumerate(trials.scale.tolist()):
      kept = load_try(tmp_path / TRIES, candidate, t)
      assert kept["qpos"][[0, 1, -1], 0] == pytest.approx([x, x + scale, x + 10 * scale], abs=1e-4)
      assert len(kept["qpos"]) == len(kept["mocap_pos"]) == 21  # A second after the last movement.
      assert kept["geom_dataid"].tolist() == [round(100 * scale)] * 2
      assert bool(kept["success"]) == (scale < 1) and str(kept["reason"]) == ("" if scale < 1 else "slipped")
  assert load_try(tmp_path / TRIES, 60, 0) is None and failed_tries(tmp_path / TRIES, 60) == []


def test_time_left_counts_waves_and_planning(tmp_path):
  search = _search(tmp_path, RATES)
  search.num_envs, envs = 1000, Counter({0.9: 500, 1.1: 500})
  assert search._time_left(Counter(), envs) is None
  search._measure_pace(1000, 300.0, 200.0)  # 100 s to simulate a wave, 0.2 s of planning a trial.
  search._measure_pace(10, 150.0, 50.0)  # Too small to replace it.
  search._ahead = {FINAL: 1000, DISTURBANCE: 100}
  # One more wave here, two of the final, one of shaking; 1120 trials.
  assert search._time_left(Counter({0.9: 20}), envs) == pytest.approx(4 * 100 + 1120 * 0.2)


def test_optional_filters_drop_grasps_before_the_combined_trials(tmp_path):
  search = _search(tmp_path, RATES, **{"robustness.perception_trials": 20, "robustness.workspace_trials": 50})
  search.run()
  assert [(n, r) for n, r, _ in search.asked][:3] == [
    (PERCEPTION, [0, 1, 2, 3, 4]), (WORKSPACE, [0, 1, 2, 3]), (COMBINED, [0, 1, 2, 3]),
  ]  # fmt: skip


def test_no_robust_grasp_is_reported_and_writes_no_target(tmp_path):
  rates = {**RATES, COMBINED: [0.0] * 5}
  (tmp_path / "best_grasp.yaml").write_text("stale: true")
  summary = _search(tmp_path, rates).run()
  assert "combined" in summary["status"]
  assert not (tmp_path / "best_grasp.yaml").exists()
  assert (tmp_path / "ranked_grasps.json").is_file()


def test_disturbance_test_can_be_turned_off(tmp_path):
  search = _search(tmp_path, RATES, **{"robustness.disturbance.enabled": False})
  search.run()
  assert DISTURBANCE not in [n for n, _, _ in search.asked]
  assert (tmp_path / "best_grasp.yaml").is_file()


def test_selected_grasp_loads_as_the_reward_target(tmp_path):
  _search(tmp_path, RATES).run()
  target = GraspCompatibilityConfig(enabled=True, target_file=tmp_path / "best_grasp.yaml").resolve_target("tape")
  best = yaml.safe_load((tmp_path / "best_grasp.yaml").read_text(encoding="utf-8"))
  assert target.target_position == pytest.approx(tuple(best["target_position"]))
  assert target.target_quaternion == pytest.approx(tuple(best["target_quaternion"]), abs=1e-5)


def test_a_run_continues_only_with_its_own_settings(tmp_path):
  _search(tmp_path, RATES)
  _search(tmp_path, RATES)
  with pytest.raises(ValueError, match="other settings"):
    _search(tmp_path, RATES, seed=1)


def test_saved_configs_load_and_equal_the_originals(tmp_path):
  _search(tmp_path, RATES)
  assert load_scene_config(tmp_path / "resolved_configs/scene.yaml") == load_scene_config(FILES["scene"])
  release = load_release_task_config(tmp_path / "resolved_configs/release_task.yaml")
  assert release == load_release_task_config(FILES["release_task"])


def _nominal(n, push=0.0, twist=0.0, slip=0.0, turn=0.0):
  values = {"grasp_shift_m": push, "grasp_shift_rad": np.radians(twist), "slip_m": slip, "slip_rad": np.radians(turn)}
  return {k: np.broadcast_to(v, n).astype(float).copy() for k, v in values.items()}


def test_the_shortlist_prefers_grasps_that_move_the_object_least(tmp_path):
  search = _search(tmp_path, RATES, **{"robustness.max_candidates": 2})
  p = torch.zeros(5, 7)
  p[:, 0], p[:, 3] = torch.linspace(0, 0.2, 5), 1.0
  c, good = Candidates(torch.arange(5), p, torch.full((5,), 0.046)), np.arange(5)
  # Scores 2 * (mm + deg while closing) + (mm + deg in the grip): 8, 80, 9, 20, 10.
  nominal = _nominal(5, push=[0.004, 0, 0, 0.01, 0.005], twist=[0, 40, 0, 0, 0], slip=[0, 0, 0.005, 0, 0], turn=[0, 0, 4, 0, 0])
  assert search.shortlist(c, good, nominal).tolist() == [0, 2]
  assert search.shortlist(c, good[1:], nominal).tolist() == [2, 4]
  assert search.shortlist(c, good[:2], nominal).tolist() == [0, 1]  # Few enough: all.


def test_the_shortlist_skips_near_copies_of_a_better_grasp(tmp_path):
  search = _search(tmp_path, RATES, **{"robustness.max_candidates": 3})
  # Two near copies, the same pose with another opening, one turned by 10 deg, one 6 mm away.
  p = torch.zeros(5, 7)
  p[:, 3] = 1.0
  p[1, 0], p[4, 0] = 0.002, 0.006
  p[3, 3], p[3, 4] = math.cos(math.radians(5)), math.sin(math.radians(5))
  c = Candidates(torch.arange(5), p, torch.tensor([0.046, 0.046, 0.08, 0.046, 0.046]))
  nominal = _nominal(5, push=[0.001, 0.002, 0.003, 0.004, 0.005])
  assert search.shortlist(c, np.arange(5), nominal).tolist() == [0, 2, 3]


def test_shakes_that_were_not_possible_are_no_score(tmp_path):
  search = _search(tmp_path, RATES)
  real = search._test

  def test(name, c, rows, count):
    out = real(name, c, rows, count)
    if name == DISTURBANCE:
      out["outcome"][0] = 2
    return out

  search._test = test
  search.run()
  best, second = json.loads((tmp_path / "ranked_grasps.json").read_text(encoding="utf-8"))[:2]
  assert best["candidate_id"] == 30  # Not ruled out.
  assert best["metrics"]["disturbance_success_rate"] is None
  assert best["metrics"][DISTURBANCE] == {"passed": 0, "failed": 0, "not_possible": 10}
  assert second["metrics"][DISTURBANCE] == {"passed": 4, "failed": 6, "not_possible": 0}
  report = (tmp_path / "report.txt").read_text(encoding="utf-8")
  assert "0/0/10" in report and "4/6/0" in report


def test_only_the_chosen_envs_are_shaken(monkeypatch):
  """The others go on to the transport, where they fail or succeed for their own reasons."""
  n = 5
  pose, zero, everyone = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]]).repeat(n, 1), torch.zeros(n), torch.ones(n, dtype=torch.bool)
  log = SimpleNamespace(finite=everyone, tracking_error=zero, robot_force=zero)
  plan = Plan(everyone, torch.zeros(n, 2, 6), torch.full((n,), 2), 0.02, np.full(n, "", dtype=object))
  sim = MagicMock(num_envs=n, device="cpu", object_pose=pose, tcp_pose=pose, carriage=zero, grasped=everyone)
  sim.perceived.return_value = sim.grasp_pose.return_value = pose
  sim.task.lift_threshold, sim.task.action.gripper_goal_time_s = 0.02, 0.5
  executor = MagicMock(cfg=PlanningConfig().execution)
  executor.hold.return_value = executor.follow_plan.return_value = log
  goals = MagicMock(transport_goal_tolerance=SimpleNamespace(position_m=0.02, rotation_deg=10.0))
  arrived = iter((everyone, torch.arange(n) != 4))

  def carry(*_, **__):
    ok = next(arrived)
    why = np.where(ok.numpy(), "", "path").astype(object)
    return SimpleNamespace(plan=plan, success=ok, slip_m=zero, slip_rad=zero, position_error=zero, rotation_error=zero, log=log, reason=why)

  monkeypatch.setattr(attempt, "transport_held_object", carry)
  monkeypatch.setattr(attempt, "nearby_goals", lambda *_: None)
  attempts = attempt.GraspAttempts(sim, MagicMock(), executor, PlanningConfig(), goals)
  # Env 0 has no possible shake and goes on without one, env 1 loses the object in it. As in the simulation, so do the idle ones.
  feasible, held = torch.tensor([False, True, True, False, False]), torch.tensor([True, False, True, True, True])
  why = np.where(held.numpy(), "", "dropped").astype(object)
  monkeypatch.setattr(attempts, "_shake", lambda shakes, active: (feasible & active, held, why, {}))
  result = attempts.run(pose, torch.full((n,), 0.04), MagicMock(), shakes=MagicMock(), approach=plan, shake_only=torch.arange(n) < 3)
  assert result.stage.tolist() == ["", "disturbance", "", "", "transport"]
  assert result.valid.tolist() == [True] * 5
  assert result.success.tolist() == [True, False, True, True, False]
  # In the shaking test (no ``shake_only``) an impossible shake ends the attempt, and it does not count.
  arrived = iter((everyone, everyone))
  result = attempts.run(pose, torch.full((n,), 0.04), MagicMock(), shakes=MagicMock(), approach=plan)
  assert result.stage.tolist() == ["disturbance"] * 2 + [""] + ["disturbance"] * 2
  assert result.valid.tolist() == [False, True, True, False, False]


def test_shakes_leave_and_return_smoothly_within_their_ranges():
  cfg = DisturbanceConfig()
  s = Shakes.sample(cfg, 64, 3, "cpu")
  assert torch.equal(s.direction, Shakes.sample(cfg, 64, 3, "cpu").direction)
  start = torch.tensor([[0.4, 0.0, 0.2, 1.0, 0, 0, 0]]).repeat(64, 1)
  t = torch.linspace(0, cfg.duration_s, 601)
  path = s.tcp_path(start, 0, t, cfg.duration_s)
  assert torch.allclose(path[:, 0], start, atol=1e-6) and torch.allclose(path[:, -1], start, atol=1e-5)
  moved = (path[..., :3] - start[:, None, :3]).norm(dim=-1).amax(1)
  assert moved.max() <= cfg.translation_amplitude_m[1] + 1e-5 and moved.min() > 0.5 * cfg.translation_amplitude_m[0]
  e = pose_error(start[:, None].expand(-1, 601, 7).reshape(-1, 7), path.reshape(-1, 7))[:, 3:].norm(dim=-1)
  assert e.max() <= math.radians(cfg.rotation_amplitude_deg[1]) + 1e-3
  speed = path[..., :3].diff(dim=1).norm(dim=-1) / (t[1] - t[0])
  assert speed[:, 0].max() < 0.01 and speed[:, -1].max() < 0.01


def test_transport_goal_noise_is_clipped_and_leaves_other_axes():
  noise = TransportGoalNoiseConfig((0.01, 0.0, 0.02), (0.0, 0.0, 5.0), 2.0)
  goal = (0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0)
  goals = perturbed_goals(goal, noise, 2000, 3, torch.Generator().manual_seed(0))
  assert goals.shape == (2000, 3, 7)
  d = goals.reshape(-1, 7) - torch.tensor(goal)
  assert d[:, 0].abs().max() <= 0.0201 and d[:, 2].abs().max() <= 0.0401 and d[:, 1].abs().max() < 1e-6
  assert d[:, 0].std() == pytest.approx(0.0095, abs=0.001)
  turn = 2 * torch.atan2(goals[..., 6], goals[..., 3])
  assert turn.abs().max() <= math.radians(10.01) and goals[..., 4:6].abs().max() < 1e-6
  assert not torch.equal(goals[:, 0], goals[:, 1])


def test_dataset_rows_are_taken_from_every_size():
  scale = torch.tensor([0.9] * 50 + [1.0] * 5 + [1.1] * 50)
  keep = scale[balanced(scale, 30)]
  assert len(keep) == 30 and (keep == 1.0).sum() == 5
  assert abs(int((keep == 0.9).sum()) - int((keep == scale[-1]).sum())) <= 1


