"""Scoring, selection and bookkeeping of the grasp discovery, and what is drawn at random. No physics."""

import json
import math

import numpy as np
import pytest
import torch
import yaml


from tabletop_sim.planning.attempt import MEASUREMENTS, Shakes
from tabletop_sim.planning.config import DisturbanceConfig, PlanningConfig
from tabletop_sim.planning.discovery import COMBINED, DISTURBANCE, PERCEPTION, WORKSPACE, Discovery, choose, success_rate
from tabletop_sim.planning.release_starts import _balanced, perturbed_goals
from tabletop_sim.planning.robot_model import pose_error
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


def _data(rates, slips, n=100):
  outcome = np.stack([(np.arange(n) < r * n).astype(int) for r in rates])
  return {"outcome": outcome, "slip_m": np.repeat(np.array(slips)[:, None], n, 1)}


def test_best_grasp_is_the_highest_rate_and_slip_breaks_near_ties():
  rows = np.array([7, 8, 9])
  assert choose(rows, _data([0.6, 0.9, 0.7], [0.0, 0.005, 0.0])) == 8
  assert choose(rows, _data([0.6, 0.90, 0.89], [0.0, 0.005, 0.001])) == 9
  assert choose(rows, _data([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])) is None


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
  cfg = PlanningConfig().with_overrides({"robustness.finalists": 2, **overrides})
  search = FakeDiscovery(scene, task, load_release_task_config(FILES["release_task"]), cfg, tmp_path, "cpu", files=FILES)
  search.true_rates, search.asked = rates, []
  return search


#                 candidate: 0     10    20    30    40
RATES = {
  PERCEPTION: [0.95, 1.00, 0.90, 1.00, 0.20],
  WORKSPACE: [0.90, 0.98, 0.86, 0.96, 1.00],
  DISTURBANCE: [1.00, 0.40, 0.95, 1.00, 1.00],
  COMBINED: [0.84, 0.88, 0.79, 0.91, 1.00],
  "final": [0.86, 0.88, 0.79, 0.90, 1.00],
}


def test_the_specs_example_selects_d(tmp_path):
  """Grasp D: the best combined rate among those that pass the disturbance test."""
  search = _search(tmp_path, RATES)
  summary = search.run()
  assert summary["status"] == "selected"
  best = yaml.safe_load((tmp_path / "best_grasp.yaml").read_text(encoding="utf-8"))
  assert best["candidate_id"] == 30 and best["object"] == "tape"
  assert best["metrics"]["combined_success_rate"] == pytest.approx(0.91)
  assert best["metrics"]["final_success_rate"] == pytest.approx(0.90)
  # Dropped for perception (40) and for shaking (10), they cost no further trials.
  assert [(n, r) for n, r, _ in search.asked] == [
    (PERCEPTION, [0, 1, 2, 3, 4]), (WORKSPACE, [0, 1, 2, 3]), (DISTURBANCE, [0, 1, 2, 3]), (COMBINED, [0, 2, 3]), ("final", [3, 0]),
  ]  # fmt: skip
  ranked = json.loads((tmp_path / "ranked_grasps.json").read_text(encoding="utf-8"))
  assert [e["candidate_id"] for e in ranked[:3]] == [30, 0, 20]
  assert [e["eligible"] for e in ranked] == [True, True, True, False, False]
  assert summary["funnel"] == {
    "Candidates sampled": 100, "Geometrically feasible": 20, "Grasp plans found": 6, "Stable grasps": 0,
    "Transport plans found": 0, "Successful transports": 5, "Robust grasps": 3,
  }  # fmt: skip
  with np.load(tmp_path / "trial_results.npz") as data:
    assert data["combined/outcome"].shape == (3, 100)


def test_no_robust_grasp_is_reported_and_writes_no_target(tmp_path):
  rates = {**RATES, DISTURBANCE: [0.5] * 5}
  (tmp_path / "best_grasp.yaml").write_text("stale: true")
  summary = _search(tmp_path, rates).run()
  assert "disturbance" in summary["status"]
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


def test_spread_keeps_distinct_grasps(tmp_path):
  search = _search(tmp_path, RATES)
  # Fifty near copies and two others.
  p = torch.zeros(52, 7)
  p[:, 3] = 1.0
  p[:50, 0] = torch.linspace(0, 1e-3, 50)
  p[50, 0], p[51, 1] = 0.05, 0.05
  c = Candidates(torch.arange(52), p, torch.full((52,), 0.046))
  kept = search.spread(c, np.arange(52), np.zeros(52), 4)
  assert {50, 51} <= set(kept.tolist()) and len(kept) == 4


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
  keep = scale[_balanced(scale, 30)]
  assert len(keep) == 30 and (keep == 1.0).sum() == 5
  assert abs(int((keep == 0.9).sum()) - int((keep == scale[-1]).sum())) <= 1


