"""The planning configuration file: complete, strict, and checked against the robot."""

import pytest
import yaml

from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning.config import DEFAULT_PLANNING, PlanningConfig, load_planning_config
from tabletop_sim.planning.discovery import plain
from tabletop_sim.scene.config import ConfigError


def _write(tmp_path, change):
  data = yaml.safe_load(DEFAULT_PLANNING.read_text(encoding="utf-8"))
  change(data)
  path = tmp_path / "planning.yaml"
  path.write_text(yaml.safe_dump(data), encoding="utf-8")
  return path


def test_default_file_lists_every_option_at_its_default():
  data = yaml.safe_load(DEFAULT_PLANNING.read_text(encoding="utf-8"))
  assert load_planning_config() == PlanningConfig()

  def keys(d):
    return {k: keys(v) for k, v in d.items() if isinstance(v, dict)} | {k: None for k, v in d.items() if not isinstance(v, dict)}

  assert keys(data) == keys(plain(PlanningConfig()))


@pytest.mark.parametrize(
  ("change", "field"),
  [
    (lambda d: d["planner"].update(speed=1), "speed"),
    (lambda d: d["planner"].update(backend="ompl"), "backend"),
    (lambda d: d["planner"].update(arm_spheres="mesh"), "arm_spheres"),
    (lambda d: d["planner"].update(velocity_scale=1.5), "velocity_scale"),
    (lambda d: d["planner"].update(carrying_margin_m=-0.01), "carrying_margin_m"),
    (lambda d: d["planner"].update(max_attempts="many"), "max_attempts"),
    (lambda d: d["grasp_sampling"].update(elevations_deg=[0, 100]), "elevations_deg"),
    (lambda d: d["grasp_sampling"].update(azimuths_deg=[]), "azimuths_deg"),
    (lambda d: d["grasp_sampling"].update(rolls_deg=[0, 400]), "rolls_deg"),
    (lambda d: d["grasp_sampling"].update(gripper_openings_m=[]), "gripper_openings_m"),
    (lambda d: d["robustness"].update(min_progress_rate=90), "min_progress_rate"),
    (lambda d: d["robustness"].update(closing_weight=-1), "closing_weight"),
    (lambda d: d["release_start_generation"].update(num_rows=0), "num_rows"),
  ],
)
def test_mistakes_name_the_field(tmp_path, change, field):
  with pytest.raises(ConfigError, match=field):
    load_planning_config(_write(tmp_path, change))


@pytest.mark.parametrize("name", ["finger_spheres", "held_object_spheres"])
def test_sphere_counts_may_be_left_to_the_rule(tmp_path, name):
  for value in (None, 20):
    path = _write(tmp_path, lambda d, v=value: d["planner"].update({name: v}))
    assert getattr(load_planning_config(path).planner, name) == value
  with pytest.raises(ConfigError, match=name):
    load_planning_config(_write(tmp_path, lambda d: d["planner"].update({name: 0})))


def test_overrides_replace_single_values():
  cfg = PlanningConfig().with_overrides({"robustness.disturbance.trials": 3, "seed": None})
  assert cfg.robustness.disturbance.trials == 3 and cfg.seed == PlanningConfig().seed
  assert cfg.robustness.combined_trials == PlanningConfig().robustness.combined_trials
  with pytest.raises(ConfigError, match="num_candidates"):
    PlanningConfig().with_overrides({"grasp_sampling.num_candidates": -1})


def test_openings_are_total_gaps_within_the_grippers_range():
  emb = get_embodiment("trossen_wxai_base_real_friction_grip")
  PlanningConfig().grasp_sampling.check_openings(emb)
  too_wide = PlanningConfig().with_overrides({"grasp_sampling.gripper_openings_m": (0.05, 2 * emb.gripper_open + 0.01)})
  with pytest.raises(ConfigError, match="gripper_openings_m"):
    too_wide.grasp_sampling.check_openings(emb)
