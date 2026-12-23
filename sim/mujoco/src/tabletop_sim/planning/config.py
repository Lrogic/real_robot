"""Planning configuration (YAML): the motion planner, the trajectory executor, grasp sampling and
evaluation, and release start generation. ``configs/planning/default.yaml`` lists every option.

It holds algorithm settings only. What a task already defines (closure time, grasp detection,
lift height and threshold, perception noise, physics ranges, goals and their tolerance) is read
from the scene and task files.
"""

from __future__ import annotations

import math
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

from tabletop_sim import CONFIGS_DIR
from tabletop_sim.embodiments import EmbodimentCfg
from tabletop_sim.scene.config import ConfigError, _check_keys, _number, _vec, read_config

DEFAULT_PLANNING = CONFIGS_DIR / "planning" / "default.yaml"
BACKENDS = ("curobo_v2",)
ARM_SPHERES = ("rule", "curobo")


def _positive(where: str, obj: Any, *names: str, zero: bool = False) -> None:
  for name in names:
    value = getattr(obj, name)
    if not (value >= 0 if zero else value > 0):
      raise ConfigError(f"{where}.{name} must be {'nonnegative' if zero else 'positive'}, got {value}")


def _fraction(where: str, obj: Any, *names: str) -> None:
  for name in names:
    if not 0 <= getattr(obj, name) <= 1:
      raise ConfigError(f"{where}.{name} must be in [0, 1], got {getattr(obj, name)}")


def _range(where: str, name: str, value: tuple[float, float], lo: float, hi: float) -> None:
  if not lo <= value[0] <= value[1] <= hi:
    raise ConfigError(f"{where}.{name} must satisfy {lo:g} <= lo <= hi <= {hi:g}, got {list(value)}")


@dataclass(frozen=True)
class PlannerConfig:
  backend: str = "curobo_v2"
  collision_margin_m: float = 0.005
  """Extra clearance of the arm links and the gripper body from the scene. The fingers have none: a
  grasp needs them this close to things."""
  carrying_margin_m: float = 0.020
  """The same for the arm, the fingers and the held object in the transport, where the arm runs up to
  2 cm beside its plan at the speed below. Not in a lift, which starts on the table. A transport goal
  must be clear of the scene by more than this."""
  velocity_scale: float = 0.25
  """Of the embodiment's ``joint_velocity_limits``. At 0.5 the arm ran up to 4 cm beside its plan."""
  acceleration_scale: float = 0.125
  max_acceleration: float = 15.0
  """rad/s^2 at scale 1. cuRobo's default for its arms; not measured on this one."""
  max_jerk: float = 500.0
  max_attempts: int = 5
  timeout_s: float = 5.0
  """A batch gets no further attempt once it has taken this long."""
  batch_size: int = 8
  """Problems solved together, each with its own collision world. On a 32 GB V100, 8 took 9 GiB, 16
  took 17 at the same speed, and 32 did not fit."""
  ik_seeds: int = 32
  trajopt_seeds: int = 4
  position_tolerance_m: float = 0.002
  rotation_tolerance_deg: float = 1.5
  interpolation_dt_s: float = 0.02
  max_motion_s: float = 10.0
  """Longest single motion (an approach, a lift or a transport); a goal that needs longer is refused.
  The GPU holds this much of every path that is tried, whatever its length."""
  arm_spheres: str = "curobo"
  """Where the arm links' spheres come from: ``rule`` (``robot_model.geom_spheres``) or ``curobo``
  (its fit, saved by ``scripts/fit_arm_spheres.py``)."""
  finger_spheres: int | None = None
  """Spheres that stand for each finger. None: ``robot_model.geom_spheres``' rule (40 on the WXAI)."""
  held_object_spheres: int | None = 100
  """Spheres that stand for the carried object. None: as many as cuRobo would take for its size
  (``geometry.automatic_sphere_count``)."""
  symmetry_attempts: int = 8
  """Equivalent goal orientations of a symmetric object that a transport may try, the closest first
  (a ``box`` has 4 at most; ``spin_z`` spreads them evenly over the turn)."""

  def __post_init__(self) -> None:
    where = "planning.planner"
    if self.backend not in BACKENDS:
      raise ConfigError(f"{where}.backend must be one of {BACKENDS}, got {self.backend!r}")
    if self.arm_spheres not in ARM_SPHERES:
      raise ConfigError(f"{where}.arm_spheres must be one of {ARM_SPHERES}, got {self.arm_spheres!r}")
    _positive(where, self, "collision_margin_m", "carrying_margin_m", zero=True)
    _positive(
      where, self, "max_acceleration", "max_jerk", "max_attempts", "timeout_s", "batch_size", "ik_seeds",
      "trajopt_seeds", "position_tolerance_m", "rotation_tolerance_deg", "interpolation_dt_s",
      "max_motion_s", "symmetry_attempts", "velocity_scale", "acceleration_scale",
    )
    for name in ("finger_spheres", "held_object_spheres"):
      if getattr(self, name) is not None:
        _positive(where, self, name)
    _fraction(where, self, "velocity_scale", "acceleration_scale")


@dataclass(frozen=True)
class ExecutionConfig:
  """How planned joint trajectories reach the actuators."""

  command_hz: float | None = None
  """Rate of new joint position targets. null: every physics step, as the policies' IK commands."""
  blend_s: float = 0.3
  """The difference between the last commanded target and the trajectory's start fades out over
  this long, so that taking over from the policy does not jump."""
  settle_gain: float = 4.0
  """At the end of a trajectory the target moves past the final position by this many times the
  remaining joint error: dry friction makes the arm creep up to it slowly otherwise."""
  settle_limit_rad: float = 0.05
  """Largest such correction, per joint."""
  tracking_tolerance_rad: float = 0.3
  """A larger joint tracking error fails the motion."""
  settle_s: float = 0.4
  """Waited at the end of every motion."""
  collision_force_n: float = 1.0
  """A contact the plan did not intend fails the attempt above this force."""

  def __post_init__(self) -> None:
    where = "planning.execution"
    if self.command_hz is not None:
      _positive(where, self, "command_hz")
    _positive(where, self, "blend_s", "settle_gain", "settle_limit_rad", "settle_s", zero=True)
    _positive(where, self, "tracking_tolerance_rad", "collision_force_n")


@dataclass(frozen=True)
class GraspSamplingConfig:
  """Every combination of these is a candidate (``sampling.grasp_grid``)."""

  num_candidates: int | None = None
  """Take only this many of them, at random. None: all."""
  lateral_samples: tuple[int, int] = (5, 5)
  """Positions across the object's extent along the closing direction and across the fingers."""
  depth_samples: int = 5
  azimuths_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
  """Side the gripper comes from, around the object at its nominal pose; 0 is world +x."""
  elevations_deg: tuple[float, ...] = (0.0, 30.0, 60.0, 90.0)
  """Of the approach direction: 90 straight down, 0 horizontal, negative from below."""
  rolls_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
  """Turns of the gripper about the approach direction; 0 closes horizontally."""
  gripper_openings_m: tuple[float, ...] = (0.024, 0.046, 0.080)
  """Total gap between the finger pads before closing (twice one carriage's position)."""

  def __post_init__(self) -> None:
    where = "planning.grasp_sampling"
    _positive(where, self, "depth_samples")
    if self.num_candidates is not None:
      _positive(where, self, "num_candidates")
    if min(self.lateral_samples) < 1:
      raise ConfigError(f"{where}.lateral_samples must be positive, got {list(self.lateral_samples)}")
    for name in ("azimuths_deg", "rolls_deg"):
      angles = getattr(self, name)
      if not angles or min(angles) < -360 or max(angles) > 360:
        raise ConfigError(f"{where}.{name} must list angles in [-360, 360], got {list(angles)}")
    if not self.elevations_deg or min(self.elevations_deg) < -90 or max(self.elevations_deg) > 90:
      raise ConfigError(f"{where}.elevations_deg must list angles in [-90, 90], got {list(self.elevations_deg)}")
    if not self.gripper_openings_m or min(self.gripper_openings_m) <= 0:
      raise ConfigError(f"{where}.gripper_openings_m must list positive gaps")

  def check_openings(self, emb: EmbodimentCfg) -> None:
    lo, hi = 2 * emb.gripper_closed, 2 * emb.gripper_open
    bad = [g for g in self.gripper_openings_m if not lo < g <= hi + 1e-9]
    if bad:
      raise ConfigError(
        f"planning.grasp_sampling.gripper_openings_m {bad}: the total finger gap of {emb.name} is in "
        f"({lo:g}, {hi:g}] m"
      )


@dataclass(frozen=True)
class GraspEvaluationConfig:
  preliminary_transport_ik: bool = False
  """Drop candidates whose sampled grasp has no IK solution at the transport goal, before planning."""
  min_pad_contact: float = 0.05
  """Share of the finger pads' area with object between them."""
  penetration_tolerance_m: float = 0.001
  close_settle_s: float = 0.3
  """Waited after the closure time before the grasp is judged."""
  stable_hold_steps: int = 10
  """Control steps the lifted object must stay grasped and at its lift goal."""
  max_relative_slip_m: float = 0.01
  max_relative_rotation_deg: float = 10.0

  def __post_init__(self) -> None:
    where = "planning.grasp_evaluation"
    _fraction(where, self, "min_pad_contact")
    _positive(where, self, "penetration_tolerance_m", "close_settle_s", zero=True)
    _positive(where, self, "stable_hold_steps", "max_relative_slip_m", "max_relative_rotation_deg")


@dataclass(frozen=True)
class DisturbanceConfig:
  """Shaking of the lifted object: along random directions and about random axes, one sinusoid
  each, with amplitudes and frequencies uniform in the ranges and a smooth start and end."""

  enabled: bool = True
  trials: int = 10
  """Of each finalist. They only rule out finalists that hold clearly worse than others they are tied with."""
  duration_s: float = 3.0
  settle_s: float = 0.5
  translation_amplitude_m: tuple[float, float] = (0.01, 0.03)
  rotation_amplitude_deg: tuple[float, float] = (5.0, 15.0)
  frequency_hz: tuple[float, float] = (0.5, 2.0)
  max_resamples: int = 5
  """Draws of an infeasible motion before the trial is dropped as invalid."""

  def __post_init__(self) -> None:
    where = "planning.robustness.disturbance"
    _positive(where, self, "trials", "duration_s", "max_resamples")
    _positive(where, self, "settle_s", zero=True)
    _range(where, "translation_amplitude_m", self.translation_amplitude_m, 0, 0.2)
    _range(where, "rotation_amplitude_deg", self.rotation_amplitude_deg, 0, 90)
    _range(where, "frequency_hz", self.frequency_hz, 0.01, 20)


@dataclass(frozen=True)
class RobustnessConfig:
  perception_trials: int = 0
  """Pose noise alone, and object placement alone: filters before the combined trials, which have
  both. 0: skipped."""
  workspace_trials: int = 0
  combined_trials: int = 20
  """Pose noise, placement, physics and sizes together, for every candidate on the shortlist."""
  difficulty: float = 1.0
  """Curriculum difficulty of the pose noise and the physics ranges."""
  max_candidates: int = 100
  """The shortlist: of more nominal successes, those that moved the object least, without near copies."""
  closing_weight: float = 2.0
  """How much moving the object while the fingers close counts there, against slipping in the grip later."""
  min_progress_rate: float = 0.5
  """Success rate in the perception and workspace trials below which a candidate is dropped."""
  finalists: int = 10
  finalist_trials: int = 100
  """Combined trials, drawn independently, that decide between the finalists."""
  disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)

  def __post_init__(self) -> None:
    where = "planning.robustness"
    _positive(where, self, "combined_trials", "max_candidates", "finalists")
    _positive(where, self, "perception_trials", "workspace_trials", "finalist_trials", zero=True)
    _fraction(where, self, "difficulty", "min_progress_rate")
    if self.closing_weight < 0:
      raise ConfigError(f"{where}.closing_weight must not be negative, got {self.closing_weight}")


@dataclass(frozen=True)
class ReleaseStartConfig:
  num_rows: int = 50000
  num_envs: int = 2048
  goal_attempts: int = 3
  """Perturbed destinations tried for one grasp before giving up on it."""
  max_waves: int = 200
  """Batches of ``num_envs`` attempts before giving up on ``num_rows``."""

  def __post_init__(self) -> None:
    _positive("planning.release_start_generation", self, "num_rows", "num_envs", "goal_attempts", "max_waves")


@dataclass(frozen=True)
class PlanningConfig:
  planner: PlannerConfig = field(default_factory=PlannerConfig)
  execution: ExecutionConfig = field(default_factory=ExecutionConfig)
  grasp_sampling: GraspSamplingConfig = field(default_factory=GraspSamplingConfig)
  grasp_evaluation: GraspEvaluationConfig = field(default_factory=GraspEvaluationConfig)
  robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
  release_start_generation: ReleaseStartConfig = field(default_factory=ReleaseStartConfig)
  seed: int = 42

  def with_overrides(self, overrides: dict[str, Any]) -> PlanningConfig:
    """A copy with some values replaced, by dotted name; None values are skipped (unset flags)."""
    out = self
    for name, value in overrides.items():
      if value is not None:
        out = _replace_path(out, name.split("."), value)
    return out


def _replace_path(obj: Any, path: list[str], value: Any) -> Any:
  if len(path) > 1:
    value = _replace_path(getattr(obj, path[0]), path[1:], value)
  return replace(obj, **{path[0]: value})


def _parse(where: str, value: Any, kind: Any) -> Any:
  """``value`` from YAML as the annotated type ``kind``."""
  args = typing.get_args(kind)
  if type(None) in args:
    if value is None:
      return None
    kind = next(a for a in args if a is not type(None))
    args = typing.get_args(kind)
  if is_dataclass(kind):
    if not isinstance(value, dict):
      raise ConfigError(f"{where} must be a mapping")
    _check_keys(where, value, kind)
    hints = typing.get_type_hints(kind)
    out = {k: _parse(f"{where}.{k}", v, hints[k]) for k, v in value.items()}
    missing = [f.name for f in fields(kind) if f.name not in out and f.default is MISSING and f.default_factory is MISSING]
    if missing:
      raise ConfigError(f"{where}: missing {missing}")
    return kind(**out)
  if typing.get_origin(kind) is tuple:
    if not isinstance(value, list):
      raise ConfigError(f"{where} must be a list, got {value!r}")
    if args[-1] is not Ellipsis:
      _vec(where, value, len(args))
    return tuple(_parse(f"{where}[{i}]", v, args[0]) for i, v in enumerate(value))
  if kind is bool or kind is str:
    if not isinstance(value, kind):
      raise ConfigError(f"{where} must be a {kind.__name__}, got {value!r}")
    return value
  number = _number(where, value)
  if kind is int:
    if number != math.floor(number):
      raise ConfigError(f"{where} must be an integer, got {value!r}")
    return int(number)
  return number


def load_planning_config(path: str | Path = DEFAULT_PLANNING) -> PlanningConfig:
  return _parse("planning", read_config(path), PlanningConfig)
