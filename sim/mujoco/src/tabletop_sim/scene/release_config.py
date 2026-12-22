"""Release task configuration (YAML) and its validation.

The release task starts with the manipulated object grasped at the end of the transport and
ends with it placed at its goal. Both poses are the manipulated object's, given in the frame of
the scene's ``reference_object`` (an object, or a group of objects that share a frame)::

  <shared with the grasp task: smoothness / joint-limit / gripper-switch weights,
   reward_normalization, include_is_grasped_obs, grasp_min_force, grasp_max_angle_deg,
   grasp_max_closure, timing, action, curriculum>
  <release rewards and terminations: w_place ... topple_displacement_m>
  domain_randomization: <grasp's, minus size-variant clearance, plus friction.support_object>
  goal_pose_noise: <PoseNoiseSourceConfig>
  goals: <GoalsConfig: transport_goal_pose, release_goal_pose, transport_goal_tolerance>
  start: <StartConfig: dataset, transport_goal_noise, settle_steps_range>

``configs/release/tasks/tape/release_tape.yaml`` lists every option. Poses are
``[x, y, z, qw, qx, qy, qz]``. Where the objects start, and how they are randomized, is the
scene's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from tabletop_sim.scene.config import (
  ActionConfig,
  ConfigError,
  CurriculumConfig,
  DomainRandomizationConfig,
  FrictionCoefficients,
  FrictionRandomizationConfig,
  JointFrictionConfig,
  ObjectPoseNoiseConfig,
  ObjectSizeVariantsConfig,
  PlacementUnit,
  Pose,
  PoseNoiseSourceConfig,
  SceneConfig,
  TimingConfig,
  _check_keys,
  _number,
  _pose,
  _vec,
  read_config,
)

RETREAT_MODES = ("height", "distance")
_REMOVED = {
  "relative_placement": "the scene's reference_object (its nominal pose, symmetry and "
  "pose_randomization) and task.goals",
}
_REMOVED_START = (
  "arrival", "ball_radius", "min_height_above_goal", "tcp_rotation_noise_std_deg", "offset_m",
  "offset_position_noise_std_m", "offset_rotation_noise_std_deg", "transport_clearance",
)


@dataclass(frozen=True)
class TransportToleranceConfig:
  """How far the object may end from the destination the transport was asked for."""

  position_m: float = 0.02
  rotation_deg: float = 10.0
  """Angle to the closest symmetric copy of the requested orientation."""

  @classmethod
  def from_dict(cls, data: Any) -> TransportToleranceConfig:
    where = "task.goals.transport_goal_tolerance"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be a mapping")
    _check_keys(where, data, cls)
    kwargs = {k: _number(f"{where}.{k}", v) for k, v in data.items()}
    for k, v in kwargs.items():
      if v <= 0:
        raise ConfigError(f"{where}.{k} must be positive, got {v}")
    return cls(**kwargs)


@dataclass(frozen=True)
class GoalsConfig:
  """Manipulated object poses in the reference frame (``scene.reference``). At every start the
  reference's orientation is first replaced by its symmetric copy closest to nominal
  (``tasks/common/mdp/symmetry.py::goal_in_world``)."""

  release_goal_pose: Pose
  """Where the object ends up after the release."""
  transport_goal_pose: Pose | None = None
  """Where the held object is when the release policy takes over. None: not specified yet, so
  grasp discovery and start generation refuse the task."""
  transport_goal_tolerance: TransportToleranceConfig = field(default_factory=TransportToleranceConfig)

  def require_transport_goal(self) -> Pose:
    if self.transport_goal_pose is None:
      raise ConfigError(
        "task.goals.transport_goal_pose is not set: give the held object's pose, in the reference "
        "frame, at which the release policy should take over"
      )
    return self.transport_goal_pose

  @classmethod
  def from_dict(cls, data: Any) -> GoalsConfig:
    where = "task.goals"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be a mapping")
    _check_keys(where, data, cls)
    if "release_goal_pose" not in data:
      raise ConfigError(f"{where}.release_goal_pose is required")
    transport = data.get("transport_goal_pose")
    return cls(
      release_goal_pose=_pose(f"{where}.release_goal_pose", data["release_goal_pose"]),
      transport_goal_pose=None if transport is None else _pose(f"{where}.transport_goal_pose", transport),
      transport_goal_tolerance=TransportToleranceConfig.from_dict(data.get("transport_goal_tolerance", {})),
    )


@dataclass(frozen=True)
class TransportGoalNoiseConfig:
  """Perturbation of the transport goal, drawn before the motion is planned: N(0, std) per axis
  of the symmetry-adjusted reference frame, each component clipped at ``clip_sigma`` std. The
  rotation (a rotation vector) turns the object about its own origin. The release goal stays."""

  position_std_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
  rotation_std_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
  clip_sigma: float = 2.0

  @property
  def max_position_m(self) -> float:
    return self.clip_sigma * math.hypot(*self.position_std_m)

  @property
  def max_rotation_deg(self) -> float:
    return self.clip_sigma * math.hypot(*self.rotation_std_deg)

  @classmethod
  def from_dict(cls, data: Any) -> TransportGoalNoiseConfig:
    where = "task.start.transport_goal_noise"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be a mapping")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    for name in ("position_std_m", "rotation_std_deg"):
      if name in data:
        kwargs[name] = _vec(f"{where}.{name}", data[name], 3)
        if min(kwargs[name]) < 0:
          raise ConfigError(f"{where}.{name} must be nonnegative, got {data[name]}")
    if "clip_sigma" in data:
      kwargs["clip_sigma"] = _number(f"{where}.clip_sigma", data["clip_sigma"])
      if kwargs["clip_sigma"] <= 0:
        raise ConfigError(f"{where}.clip_sigma must be positive")
    return cls(**kwargs)


@dataclass(frozen=True)
class StartConfig:
  """The start-state dataset (``scripts/generate_release_starts.py``) and how its states are
  produced; the env checks the dataset was made with these values."""

  dataset: Path | None = None
  """Start-state ``.pt`` file, relative to the task file; its ``.meta.json`` sits beside it.
  None: the env cannot be built until one is generated."""
  transport_goal_noise: TransportGoalNoiseConfig = field(default_factory=TransportGoalNoiseConfig)
  settle_steps_range: tuple[int, int] = (0, 10)
  """Control steps waited at the end of the transport, uniform in [lo, hi], before the state is
  checked and recorded."""

  def __post_init__(self) -> None:
    lo, hi = self.settle_steps_range
    if not (0 <= lo <= hi):
      raise ConfigError("task.start.settle_steps_range must satisfy 0 <= lo <= hi")

  @classmethod
  def from_dict(cls, data: Any, base_dir: Path) -> StartConfig:
    where = "task.start"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be a mapping")
    removed = [k for k in _REMOVED_START if k in data]
    if removed:
      raise ConfigError(
        f"{where}: {removed} belonged to the scripted transport, which is gone. Give "
        "task.goals.transport_goal_pose and task.start.transport_goal_noise instead"
      )
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    if data.get("dataset") is not None:
      if not isinstance(data["dataset"], str) or not data["dataset"]:
        raise ConfigError(f"{where}.dataset must be a non-empty string or null")
      kwargs["dataset"] = (base_dir / data["dataset"]).resolve()
    if "transport_goal_noise" in data:
      kwargs["transport_goal_noise"] = TransportGoalNoiseConfig.from_dict(data["transport_goal_noise"])
    if "settle_steps_range" in data:
      value = data["settle_steps_range"]
      if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
      ):
        raise ConfigError(f"{where}.settle_steps_range must be two integers, got {value!r}")
      kwargs["settle_steps_range"] = (value[0], value[1])
    return cls(**kwargs)


@dataclass(frozen=True)
class ReleaseFrictionConfig(FrictionRandomizationConfig):
  """Grasp's contact-pair friction randomization plus a third interface:
  manipulated object vs. every reference object."""

  support_object: FrictionCoefficients = (0.5, 0.005, 0.0001)

  def __post_init__(self) -> None:
    super().__post_init__()
    value = self.support_object
    if len(value) != 3 or not all(math.isfinite(v) and v > 0 for v in value):
      raise ConfigError(
        "domain_randomization.friction.support_object must be 3 finite positive coefficients"
      )

  @classmethod
  def from_dict(cls, data: Any) -> ReleaseFrictionConfig:
    if not isinstance(data, dict):
      raise ConfigError("task.domain_randomization.friction must be an object")
    rest = {k: v for k, v in data.items() if k != "support_object"}
    base = super().from_dict(rest)
    if "support_object" not in data:
      return base  # type: ignore[return-value]
    value = _vec("task.domain_randomization.friction.support_object", data["support_object"], 3)
    return replace(base, support_object=value)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ReleaseDomainRandomizationConfig:
  """Grasp's domain randomization with object-reference friction and without the size variants'
  reset clearance."""

  stiffness_damping_enabled: bool = False
  stiffness_scale_range: tuple[float, float] = (0.8, 1.2)
  damping_scale_range: tuple[float, float] = (0.8, 1.2)
  object_size_variants: ObjectSizeVariantsConfig = field(default_factory=ObjectSizeVariantsConfig)
  """``enabled`` and ``scales`` only; ``scales`` must be the dataset's."""
  friction: ReleaseFrictionConfig = field(default_factory=ReleaseFrictionConfig)
  object_pose_noise: ObjectPoseNoiseConfig = field(default_factory=ObjectPoseNoiseConfig)
  joint_friction: JointFrictionConfig = field(default_factory=JointFrictionConfig)
  object_pose_delay_s: float = 0.0
  action_hold_probability: float = 0.0

  @classmethod
  def from_dict(cls, data: Any) -> ReleaseDomainRandomizationConfig:
    where = "task.domain_randomization"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    sizes = data.get("object_size_variants")
    if isinstance(sizes, dict) and "clearance" in sizes:
      raise ConfigError(
        f"{where}.object_size_variants.clearance does not apply to release "
        "(the object starts in the hand)"
      )
    shared = {k: v for k, v in data.items() if k != "friction"}
    grasp = DomainRandomizationConfig.from_dict(shared)  # validates the shared options
    kwargs = {f.name: getattr(grasp, f.name) for f in fields(cls) if f.name != "friction"}
    if "friction" in data:
      kwargs["friction"] = ReleaseFrictionConfig.from_dict(data["friction"])
    return cls(**kwargs)


def _default_goal_noise() -> PoseNoiseSourceConfig:
  return PoseNoiseSourceConfig(
    translation_std_m=(0.003, 0.003, 0.003), rotation_std_deg=(2.0, 2.0, 2.0)
  )


def _default_curriculum() -> CurriculumConfig:
  return CurriculumConfig(metric_name="released_frac")


@dataclass(frozen=True)
class ReleaseTaskConfig:
  """Reward, termination, observation and start-state parameters of the release task."""

  goals: GoalsConfig
  start: StartConfig = field(default_factory=StartConfig)

  # Shared with the grasp task (same meaning as in TaskConfig).
  gripper_speed_threshold: float = 0.5
  w_gripper_speed: float = 0.0
  w_joint_pos_limits: float = -10.0
  w_gripper_switch: float = 0.0
  w_joint_vel: float = 0.0
  """Weight (nonpositive) of the sum of squared arm joint velocities (rad/s)^2, every step,
  times the episode's curriculum difficulty: the penalty starts at 0 and reaches full weight
  with the curriculum, so a nonzero weight needs ``curriculum.enabled``. 0 leaves the term out."""
  w_action_rate: float = 0.0
  """Weight (nonpositive) of the change in the arm actions from the previous control step,
  both clipped to [-1, 1] as the action term applies them: sum over the six arm actions of
  (a_t - a_{t-1})^2, up to 24, times the curriculum difficulty as ``w_joint_vel``. Penalizes
  reversals and jumps, not steady motion; the gripper action is left out. The policy sees
  a_{t-1} through the ``last_action`` observation. 0 leaves the term out."""
  reward_normalization: float = 10.0
  include_is_grasped_obs: bool = True
  grasp_min_force: float = 0.2
  grasp_max_angle_deg: float = 110.0
  grasp_max_closure: float = 1.0

  # Release rewards.
  w_place: float = 1.0
  """Weight of ``place = 1 - tanh(place_pos_scale * d_pos + place_rot_scale * d_rot)``."""
  place_pos_scale: float = 30.0
  """1/m."""
  place_rot_scale: float = 2.0
  """1/rad. d_rot is the angle to the closest symmetric goal orientation."""
  w_released: float = 2.0
  """Weight of ``released``: within the tolerances, no finger touches the
  object, the gripper is open, and the object is still."""
  release_pos_tol: float = 0.01
  release_rot_tol_deg: float = 10.0
  release_max_closure: float = 0.5
  """Gripper closure (0 open, 1 closed) at or below which the gripper counts as open."""
  w_retreat: float = 1.0
  """Weight of ``retreat``: once the object is placed, the fingers are off it and the gripper is
  open, a fraction in [0, 1] of how far the TCP has backed away (``retreat_mode``)."""
  retreat_mode: Literal["height", "distance"] = "height"
  """``height``: clamp((tcp_z - object_z) / retreat_height, 0, 1), the TCP risen above the
  object's centre (a block let go from above). ``distance``: clamp(|tcp - object centre| /
  retreat_distance, 0, 1), the TCP that far from the object's centre in any direction (a roll
  hung on a ruler, let go from its side)."""
  retreat_height: float = 0.05
  retreat_distance: float = 0.10
  w_robot_collision: float = -1.0
  """Weight (nonpositive) of the fraction of the control step's substeps in which
  a moving robot part touches the support surface or a reference object (the
  ``touched_relative`` metric logs the reference objects alone)."""
  w_support_disturb: float = -1.0
  """Weight (nonpositive) of the mean over reference objects of
  ``tanh(disturb_pos_scale * displacement + disturb_rot_scale * rotation)``
  from their reset poses."""
  disturb_pos_scale: float = 50.0
  disturb_rot_scale: float = 5.0
  w_terminated: float = -5.0
  """Weight (nonpositive) on the step an episode terminates (drop or topple)."""

  # Opening score. Every step whose gripper command switches to open is scored closeness x
  # (1 - d x (1 - stillness)), d the episode's curriculum difficulty: at d = 0 only closeness
  # to the goal counts, at d = 1 the full product. The episode keeps its lowest score, which
  # scales ``released``, so one hurried or misplaced opening caps the rest of the episode and
  # reopening well later does not repair it. Logged as ``release_quality``, with the lowest of
  # each factor as ``release_stillness`` and ``release_closeness``.
  release_stillness_speed_scale: float = 11.0
  """1/(m/s). Stillness is (1 - tanh(speed_scale * speed)) * (1 - tanh(spin_scale * spin)).
  Used for the stillness scored at an opening and for the object's current stillness inside
  ``released`` (every step). 11 puts the score's midpoint at 0.05 m/s, where a release toward
  the edge of the 25 mm support tops starts to cost sideways margin."""
  release_stillness_spin_scale: float = 0.5
  """1/(rad/s). Spin barely affects whether a released bridge stays on the supports, so it
  is scored leniently (midpoint about 1.1 rad/s)."""
  release_latch_open: bool = False
  """The first open command is final for the episode: every later gripper command is read as
  open. One release decision per episode, so the opening score is
  that decision's, and the policy cannot toggle the gripper. The real arm's release option has to latch the same way."""
  release_closeness_pos_scale: float = 30.0
  """1/m. Closeness at an opening: 1 - tanh(pos_scale x d_pos + rot_scale x d_rot), d_pos and
  d_rot the distance and angle to the nearest symmetric goal (``place``'s kernel form, with its
  own scales)."""
  release_closeness_rot_scale: float = 2.0
  """1/rad, see ``release_closeness_pos_scale``."""

  # Terminations.
  drop_below_goal_m: float = 0.03
  """The object counts as dropped when it is not grasped and its centre is this
  far below the goal centre."""
  topple_tilt_deg: float = 30.0
  topple_displacement_m: float = 0.03
  """A reference object counts as toppled past this tilt or displacement from its reset pose."""

  goal_pose_noise: PoseNoiseSourceConfig = field(default_factory=_default_goal_noise)
  """Error of the actor's goal: one draw at reset, kept for the episode, scaled
  by the episode difficulty. Off unless enabled."""

  timing: TimingConfig = field(default_factory=lambda: TimingConfig(episode_steps=150))
  action: ActionConfig = field(default_factory=ActionConfig)
  domain_randomization: ReleaseDomainRandomizationConfig = field(
    default_factory=ReleaseDomainRandomizationConfig
  )
  curriculum: CurriculumConfig = field(default_factory=_default_curriculum)

  @property
  def object_pose_delay_substeps(self) -> int:
    delay = self.domain_randomization.object_pose_delay_s
    exact = delay / self.timing.sim_dt
    if abs(exact - round(exact)) > 1e-6:
      raise ConfigError(
        f"task.domain_randomization.object_pose_delay_s={delay} must be a multiple of "
        f"timing.sim_dt={self.timing.sim_dt}"
      )
    return round(exact)

  @property
  def command_delay_substeps(self) -> int:
    delay = self.action.command_delay_s
    exact = delay / self.timing.sim_dt
    if abs(exact - round(exact)) > 1e-6:
      raise ConfigError(
        f"task.action.command_delay_s={delay} must be a multiple of timing.sim_dt={self.timing.sim_dt}"
      )
    return round(exact)

  def __post_init__(self) -> None:
    self.goal_pose_noise.validate("task.goal_pose_noise")
    for name in (
      "w_gripper_speed",
      "w_joint_pos_limits",
      "w_gripper_switch",
      "w_joint_vel",
      "w_action_rate",
      "w_robot_collision",
      "w_support_disturb",
      "w_terminated",
    ):
      value = getattr(self, name)
      if not (math.isfinite(value) and value <= 0):
        raise ConfigError(f"task.{name} must be finite and nonpositive, got {value}")
    for name in (
      "gripper_speed_threshold",
      "w_place",
      "w_released",
      "w_retreat",
      "place_pos_scale",
      "place_rot_scale",
      "release_stillness_speed_scale",
      "release_stillness_spin_scale",
      "release_closeness_pos_scale",
      "release_closeness_rot_scale",
      "disturb_pos_scale",
      "disturb_rot_scale",
    ):
      value = getattr(self, name)
      if not (math.isfinite(value) and value >= 0):
        raise ConfigError(f"task.{name} must be finite and nonnegative, got {value}")
    if not 0 < self.grasp_max_closure <= 1:
      raise ConfigError(f"task.grasp_max_closure must be in (0, 1], got {self.grasp_max_closure}")
    if not self.curriculum.enabled:
      raise ConfigError(
        "release needs curriculum.enabled: the opening score and the smoothness penalties are "
        "scaled by the curriculum difficulty, which is 0 without it"
      )
    for name in (
      "release_pos_tol",
      "release_rot_tol_deg",
      "retreat_height",
      "retreat_distance",
      "drop_below_goal_m",
      "topple_tilt_deg",
      "topple_displacement_m",
      "reward_normalization",
    ):
      value = getattr(self, name)
      if not (math.isfinite(value) and value > 0):
        raise ConfigError(f"task.{name} must be finite and positive, got {value}")
    if self.retreat_mode not in RETREAT_MODES:
      raise ConfigError(f"task.retreat_mode must be one of {RETREAT_MODES}, got {self.retreat_mode!r}")
    if not 0.0 <= self.release_max_closure <= 1.0:
      raise ConfigError("task.release_max_closure must be in [0, 1]")
    _ = self.timing.decimation
    _ = self.object_pose_delay_substeps
    _ = self.command_delay_substeps

  def validate_scene(self, scene: SceneConfig) -> PlacementUnit:
    """The scene's reference, which the goals are relative to."""
    if scene.reference is None:
      raise ConfigError(
        f"release needs the scene's 'reference_object' ({scene.scene_name!r} has none): "
        "task.goals are relative to it"
      )
    if scene.support_surface is None:
      raise ConfigError("release needs the scene's 'support_surface'")
    return scene.reference

  @classmethod
  def from_dict(cls, data: dict[str, Any], base_dir: Path) -> ReleaseTaskConfig:
    for name, new in _REMOVED.items():
      if name in data:
        raise ConfigError(
          f"task.{name} was replaced by {new}. Release tasks from before that do not load; see "
          "docs/grasp_planning.md, 'Migrating a release task'"
        )
    _check_keys("task", data, cls)
    if "goals" not in data:
      raise ConfigError("task.goals is required")
    kwargs: dict[str, Any] = {"goals": GoalsConfig.from_dict(data["goals"])}
    for f in fields(cls):
      if f.name not in data or f.name == "goals":
        continue
      value = data[f.name]
      if f.name == "start":
        kwargs[f.name] = StartConfig.from_dict(value, base_dir)
      elif f.name == "timing":
        _check_keys("task.timing", value, TimingConfig)
        kwargs[f.name] = TimingConfig(
          sim_dt=float(value.get("sim_dt", TimingConfig.sim_dt)),
          control_hz=float(value.get("control_hz", TimingConfig.control_hz)),
          episode_steps=int(value.get("episode_steps", 150)),
        )
      elif f.name == "action":
        _check_keys("task.action", value, ActionConfig)
        kwargs[f.name] = ActionConfig(
          **{k: v if k == "ee_goal_interpolation" else float(v) for k, v in value.items()}
        )
      elif f.name == "domain_randomization":
        kwargs[f.name] = ReleaseDomainRandomizationConfig.from_dict(value)
      elif f.name == "curriculum":
        kwargs[f.name] = CurriculumConfig.from_dict({"metric_name": "released_frac", **value})
      elif f.name == "goal_pose_noise":
        kwargs[f.name] = PoseNoiseSourceConfig.from_dict(
          value, "task.goal_pose_noise", _default_goal_noise()
        )
      elif f.name in ("include_is_grasped_obs", "release_latch_open"):
        kwargs[f.name] = bool(value)
      elif f.name == "retreat_mode":
        kwargs[f.name] = value
      else:
        kwargs[f.name] = _number(f"task.{f.name}", value)
    return cls(**kwargs)


def load_release_task_config(path: str | Path) -> ReleaseTaskConfig:
  path = Path(path).resolve()
  return ReleaseTaskConfig.from_dict(read_config(path), base_dir=path.parent)
