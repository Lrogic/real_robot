"""Building blocks of the mjlab environment configs shared by the tasks: entities, actions,
the robot's own observations, smoothness and limit penalties, sensors, friction pairs,
randomization events, curriculum and simulation settings."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from mjlab.envs.mdp import joint_pos_limits, nan_detection, time_out
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from tabletop_sim.embodiments import EmbodimentCfg
from tabletop_sim.embodiments.base import finger_collision_geoms, load_spec
from tabletop_sim.scene import (
  ACTION_SPACES,
  CameraConfig,
  ConfigError,
  FrictionRandomizationConfig,
  PoseNoiseSourceConfig,
  SceneConfig,
  TaskConfig,
)
from tabletop_sim.scene.builder import ContactPairGroup, PairGeom, scene_pair_geoms
from tabletop_sim.tasks.common import mdp

if TYPE_CHECKING:
  from tabletop_sim.scene.config import DomainRandomizationConfig
  from tabletop_sim.scene.release_config import (
    ReleaseDomainRandomizationConfig,
    ReleaseFrictionConfig,
    ReleaseTaskConfig,
  )

PERCEPTION_NAME = "object_perception"
ACTION_HOLD_NAME = "action_hold"
GRIPPER_ACTION_NAME = "gripper"
ARM_ACTION_NAME = "arm"
POSE_HISTORY_SENSOR = "object_pose_history"
FINGER_SENSORS = ("left_finger_object_contact", "right_finger_object_contact")
# Per-world contact / constraint budget. Elliptic cones use several constraint
# rows per contact, and a gripped box can touch the fingers and table at once.
NCONMAX_PER_OBJECT = 32
NJMAX_PER_OBJECT = 192
# Extra per-world budget for each additional collision geom on a compound mesh
# (e.g. convex-decomposed non-convex objects under condim-6 pairs).
NCONMAX_PER_EXTRA_GEOM = 8
NJMAX_PER_EXTRA_GEOM = 48
GRIPPER_PAIRS = "gripper_object"
TABLE_PAIRS = "table_object"


def contact_budgets(scene: SceneConfig) -> tuple[int, int]:
  """Per-world ``(nconmax, njmax)`` scaled by objects and compound collision parts."""
  extra_geoms = sum(max(0, o.num_collision_geoms - 1) for o in scene.objects)
  nconmax = NCONMAX_PER_OBJECT * len(scene.objects) + 32 + NCONMAX_PER_EXTRA_GEOM * extra_geoms
  njmax = NJMAX_PER_OBJECT * len(scene.objects) + 128 + NJMAX_PER_EXTRA_GEOM * extra_geoms
  return nconmax, njmax


# action_space -> (arm control, gripper mode).
_ACTION_SPACE_PARTS = {
  "ee_delta_pose_binary_gripper": ("ee_delta_pose", "binary"),
  "delta_joint_abs_gripper": ("delta_joint", "absolute"),
  "ee_delta_pose_delta_gripper": ("ee_delta_pose", "delta"),
  "delta_joint_delta_gripper": ("delta_joint", "delta"),
}
assert set(_ACTION_SPACE_PARTS) == set(ACTION_SPACES)


def make_actions(
  emb: EmbodimentCfg, action_space: str, task: TaskConfig | ReleaseTaskConfig
) -> dict[str, ActionTermCfg]:
  if action_space not in _ACTION_SPACE_PARTS:
    raise ValueError(f"action_space must be one of {ACTION_SPACES}, got {action_space!r}")
  arm_kind, gripper_mode = _ACTION_SPACE_PARTS[action_space]
  hold = ACTION_HOLD_NAME if task.domain_randomization.action_hold_probability > 0 else None
  if gripper_mode != "binary":
    for name, value in (
      ("action.gripper_goal_time_s", task.action.gripper_goal_time_s),
      ("w_gripper_switch", task.w_gripper_switch),
    ):
      if value != 0:
        raise ConfigError(f"task.{name} needs a binary gripper action space, got {action_space!r}")
  gripper = mdp.GripperActionCfg(
    hold_command_name=hold,
    entity_name="robot",
    joint_name=emb.gripper_actuator_joint,
    open_pos=emb.gripper_open,
    closed_pos=emb.gripper_closed,
    mode=gripper_mode,
    delta_scale=task.action.gripper_delta_scale,
    goal_time_s=task.action.gripper_goal_time_s,
  )
  if arm_kind == "ee_delta_pose":
    arm: ActionTermCfg = mdp.ClippedDifferentialIKActionCfg(
      hold_command_name=hold,
      interpolate_goal=task.action.ee_goal_interpolation,
      command_delay_substeps=task.command_delay_substeps,
      entity_name="robot",
      actuator_names=emb.arm_joint_names,
      frame_type="site",
      frame_name=emb.tcp_site,
      use_relative_mode=True,
      delta_pos_scale=task.action.ee_pos_scale,
      delta_ori_scale=task.action.ee_rot_scale,
      damping=emb.ik.damping,
      max_dq=emb.ik.max_dq,
      position_weight=emb.ik.position_weight,
      orientation_weight=emb.ik.orientation_weight,
      joint_limit_weight=emb.ik.joint_limit_weight,
      posture_weight=emb.ik.posture_weight,
    )
  else:
    for name in ("ee_goal_interpolation", "command_delay_s"):
      if getattr(task.action, name):
        raise ConfigError(
          f"task.action.{name} needs an end-effector action space, got {action_space!r}"
        )
    arm = mdp.DeltaJointPositionActionCfg(
      hold_command_name=hold,
      entity_name="robot",
      joint_names=emb.arm_joint_names,
      scale=task.action.joint_delta_scale,
    )
  return {ARM_ACTION_NAME: arm, GRIPPER_ACTION_NAME: gripper}


class Entities:
  """Fresh ``SceneEntityCfg``s per call, so no two terms share a resolved cfg."""

  def __init__(self, emb: EmbodimentCfg, object_name: str):
    self.emb = emb
    self.object_name = object_name

  def tcp(self) -> SceneEntityCfg:
    return SceneEntityCfg("robot", site_names=(self.emb.tcp_site,), preserve_order=True)

  def arm(self) -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=self.emb.arm_joint_names, preserve_order=True)

  def gripper(self) -> SceneEntityCfg:
    return SceneEntityCfg(
      "robot", joint_names=self.emb.gripper_joint_names, preserve_order=True
    )

  def fingers(self) -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names=self.emb.finger_bodies, preserve_order=True)

  def object(self) -> SceneEntityCfg:
    return SceneEntityCfg(self.object_name)

  def grasp_params(self, task: TaskConfig | ReleaseTaskConfig) -> dict:
    """Parameters of the common ``task_state.is_grasped``."""
    return {
      "sensor_names": FINGER_SENSORS,
      "finger_cfg": self.fingers(),
      "finger_outward_axes": self.emb.finger_outward_axes,
      "min_force": task.grasp_min_force,
      "max_angle_deg": task.grasp_max_angle_deg,
      "gripper_cfg": self.gripper(),
      "open_pos": self.emb.gripper_open,
      "closed_pos": self.emb.gripper_closed,
      "max_closure": task.grasp_max_closure,
    }


def robot_observation_terms(ent: Entities) -> dict[str, ObservationTermCfg]:
  """qpos, qvel, ee_pose and gripper_width: the robot's own observation terms (grasp and release,
  actor and critic)."""
  obs = mdp.observations
  joints = lambda: {"arm_cfg": ent.arm(), "gripper_cfg": ent.gripper()}  # noqa: E731
  return {
    "qpos": ObservationTermCfg(func=obs.joint_pos, params=joints()),
    "qvel": ObservationTermCfg(func=obs.joint_vel, params=joints()),
    "ee_pose": ObservationTermCfg(func=obs.ee_pose, params={"tcp_cfg": ent.tcp()}),
    "gripper_width": ObservationTermCfg(
      func=obs.gripper_width,
      params={
        "gripper_cfg": ent.gripper(),
        "open_pos": ent.emb.gripper_open,
        "closed_pos": ent.emb.gripper_closed,
      },
    ),
  }


def last_action_term() -> ObservationTermCfg:
  """The previous arm action, clipped to [-1, 1]: w_action_rate depends on it."""
  return ObservationTermCfg(
    func=mdp.observations.last_action_clipped, params={"action_name": ARM_ACTION_NAME}
  )


def smoothness_rewards(
  task: TaskConfig | ReleaseTaskConfig, ent: Entities
) -> dict[str, RewardTermCfg]:
  """action_rate (clipped arm action change) and joint_vel (squared arm joint speeds), both
  scaled by the curriculum difficulty; each only when its weight is nonzero."""
  r, n = mdp.rewards, task.reward_normalization
  out: dict[str, RewardTermCfg] = {}
  if task.w_action_rate != 0:
    out["action_rate"] = RewardTermCfg(
      func=r.action_rate_clipped,
      weight=task.w_action_rate / n,
      params={"action_name": ARM_ACTION_NAME},
    )
  if task.w_joint_vel != 0:
    out["joint_vel"] = RewardTermCfg(
      func=r.joint_vel_l2, weight=task.w_joint_vel / n, params={"asset_cfg": ent.arm()}
    )
  return out


def limit_rewards(
  task: TaskConfig | ReleaseTaskConfig, ent: Entities
) -> dict[str, RewardTermCfg]:
  """gripper_speed and joint_pos_limits."""
  n = task.reward_normalization
  return {
    "gripper_speed": RewardTermCfg(
      func=mdp.rewards.joint_speed_excess,
      weight=task.w_gripper_speed / n,
      params={"asset_cfg": ent.gripper(), "speed_threshold": task.gripper_speed_threshold},
    ),
    "joint_pos_limits": RewardTermCfg(
      func=joint_pos_limits,
      weight=task.w_joint_pos_limits / n,
      # Arm only: the gripper may open and close over its full range.
      params={"asset_cfg": ent.arm()},
    ),
  }


def gripper_switch_rewards(task: TaskConfig | ReleaseTaskConfig) -> dict[str, RewardTermCfg]:
  if task.w_gripper_switch == 0:
    return {}
  return {
    "gripper_switch": RewardTermCfg(
      func=mdp.rewards.gripper_switch,
      weight=task.w_gripper_switch / task.reward_normalization,
      params={"action_name": GRIPPER_ACTION_NAME},
    )
  }


def base_terminations() -> dict[str, TerminationTermCfg]:
  # nan_detection resets an env whose physics state went non-finite (a rare contact blow-up).
  # Without it one such env out of thousands ends training with a NaN observation; with it the
  # env gets a zero reward (the reward manager zeroes NaN), is reset before its observation is
  # computed, and is counted in Episode_Termination/nan_detection. It never fires otherwise.
  return {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "nan_detection": TerminationTermCfg(func=nan_detection),
  }


def difficulty_curriculum(
  task: TaskConfig | ReleaseTaskConfig, metrics: dict[str, MetricsTermCfg]
) -> dict[str, CurriculumTermCfg]:
  c = task.curriculum
  if not c.enabled:
    return {}
  metric = metrics.get(c.metric_name)
  if metric is None:
    raise ConfigError(
      f"task.curriculum.metric_name {c.metric_name!r} is not a metric; "
      f"available: {sorted(metrics)}"
    )
  if metric.reduce != "sum":
    raise ConfigError(
      f"task.curriculum.metric_name {c.metric_name!r} must use reduce='sum', "
      f"got {metric.reduce!r}"
    )
  return {
    mdp.curriculum.TERM_NAME: CurriculumTermCfg(
      func=mdp.curriculum.GraspDifficultyCurriculum,
      params={
        "metric_name": c.metric_name,
        "initial_difficulty": c.initial_difficulty,
        "max_difficulty": c.max_difficulty,
        "difficulty_increment": c.difficulty_increment,
        "performance_threshold": c.performance_threshold,
        "min_completed_episodes": c.min_completed_episodes,
      },
    )
  }


def termination_counts() -> dict[str, CurriculumTermCfg]:
  """Running totals of each termination term since the env was built, logged as
  ``Curriculum/termination_counts/<term>`` (see ``mdp.termination_counts``)."""
  tc = mdp.termination_counts
  return {tc.TERM_NAME: CurriculumTermCfg(func=tc.TerminationCounts)}


def finger_sensors(emb: EmbodimentCfg, object_name: str) -> tuple[ContactSensorCfg, ...]:
  return tuple(
    ContactSensorCfg(
      name=sensor_name,
      primary=ContactMatch(mode="body", pattern=body, entity="robot"),
      secondary=ContactMatch(mode="body", pattern=object_name, entity=object_name),
      fields=("found", "force"),
      reduce="netforce",
    )
    for sensor_name, body in zip(FINGER_SENSORS, emb.finger_bodies, strict=True)
  )


def robot_contact_sensor(
  name: str, emb: EmbodimentCfg, target: str, decimation: int
) -> ContactSensorCfg:
  """Contacts between the robot's moving bodies (everything below the first arm joint,
  fingers included; never the fixed base) and the object ``target``, with one force sample
  per physics substep of a control step."""
  robot_spec = load_spec(emb)  # Owns the joint below; keep it alive while reading it.
  first_moving_body = robot_spec.joint(emb.arm_joint_names[0]).parent.name
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="subtree", pattern=first_moving_body, entity="robot"),
    secondary=ContactMatch(mode="body", pattern=target, entity=target),
    fields=("found", "force"),
    reduce="netforce",
    history_length=decimation,
  )


def friction_pair_groups(
  scene: SceneConfig, emb: EmbodimentCfg, friction: FrictionRandomizationConfig
) -> tuple[ContactPairGroup, ...]:
  """Gripper-object and table-object pair groups of the manipulated object;
  none when friction randomization is disabled."""
  if not friction.enabled:
    return ()
  support = scene.support_surface
  if support is None or support.object is None:
    raise ConfigError(
      "domain_randomization.friction needs the scene's 'support_surface' to be an object"
    )
  table = next(o for o in scene.objects if o.name == support.object)
  robot_spec = load_spec(emb)  # Owns the geoms below; keep it alive while reading them.
  left, right = finger_collision_geoms(robot_spec, emb)
  fingers = tuple(PairGeom.from_spec(g, prefix="robot/") for g in (*left, *right))
  return (
    ContactPairGroup(GRIPPER_PAIRS, fingers, friction.gripper_object),
    ContactPairGroup(TABLE_PAIRS, scene_pair_geoms(table), friction.table_object),
  )


def pose_noise(src: PoseNoiseSourceConfig) -> mdp.GaussianPoseNoise:
  return mdp.GaussianPoseNoise(
    enabled=src.enabled,
    translation_std=src.translation_std_m,
    rotation_std=tuple(math.radians(v) for v in src.rotation_std_deg),  # type: ignore[arg-type]
    translation_clip_sigma=src.translation_clip_sigma,
    rotation_clip_sigma=src.rotation_clip_sigma,
  )


def viewer(camera: CameraConfig) -> ViewerConfig:
  eye, target = camera.render_eye, camera.render_target
  fwd = [t - e for e, t in zip(eye, target, strict=True)]
  dist = math.sqrt(sum(f * f for f in fwd))
  return ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=tuple(target),
    distance=dist,
    azimuth=math.degrees(math.atan2(fwd[1], fwd[0])),
    elevation=math.degrees(math.asin(fwd[2] / dist)),
    max_extra_envs=0,
  )


def arm_randomization_events(
  emb: EmbodimentCfg, dr: DomainRandomizationConfig | ReleaseDomainRandomizationConfig
) -> dict[str, EventTermCfg]:
  """Stiffness/damping and joint friction randomization, each only when enabled."""
  events: dict[str, EventTermCfg] = {}
  if dr.stiffness_damping_enabled:
    # Reads each env's episode difficulty, which mjlab's curriculum manager
    # assigns before any reset event runs.
    targets = emb.stiffness_damping
    events["randomize_stiffness_damping"] = EventTermCfg(
      func=mdp.STIFFNESS_DAMPING_EVENTS[targets.damping_source],
      mode="reset",
      params={
        "entity_name": "robot",
        "stiffness_actuators": targets.stiffness_actuators,
        "damping_targets": (
          targets.damping_joints
          if targets.damping_source == "joint"
          else targets.damping_actuators
        ),
        "stiffness_scale_range": dr.stiffness_scale_range,
        "damping_scale_range": dr.damping_scale_range,
      },
    )
  if dr.joint_friction.enabled:
    events["randomize_joint_friction"] = EventTermCfg(
      func=mdp.RandomizeJointFriction,
      mode="reset",
      params={
        "entity_name": "robot",
        "joint_names": emb.arm_joint_names,
        "scale_range": dr.joint_friction.scale_range,
      },
    )
  return events


def pair_friction_events(
  object_name: str,
  pair_groups: tuple[ContactPairGroup, ...],
  friction: FrictionRandomizationConfig | ReleaseFrictionConfig,
) -> dict[str, EventTermCfg]:
  """Gripper-object and table-object friction randomization for the groups of
  :func:`friction_pair_groups`; none when there are none."""
  if not pair_groups:
    return {}
  # Like the stiffness/damping event, reads the episode difficulty the
  # curriculum manager assigned earlier in the same reset.
  gripper_pairs, table_pairs = pair_groups
  event = EventTermCfg(
    func=mdp.RandomizePairFriction,
    mode="reset",
    params={
      "gripper_cfg": SceneEntityCfg(object_name, pair_names=(gripper_pairs.pair_name_pattern,)),
      "table_cfg": SceneEntityCfg(object_name, pair_names=(table_pairs.pair_name_pattern,)),
      "gripper_friction": friction.gripper_object,
      "table_friction": friction.table_object,
      "sliding_scale_range": friction.sliding_scale_range,
      "torsional_scale_range": friction.torsional_scale_range,
      "rolling_scale_range": friction.rolling_scale_range,
    },
  )
  return {"randomize_pair_friction": event}


def sim_cfg(scene: SceneConfig, emb: EmbodimentCfg, sim_dt: float) -> SimulationCfg:
  nconmax, njmax = contact_budgets(scene)
  return SimulationCfg(
    nconmax=nconmax,
    njmax=njmax,
    mujoco=MujocoCfg(
      timestep=sim_dt, integrator=emb.integrator, impratio=emb.impratio, cone=emb.cone
    ),
  )
