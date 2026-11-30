"""Build the mjlab environment config for the grasp-lift-hold task from a scene
JSON and a task JSON."""

from __future__ import annotations

import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_limits, nan_detection, time_out
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, SensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from tabletop_sim import CONFIGS_DIR
from tabletop_sim.embodiments import EmbodimentCfg, build_entity_cfg, get_embodiment
from tabletop_sim.embodiments.base import finger_collision_geoms, load_spec
from tabletop_sim.scene import (
  ACTION_SPACES,
  CameraConfig,
  ConfigError,
  FrictionRandomizationConfig,
  PoseNoiseSourceConfig,
  SceneConfig,
  TaskConfig,
  load_scene_config,
  load_task_config,
  scene_entity_cfgs,
)
from tabletop_sim.scene.builder import ContactPairGroup, PairGeom, scene_pair_geoms
from tabletop_sim.tasks.grasp import mdp

COMMAND_NAME = "grasp"
PERCEPTION_NAME = "object_perception"
ACTION_HOLD_NAME = "action_hold"
GRIPPER_ACTION_NAME = "gripper"
ARM_ACTION_NAME = "arm"
POSE_HISTORY_SENSOR = "object_pose_history"
TABLE_CONTACT_SENSOR = "robot_table_contact"
FINGER_SENSORS = ("left_finger_object_contact", "right_finger_object_contact")
DEFAULT_SCENE = CONFIGS_DIR / "grasp" / "scenes" / "jenga" / "tabletop_jenga_wxai.json"
DEFAULT_TASK = CONFIGS_DIR / "grasp" / "tasks" / "jenga" / "grasp_wxai.json"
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


def _actions(emb: EmbodimentCfg, action_space: str, task: TaskConfig) -> dict[str, ActionTermCfg]:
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


class _Entities:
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

  def grasp_params(self, task: TaskConfig) -> dict:
    return {
      "sensor_names": FINGER_SENSORS,
      "finger_cfg": self.fingers(),
      "finger_outward_axes": self.emb.finger_outward_axes,
      "min_force": task.grasp_min_force,
      "max_angle_deg": task.grasp_max_angle_deg,
    }

  def hold_params(self, task: TaskConfig) -> dict:
    """Shared by the stable_hold reward and the mean_hold_score metric."""
    return {
      "command_name": COMMAND_NAME,
      "object_cfg": self.object(),
      "lift_threshold": task.lift_threshold,
      **self.grasp_params(task),
    }


def robot_observation_terms(ent: _Entities) -> dict[str, ObservationTermCfg]:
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


def smoothness_rewards(
  w_action_rate: float, w_joint_vel: float, n: float, ent: _Entities, by_difficulty: bool
) -> dict[str, RewardTermCfg]:
  """action_rate (clipped arm action change) and joint_vel (squared arm joint speeds), each
  only when its weight is nonzero; ``by_difficulty`` scales both by the curriculum difficulty."""
  r = mdp.rewards
  out: dict[str, RewardTermCfg] = {}
  if w_action_rate != 0:
    out["action_rate"] = RewardTermCfg(
      func=r.action_rate_clipped,
      weight=w_action_rate / n,
      params={"action_name": ARM_ACTION_NAME, "by_difficulty": by_difficulty},
    )
  if w_joint_vel != 0:
    out["joint_vel"] = RewardTermCfg(
      func=r.joint_vel_l2,
      weight=w_joint_vel / n,
      params={"asset_cfg": ent.arm(), "by_difficulty": by_difficulty},
    )
  return out


def _observations(task: TaskConfig, ent: _Entities) -> dict[str, ObservationGroupCfg]:
  obs = mdp.observations

  def terms(critic: bool) -> dict[str, ObservationTermCfg]:
    t = robot_observation_terms(ent)
    v2 = task.smooth_relative_v2
    if critic:
      t |= {
        "object_pose": ObservationTermCfg(
          func=obs.object_pose, params={"object_cfg": ent.object()}
        ),
        **(
          {"tcp_to_obj_pose": ObservationTermCfg(
            func=obs.tcp_to_obj_pose, params={"tcp_cfg": ent.tcp(), "object_cfg": ent.object()}
          )}
          if v2
          else {"tcp_to_obj_pos": ObservationTermCfg(
            func=obs.tcp_to_obj_pos, params={"tcp_cfg": ent.tcp(), "object_cfg": ent.object()}
          )}
        ),
        "obj_to_goal_pos": ObservationTermCfg(
          func=obs.obj_to_goal_pos,
          params={"command_name": COMMAND_NAME, "object_cfg": ent.object()},
        ),
      }
    else:
      perceived = {"perception_name": PERCEPTION_NAME}
      if not v2:
        # v2: no object_pose for the actor; ee_pose and tcp_to_obj_pose carry it.
        t["object_pose"] = ObservationTermCfg(func=obs.perceived_object_pose, params=perceived)
      t |= {
        **(
          {"tcp_to_obj_pose": ObservationTermCfg(
            func=obs.perceived_tcp_to_obj_pose, params={"tcp_cfg": ent.tcp(), **perceived}
          )}
          if v2
          else {"tcp_to_obj_pos": ObservationTermCfg(
            func=obs.perceived_tcp_to_obj_pos, params={"tcp_cfg": ent.tcp(), **perceived}
          )}
        ),
        "obj_to_goal_pos": ObservationTermCfg(
          func=obs.perceived_obj_to_goal_pos, params=perceived
        ),
      }
    if critic and task.include_is_grasped_obs:
      t["is_grasped"] = ObservationTermCfg(func=obs.is_grasped, params=ent.grasp_params(task))
    if v2:
      # The previous arm action, clipped: w_action_rate depends on it.
      t["last_action"] = ObservationTermCfg(func=obs.last_action_clipped, params={"action_name": ARM_ACTION_NAME})
    return t

  # Object pose noise lives in the PERCEPTION_NAME command; observation-manager
  # corruption stays off so it is never applied twice.
  return {
    "actor": ObservationGroupCfg(terms(critic=False), enable_corruption=False),
    "critic": ObservationGroupCfg(terms(critic=True), enable_corruption=False),
  }


def _rewards(task: TaskConfig, ent: _Entities) -> dict[str, RewardTermCfg]:
  r = mdp.rewards
  n = task.reward_normalization
  goal = lambda: {"command_name": COMMAND_NAME, "object_cfg": ent.object()}  # noqa: E731
  rewards = {
    "reach": RewardTermCfg(
      func=r.reach,
      weight=task.w_reach / n,
      params={
        "tcp_cfg": ent.tcp(),
        "object_cfg": ent.object(),
        "scale": task.reach_scale,
      },
    ),
    "grasp": RewardTermCfg(func=r.grasp, weight=task.w_grasp / n, params=ent.grasp_params(task)),
    "lift_target": RewardTermCfg(
      func=r.lift_target,
      weight=task.w_lift_target / n,
      params={**goal(), **ent.grasp_params(task), "scale": task.lift_target_scale},
    ),
    "stable_hold": RewardTermCfg(
      func=r.stable_hold, weight=task.w_hold / n, params=ent.hold_params(task)
    ),
    "arm_speed": RewardTermCfg(
      func=r.joint_speed_excess,
      weight=task.w_arm_speed / n,
      params={"asset_cfg": ent.arm(), "speed_threshold": task.arm_speed_threshold},
    ),
    "gripper_speed": RewardTermCfg(
      func=r.joint_speed_excess,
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
  if task.w_gripper_switch != 0:
    rewards["gripper_switch"] = RewardTermCfg(
      func=r.gripper_switch,
      weight=task.w_gripper_switch / n,
      params={"action_name": GRIPPER_ACTION_NAME},
    )
  rewards |= smoothness_rewards(task.w_action_rate, task.w_joint_vel, n, ent, by_difficulty=True)
  if task.w_table_contact != 0:
    rewards["table_contact"] = RewardTermCfg(
      func=r.table_contact,
      weight=task.w_table_contact / n,
      params={"sensor_name": TABLE_CONTACT_SENSOR},
    )
  return rewards


def _terminations() -> dict[str, TerminationTermCfg]:
  # nan_detection resets an env whose physics state went non-finite (a rare contact blow-up).
  # Without it one such env out of thousands ends training with a NaN observation; with it the
  # env gets a zero reward (the reward manager zeroes NaN), is reset before its observation is
  # computed, and is counted in Episode_Termination/nan_detection. It never fires otherwise.
  return {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "nan_detection": TerminationTermCfg(func=nan_detection),
  }


def _metrics(task: TaskConfig, ent: _Entities) -> dict[str, MetricsTermCfg]:
  m = mdp.metrics
  metrics = {
    # Per-env sum of the unweighted stable_hold reward / that env's own step
    # count, including the final pre-reset step.
    "mean_hold_score": MetricsTermCfg(
      func=mdp.rewards.stable_hold, params=ent.hold_params(task), reduce="mean"
    ),
    "grasped_frac": MetricsTermCfg(
      func=m.grasped_fraction, params=ent.grasp_params(task), reduce="sum"
    ),
    "max_lift": MetricsTermCfg(
      func=m.lift_height,
      params={"command_name": COMMAND_NAME, "object_cfg": ent.object()},
      reduce="max",
    ),
    "grasped_lifted_frac": MetricsTermCfg(
      func=m.grasped_lifted_fraction,
      params={
        **ent.grasp_params(task),
        "command_name": COMMAND_NAME,
        "object_cfg": ent.object(),
        "lift_threshold": task.lift_threshold,
      },
      reduce="sum",
    ),
  }
  if task.w_gripper_switch != 0:
    # Open/close command changes in the episode.
    metrics["gripper_switches"] = MetricsTermCfg(
      func=mdp.rewards.gripper_switch, params={"action_name": GRIPPER_ACTION_NAME}, reduce="sum"
    )
  if task.w_table_contact != 0:
    contact = lambda: {"sensor_name": TABLE_CONTACT_SENSOR}  # noqa: E731
    metrics |= {
      # Fraction of the episode some moving robot part is on the table.
      "table_contact_frac": MetricsTermCfg(
        func=mdp.rewards.table_contact, params=contact(), reduce="mean"
      ),
      # 1 for an episode with any robot-table contact; logged as the fraction
      # of such episodes.
      "table_collision": MetricsTermCfg(func=m.table_touched, params=contact(), reduce="max"),
    }
  return metrics


def _curriculum(
  task: TaskConfig, metrics: dict[str, MetricsTermCfg]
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


def _termination_counts() -> dict[str, CurriculumTermCfg]:
  """Running totals of each termination term since the env was built, logged as
  ``Curriculum/termination_counts/<term>`` (see ``mdp.termination_counts``)."""
  tc = mdp.termination_counts
  return {tc.TERM_NAME: CurriculumTermCfg(func=tc.TerminationCounts)}


def _finger_sensors(emb: EmbodimentCfg, object_name: str) -> tuple[ContactSensorCfg, ...]:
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


def _table_contact_sensor(
  scene: SceneConfig, emb: EmbodimentCfg, task: TaskConfig
) -> ContactSensorCfg:
  """Contacts between the robot's moving bodies (everything below the first
  arm joint, fingers included; never the fixed base) and the support surface
  object, with one force sample per physics substep of a control step."""
  support = scene.support_surface
  if support is None or support.object is None:
    raise ConfigError("task.w_table_contact needs the scene's 'support_surface' to be an object")
  robot_spec = load_spec(emb)  # Owns the joint below; keep it alive while reading it.
  first_moving_body = robot_spec.joint(emb.arm_joint_names[0]).parent.name
  return ContactSensorCfg(
    name=TABLE_CONTACT_SENSOR,
    primary=ContactMatch(mode="subtree", pattern=first_moving_body, entity="robot"),
    secondary=ContactMatch(mode="body", pattern=support.object, entity=support.object),
    fields=("found", "force"),
    reduce="netforce",
    history_length=task.timing.decimation,
  )


def _friction_pair_groups(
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


def _pose_noise(src: PoseNoiseSourceConfig) -> mdp.GaussianPoseNoise:
  return mdp.GaussianPoseNoise(
    enabled=src.enabled,
    translation_std=src.translation_std_m,
    rotation_std=tuple(math.radians(v) for v in src.rotation_std_deg),  # type: ignore[arg-type]
    translation_clip_sigma=src.translation_clip_sigma,
    rotation_clip_sigma=src.rotation_clip_sigma,
  )


def _viewer(camera: CameraConfig) -> ViewerConfig:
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


def make_grasp_env_cfg_from_configs(
  scene: SceneConfig,
  task: TaskConfig,
  action_space: str | None = None,
  num_envs: int = 1,
) -> ManagerBasedRlEnvCfg:
  emb = get_embodiment(scene.robot.embodiment)
  action_space = action_space or scene.robot.action_space
  timing = task.timing
  obj = scene.manipulated

  dr = task.domain_randomization
  size_variants = dr.object_size_variants
  events: dict[str, EventTermCfg] = {
    "reset_scene_to_default": EventTermCfg(func=reset_scene_to_default, mode="reset"),
  }
  placement = {
    "entity_name": obj.name,
    "radius": dr.object_reset_radius,
    "yaw_range_deg": dr.object_reset_yaw_range_deg,
  }
  if size_variants.enabled:
    if obj.primitive != "mesh":
      raise ConfigError(
        f"domain_randomization.object_size_variants needs a mesh manipulated object, "
        f"got {obj.name!r} ({obj.primitive})"
      )
    if scene.support_surface is None:
      raise ConfigError(
        "domain_randomization.object_size_variants needs the scene's 'support_surface'"
      )
    events[f"reset_{obj.name}_xy"] = EventTermCfg(
      func=mdp.ResetObjectOnSupport,
      mode="reset",
      params={
        **placement,
        "support_height": scene.support_height(),
        "clearance": size_variants.clearance,
      },
    )
  else:
    events[f"reset_{obj.name}_xy"] = EventTermCfg(
      func=mdp.reset_object_xy_in_disk_with_yaw, mode="reset", params=placement
    )
  for o in scene.objects:
    if o.name != obj.name and len(o.initial_poses) > 1:
      events[f"reset_{o.name}_pose"] = EventTermCfg(
        func=mdp.reset_object_from_pose_list,
        mode="reset",
        params={"entity_name": o.name, "poses": o.initial_poses},
      )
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
  friction = dr.friction
  pair_groups = _friction_pair_groups(scene, emb, friction)
  if pair_groups:
    # Like the stiffness/damping event, reads the episode difficulty the
    # curriculum manager assigned earlier in the same reset.
    gripper_pairs, table_pairs = pair_groups
    events["randomize_pair_friction"] = EventTermCfg(
      func=mdp.RandomizePairFriction,
      mode="reset",
      params={
        "gripper_cfg": SceneEntityCfg(obj.name, pair_names=(gripper_pairs.pair_name_pattern,)),
        "table_cfg": SceneEntityCfg(obj.name, pair_names=(table_pairs.pair_name_pattern,)),
        "gripper_friction": friction.gripper_object,
        "table_friction": friction.table_object,
        "sliding_scale_range": friction.sliding_scale_range,
        "torsional_scale_range": friction.torsional_scale_range,
        "rolling_scale_range": friction.rolling_scale_range,
      },
    )

  ent = _Entities(emb, obj.name)
  metrics = _metrics(task, ent)
  goal = mdp.GraspGoalCommandCfg(
    object_name=obj.name, target_lift_height=task.target_lift_height, debug_vis=True
  )
  sensors: tuple[SensorCfg, ...] = _finger_sensors(emb, obj.name)
  delay_substeps = task.object_pose_delay_substeps
  if delay_substeps > 0:
    sensors += (
      mdp.ObjectPoseHistoryCfg(
        name=POSE_HISTORY_SENSOR, object_name=obj.name, delay_substeps=delay_substeps
      ),
    )
  if task.w_table_contact != 0:
    sensors += (_table_contact_sensor(scene, emb, task),)
  perception = mdp.PerceivedObjectPoseCfg(
    object_name=obj.name,
    target_lift_height=task.target_lift_height,
    persistent_bias=_pose_noise(dr.object_pose_noise.persistent_bias),
    per_step=_pose_noise(dr.object_pose_noise.per_step),
    history_sensor_name=POSE_HISTORY_SENSOR if delay_substeps > 0 else None,
  )
  commands: dict[str, CommandTermCfg] = {COMMAND_NAME: goal, PERCEPTION_NAME: perception}
  if dr.action_hold_probability > 0:
    commands[ACTION_HOLD_NAME] = mdp.ActionHoldCfg(probability=dr.action_hold_probability)

  nconmax, njmax = contact_budgets(scene)
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      entities=scene_entity_cfgs(
        scene,
        build_entity_cfg(emb, name_finger_geoms=friction.enabled),
        size_variants,
        pair_groups,
      ),
      sensors=sensors,
    ),
    observations=_observations(task, ent),
    actions=_actions(emb, action_space, task),
    commands=commands,
    events=events,
    rewards=_rewards(task, ent),
    terminations=_terminations(),
    curriculum={**_curriculum(task, metrics), **_termination_counts()},
    metrics=metrics,
    viewer=_viewer(scene.camera),
    sim=SimulationCfg(
      nconmax=nconmax,
      njmax=njmax,
      mujoco=MujocoCfg(
        timestep=timing.sim_dt,
        integrator=emb.integrator,
        impratio=emb.impratio,
        cone=emb.cone,
      ),
    ),
    decimation=timing.decimation,
    # Slightly under N steps so float rounding cannot add an extra step.
    episode_length_s=timing.episode_steps * timing.step_dt - 1e-6,
    scale_rewards_by_dt=False,
  )


def make_grasp_env_cfg(
  scene_path: str | Path = DEFAULT_SCENE,
  task_path: str | Path = DEFAULT_TASK,
  action_space: str | None = None,
  num_envs: int = 1,
) -> ManagerBasedRlEnvCfg:
  return make_grasp_env_cfg_from_configs(
    load_scene_config(scene_path), load_task_config(task_path), action_space, num_envs
  )
