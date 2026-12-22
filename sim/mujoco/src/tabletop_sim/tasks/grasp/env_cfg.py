"""Build the mjlab environment config for the grasp-lift-hold task from a scene
file and a task file."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactSensorCfg, SensorCfg
from tabletop_sim import CONFIGS_DIR
from tabletop_sim.embodiments import EmbodimentCfg, build_entity_cfg, get_embodiment
from tabletop_sim.scene import (
  ConfigError,
  SceneConfig,
  TaskConfig,
  load_grasp_configs,
  scene_entity_cfgs,
)
from tabletop_sim.scene.validation import validate_layout
from tabletop_sim.tasks.common import env_cfg as common_cfg
from tabletop_sim.tasks.common import mdp as common_mdp
from tabletop_sim.tasks.common.env_cfg import (
  ACTION_HOLD_NAME,
  ARM_ACTION_NAME,
  GRIPPER_ACTION_NAME,
  PERCEPTION_NAME,
  POSE_HISTORY_SENSOR,
)
from tabletop_sim.tasks.grasp import mdp

COMMAND_NAME = "grasp"
TABLE_CONTACT_SENSOR = "robot_table_contact"
DEFAULT_SCENE = CONFIGS_DIR / "scenes" / "jenga" / "tabletop_jenga_wxai.yaml"
DEFAULT_TASK = CONFIGS_DIR / "grasp" / "tasks" / "jenga" / "grasp_wxai.yaml"


def hold_params(task: TaskConfig, ent: common_cfg.Entities) -> dict:
  """Shared by the stable_hold reward and the mean_hold_score metric."""
  return {
    "command_name": COMMAND_NAME,
    "object_cfg": ent.object(),
    "lift_threshold": task.lift_threshold,
    **ent.grasp_params(task),
  }


def compat_params(task: TaskConfig, scene: SceneConfig, ent: common_cfg.Entities) -> dict:
  """Shared by the grasp_compatibility reward and its metrics."""
  return {
    "tcp_cfg": ent.tcp(),
    "object_cfg": ent.object(),
    **common_mdp.grasp_compatibility.config_params(task.grasp_compatibility, scene),
  }


def _observations(
  task: TaskConfig, ent: common_cfg.Entities
) -> dict[str, ObservationGroupCfg]:
  obs, common_obs = mdp.observations, common_mdp.observations

  def terms(critic: bool) -> dict[str, ObservationTermCfg]:
    t = common_cfg.robot_observation_terms(ent)
    if critic:
      t |= {
        "object_pose": ObservationTermCfg(
          func=common_obs.object_pose, params={"object_cfg": ent.object()}
        ),
        "tcp_to_obj_pose": ObservationTermCfg(
          func=common_obs.tcp_to_obj_pose,
          params={"tcp_cfg": ent.tcp(), "object_cfg": ent.object()},
        ),
        "obj_to_goal_pos": ObservationTermCfg(
          func=obs.obj_to_goal_pos,
          params={"command_name": COMMAND_NAME, "object_cfg": ent.object()},
        ),
      }
      if task.include_is_grasped_obs:
        t["is_grasped"] = ObservationTermCfg(
          func=common_obs.is_grasped, params=ent.grasp_params(task)
        )
    else:
      # No object pose in the base frame: ee_pose and tcp_to_obj_pose carry it.
      perceived = {"perception_name": PERCEPTION_NAME}
      t |= {
        "tcp_to_obj_pose": ObservationTermCfg(
          func=common_obs.perceived_tcp_to_obj_pose, params={"tcp_cfg": ent.tcp(), **perceived}
        ),
        "obj_to_goal_pos": ObservationTermCfg(
          func=obs.perceived_obj_to_goal_pos, params=perceived
        ),
      }
    t["last_action"] = common_cfg.last_action_term()
    return t

  # Object pose noise lives in the PERCEPTION_NAME command; observation-manager
  # corruption stays off so it is never applied twice.
  return {
    "actor": ObservationGroupCfg(terms(critic=False), enable_corruption=False),
    "critic": ObservationGroupCfg(terms(critic=True), enable_corruption=False),
  }


def _rewards(task: TaskConfig, scene: SceneConfig, ent: common_cfg.Entities) -> dict[str, RewardTermCfg]:
  r = mdp.rewards
  n = task.reward_normalization
  goal = lambda: {"command_name": COMMAND_NAME, "object_cfg": ent.object()}  # noqa: E731
  # What draws the TCP in: a desired grasp when there is one, else the object itself. Never both.
  if task.grasp_compatibility.enabled:
    approach = {
      "grasp_compatibility": RewardTermCfg(
        func=common_mdp.grasp_compatibility.grasp_compatibility,
        weight=task.grasp_compatibility.weight / n,
        params=compat_params(task, scene, ent),
      )
    }
  else:
    approach = {
      "reach": RewardTermCfg(
        func=r.reach,
        weight=task.w_reach / n,
        params={
          "tcp_cfg": ent.tcp(),
          "object_cfg": ent.object(),
          "scale": task.reach_scale,
        },
      )
    }
  rewards = {
    **approach,
    "grasp": RewardTermCfg(func=r.grasp, weight=task.w_grasp / n, params=ent.grasp_params(task)),
    "lift_target": RewardTermCfg(
      func=r.lift_target,
      weight=task.w_lift_target / n,
      params={**goal(), **ent.grasp_params(task), "scale": task.lift_target_scale},
    ),
    "stable_hold": RewardTermCfg(
      func=r.stable_hold, weight=task.w_hold / n, params=hold_params(task, ent)
    ),
    **common_cfg.limit_rewards(task, ent),
    **common_cfg.gripper_switch_rewards(task),
    **common_cfg.smoothness_rewards(task, ent),
  }
  if task.w_table_contact != 0:
    rewards["table_contact"] = RewardTermCfg(
      func=common_mdp.rewards.table_contact,
      weight=task.w_table_contact / n,
      params={"sensor_name": TABLE_CONTACT_SENSOR},
    )
  return rewards


def _metrics(task: TaskConfig, scene: SceneConfig, ent: common_cfg.Entities) -> dict[str, MetricsTermCfg]:
  m = mdp.metrics
  metrics = {
    # Per-env sum of the unweighted stable_hold reward / that env's own step
    # count, including the final pre-reset step.
    "mean_hold_score": MetricsTermCfg(
      func=mdp.rewards.stable_hold, params=hold_params(task, ent), reduce="mean"
    ),
    "grasped_frac": MetricsTermCfg(
      func=common_mdp.metrics.grasped_fraction, params=ent.grasp_params(task), reduce="sum"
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
  if task.grasp_compatibility.enabled:
    # Unweighted compatibility reward, mean over all steps; the TCP errors to the desired
    # grasp only over grasped-and-lifted steps (see GraspedLiftedPoseError).
    metrics["grasp_compatibility"] = MetricsTermCfg(
      func=common_mdp.grasp_compatibility.grasp_compatibility,
      params=compat_params(task, scene, ent),
      reduce="mean",
    )
    for name, quantity in (("grasp_position_error", "position_cm"), ("grasp_orientation_error", "orientation_deg")):
      metrics[name] = MetricsTermCfg(
        func=m.GraspedLiftedPoseError,
        params={
          "quantity": quantity,
          **compat_params(task, scene, ent),
          **ent.grasp_params(task),
          "command_name": COMMAND_NAME,
          "lift_threshold": task.lift_threshold,
        },
        reduce="last",
      )
  if task.w_gripper_switch != 0:
    # Open/close command changes in the episode.
    metrics["gripper_switches"] = MetricsTermCfg(
      func=common_mdp.rewards.gripper_switch, params={"action_name": GRIPPER_ACTION_NAME}, reduce="sum"
    )
  if task.w_table_contact != 0:
    contact = lambda: {"sensor_name": TABLE_CONTACT_SENSOR}  # noqa: E731
    metrics |= {
      # Fraction of the episode some moving robot part is on the table.
      "table_contact_frac": MetricsTermCfg(
        func=common_mdp.rewards.table_contact, params=contact(), reduce="mean"
      ),
      # 1 for an episode with any robot-table contact; logged as the fraction
      # of such episodes.
      "table_collision": MetricsTermCfg(func=m.table_touched, params=contact(), reduce="max"),
    }
  return metrics


def placement_events(scene: SceneConfig, task: TaskConfig) -> dict[str, EventTermCfg]:
  """Reset events that place the scene's objects (after ``reset_scene_to_default`` put each at
  its nominal pose): the manipulated object, then every other object or group that is
  randomized or has several start poses."""
  obj = scene.manipulated
  sizes = task.domain_randomization.object_size_variants
  placement = {
    "entity_name": obj.name,
    "radius": obj.pose_randomization.xy_radius,
    "yaw_range_deg": obj.pose_randomization.yaw_range_deg,
  }
  events: dict[str, EventTermCfg] = {}
  if sizes.enabled:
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
      params={**placement, "support_height": scene.support_height(), "clearance": sizes.clearance},
    )
  else:
    events[f"reset_{obj.name}_xy"] = EventTermCfg(
      func=mdp.reset_object_xy_in_disk_with_yaw, mode="reset", params=placement
    )
  for unit in scene.placement_units:
    if unit.name == obj.name:
      continue
    if unit.pose_randomization.enabled:
      events[f"reset_{unit.name}_pose"] = EventTermCfg(
        func=mdp.reset_unit_in_disk_with_yaw,
        mode="reset",
        params={
          "entity_names": unit.members,
          "frame_position": unit.nominal_pose[:3],
          "radius": unit.pose_randomization.xy_radius,
          "yaw_range_deg": unit.pose_randomization.yaw_range_deg,
        },
      )
    elif unit.name == unit.members[0] and len(scene.object(unit.name).initial_poses) > 1:
      events[f"reset_{unit.name}_pose"] = EventTermCfg(
        func=mdp.reset_object_from_pose_list,
        mode="reset",
        params={"entity_name": unit.name, "poses": scene.object(unit.name).initial_poses},
      )
  return events


def _table_contact_sensor(
  scene: SceneConfig, emb: EmbodimentCfg, task: TaskConfig
) -> ContactSensorCfg:
  support = scene.support_surface
  if support is None or support.object is None:
    raise ConfigError("task.w_table_contact needs the scene's 'support_surface' to be an object")
  return common_cfg.robot_contact_sensor(
    TABLE_CONTACT_SENSOR, emb, support.object, task.timing.decimation
  )


def make_grasp_env_cfg_from_configs(
  scene: SceneConfig,
  task: TaskConfig,
  action_space: str | None = None,
  num_envs: int = 1,
) -> ManagerBasedRlEnvCfg:
  sizes = task.domain_randomization.object_size_variants
  validate_layout(scene, max(sizes.scales) if sizes.enabled else 1.0)
  task = replace(
    task, grasp_compatibility=task.grasp_compatibility.resolve_target(scene.manipulated_object)
  )
  emb = get_embodiment(scene.robot.embodiment)
  action_space = action_space or scene.robot.action_space
  timing = task.timing
  obj = scene.manipulated

  dr = task.domain_randomization
  size_variants = dr.object_size_variants
  events: dict[str, EventTermCfg] = {
    "reset_scene_to_default": EventTermCfg(func=reset_scene_to_default, mode="reset"),
  }
  events |= placement_events(scene, task)
  events |= common_cfg.arm_randomization_events(emb, dr)
  friction = dr.friction
  pair_groups = common_cfg.friction_pair_groups(scene, emb, friction)
  events |= common_cfg.pair_friction_events(obj.name, pair_groups, friction)

  ent = common_cfg.Entities(emb, obj.name)
  metrics = _metrics(task, scene, ent)
  goal = mdp.GraspGoalCommandCfg(
    object_name=obj.name, target_lift_height=task.target_lift_height, debug_vis=True
  )
  sensors: tuple[SensorCfg, ...] = common_cfg.finger_sensors(emb, obj.name)
  delay_substeps = task.object_pose_delay_substeps
  if delay_substeps > 0:
    sensors += (
      common_mdp.ObjectPoseHistoryCfg(
        name=POSE_HISTORY_SENSOR, object_name=obj.name, delay_substeps=delay_substeps
      ),
    )
  if task.w_table_contact != 0:
    sensors += (_table_contact_sensor(scene, emb, task),)
  perception = common_mdp.PerceivedObjectPoseCfg(
    object_name=obj.name,
    target_lift_height=task.target_lift_height,
    persistent_bias=common_cfg.pose_noise(dr.object_pose_noise.persistent_bias),
    per_step=common_cfg.pose_noise(dr.object_pose_noise.per_step),
    history_sensor_name=POSE_HISTORY_SENSOR if delay_substeps > 0 else None,
  )
  commands: dict[str, CommandTermCfg] = {COMMAND_NAME: goal, PERCEPTION_NAME: perception}
  if dr.action_hold_probability > 0:
    commands[ACTION_HOLD_NAME] = common_mdp.ActionHoldCfg(probability=dr.action_hold_probability)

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
    actions=common_cfg.make_actions(emb, action_space, task),
    commands=commands,
    events=events,
    rewards=_rewards(task, scene, ent),
    terminations=common_cfg.base_terminations(),
    curriculum={**common_cfg.difficulty_curriculum(task, metrics), **common_cfg.termination_counts()},
    metrics=metrics,
    viewer=common_cfg.viewer(scene.camera),
    sim=common_cfg.sim_cfg(scene, emb, timing.sim_dt),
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
    *load_grasp_configs(scene_path, task_path), action_space, num_envs
  )
