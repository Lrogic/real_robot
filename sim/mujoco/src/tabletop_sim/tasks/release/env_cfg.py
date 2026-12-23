"""Build the mjlab environment config for the release task from a scene file
and a release task file. The building blocks it shares with grasp (actions,
entities, sensors, friction pairs, pose noise, viewer, curriculum) are in
``tasks/common``."""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.envs.mdp.rewards import is_terminated
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import SensorCfg
from tabletop_sim import CONFIGS_DIR
from tabletop_sim.embodiments import build_entity_cfg, get_embodiment
from tabletop_sim.scene import SceneConfig, load_scene_config, scene_entity_cfgs
from tabletop_sim.scene.builder import ContactPairGroup, scene_pair_geoms
from tabletop_sim.scene.validation import validate_layout
from tabletop_sim.scene.release_config import ReleaseTaskConfig, load_release_task_config
from tabletop_sim.tasks.common import env_cfg as common_cfg
from tabletop_sim.tasks.common import mdp as common_mdp
from tabletop_sim.tasks.common.env_cfg import (
  ACTION_HOLD_NAME,
  FINGER_SENSORS,
  GRIPPER_ACTION_NAME,
  PERCEPTION_NAME,
  POSE_HISTORY_SENSOR,
)
from tabletop_sim.tasks.release import mdp, starts

COMMAND_NAME = "release_goal"
GOAL_PERCEPTION_NAME = "goal_perception"
SUPPORT_PAIRS = "support_object"
DEFAULT_SCENE = CONFIGS_DIR / "scenes" / "tape" / "tabletop_tape_box_ruler_wxai.yaml"
DEFAULT_TASK = CONFIGS_DIR / "release" / "tasks" / "tape" / "release_tape.yaml"


def contact_sensor_name(target: str) -> str:
  return f"robot_{target}_contact"


def reference_members(scene: SceneConfig) -> tuple[str, ...]:
  """The objects the goal is relative to (one, or a group's members)."""
  assert scene.reference is not None
  return scene.reference.members


def collision_targets(scene: SceneConfig) -> tuple[str, ...]:
  """What the robot is penalized for touching: the support surface and the reference objects."""
  support = scene.support_surface
  surface = (support.object,) if support is not None and support.object is not None else ()
  return (*surface, *scene.touchable_reference)


def _support_pair_group(scene: SceneConfig, task: ReleaseTaskConfig) -> ContactPairGroup:
  names = scene.touchable_reference
  partners = tuple(g for o in scene.objects if o.name in names for g in scene_pair_geoms(o))
  return ContactPairGroup(SUPPORT_PAIRS, partners, task.domain_randomization.friction.support_object)


def _observations(
  task: ReleaseTaskConfig, scene: SceneConfig, ent: common_cfg.Entities
) -> dict[str, ObservationGroupCfg]:
  obs, common_obs = mdp.observations, common_mdp.observations
  supports = reference_members(scene)
  symmetry = scene.manipulated.symmetry

  def terms(critic: bool) -> dict[str, ObservationTermCfg]:
    t = common_cfg.robot_observation_terms(ent)
    if critic:
      t |= {
        "object_pose": ObservationTermCfg(func=common_obs.object_pose, params={"object_cfg": ent.object()}),
        "tcp_to_obj_pose": ObservationTermCfg(
          func=common_obs.tcp_to_obj_pose, params={"tcp_cfg": ent.tcp(), "object_cfg": ent.object()}
        ),
        "obj_to_goal_pose": ObservationTermCfg(
          func=obs.obj_to_goal_pose,
          params={"command_name": COMMAND_NAME, "object_cfg": ent.object()},
        ),
        "support_poses": ObservationTermCfg(
          func=obs.support_poses, params={"support_names": supports}
        ),
      }
      if task.include_is_grasped_obs:
        t["is_grasped"] = ObservationTermCfg(func=common_obs.is_grasped, params=ent.grasp_params(task))
    else:
      perceived = {"perception_name": PERCEPTION_NAME}
      # No object pose in the base frame: ee_pose and tcp_to_obj_pose carry it.
      t |= {
        "tcp_to_obj_pose": ObservationTermCfg(
          func=common_obs.perceived_tcp_to_obj_pose, params={"tcp_cfg": ent.tcp(), **perceived}
        ),
        "obj_to_goal_pose": ObservationTermCfg(
          func=obs.perceived_obj_to_goal_pose,
          params={**perceived, "goal_perception_name": GOAL_PERCEPTION_NAME, "symmetry": symmetry},
        ),
      }
    t["last_action"] = common_cfg.last_action_term()
    return t

  return {
    "actor": ObservationGroupCfg(terms(critic=False), enable_corruption=False),
    "critic": ObservationGroupCfg(terms(critic=True), enable_corruption=False),
  }


def _let_go_params(task: ReleaseTaskConfig, ent: common_cfg.Entities) -> dict:
  """Params of ``let_go_at_goal`` (placed, fingers clear, gripper open)."""
  return {
    "command_name": COMMAND_NAME,
    "object_cfg": ent.object(),
    "pos_tol": task.release_pos_tol,
    "rot_tol_deg": task.release_rot_tol_deg,
    "sensor_names": FINGER_SENSORS,
    "gripper_cfg": ent.gripper(),
    "open_pos": ent.emb.gripper_open,
    "closed_pos": ent.emb.gripper_closed,
    "max_closure": task.release_max_closure,
  }


def _released_params(task: ReleaseTaskConfig, ent: common_cfg.Entities, scaled: bool = True) -> dict:
  """Params of ``released``. ``scaled`` adds the score of the episode's gripper openings
  (rewards); metrics pass ``scaled=False`` to count releases as they are."""
  extra = {"stillness_action_name": GRIPPER_ACTION_NAME} if scaled else {}
  return {
    **extra,
    **_let_go_params(task, ent),
    # The same scales as the stillness scored at an opening (HeldGripperAction).
    "stillness_speed_scale": task.release_stillness_speed_scale,
    "stillness_spin_scale": task.release_stillness_spin_scale,
  }


def _rewards(task: ReleaseTaskConfig, scene: SceneConfig, ent: common_cfg.Entities) -> dict:
  r = mdp.rewards
  n = task.reward_normalization
  supports, collision = reference_members(scene), collision_targets(scene)
  return {
    "place": RewardTermCfg(
      func=r.place,
      weight=task.w_place / n,
      params={
        "command_name": COMMAND_NAME,
        "object_cfg": ent.object(),
        "pos_scale": task.place_pos_scale,
        "rot_scale": task.place_rot_scale,
      },
    ),
    "released": RewardTermCfg(func=r.released, weight=task.w_released / n, params=_released_params(task, ent)),
    "retreat": RewardTermCfg(
      func=r.retreat,
      weight=task.w_retreat / n,
      params={
        "tcp_cfg": ent.tcp(),
        "retreat_height": task.retreat_height,
        "retreat_mode": task.retreat_mode,
        "retreat_distance": task.retreat_distance,
        **_let_go_params(task, ent),
      },
    ),
    "robot_collision": RewardTermCfg(
      func=r.robot_collision,
      weight=task.w_robot_collision / n,
      params={"sensor_names": tuple(contact_sensor_name(c) for c in collision)},
    ),
    "support_disturb": RewardTermCfg(
      func=r.support_disturb,
      weight=task.w_support_disturb / n,
      params={
        "command_name": COMMAND_NAME,
        "support_names": supports,
        "pos_scale": task.disturb_pos_scale,
        "rot_scale": task.disturb_rot_scale,
      },
    ),
    "terminated": RewardTermCfg(func=is_terminated, weight=task.w_terminated / n),
    **common_cfg.limit_rewards(task, ent),
    **common_cfg.smoothness_rewards(task, ent),
    **common_cfg.gripper_switch_rewards(task),
  }


def _terminations(
  task: ReleaseTaskConfig, scene: SceneConfig, ent: common_cfg.Entities
) -> dict[str, TerminationTermCfg]:
  t = mdp.terminations
  return {
    **common_cfg.base_terminations(),
    "object_dropped": TerminationTermCfg(
      func=t.object_dropped,
      params={
        "command_name": COMMAND_NAME,
        "object_cfg": ent.object(),
        "drop_below_goal_m": task.drop_below_goal_m,
        **ent.grasp_params(task),
      },
    ),
    "support_toppled": TerminationTermCfg(
      func=t.support_toppled,
      params={
        "command_name": COMMAND_NAME,
        "support_names": reference_members(scene),
        "tilt_deg": task.topple_tilt_deg,
        "displacement_m": task.topple_displacement_m,
      },
    ),
  }


def _metrics(task: ReleaseTaskConfig, scene: SceneConfig, ent: common_cfg.Entities) -> dict:
  m = mdp.metrics
  goal = lambda: {"command_name": COMMAND_NAME, "object_cfg": ent.object()}  # noqa: E731
  tol = {"pos_tol": task.release_pos_tol, "rot_tol_deg": task.release_rot_tol_deg}
  terms = _terminations(task, scene, ent)
  metrics = {
    # Curriculum default: released steps / max episode length.
    "released_frac": MetricsTermCfg(
      func=m.released_fraction, params=_released_params(task, ent, scaled=False), reduce="sum"
    ),
    "placed_frac": MetricsTermCfg(func=m.placed_fraction, params={**goal(), **tol}, reduce="sum"),
    "final_pos_err": MetricsTermCfg(func=m.position_error, params=goal(), reduce="last"),
    "final_rot_err_deg": MetricsTermCfg(func=m.rotation_error_deg, params=goal(), reduce="last"),
    "grasped_frac": MetricsTermCfg(
      func=common_mdp.metrics.grasped_fraction, params=ent.grasp_params(task), reduce="sum"
    ),
    "dropped": MetricsTermCfg(
      func=m.object_dropped_metric, params=terms["object_dropped"].params, reduce="max"
    ),
    "toppled": MetricsTermCfg(
      func=m.support_toppled_metric, params=terms["support_toppled"].params, reduce="max"
    ),
    # 1 for an episode in which a robot part touched the table or a reference object ...
    "collided": MetricsTermCfg(
      func=m.collided,
      params={"sensor_names": tuple(contact_sensor_name(c) for c in collision_targets(scene))},
      reduce="max",
    ),
  }
  if scene.touchable_reference:
    # ... and the reference objects alone.
    metrics["touched_relative"] = MetricsTermCfg(
      func=m.collided,
      params={"sensor_names": tuple(contact_sensor_name(c) for c in scene.touchable_reference)},
      reduce="max",
    )
  # The lowest score over the episode's gripper openings, and its factors.
  for name in ("release_stillness", "release_closeness", "release_quality"):
    metrics[name] = MetricsTermCfg(
      func=getattr(m, name), params={"action_name": GRIPPER_ACTION_NAME}, reduce="last"
    )
  # Gripper command changes per episode, logged whether or not they are penalized.
  metrics["gripper_switches"] = MetricsTermCfg(
    func=common_mdp.rewards.gripper_switch, params={"action_name": GRIPPER_ACTION_NAME}, reduce="sum"
  )
  return metrics


def make_release_env_cfg_from_configs(
  scene: SceneConfig,
  task: ReleaseTaskConfig,
  action_space: str | None = None,
  num_envs: int = 1,
  check_dataset: bool = True,
) -> ManagerBasedRlEnvCfg:
  reference = task.validate_scene(scene)
  sizes = task.domain_randomization.object_size_variants
  validate_layout(scene, max(sizes.scales) if sizes.enabled else 1.0)
  dataset = task.start.dataset
  if dataset is None:
    raise ValueError("task.start.dataset is not set; generate one with scripts/generate_release_starts.py")
  if check_dataset:
    starts.check_meta(task, scene, starts.read_meta(dataset))
  emb = get_embodiment(scene.robot.embodiment)
  action_space = action_space or scene.robot.action_space
  timing = task.timing
  obj = scene.manipulated
  supports = reference.members
  dr = task.domain_randomization
  if sizes.enabled and obj.primitive != "mesh":
    raise ValueError("domain_randomization.object_size_variants needs a mesh manipulated object")

  events: dict[str, EventTermCfg] = {
    "reset_scene_to_default": EventTermCfg(func=reset_scene_to_default, mode="reset"),
    "restore_start": EventTermCfg(
      func=mdp.RestoreReleaseStart,
      mode="reset",
      params={"dataset": str(dataset), "object_name": obj.name, "support_names": supports},
    ),
  }
  # The arm and grip physics of the start, drawn from the ranges in task.domain_randomization
  # when it was generated; scaled by the curriculum difficulty as a fresh draw would be.
  events["restore_arm_physics"] = EventTermCfg(
    func=common_mdp.physics_state.RestoreArmPhysics,
    mode="reset",
    params={"source": mdp.recorded_physics},
  )
  friction = dr.friction
  pair_groups = common_cfg.friction_pair_groups(scene, emb, friction)
  if pair_groups:
    events["restore_pair_friction"] = EventTermCfg(
      func=common_mdp.physics_state.RestorePairFriction,
      mode="reset",
      params={"source": mdp.recorded_physics, "object_name": obj.name},
    )
  if pair_groups and scene.touchable_reference:
    support_pairs = _support_pair_group(scene, task)
    pair_groups = (*pair_groups, support_pairs)
    events["randomize_support_pair_friction"] = EventTermCfg(
      func=mdp.RandomizeSupportPairFriction,
      mode="reset",
      params={
        "support_cfg": SceneEntityCfg(obj.name, pair_names=(support_pairs.pair_name_pattern,)),
        "sliding_scale_range": friction.sliding_scale_range,
        "torsional_scale_range": friction.torsional_scale_range,
        "rolling_scale_range": friction.rolling_scale_range,
      },
    )

  ent = common_cfg.Entities(emb, obj.name)
  metrics = _metrics(task, scene, ent)

  sensors: tuple[SensorCfg, ...] = common_cfg.finger_sensors(emb, obj.name)
  sensors += tuple(
    common_cfg.robot_contact_sensor(contact_sensor_name(c), emb, c, timing.decimation)
    for c in collision_targets(scene)
  )
  delay_substeps = task.object_pose_delay_substeps
  if delay_substeps > 0:
    sensors += (
      common_mdp.ObjectPoseHistoryCfg(
        name=POSE_HISTORY_SENSOR, object_name=obj.name, delay_substeps=delay_substeps
      ),
    )

  # Order matters: the perceived goal reads this reset's clean goal.
  commands: dict[str, CommandTermCfg] = {
    COMMAND_NAME: mdp.ReleaseGoalCommandCfg(
      support_names=supports, symmetry=obj.symmetry, debug_vis=True
    ),
    GOAL_PERCEPTION_NAME: mdp.PerceivedGoalCfg(
      goal_command_name=COMMAND_NAME, noise=common_cfg.pose_noise(task.goal_pose_noise)
    ),
    PERCEPTION_NAME: common_mdp.PerceivedObjectPoseCfg(
      object_name=obj.name,
      target_lift_height=0.0,  # Its lift goal is unused; release reads PerceivedGoal.
      persistent_bias=common_cfg.pose_noise(dr.object_pose_noise.persistent_bias),
      per_step=common_cfg.pose_noise(dr.object_pose_noise.per_step),
      history_sensor_name=POSE_HISTORY_SENSOR if delay_substeps > 0 else None,
    ),
  }
  if dr.action_hold_probability > 0:
    commands[ACTION_HOLD_NAME] = common_mdp.ActionHoldCfg(probability=dr.action_hold_probability)

  actions = common_cfg.make_actions(emb, action_space, task)  # type: ignore[arg-type]
  actions[GRIPPER_ACTION_NAME] = mdp.HeldGripperActionCfg.from_grasp(  # type: ignore[arg-type]
    actions[GRIPPER_ACTION_NAME],
    latch_open=task.release_latch_open,
    stillness_object=obj.name,
    stillness_speed_scale=task.release_stillness_speed_scale,
    stillness_spin_scale=task.release_stillness_spin_scale,
    closeness_command=COMMAND_NAME,
    closeness_pos_scale=task.release_closeness_pos_scale,
    closeness_rot_scale=task.release_closeness_rot_scale,
  )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      entities=scene_entity_cfgs(scene, build_entity_cfg(emb, name_finger_geoms=friction.enabled), sizes, pair_groups),
      sensors=sensors,
    ),
    observations=_observations(task, scene, ent),
    actions=actions,
    commands=commands,
    events=events,
    rewards=_rewards(task, scene, ent),
    terminations=_terminations(task, scene, ent),
    curriculum={**common_cfg.difficulty_curriculum(task, metrics), **common_cfg.termination_counts()},  # type: ignore[arg-type]
    metrics=metrics,
    viewer=common_cfg.viewer(scene.camera),
    sim=common_cfg.sim_cfg(scene, emb, timing.sim_dt),
    decimation=timing.decimation,
    episode_length_s=timing.episode_steps * timing.step_dt - 1e-6,
    scale_rewards_by_dt=False,
  )


def make_release_env_cfg(
  scene_path: str | Path = DEFAULT_SCENE,
  task_path: str | Path = DEFAULT_TASK,
  action_space: str | None = None,
  num_envs: int = 1,
) -> ManagerBasedRlEnvCfg:
  return make_release_env_cfg_from_configs(
    load_scene_config(scene_path), load_release_task_config(task_path), action_space, num_envs
  )
