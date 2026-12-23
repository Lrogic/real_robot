"""Release task config: schema, validation, and the dataset metadata check."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tabletop_sim import CONFIGS_DIR
from tabletop_sim.scene import ConfigError, load_scene_config, read_config
from tabletop_sim.scene.config import load_grasp_configs
from tabletop_sim.scene.release_config import ReleaseTaskConfig, load_release_task_config
from tabletop_sim.tasks.release import starts

TASKS = sorted((CONFIGS_DIR / "release" / "tasks").glob("*/*.yaml"))
SCENES = CONFIGS_DIR / "scenes"
TAPE_TASK = CONFIGS_DIR / "release" / "tasks" / "tape" / "release_tape.yaml"
TAPE_SCENE = SCENES / "tape" / "tabletop_tape_box_ruler_wxai.yaml"
TOWER_TASK = CONFIGS_DIR / "release" / "tasks" / "jenga" / "release_tower_wxai.yaml"
TOWER_SCENE = SCENES / "jenga" / "tabletop_jenga_tower_wxai.yaml"
BRIDGE_TASK = CONFIGS_DIR / "release" / "tasks" / "jenga" / "release_bridge_wide_10hz_ramp_wxai.yaml"
BRIDGE_SCENE = SCENES / "jenga" / "tabletop_jenga_bridge_wxai.yaml"
STACK_TASK = CONFIGS_DIR / "release" / "tasks" / "cup" / "release_cup_stack.yaml"
STACK_SCENE = SCENES / "cup" / "tabletop_cup_stack_wxai.yaml"
PYRAMID_TOP_TASK = CONFIGS_DIR / "release" / "tasks" / "cup" / "release_cup_pyramid_top.yaml"
PYRAMID_TOP_SCENE = SCENES / "cup" / "tabletop_cup_pyramid_top_wxai.yaml"
PYRAMID_BASE_TASK = CONFIGS_DIR / "release" / "tasks" / "cup" / "release_cup_pyramid_base.yaml"
PYRAMID_BASE_SCENE = SCENES / "cup" / "tabletop_cup_pyramid_base_wxai.yaml"
APPLE_TASK = CONFIGS_DIR / "release" / "tasks" / "fruit" / "release_apple_basket.yaml"
APPLE_SCENE = SCENES / "fruit" / "tabletop_apple_basket_wxai.yaml"
PEAR_TASK = CONFIGS_DIR / "release" / "tasks" / "fruit" / "release_pear_basket.yaml"
PEAR_SCENE = SCENES / "fruit" / "tabletop_pear_basket_wxai.yaml"
POUR_TASK = CONFIGS_DIR / "release" / "tasks" / "cup" / "release_cup_pour.yaml"
POUR_SCENE = SCENES / "cup" / "tabletop_cup_pour_wxai.yaml"
MUG_TASK = CONFIGS_DIR / "release" / "tasks" / "mug" / "release_mug_tree.yaml"
MUG_SCENE = SCENES / "mug" / "tabletop_mug_tree_wxai.yaml"
PAIRS = [(TAPE_TASK, TAPE_SCENE), (TOWER_TASK, TOWER_SCENE), (BRIDGE_TASK, BRIDGE_SCENE), (STACK_TASK, STACK_SCENE), (PYRAMID_TOP_TASK, PYRAMID_TOP_SCENE),
         (PYRAMID_BASE_TASK, PYRAMID_BASE_SCENE), (APPLE_TASK, APPLE_SCENE), (PEAR_TASK, PEAR_SCENE), (POUR_TASK, POUR_SCENE), (MUG_TASK, MUG_SCENE)]


def _load(tmp_path: Path, data: dict) -> ReleaseTaskConfig:
  path = tmp_path / "task.json"
  path.write_text(json.dumps(data))
  return load_release_task_config(path)


def _tape() -> dict:
  return read_config(TAPE_TASK)


def _keys(d: dict, prefix: str = "") -> set[str]:
  out = set()
  for k, v in d.items():
    if isinstance(v, dict):
      out |= _keys(v, f"{prefix}{k}.")
    else:
      out.add(prefix + k)
  return out


@pytest.mark.parametrize("task_path", TASKS, ids=lambda p: p.name)
def test_checked_in_tasks_list_every_option(task_path):
  """Every release task file writes out every option (as grasp_wxai.yaml does)."""
  from dataclasses import asdict

  written = read_config(task_path)
  cfg = asdict(load_release_task_config(task_path))
  # The shared size-variant config keeps a clearance field that release rejects.
  del cfg["domain_randomization"]["object_size_variants"]["clearance"]
  assert _keys(written) == _keys(cfg)


@pytest.mark.parametrize(("task_path", "scene_path"), PAIRS, ids=lambda p: p.stem)
def test_checked_in_tasks_match_their_scenes(task_path, scene_path):
  load_release_task_config(task_path).validate_scene(load_scene_config(scene_path))


GRASP_TASKS = {
  "cup/grasp_cup_stack_10hz": (STACK_SCENE, STACK_TASK),
  "cup/grasp_cup_pyramid_top_10hz": (PYRAMID_TOP_SCENE, PYRAMID_TOP_TASK),
  "cup/grasp_cup_pyramid_base_10hz": (PYRAMID_BASE_SCENE, PYRAMID_BASE_TASK),
  "cup/grasp_cup_pour_10hz": (POUR_SCENE, POUR_TASK),
  "fruit/grasp_apple_10hz": (APPLE_SCENE, APPLE_TASK),
  "fruit/grasp_pear_10hz": (PEAR_SCENE, PEAR_TASK),
}


@pytest.mark.parametrize("name", GRASP_TASKS)
def test_each_grasp_task_goes_with_its_scene_and_release(name):
  scene_path, release_path = GRASP_TASKS[name]
  _, grasp = load_grasp_configs(scene_path, CONFIGS_DIR / "grasp" / "tasks" / f"{name}.yaml")
  release = load_release_task_config(release_path)
  assert grasp.grasp_max_angle_deg == release.grasp_max_angle_deg == 60.0
  assert grasp.timing.control_hz == release.timing.control_hz
  sizes, release_sizes = (t.domain_randomization.object_size_variants for t in (grasp, release))
  assert (sizes.enabled, sizes.scales) == (release_sizes.enabled, release_sizes.scales)


def test_dataset_path_resolves_against_the_task_file():
  task = load_release_task_config(TOWER_TASK)
  assert task.start.dataset == (TOWER_TASK.parent / "../../../../data/release_starts/tower_wxai.pt").resolve()


@pytest.mark.parametrize(
  ("edit", "message"),
  [
    (lambda d: d.update(bogus=1), "unknown keys"),
    (lambda d: d["domain_randomization"].update(object_reset_radius=0.05), "unknown keys"),
    (lambda d: d["domain_randomization"]["object_size_variants"].update(clearance=0.0), "clearance"),
    (lambda d: d.update(w_robot_collision=1.0), "nonpositive"),
    (lambda d: d.update(w_place=-1.0), "nonnegative"),
    (lambda d: d.update(relative_placement={}), "reference_object"),
    (lambda d: d["goals"].pop("release_goal_pose"), "release_goal_pose is required"),
    (lambda d: d["goals"].update(transport_goal_pose=[0, 0, 0]), "transport_goal_pose"),
    (lambda d: d["goals"]["transport_goal_tolerance"].update(position_m=0.0), "position_m must be positive"),
    (lambda d: d["start"]["transport_goal_noise"].update(position_std_m=[0.0, -0.01, 0.0]), "nonnegative"),
    (lambda d: d["start"]["transport_goal_noise"].update(clip_sigma=0), "clip_sigma"),
    (lambda d: d["start"].update(min_height_above_goal=0.05), "scripted transport"),
    (lambda d: d["start"].update(settle_steps_range=[5, 2]), "settle_steps_range"),
    (lambda d: d["start"].update(arrival="above"), "arrival"),
    (lambda d: d.update(retreat_mode="up"), "retreat_mode"),
    (lambda d: d.update(retreat_distance=0.0), "retreat_distance"),
    (lambda d: d["domain_randomization"]["friction"].update(support_object=[0.5, 0.0, 0.1]), "support_object"),
    (lambda d: d.update(release_stillness_speed_scale=-1.0), "release_stillness_speed_scale"),
    (lambda d: d.update(w_joint_vel=0.5), "w_joint_vel"),
    (lambda d: d.update(w_action_rate=0.5), "w_action_rate"),
    (lambda d: d["curriculum"].update(enabled=False), "needs curriculum.enabled"),
    (lambda d: d.update(release_closeness_pos_scale=-1.0), "release_closeness_pos_scale"),
    (lambda d: d.update(release_stillness_spin_scale=-0.5), "release_stillness_spin_scale"),
  ],
)
def test_invalid_options_raise(tmp_path, edit, message):
  data = _tape()
  edit(data)
  with pytest.raises(ConfigError, match=message):
    _load(tmp_path, data)


def test_scene_validation():
  task, scene = load_release_task_config(TAPE_TASK), load_scene_config(TAPE_SCENE)
  assert task.validate_scene(scene).members == ("box_ruler",)
  with pytest.raises(ConfigError, match="reference_object"):
    task.validate_scene(replace(scene, reference_object=None))
  bridge = load_scene_config(BRIDGE_SCENE)
  assert load_release_task_config(BRIDGE_TASK).validate_scene(bridge).members == bridge.object_groups[0].members


def test_a_missing_transport_goal_is_reported_not_invented():
  for path in (TOWER_TASK, BRIDGE_TASK):
    with pytest.raises(ConfigError, match="transport_goal_pose is not set"):
      load_release_task_config(path).goals.require_transport_goal()
  assert len(load_release_task_config(TAPE_TASK).goals.require_transport_goal()) == 7


def _meta(task: ReleaseTaskConfig, scene) -> dict:
  sizes = task.domain_randomization.object_size_variants
  return {
    **json.loads(json.dumps(starts.generation_key(task, scene))),
    "format_version": starts.FORMAT_VERSION,
    "variant_scales": list(sizes.scales) if sizes.enabled else [1.0],
  }


def test_meta_check_accepts_matching_dataset_and_names_what_changed(tmp_path):
  task, scene = load_release_task_config(TAPE_TASK), load_scene_config(TAPE_SCENE)
  meta = _meta(task, scene)
  starts.check_meta(task, scene, meta)

  for edit, message in (
    (lambda d: d["goals"]["release_goal_pose"].__setitem__(1, 0.15), r"goals.release_goal_pose\[1\]"),
    (lambda d: d["start"]["transport_goal_noise"].update(clip_sigma=1.0), "transport_goal_noise.clip_sigma"),
    (lambda d: d["domain_randomization"].update(stiffness_scale_range=[0.5, 1.5]), "physics.stiffness_scale_range"),
  ):
    changed = _tape()
    edit(changed)
    with pytest.raises(ConfigError, match=message):
      starts.check_meta(_load(tmp_path, changed), scene, meta)
  # Settings that do not shape the starts may change.
  changed = _tape()
  changed["w_place"] = 3.0
  changed["domain_randomization"]["friction"]["support_object"] = [0.7, 0.005, 0.0001]
  starts.check_meta(_load(tmp_path, changed), scene, meta)

  moved = replace(scene, objects=tuple(
    replace(o, initial_poses=((0.0, *o.initial_poses[0][1:]),)) if o.name == "box_ruler" else o for o in scene.objects
  ))
  with pytest.raises(ConfigError, match="scene.objects"):
    starts.check_meta(task, moved, meta)
  with pytest.raises(ConfigError, match="format version 1"):
    starts.check_meta(task, scene, {**meta, "format_version": 1})
  missing = copy.deepcopy(meta)
  missing["variant_scales"] = [0.5]
  with pytest.raises(ConfigError, match="size scales"):
    starts.check_meta(task, scene, missing)


def test_missing_dataset_says_how_to_make_it(tmp_path):
  with pytest.raises(ConfigError, match="generate_release_starts"):
    starts.read_meta(tmp_path / "none.pt")


@pytest.mark.parametrize("scene_path", [TOWER_SCENE, BRIDGE_SCENE], ids=lambda p: p.name)
def test_release_scenes_use_stiff_contacts(scene_path):
  """Release stacks blocks: with MuJoCo's default solref (20 ms) a dropped block
  pushed the base block up to 16 mm into the table and it bounced back."""
  for obj in load_scene_config(scene_path).objects:
    assert obj.solref == (0.004, 1.0), obj.name


def test_every_scene_uses_the_same_stiff_contacts():
  """One physics for every task: the grasp policy is unchanged by it (same hold
  score, success and lift with default and stiff contacts)."""
  for path in sorted(CONFIGS_DIR.glob("scenes/*/*.yaml")):
    for obj in load_scene_config(path).objects:
      assert obj.solref == (0.004, 1.0) and obj.solimp is None, f"{path.name}: {obj.name}"


@pytest.mark.parametrize(
  ("value", "message"),
  [({"solref": [0.004]}, "list of 2"), ({"solref": [0.004, -1.0]}, "timeconst"),
   ({"solimp": [0.99, 0.9, 0.001, 0.5, 2.0]}, "dmin <= dmax")],
)
def test_object_contact_params_are_validated(tmp_path, value, message):
  data = read_config(TOWER_SCENE)
  data["objects"][0].update(value)
  path = TOWER_SCENE.parent / "_tmp_invalid_scene.json"
  try:
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match=message):
      load_scene_config(path)
  finally:
    path.unlink(missing_ok=True)


def test_object_solref_reaches_the_compiled_geom():
  from tabletop_sim.scene import object_spec

  obj = next(o for o in load_scene_config(TOWER_SCENE).objects if o.name == "base_block")
  model = object_spec(obj).compile()
  geom = next(g for g in range(model.ngeom) if model.geom_contype[g])
  assert tuple(model.geom_solref[geom]) == pytest.approx((0.004, 1.0))


@pytest.mark.parametrize("task_path", TASKS, ids=lambda p: p.name)
def test_checked_in_tasks_use_the_same_smoothness_weights(task_path):
  task = load_release_task_config(task_path)
  assert (task.w_joint_vel, task.w_action_rate) == (-0.5, -0.5)


@pytest.mark.parametrize(
  "key",
  [
    "w_arm_speed",
    "arm_speed_threshold",
    "w_release_moving",
    "release_scale_by_stillness",
    "release_scale_by_closeness",
    "release_stillness_curriculum",
    "smoothness_curriculum",
  ],
)
def test_removed_keys_rejected(tmp_path, key):
  data = _tape()
  data[key] = 0.0
  with pytest.raises(ConfigError, match="unknown keys"):
    _load(tmp_path, data)


def _marker_scene(tmp_path: Path, **edits):
  """The pyramid base scene with its place marker edited."""
  data = read_config(PYRAMID_BASE_SCENE)
  marker = next(o for o in data["objects"] if o["name"] == "place_marker")
  marker.update(edits)
  for o in data["objects"]:
    for key in ("asset_path", "collision_asset_path", "texture_path"):
      if key in o:
        o[key] = str((PYRAMID_BASE_SCENE.parent / o[key]).resolve())
  path = tmp_path / "scene.json"
  path.write_text(json.dumps(data))
  return load_scene_config(path)


def test_a_marker_is_the_reference_but_cannot_be_touched():
  """No collision geoms, no contact sensors or pairs, no obstacle for the planner."""
  from tabletop_sim.planning.config import PlannerConfig
  from tabletop_sim.scene import object_spec
  from tabletop_sim.tasks.release import env_cfg as rc
  from joint_space_planner import JointSpacePlanner

  scene = load_scene_config(PYRAMID_BASE_SCENE)
  assert scene.reference.members == ("place_marker",) and scene.touchable_reference == ()
  model = object_spec(scene.object("place_marker")).compile()
  assert not model.geom_contype.any() and not model.geom_conaffinity.any()
  assert scene.object("place_marker").num_collision_geoms == 0
  assert set(JointSpacePlanner(scene, PlannerConfig()).parts) == {"table", "cup"}

  cfg = rc.make_release_env_cfg_from_configs(scene, load_release_task_config(PYRAMID_BASE_TASK), check_dataset=False)
  assert not any("place_marker" in s.name for s in cfg.scene.sensors)
  assert cfg.rewards["robot_collision"].params["sensor_names"] == (rc.contact_sensor_name("table"),)
  assert "touched_relative" not in cfg.metrics
  assert "randomize_support_pair_friction" not in cfg.events
  # The goals still move with it.
  assert cfg.commands[rc.COMMAND_NAME].support_names == ("place_marker",)


def test_the_start_layout_keeps_objects_off_a_marker(tmp_path):
  from tabletop_sim.scene.validation import validate_layout

  validate_layout(load_scene_config(PYRAMID_BASE_SCENE), 1.1)
  near = _marker_scene(tmp_path, initial_poses=[[-0.25, -0.15, 0.0, 1.0, 0.0, 0.0, 0.0]])
  with pytest.raises(ConfigError, match="place_marker.*can overlap|can overlap"):
    validate_layout(near, 1.1)


@pytest.mark.parametrize(
  ("edits", "message"), [({"dynamic": True}, "dynamic: false"), ({"collides": "no"}, "must be a bool")]
)
def test_bad_markers_are_refused(tmp_path, edits, message):
  with pytest.raises(ConfigError, match=message):
    _marker_scene(tmp_path, **edits)


def test_datasets_from_before_markers_still_match():
  """The option enters a dataset's key only where it is used."""
  from tabletop_sim.tasks.release.starts import generation_key

  objects = lambda task, scene: generation_key(load_release_task_config(task), load_scene_config(scene))["scene"]["objects"]  # noqa: E731
  assert not any("collides" in o for o in objects(TAPE_TASK, TAPE_SCENE))
  assert [o["name"] for o in objects(PYRAMID_BASE_TASK, PYRAMID_BASE_SCENE) if "collides" in o] == ["place_marker"]


def test_the_goal_viewer_moves_a_marker_with_its_goals():
  import importlib.util

  spec = importlib.util.spec_from_file_location("view_goals", CONFIGS_DIR.parent / "scripts" / "view_goals.py")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  viewer = module.GoalViewer(str(PYRAMID_BASE_SCENE), str(PYRAMID_BASE_TASK), seed=0)
  marker = viewer.data.body("place_marker/place_marker")
  nominal = marker.xpos.copy()
  viewer.place(randomize=True)
  assert abs(marker.xpos - nominal).max() > 0.01
  for _, goal, _ in viewer.goals:
    assert goal[:2].tolist() == pytest.approx(marker.xpos[:2].tolist(), abs=1e-6)
  assert viewer.data.body("table/table").xpos.tolist() == pytest.approx([-0.12, 0.0, -0.03])


def test_the_fruit_scenes_differ_only_in_the_fruit_and_its_basket():
  apple, pear = load_scene_config(APPLE_SCENE), load_scene_config(PEAR_SCENE)
  assert (apple.manipulated_object, apple.reference_object) == ("apple", "apple_basket")
  assert (pear.manipulated_object, pear.reference_object) == ("pear", "pear_basket")
  for name in ("table", "apple_basket", "pear_basket"):
    assert apple.object(name) == pear.object(name)
  assert len(apple.objects) == len(pear.objects) == 4
