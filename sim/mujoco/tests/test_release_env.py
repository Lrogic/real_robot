"""Release env on a small start-state dataset (200 rows, enough to cover
every size variant) made by the real generator (grasp policy + scripted
transport) on the tower scene. Needs CUDA and the upright-block grasp
checkpoint (UPRIGHT_GRASP_CHECKPOINT, the policy the tower scene was built
for); skips otherwise."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from tabletop_sim import CONFIGS_DIR, PACKAGE_ROOT
from tabletop_sim.scene import load_scene_config
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.tasks.grasp.mdp import task_state
from tabletop_sim.tasks.release import env_cfg as rc
from tabletop_sim.tasks.release import starts
from tabletop_sim.tasks.release.mdp import current_rows, placement, rewards, terminations

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEVICE = "cuda:0"
SCENE = CONFIGS_DIR / "release" / "scenes" / "jenga" / "tabletop_jenga_tower_wxai.json"
TASK = CONFIGS_DIR / "release" / "tasks" / "jenga" / "release_tower_wxai.json"
UPRIGHT_GRASP_CHECKPOINT = (
  PACKAGE_ROOT / "logs/rsl_rl/joint_friction-no_slip_interpolation/2026-11-19_14-33-28/model_999.pt"
)
NUM_ENVS = 32


def _grasp_checkpoint() -> Path:
  return UPRIGHT_GRASP_CHECKPOINT


def _task_file(tmp: Path, dataset: Path, **edits) -> Path:
  data = json.loads(TASK.read_text())
  data["start"]["dataset"] = str(dataset)
  for key, value in edits.items():
    node = data
    *parents, leaf = key.split(".")
    for p in parents:
      node = node[p]
    node[leaf] = value
  path = tmp / f"task_{abs(hash(tuple(sorted(edits.items())))) % 10**8}.json"
  path.write_text(json.dumps(data))
  return path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
  ckpt = _grasp_checkpoint()
  if not ckpt.is_file():
    pytest.skip(f"grasp checkpoint {ckpt} not found")
  spec = importlib.util.spec_from_file_location(
    "generate_release_starts", PACKAGE_ROOT / "scripts" / "generate_release_starts.py"
  )
  gen = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(gen)  # type: ignore[union-attr]
  out = tmp_path_factory.mktemp("starts") / "starts.pt"
  args = Namespace(
    scene=str(SCENE), task=str(TASK), grasp_checkpoint=str(ckpt),
    grasp_task=str(ckpt.parent / "params" / "task.json"), out=str(out), rows=200, num_envs=256,
    difficulty=1.0, hold_steps=10, grasp_timeout=250, phase_timeout=120, seed=0, device=DEVICE,
  )
  torch.manual_seed(0)
  gen.Generator(args).run()
  return out


def _env(tmp: Path, dataset: Path, num_envs: int = NUM_ENVS, **edits) -> ManagerBasedRlEnv:
  task = load_release_task_config(_task_file(tmp, dataset, **edits))
  cfg = rc.make_release_env_cfg_from_configs(load_scene_config(SCENE), task, None, num_envs)
  cfg.seed = 0
  return ManagerBasedRlEnv(cfg, device=DEVICE)


def _grasp_params(env) -> dict:
  p = env.termination_manager.get_term_cfg("object_dropped").params
  return {k: p[k] for k in ("sensor_names", "finger_cfg", "finger_outward_axes", "min_force", "max_angle_deg")}


def test_dataset_rows_are_held_and_inside_the_ball(dataset):
  data = torch.load(dataset, weights_only=False)
  meta = json.loads(starts.meta_path(dataset).read_text())
  task = load_release_task_config(TASK)
  assert data["variant_scale"].shape[0] == 200 and meta["rows"] == 200
  assert meta["kept"] >= 200 and meta["attempts"] >= meta["kept"]
  delta = data["object_root_state"][:, :3] - data["goal_pose"][:, :3]
  assert float(torch.linalg.norm(delta, dim=-1).max()) <= task.start.ball_radius + 1e-6
  assert float(delta[:, 2].min()) >= task.start.min_height_above_goal - 0.002
  assert data["support_names"] == ["base_block"]


def test_reset_restores_rows_and_keeps_the_grasp(tmp_path, dataset):
  env = _env(tmp_path, dataset)
  env.reset()
  st, rows = current_rows(env)
  obj, robot = env.scene["jenga"], env.scene["robot"]
  want = st.tensors["object_root_state"][rows, :3] + env.scene.env_origins
  assert torch.allclose(obj.data.root_link_pos_w, want, atol=1e-5)
  assert torch.allclose(robot.data.joint_pos, st.tensors["robot_joint_pos"][rows], atol=1e-5)
  gp = _grasp_params(env)
  assert float(task_state.is_grasped(env, **gp).float().mean()) == 1.0

  # Hold still with the gripper closed: the block stays in the hand (the held
  # gripper action keeps squeezing) and nothing touches the table or the base block.
  act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=DEVICE)
  act[:, -1] = -1.0
  collision = rewards.robot_collision
  names = env.reward_manager.get_term_cfg("robot_collision").params["sensor_names"]
  touched = torch.zeros(env.num_envs, dtype=torch.bool, device=DEVICE)
  for _ in range(10):
    _, _, terminated, _, _ = env.step(act)
    touched |= collision(env, names) > 0
    assert not terminated.any()
  assert float(task_state.is_grasped(env, **gp).float().mean()) >= 0.95
  assert float(touched.float().mean()) <= 0.05
  env.close()


def test_actor_and_critic_goal_obs_agree_without_noise(tmp_path, dataset):
  env = _env(
    tmp_path,
    dataset,
    **{
      "goal_pose_noise.enabled": False,
      "domain_randomization.object_pose_noise.persistent_bias.enabled": False,
      "domain_randomization.object_pose_noise.per_step.enabled": False,
    },
  )
  obs, _ = env.reset()
  om = env.observation_manager
  def term(group, name):
    names = om.active_terms[group]
    dims = [d[0] for d in om.group_obs_term_dim[group]]
    start = sum(dims[: names.index(name)])
    return obs[group][:, start : start + dims[names.index(name)]]
  # The actor has no object_pose term (see release env_cfg); its relative terms match the critic's.
  for name in ("tcp_to_obj_pose", "obj_to_goal_pose"):
    assert torch.allclose(term("actor", name), term("critic", name), atol=1e-5), name
  # The goal observation uses the symmetric goal nearest the object, so at the
  # start its rotation part is a small turn (TCP noise + slip only).
  q = term("critic", "obj_to_goal_pose")[:, 3:]
  angle = 2 * torch.acos(q[:, 0].clamp(max=1.0))
  assert float(torch.rad2deg(angle).max()) < 25.0
  env.close()


def test_place_reward_and_topple_termination(tmp_path, dataset):
  env = _env(tmp_path, dataset, num_envs=4)
  env.reset()
  goal = env.command_manager.get_term(rc.COMMAND_NAME)
  obj = env.scene["jenga"]
  ocfg = env.reward_manager.get_term_cfg("place").params["object_cfg"]
  # Put the object exactly at a symmetric copy of the goal: place = 1.
  pose = torch.cat((goal.goal_pos, placement.closest_symmetric_quat(goal.goal_quat, obj.data.root_link_quat_w, "box")), -1)
  obj.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  r = rewards.place(env, rc.COMMAND_NAME, ocfg, 30.0, 2.0)
  assert torch.allclose(r, torch.ones_like(r), atol=1e-4)
  # Push the base block 5 cm: toppled (displacement > 3 cm) and disturbed.
  base = env.scene["base_block"]
  moved = torch.cat((base.data.root_link_pos_w + torch.tensor([0.05, 0, 0], device=DEVICE), base.data.root_link_quat_w), -1)
  base.write_root_link_pose_to_sim(moved)
  env.sim.forward()
  assert bool(terminations.support_toppled(env, rc.COMMAND_NAME, ("base_block",), 30.0, 0.03).all())
  assert float(rewards.support_disturb(env, rc.COMMAND_NAME, ("base_block",), 50.0, 5.0).min()) > 0.9
  env.close()


def test_termination_counts_are_running_totals(tmp_path, dataset):
  """Curriculum/termination_counts/<term> is the total number of episodes each
  term ended since the env was built (not a per-step average)."""
  env = _env(tmp_path, dataset)
  env.reset()
  act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=DEVICE)
  act[:, -1] = 1.0  # open at once: the block falls off and episodes end as object_dropped
  dropped = 0
  previous = 0
  for _ in range(40):
    env.step(act)
    dropped += int(env.termination_manager.get_term("object_dropped").sum())
    totals = env.curriculum_manager._curriculum_state["termination_counts"]
    assert totals["object_dropped"] >= previous
    previous = totals["object_dropped"]
  assert dropped > 0
  assert totals["object_dropped"] == dropped
  env.close()


def test_release_moving_penalizes_opening_on_a_moving_object(tmp_path, dataset):
  """release_moving fires only on the step the gripper is commanded open, and is
  about 0 when the held object is still and large when it moves."""
  env = _env(tmp_path, dataset, num_envs=16)
  ocfg = env.reward_manager.get_term_cfg("release_moving").params["object_cfg"]
  dim = env.action_manager.total_action_dim

  def penalty_on_open(arm_action):
    env.reset()
    hold = torch.zeros(env.num_envs, dim, device=DEVICE)
    hold[:, -1] = -1.0
    for _ in range(15):  # settle in the hand, gripper closed
      env.step(hold)
    move = hold.clone()
    move[:, :6] = torch.tensor(arm_action, device=DEVICE)
    for _ in range(3):
      env.step(move)
    assert float(rewards.release_moving(env, "gripper", ocfg).abs().max()) == 0.0  # no switch yet
    opened = move.clone()
    opened[:, -1] = 1.0
    env.step(opened)
    at_open = rewards.release_moving(env, "gripper", ocfg).clone()
    env.step(opened)
    after = rewards.release_moving(env, "gripper", ocfg)
    assert float(after.abs().max()) == 0.0  # only the switching step counts
    return at_open

  still = penalty_on_open([0.0] * 6)
  moving = penalty_on_open([0.0, 0.0, -1.0, 0.0, 0.0, 1.0])  # descend and turn at full speed
  assert float(still.median()) < 0.1
  assert float(moving.median()) > 0.3
  env.close()


def test_release_rewards_scale_with_the_least_still_opening(tmp_path, dataset):
  """With release_scale_by_stillness, the gripper action records the object's stillness when
  the command switches to open and keeps the episode's minimum; released (and retreat
  through it) are multiplied by it."""
  env = _env(tmp_path, dataset, num_envs=16, release_scale_by_stillness=True)
  grip = env.action_manager.get_term("gripper")
  params = dict(env.reward_manager.get_term_cfg("released").params)
  assert params["stillness_action_name"] == "gripper"
  unscaled = {k: v for k, v in params.items() if k != "stillness_action_name"}
  dim = env.action_manager.total_action_dim

  def open_after(arm_action, steps=3):
    env.reset()
    assert bool((grip.release_stillness == 1.0).all())  # reset
    hold = torch.zeros(env.num_envs, dim, device=DEVICE); hold[:, -1] = -1.0
    for _ in range(15):
      env.step(hold)
    move = hold.clone(); move[:, :6] = torch.tensor(arm_action, device=DEVICE)
    for _ in range(steps):
      env.step(move)
    opened = move.clone(); opened[:, -1] = 1.0
    env.step(opened)
    return grip.release_stillness.clone(), hold, opened

  still, _, _ = open_after([0.0] * 6)
  # Held still for 15 steps: about at rest (a block can still settle a few mm/s after the reset).
  assert float(still.median()) > 0.95 and float(still.min()) > 0.9
  moving, hold, opened = open_after([0.0, 0.0, -1.0, 0.0, 0.0, 1.0])  # descend and turn at full speed
  assert float(moving.median()) < 0.5
  # The rewards are the unscaled ones times the recorded value.
  scaled = rewards.released(env, **params)
  assert torch.allclose(scaled, rewards.released(env, **unscaled) * grip.release_stillness)
  # A regrasp and a calm second release do not repair the hurried first one.
  for _ in range(10):
    env.step(hold)
  calm = hold.clone(); calm[:, -1] = 1.0
  env.step(calm)
  assert bool((grip.release_stillness <= moving + 1e-6).all())
  assert float(grip.release_stillness.median()) < 0.5
  env.close()


def test_opening_away_from_the_goal_scores_low_closeness(tmp_path, dataset):
  """With release_scale_by_closeness, each opening's score is stillness x closeness to the goal
  (place's kernel), and released uses the episode's lowest score."""
  env = _env(tmp_path, dataset, num_envs=16, release_scale_by_stillness=True, release_scale_by_closeness=True)
  grip = env.action_manager.get_term("gripper")
  goal = env.command_manager.get_term("release_goal")
  obj = env.scene["jenga"]
  assert {"release_closeness", "release_quality"} <= set(env.metrics_manager.active_terms)
  dim = env.action_manager.total_action_dim
  env.reset()
  hold = torch.zeros(env.num_envs, dim, device=DEVICE); hold[:, -1] = -1.0
  for _ in range(15):
    env.step(hold)
  # The state the opening is scored on.
  d_pos = torch.linalg.norm(obj.data.root_link_pos_w - goal.goal_pos, dim=-1)
  d_rot = placement.symmetric_rotation_distance(goal.goal_quat, obj.data.root_link_quat_w, goal.cfg.symmetry)
  opened = hold.clone(); opened[:, -1] = 1.0
  env.step(opened)
  task = load_release_task_config(TASK)
  expected = 1.0 - torch.tanh(task.release_closeness_pos_scale * d_pos + task.release_closeness_rot_scale * d_rot)
  assert float(d_pos.min()) > 0.01  # the starts hold the block above the goal
  assert torch.allclose(grip.release_closeness, expected, atol=1e-4)
  assert float(grip.release_stillness.min()) > 0.9  # held still: only closeness is low
  assert torch.allclose(grip.release_quality, grip.release_stillness * grip.release_closeness)
  assert float(grip.release_quality.median()) < 0.5
  env.close()


def test_release_stillness_curriculum_blends_stillness_in_by_difficulty(tmp_path, dataset):
  """score = closeness x (1 - d x (1 - stillness)): closeness alone at d = 0, the product at d = 1."""
  for d in (0.0, 1.0):
    env = _env(tmp_path, dataset, num_envs=16, release_scale_by_stillness=True, release_scale_by_closeness=True,
               release_stillness_curriculum=True, **{"curriculum.initial_difficulty": d})
    grip = env.action_manager.get_term("gripper")
    dim = env.action_manager.total_action_dim
    env.reset()
    move = torch.zeros(env.num_envs, dim, device=DEVICE); move[:, -1] = -1.0
    for _ in range(10):
      env.step(move)
    move[:, :6] = torch.tensor([0.0, 0.0, -1.0, 0.0, 0.0, 1.0], device=DEVICE)  # move while held
    for _ in range(3):
      env.step(move)
    opened = move.clone(); opened[:, -1] = 1.0
    env.step(opened)
    s, c, q = grip.release_stillness, grip.release_closeness, grip.release_quality
    assert float(s.median()) < 0.9  # the opening happened while moving
    expected = c if d == 0.0 else s * c
    assert torch.allclose(q, expected, atol=1e-6), d
    env.close()


def test_retreat_ignores_the_release_score(tmp_path, dataset):
  """retreat = lift x (placed, fingers clear, gripper open), not released x lift."""
  env = _env(tmp_path, dataset, num_envs=8, release_scale_by_stillness=True, release_scale_by_closeness=True)
  cfg = env.reward_manager.get_term_cfg("retreat")
  assert "stillness_action_name" not in cfg.params and "stillness_speed_scale" not in cfg.params
  dim = env.action_manager.total_action_dim
  a = torch.zeros(env.num_envs, dim, device=DEVICE); a[:, -1] = 1.0
  env.reset()
  for _ in range(5):
    env.step(a)
  params = {k: v for k, v in cfg.params.items() if k not in ("tcp_cfg", "retreat_height", "retreat_mode", "retreat_distance")}
  tcp_pos, _ = task_state.tcp_pose_w(env, cfg.params["tcp_cfg"])
  obj_z = env.scene["jenga"].data.root_link_pos_w[:, 2]
  lift = ((tcp_pos[:, 2] - obj_z) / cfg.params["retreat_height"]).clamp(0.0, 1.0)
  expected = rewards.let_go_at_goal(env, **params).float() * lift
  assert torch.allclose(rewards.retreat(env, **cfg.params), expected)
  env.close()


def test_retreat_distance_mode_measures_from_the_object_centre(tmp_path, dataset):
  """retreat_mode distance: |tcp - object centre| / retreat_distance, capped at 1, same gate."""
  env = _env(tmp_path, dataset, num_envs=8, retreat_mode="distance", retreat_distance=0.08)
  cfg = env.reward_manager.get_term_cfg("retreat")
  assert cfg.params["retreat_mode"] == "distance" and cfg.params["retreat_distance"] == 0.08
  dim = env.action_manager.total_action_dim
  a = torch.zeros(env.num_envs, dim, device=DEVICE); a[:, -1] = 1.0
  env.reset()
  for _ in range(5):
    env.step(a)
  params = {k: v for k, v in cfg.params.items() if k not in ("tcp_cfg", "retreat_height", "retreat_mode", "retreat_distance")}
  tcp_pos, _ = task_state.tcp_pose_w(env, cfg.params["tcp_cfg"])
  obj = env.scene["jenga"].data.root_link_pos_w
  away = (torch.linalg.norm(tcp_pos - obj, dim=-1) / 0.08).clamp(0.0, 1.0)
  expected = rewards.let_go_at_goal(env, **params).float() * away
  assert torch.allclose(rewards.retreat(env, **cfg.params), expected)
  env.close()


def test_latch_open_keeps_the_gripper_open_and_scores_one_opening(tmp_path, dataset):
  """release_latch_open: after the first open command every command reads as open."""
  env = _env(tmp_path, dataset, num_envs=8, release_latch_open=True, release_scale_by_stillness=True)
  grip = env.action_manager.get_term("gripper")
  dim = env.action_manager.total_action_dim
  close = torch.zeros(env.num_envs, dim, device=DEVICE); close[:, -1] = -1.0
  opened = close.clone(); opened[:, -1] = 1.0
  env.reset()
  env.step(close)
  assert not bool(grip.latched.any())
  half = torch.arange(env.num_envs, device=DEVICE) < env.num_envs // 2
  env.step(torch.where(half[:, None], opened, close))  # open in the first half only
  assert torch.equal(grip.latched, half)
  switches = 0
  for _ in range(4):
    env.step(close)  # the latched half stays open, the rest stays closed
    switches += int(grip.switched.sum())
  is_open = (grip._target[:, 0] - 0.5 * (grip.cfg.open_pos + grip.cfg.closed_pos)) * (
    grip.cfg.open_pos - grip.cfg.closed_pos
  ) > 0
  assert torch.equal(is_open, half)
  assert switches == 0
  env.reset()
  assert not bool(grip.latched.any())
  env.close()


def test_smoothness_curriculum_scales_the_penalties_by_difficulty(tmp_path, dataset):
  values = {}
  for d in (0.0, 1.0):
    env = _env(tmp_path, dataset, num_envs=8, w_joint_vel=-1.0, w_action_rate=-0.5, smoothness_curriculum=True,
               **{"curriculum.initial_difficulty": d})
    dim = env.action_manager.total_action_dim
    move = torch.zeros(env.num_envs, dim, device=DEVICE); move[:, 2] = -1.0; move[:, -1] = -1.0
    env.reset()
    for _ in range(3):
      env.step(move)
    jv, ar = (env.reward_manager.get_term_cfg(n) for n in ("joint_vel", "action_rate"))
    raw = torch.sum(env.scene["robot"].data.joint_vel[:, :6] ** 2, dim=1)
    values[d] = (jv.func(env, **jv.params), raw, ar.params["by_difficulty"])
    env.close()
  assert torch.all(values[0.0][0] == 0.0) and values[0.0][2]
  assert torch.allclose(values[1.0][0], values[1.0][1]) and float(values[1.0][1].min()) > 0.0


def test_joint_vel_penalty_is_the_arm_joints_squared_speed(tmp_path, dataset):
  env = _env(tmp_path, dataset, num_envs=8, w_joint_vel=-1.0)
  cfg = env.reward_manager.get_term_cfg("joint_vel")
  robot = env.scene["robot"]
  arm = cfg.params["asset_cfg"]
  assert [robot.joint_names[i] for i in arm.joint_ids] == [f"joint_{i}" for i in range(6)]
  dim = env.action_manager.total_action_dim
  move = torch.zeros(env.num_envs, dim, device=DEVICE); move[:, 2] = -1.0; move[:, -1] = -1.0
  env.reset()
  for _ in range(3):
    env.step(move)
  expected = torch.sum(robot.data.joint_vel[:, :6] ** 2, dim=1)
  assert float(expected.min()) > 0.0
  assert torch.allclose(cfg.func(env, **cfg.params), expected)
  env.close()


def test_actor_observations_and_clipped_action_rate(tmp_path, dataset):
  env = _env(tmp_path, dataset, num_envs=8, w_action_rate=-0.25)
  om = env.observation_manager
  actor, critic = om.active_terms["actor"], om.active_terms["critic"]
  assert "qpos" in actor and "object_pose" not in actor and "last_action" in actor
  assert {"qpos", "object_pose", "last_action"} <= set(critic)
  assert {"tcp_to_obj_pose", "obj_to_goal_pose"} <= set(actor)
  dim = env.action_manager.total_action_dim
  cfg = env.reward_manager.get_term_cfg("action_rate")
  env.reset()
  a1 = torch.zeros(env.num_envs, dim, device=DEVICE); a1[:, 0] = 5.0; a1[:, 2] = -0.5; a1[:, -1] = -3.0
  a2 = a1.clone(); a2[:, 0] = -0.25; a2[:, 2] = 0.5
  env.step(a1)
  obs, *_ = env.step(a2)
  # last_action is the arm part of the action just applied, clipped; it is the actor's last term.
  last = env.observation_manager.compute_group("actor")
  assert torch.allclose(last[:, -6:], a2[:, :6].clamp(-1, 1))
  # Arm only, clipped: (-0.25 - 1)^2 + (0.5 + 0.5)^2; the gripper is left out.
  expected = torch.full((env.num_envs,), 1.25 ** 2 + 1.0, device=DEVICE)
  assert torch.allclose(cfg.func(env, **cfg.params), expected)
  env.close()


def test_released_frac_sums_the_unscaled_released_value(tmp_path, dataset):
  from tabletop_sim.tasks.release.mdp import metrics
  env = _env(tmp_path, dataset, num_envs=8, release_scale_by_stillness=True)
  mm = env.metrics_manager
  cfg = mm._term_cfgs[mm.active_terms.index("released_frac")]
  assert "stillness_action_name" not in cfg.params  # no opening score in the metric
  dim = env.action_manager.total_action_dim
  a = torch.zeros(env.num_envs, dim, device=DEVICE); a[:, -1] = 1.0
  env.reset()
  for _ in range(5):
    env.step(a)
  expected = rewards.released(env, **cfg.params) / env.max_episode_length
  assert torch.allclose(metrics.released_fraction(env, **cfg.params), expected)
  env.close()


def test_stillness_scaling_off_leaves_released_unchanged(tmp_path, dataset):
  env = _env(tmp_path, dataset, num_envs=4)
  params = env.reward_manager.get_term_cfg("released").params
  assert "stillness_action_name" not in params
  # The current stillness inside released uses the task's opening scales (11 per m/s, 0.5 per rad/s).
  task = load_release_task_config(TASK)
  assert (params["stillness_speed_scale"], params["stillness_spin_scale"]) == (
    task.release_stillness_speed_scale, task.release_stillness_spin_scale)
  assert "release_stillness" not in env.metrics_manager.active_terms
  assert "joint_vel" not in env.reward_manager.active_terms
  assert "action_rate" not in env.reward_manager.active_terms
  # Gripper switches are logged even though w_gripper_switch is 0.
  assert "gripper_switches" in env.metrics_manager.active_terms
  env.close()
