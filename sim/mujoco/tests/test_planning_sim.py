"""Planned motions in the physical simulation: the executor, grasp attempts, switching from a
policy, and release starts from their generation to the release env.

With CUDA and cuRobo installed, the real planner plans. Without them the tests are skipped, unless
``TABLETOP_TEST_CPU=1``: then the physics runs on the CPU (about 20 minutes; one file per process
with ``pytest -n 3 --dist loadscope``) and the test-only planner plans."""

import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch

from joint_space_planner import JointSpacePlanner
from scripted_grasp_policy import ScriptedGraspPolicy
from tabletop_sim.planning.attempt import GraspAttempts, Shakes
from tabletop_sim.planning.config import PlanningConfig
from tabletop_sim.planning.contacts import CollisionReport, TracedExecutor, sentence
from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.planner import make_planner
from tabletop_sim.planning.robot_model import compose, invert, pose_error
from tabletop_sim.planning.sim import PlanningSim, Trials
from tabletop_sim.planning.transport import relative_motion
from tabletop_sim.scene.config import load_grasp_configs
from tabletop_sim.scene.release_config import load_release_task_config
from tabletop_sim.tasks.common.mdp import physics_state
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

HAS_CUROBO = torch.cuda.is_available() and importlib.util.find_spec("curobo") is not None
DEVICE = "cuda:0" if HAS_CUROBO else "cpu"
pytestmark = pytest.mark.skipif(
  not HAS_CUROBO and os.environ.get("TABLETOP_TEST_CPU") != "1",
  reason="needs CUDA and cuRobo V2, or TABLETOP_TEST_CPU=1 (slow)",
)

SCENE_FILE = CONFIGS_DIR / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml"
RELEASE_FILE = CONFIGS_DIR / "release/tasks/tape/release_tape.yaml"
SCENE, TASK = load_grasp_configs(SCENE_FILE, CONFIGS_DIR / "grasp/tasks/tape/grasp_tape_10hz.yaml")
RELEASE = load_release_task_config(RELEASE_FILE)
CFG = PlanningConfig().with_overrides({"planner.batch_size": 8})
# Found by a discovery run: a pinch of the roll's wall, and its gap.
GOOD, GAP = [-0.0254, -0.01857, 0.01896, 0.80018, 0.16494, 0.33631, -0.4684], 0.046
COLLISIONS = Path(__file__).parents[1] / "results/test_collisions"
AWAY = [0.0, 0.0, 0.15, *GOOD[3:]]  # Closes on air above the roll.


def make_test_planner(scene, cfg, device):
  return make_planner(scene, cfg, device) if HAS_CUROBO else JointSpacePlanner(scene, cfg, device)


def show_collisions(name, executor):
  """Print every collision of a test's planned motions, and save pictures and videos of them."""
  report = CollisionReport(SCENE, executor)
  hits = [(f"motion_{executor.motions.index(m)}_env_{e}", m, e, hit) for m, e, hit in report.all_hits()]
  for label, _, _, hit in hits:
    print(f"{name} {label}: {sentence(hit)}")
  report.save(COLLISIONS / name, hits, videos=12)


class TestNominalSim:
  """One nominal simulation shared by the tests of the executor and of trials."""

  @pytest.fixture(scope="class")
  def setup(self):
    sim = PlanningSim(SCENE, TASK, 4, DEVICE, 0, randomize=False)
    planner, executor = make_test_planner(SCENE, CFG.planner, DEVICE), TrajectoryExecutor(sim, CFG.execution)
    yield sim, planner, executor
    sim.close()
    planner.close()

  def test_trajectory_is_followed_without_jumps(self, setup, monkeypatch):
    sim, _, executor = setup
    sim.start(sim.nominal_trials(4))
    executor.reset()
    q0 = sim.arm_joints
    turn = torch.tensor([0.4, 0.2, -0.2, 0.1, 0.2, 0.3], device=DEVICE) * torch.tensor([[1.0], [0.5], [0.0], [-0.5]], device=DEVICE)
    turn[3, 1:3] = 0.0
    s = torch.linspace(0, 1, 61, device=DEVICE)
    s = s**3 * (10 - 15 * s + 6 * s**2)
    path = q0[:, None] + turn[:, None] * s[None, :, None]
    sent, before = [], executor._target.clone()
    step = executor._step_physics
    monkeypatch.setattr(executor, "_step_physics", lambda: (sent.append(executor._target.clone()), step()))
    log = executor.follow(path, torch.full((4,), 61, device=DEVICE), 0.02)
    sent = torch.stack([before, *sent])
    # 0.4 rad in 1.2 s peaks at 0.625 rad/s: 1.3 mrad per 2 ms step, and a settling correction.
    assert sent.diff(dim=0).abs().max() < 0.003
    assert log.tracking_error.max() < 0.06 and log.finite.all() and log.robot_force.max() == 0
    assert (sim.arm_joints - path[:, -1]).abs().max() < 0.004
    assert pose_error(sim.tcp_pose, sim.robot.tcp_pose(path[:, -1]))[:, :3].norm(dim=-1).max() < 0.003

  def test_gripper_opens_to_intermediate_gaps(self, setup):
    sim, _, executor = setup
    sim.start(sim.nominal_trials(4))
    executor.reset()
    gaps = torch.tensor([0.024, 0.046, 0.08, 0.06], device=DEVICE)
    executor.command_gripper(gaps / 2)
    executor.hold(0.8)
    assert torch.allclose(2 * sim.carriage, gaps, atol=0.002)

  def test_trials_are_reproducible_and_restored(self, setup):
    sim, _, _ = setup
    a, b = (sim.sample_trials(6, 5, poses=True, perception=True) for _ in range(2))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))
    c = Trials.from_state_dict(a.state_dict(), DEVICE)[torch.arange(4, device=DEVICE)]
    assert all((v == 1).all() for v in c.physics.values())
    sim.start(c)
    for name, pose in c.object_poses.items():
      assert torch.allclose(sim.entity_pose(name), pose, atol=1e-6), name
    unseen = sim.perceived(sim.object_pose, 0)
    noise = TASK.domain_randomization.object_pose_noise
    bound = sum(math.hypot(*(s.translation_clip_sigma * v for v in s.translation_std_m)) for s in (noise.persistent_bias, noise.per_step))
    off = (unseen - sim.object_pose)[:, :3].norm(dim=-1)
    assert (off > 0).all() and off.max() <= bound + 1e-6


class TestAttempts:
  def test_attempts_succeed_and_fail_for_physical_reasons(self):
    """A good grasp three times without and three times with the mildest shaking of the configured
    range, one grasp that closes on air, and one with a 25 mm perception error."""
    sim = PlanningSim(SCENE, TASK, 8, DEVICE, 0, randomize=False)
    planner, executor = make_test_planner(SCENE, CFG.planner, DEVICE), TracedExecutor(sim, CFG.execution)
    try:
      trials = sim.nominal_trials(8)
      trials.bias[7, 1] = 0.025
      grasps = torch.tensor([GOOD] * 6 + [AWAY, GOOD], device=DEVICE)
      shakes = Shakes.sample(CFG.robustness.disturbance, 8, 0, DEVICE)
      shakes.amplitude[:3] = 0.0
      shakes.amplitude[3:6] = torch.tensor([0.01, math.radians(5)], device=DEVICE)
      shakes.frequency[3:6] = 1.0
      path = []
      executor.observers.append(lambda: path.append(sim.object_pose[:6, :3].clone()))
      result = GraspAttempts(sim, planner, executor, CFG, RELEASE.goals).run(
        grasps, torch.full((8,), GAP, device=DEVICE), trials, shakes=shakes
      )
      show_collisions("attempts", executor)
    finally:
      sim.close()
      planner.close()
    d, why = result.data, list(zip(result.stage, result.reason, strict=True))
    ok = result.success.cpu()
    # The pinch holds through the lift and the shake. It slips close to the limit on the way to the
    # goal, so that part depends on the path.
    assert (d["lifted"][:6] == 1).all(), why
    assert (d["shake_slip_m"][3:6] < CFG.grasp_evaluation.max_relative_slip_m).all()
    assert ok[:3].any() and ok[3:6].any(), why
    assert (d["position_error_m"][:6].cpu()[ok[:6]] < RELEASE.goals.transport_goal_tolerance.position_m).all()
    assert (d["slip_m"][:6].cpu()[ok[:6]] < CFG.grasp_evaluation.max_relative_slip_m).all()
    assert all(stage == "transport" for (stage, _), good in zip(why[:6], ok[:6], strict=True) if not good), why
    assert why[6] == ("grasp", "not_grasped")
    assert torch.isnan(d["lifted"][6]) and torch.isnan(d["position_error_m"][6])
    # The gripper went where the object was seen, 25 mm off.
    assert not ok[7] or d["grasp_shift_m"][7] > 0.01
    # The object moved by contact only: never further in a control step than the arm can carry it.
    path = torch.stack(path)[:, result.success[:6]]
    assert path.diff(dim=0).norm(dim=-1).max() < 1.5 * sim.step_dt


class TestRandomizedSim:
  def test_physics_and_sizes_are_restored_from_a_trial(self):
    sim = PlanningSim(SCENE, TASK, 4, DEVICE, 0, randomize=True)
    try:
      trials = sim.sample_trials(16, 9, poses=True, perception=True)
      assert len(trials.physics["kp_scale"].unique()) > 1
      pick = [int((trials.scale - s).abs().argmin()) for s in sim.scale]
      assert torch.allclose(trials.scale[pick], sim.scale)
      sim.start(trials[torch.tensor(pick, device=DEVICE)])
      now = physics_state.capture(sim.env, sim.object_name)
      for key, value in now.items():
        assert torch.allclose(value, trials.physics[key][pick], atol=1e-4), key
      with pytest.raises(ValueError, match="another size"):
        wrong = trials[torch.tensor(pick, device=DEVICE)]
        wrong.scale = wrong.scale + 0.05
        sim.start(wrong)
    finally:
      sim.close()


class TestPolicyCheckpoint:
  def test_checkpoint_gives_the_policys_actions_and_other_layouts_are_refused(self, tmp_path):
    from dataclasses import asdict

    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from tabletop_sim.planning.release_starts import load_policy
    from tabletop_sim.tasks.grasp.rl_cfg import grasp_ppo_runner_cfg
    from tensordict import TensorDict

    sim = PlanningSim(SCENE, TASK, 2, DEVICE, 0, randomize=False)
    try:
      agent = grasp_ppo_runner_cfg()
      runner = MjlabOnPolicyRunner(RslRlVecEnvWrapper(sim.env, clip_actions=agent.clip_actions), asdict(agent), device=DEVICE)
      sim.free_reset(3)
      obs = sim.env.observation_manager.compute()
      path = tmp_path / "model_0.pt"
      runner.save(str(path))
      want = runner.get_inference_policy(device=DEVICE)(TensorDict(obs, batch_size=[2])).detach()
      assert torch.allclose(load_policy(sim, path)(obs), want, atol=1e-6)
      older = torch.load(path, weights_only=False)
      name = next(k for k, v in older["actor_state_dict"].items() if v.ndim == 2)
      older["actor_state_dict"][name] = older["actor_state_dict"][name][:, :-3]
      torch.save(older, path)
      with pytest.raises(ValueError, match="older layout"):
        load_policy(sim, path)
    finally:
      sim.close()


class TestReleaseStarts:
  def test_generated_starts_continue_in_the_release_env(self, tmp_path):
    """Policy, planned transport, dataset, and the release env from the same states."""
    from dataclasses import replace

    from mjlab.envs import ManagerBasedRlEnv
    from tabletop_sim.planning.release_starts import StartGenerator
    from tabletop_sim.scene.config import ObjectSizeVariantsConfig
    from tabletop_sim.tasks.common.mdp import curriculum
    from tabletop_sim.tasks.release import starts
    from tabletop_sim.tasks.release.env_cfg import make_release_env_cfg_from_configs

    dr = replace(RELEASE.domain_randomization, object_size_variants=ObjectSizeVariantsConfig(enabled=True, scales=(0.95, 1.05)))
    path = tmp_path / "starts.pt"
    task = replace(RELEASE, domain_randomization=dr, start=replace(RELEASE.start, dataset=path, settle_steps_range=(0, 3)))
    cfg = CFG.with_overrides({"release_start_generation.num_envs": 12, "release_start_generation.goal_attempts": 1, "release_start_generation.num_rows": 2, "release_start_generation.max_waves": 3})
    make = lambda: StartGenerator(  # noqa: E731
      SCENE, TASK, task, cfg, path, DEVICE, lambda sim: ScriptedGraspPolicy(sim, GOOD), {"policy": "scripted"}, make_test_planner
    )
    generator = make()
    generator.executor = TracedExecutor(generator.sim, cfg.execution)
    jump = []
    take_over = generator.executor.take_over

    def spy():
      command = generator.sim.env.scene["robot"].data
      ids = generator.executor._arm_ids
      last = (command.joint_pos_target + command.encoder_bias)[:, ids].clone()
      take_over()
      jump.append((generator.executor._target - last).abs().max().item())

    generator.executor.take_over = spy
    summary = generator.run()
    show_collisions("release_starts", generator.executor)
    generator.close()
    assert summary["complete"], summary
    assert max(jump) < 1e-6
    data = starts.ReleaseStarts.load(path, "cpu")
    t = data.tensors
    assert data.num_rows == 2
    # The noise moved the destination, not the goal; each start is within tolerance of its own.
    off = (t["object_root_state"][:, :3] - t["transport_goal_pose"][:, :3]).norm(dim=-1)
    assert off.max() <= RELEASE.goals.transport_goal_tolerance.position_m + 1e-6

    env_cfg = make_release_env_cfg_from_configs(SCENE, task, num_envs=4)
    env_cfg.seed = 0
    env = ManagerBasedRlEnv(env_cfg, device=DEVICE)
    try:
      curriculum.get_curriculum_state(env).episode_difficulty.fill_(1.0)
      env.reset()
      robot, obj = env.scene["robot"], env.scene["tape"]
      tcp = robot.find_sites((get_tcp(SCENE),))[0][0]
      state = lambda: (  # noqa: E731
        torch.cat((robot.data.site_pos_w[:, tcp], robot.data.site_quat_w[:, tcp]), -1), obj.data.root_link_pose_w.clone()
      )
      tcp0, obj0 = state()
      grip0 = compose(invert(tcp0), obj0)
      ref0 = env.scene["box_ruler"].data.root_link_pose_w.clone()
      action = torch.zeros(4, env.action_manager.total_action_dim, device=DEVICE)
      action[:, -1] = -1.0
      for _ in range(5):
        env.step(action)
        tcp1, obj1 = state()
        slip = relative_motion(grip0, compose(invert(tcp1), obj1))
        assert slip[0].max() < 0.004 and slip[1].max() < 0.08
        assert (obj1 - obj0)[:, :3].norm(dim=-1).max() < 0.01
      assert torch.allclose(env.scene["box_ruler"].data.root_link_pose_w, ref0, atol=1e-4)
    finally:
      env.close()


def get_tcp(scene):
  from tabletop_sim.embodiments import get_embodiment

  return get_embodiment(scene.robot.embodiment).tcp_site
