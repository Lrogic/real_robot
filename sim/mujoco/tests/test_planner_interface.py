"""The planner interface around a solver: worlds per problem, the carried object, starts in contact,
trajectory validation, destination choice. ``test_*`` functions run on CPU with the test-only
planner; with CUDA and cuRobo installed the same tests also run on the real planner."""

import importlib.util

import pytest
import torch

from joint_space_planner import JointSpacePlanner
from tabletop_sim.planning.config import PlannerConfig
from tabletop_sim.planning.planner import IK, PATH, START, World, make_planner
from tabletop_sim.planning.robot_model import FINGER_LINKS, compose, invert, pose_error
from tabletop_sim.planning.transport import nearby_goals, plan_transport, symmetric_goals
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.tasks.common.mdp.symmetry import rotation_angle
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

SCENE = load_scene_config(CONFIGS_DIR / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml")
HAS_CUROBO = torch.cuda.is_available() and importlib.util.find_spec("curobo") is not None


@pytest.fixture(
  scope="module",
  params=["test", pytest.param("curobo", marks=pytest.mark.skipif(not HAS_CUROBO, reason="needs CUDA and cuRobo V2"))],
)
def planner(request):
  cfg = PlannerConfig(batch_size=8)
  made = JointSpacePlanner(SCENE, cfg) if request.param == "test" else make_planner(SCENE, cfg, "cuda:0")
  yield made
  made.close()


def fixed(planner, pose, n):
  return torch.tensor(pose, dtype=torch.float, device=planner.device).expand(n, 7).clone()


def world(planner, n, carriage=0.02):
  base = invert(fixed(planner, SCENE.robot.base_pose, n))
  poses = {o.name: compose(base, fixed(planner, o.nominal_pose, n)) for o in SCENE.objects}
  one = torch.ones(n, device=planner.device)
  return World(poses, one, carriage * one)


def reachable(planner, n, seed=0):
  """Collision-free postures of the present world."""
  g = torch.Generator().manual_seed(seed)
  lo, hi = planner.limits.T
  q = lo + (hi - lo) * torch.rand(len(planner.world), 6, generator=g).to(planner.device)
  return q[planner.validate_trajectory(q[:, None])][:n]


# Joint 3's soft limit keeps a gripper that points straight down from rising: goals away from the
# ready pose are made from joint angles, so that they can be reached.
STEP = (0.3, -0.12, 0.05, 0.1, 0.1, 0.2)


def test_reachable_goals_are_reached_without_collision(planner):
  planner.update_world(world(planner, 100))
  q = reachable(planner, 10)
  goal = planner.robot.tcp_pose(q)
  planner.update_world(world(planner, len(q)))
  ik = planner.solve_ik(goal)
  assert ik.success.float().mean() >= 0.8
  assert pose_error(planner.robot.tcp_pose(ik.joints), goal)[ik.success].abs().max() < 0.05
  start = planner.ready.expand(len(q), -1)
  plan = planner.plan_to_tcp_pose(start, goal)
  assert plan.success.float().mean() >= 0.6
  assert planner.validate_trajectory(plan.positions, plan.dt)[plan.success].float().mean() >= 0.9
  assert torch.allclose(plan.positions[:, 0], start, atol=1e-3)
  # Whatever failed stays where it was.
  assert (plan.positions[~plan.success] == start[0]).all()
  assert all(r in (IK, PATH) for r in plan.reason[(~plan.success).cpu().numpy()])


def test_unreachable_goals_and_bad_starts_say_so(planner):
  planner.update_world(world(planner, 3))
  goal = planner.robot.tcp_pose(planner.ready.expand(3, -1)).clone()
  goal[0, 0] += 2.0  # Far away.
  goal[1, :3] = torch.tensor([0.4, 0.0, -0.1], device=goal.device)  # Inside the table.
  start = planner.ready.expand(3, -1).clone()
  start[2, 1] = planner.limits[1, 0] - 0.3
  plan = planner.plan_to_tcp_pose(start, goal)
  assert not plan.success.any()
  assert list(plan.reason) == [IK, IK, START]


def test_every_problem_has_its_own_world(planner):
  """The same goal with the box moved onto it in one of two problems."""
  w = world(planner, 2)
  goal = planner.robot.tcp_pose(planner.ready.expand(2, -1))
  planner.update_world(w)
  assert planner.solve_ik(goal).success.all()
  w = world(planner, 2)
  w.object_poses["box_ruler"][1, :3] = goal[1, :3]
  planner.update_world(w)
  assert planner.solve_ik(goal).success.tolist() == [True, False]


def test_skipped_problems_are_left_alone(planner):
  planner.update_world(world(planner, 2))
  goal = planner.robot.tcp_pose((planner.ready + torch.tensor(STEP, device=planner.device)).expand(2, -1))
  active = torch.tensor([True, False], device=planner.device)
  plan = planner.plan_to_tcp_pose(planner.ready.expand(2, -1), goal, active)
  assert plan.success.tolist() == [True, False] and plan.reason[1] == ""


def test_carried_object_arrives_and_counts_as_geometry(planner):
  w = world(planner, 2, 0.01)
  start = planner.ready.expand(2, -1)
  tcp = planner.robot.tcp_pose(start)
  held = fixed(planner, [0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 2)
  w.object_poses["tape"] = compose(tcp, held)
  planner.update_world(w)
  planner.attach_object(held)
  step = torch.tensor(STEP, device=planner.device)
  goal = compose(planner.robot.tcp_pose(torch.stack((start[0] + step, start[1] + 0.5 * step))), held)
  plan = planner.plan_to_object_pose(start, goal)
  assert plan.success.all()
  end = compose(planner.robot.tcp_pose(plan.positions[:, -1]), held)
  assert pose_error(end, goal).abs().max() < 0.06
  # The bare gripper may stay just above the table; with the roll hanging below it may not.
  low = compose(tcp, held).clone()
  low[:, 2] = 0.005
  assert not planner.plan_to_object_pose(start, low).success.any()
  planner.detach_object()
  with pytest.raises(RuntimeError, match="attach_object"):
    planner.plan_to_object_pose(start, goal)


def test_the_carried_objects_margin_keeps_it_clear(planner):
  """Down to 5 mm above the table: fine without a margin, not with one of 10 mm."""
  w = world(planner, 1, 0.01)
  low = w.object_poses["tape"].clone()
  low[:, 2] += 0.005
  held = compose(invert(planner.robot.tcp_pose(planner.ready[None])), low)
  start = planner.ready[None] + torch.tensor([0, -0.25, 0, 0, 0, 0], device=planner.device)
  planner.update_world(w)
  ids = torch.zeros(1, dtype=torch.long, device=planner.device)
  planner.attach_object(held)
  bare = planner.held_spheres(ids)[0]
  assert planner.plan_to_object_pose(start, low).success.all()
  planner.attach_object(held, 0.01)
  wide = planner.held_spheres(ids)[0]
  used = bare[:, 3] > 0
  assert torch.allclose(wide[used, 3], bare[used, 3] + 0.01) and torch.equal(wide[~used], bare[~used])
  assert not planner.plan_to_object_pose(start, low).success.any()
  # A start that is closer than the margin stays allowed.
  assert planner.plan_to_object_pose(planner.ready[None], compose(planner.robot.tcp_pose(start), held)).success.all()
  planner.detach_object()
  assert planner.margin == 0


def test_a_lift_can_start_with_the_object_on_the_table(planner):
  """Spheres already in contact shrink at the start instead of making it invalid."""
  tcp = planner.robot.tcp_pose(planner.ready.expand(1, -1)).clone()
  w = world(planner, 1, 0.01)
  resting = w.object_poses["tape"].clone()
  tcp[:, :3] = resting[:, :3] + torch.tensor([[0.0, 0.0, 0.06]], device=planner.device)
  planner.update_world(World({**w.object_poses, "tape": resting + torch.tensor([[0, 0.5, 0, 0, 0, 0, 0]], device=planner.device)}, w.scale, w.carriage))
  ik = planner.solve_ik(tcp)
  assert ik.success.all()
  held = compose(invert(planner.robot.tcp_pose(ik.joints)), resting)
  planner.update_world(w)
  planner.attach_object(held)
  ids = torch.zeros(1, dtype=torch.long, device=planner.device)
  full, shrunk = (planner.gripper_spheres(ids, s)["held"][0, :, 3] for s in (None, ik.joints))
  assert (shrunk < full - 1e-6).any() and (shrunk > 0).sum() > 20
  raised = ik.joints + torch.tensor([0, -0.25, 0, 0, 0, 0], device=planner.device)
  goal = compose(planner.robot.tcp_pose(raised), held)
  assert goal[0, 2] > resting[0, 2] + 0.05
  assert planner.plan_to_object_pose(ik.joints, goal).success.all()


def test_validation_catches_self_collision_limits_and_speed(planner):
  planner.update_world(world(planner, 1))
  q = planner.ready.clone()[None, None]
  assert planner.validate_trajectory(q).all()
  over = q.clone()
  over[..., 1] = planner.limits[1, 1] + 0.05
  assert not planner.validate_trajectory(over).any()
  # The gripper folded back into the upper arm; the elevated pose keeps it off the table.
  g = torch.Generator().manual_seed(1)
  lo, hi = planner.limits.T
  many = lo + (hi - lo) * torch.rand(400, 6, generator=g).to(planner.device)
  far = world(planner, 400)
  far.object_poses = {k: v + torch.tensor([0, 0, -5.0, 0, 0, 0, 0], device=planner.device) for k, v in far.object_poses.items()}
  planner.update_world(far)
  touching = ~planner.validate_trajectory(many[:, None])

  assert touching.any() and touching.float().mean() < 0.3
  planner.update_world(world(planner, 1))
  t = torch.linspace(0, 1, 20, device=planner.device)[None, :, None]
  path = q + t * torch.tensor([0.3, 0, 0, 0, 0, 0], device=planner.device)
  assert not planner.validate_trajectory(path, dt=0.001).any()


def test_a_single_posture_with_a_finger_in_the_table_is_not_free(planner):
  """Only a path may start in contact: a posture is judged with the fingers at full size."""
  g = torch.Generator().manual_seed(2)
  lo, hi = planner.limits.T
  q = lo + (hi - lo) * torch.rand(400, 6, generator=g).to(planner.device)
  planner.update_world(world(planner, len(q)))
  centers, rows = planner.robot.sphere_centers(q, planner.world.carriage), torch.arange(len(q), device=planner.device)
  deep = torch.zeros(len(q), dtype=torch.bool, device=planner.device)
  for name in FINGER_LINKS:
    radius = torch.tensor(planner.robot.spheres[name][:, 3], dtype=torch.float, device=planner.device)
    deep |= (planner.world_distance(centers[name], rows) < radius).any(1)
  assert deep.any() and not planner.validate_trajectory(q[:, None])[deep].any()


def test_arm_and_fingers_keep_their_clearance_only_while_carrying(planner):
  planner.update_world(world(planner, 1, 0.01))
  ids = torch.zeros(1, dtype=torch.long, device=planner.device)
  last = planner.robot.link_names[-1]

  def radii(start=None):
    spheres = {**planner.gripper_spheres(ids, start), **planner.arm_spheres(ids, start)}
    return torch.cat([spheres[n][0, :, 3] for n in (FINGER_LINKS[0], last)])

  plain = radii()
  planner.attach_object(fixed(planner, [0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 1), 0.02)
  assert torch.allclose(radii(), plain + 0.02)
  assert torch.allclose(planner.arm_spheres(ids, None, 0.005)[last], planner.arm_spheres(ids, None)[last])
  # With the box against the gripper at the start the arm's margin gives way, down to ``always``.
  tcp = planner.robot.tcp_pose(planner.ready[None])
  planner.world.object_poses["box_ruler"][0, :3] = tcp[0, :3]
  near, bare = planner.arm_spheres(ids, planner.ready[None], 0.005)[last], planner.robot.spheres[last][:, 3]
  extra = near[0, :, 3].cpu() - torch.tensor(bare, dtype=torch.float)
  assert (extra >= 0.005 - 1e-6).all() and (extra <= 0.02 + 1e-6).all() and (extra < 0.019).any()
  planner.detach_object()
  assert torch.equal(radii(), plain)


def test_the_margin_does_not_make_the_arm_hit_itself(planner):
  """Far from everything, the same postures are free with a margin as without."""
  g = torch.Generator().manual_seed(4)
  lo, hi = planner.limits.T
  n = 64
  q = lo + (hi - lo) * torch.rand(n, 6, generator=g).to(planner.device)
  far = world(planner, n, 0.01)
  far.object_poses = {k: v + torch.tensor([0, 0, -5.0, 0, 0, 0, 0], device=planner.device) for k, v in far.object_poses.items()}
  planner.update_world(far)
  held = fixed(planner, [0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], n)
  planner.attach_object(held)
  plain, goal = planner.validate_trajectory(q[:, None]), planner.robot.tcp_pose(q)
  solved = planner.solve_ik(goal, q).success
  planner.attach_object(held, 0.05)
  assert torch.equal(planner.validate_trajectory(q[:, None]), plain) and plain.any()
  assert planner.solve_ik(goal, q).success.sum() >= solved.sum() - 2
  planner.detach_object()


def test_transport_takes_the_first_destination_it_can_reach(planner):
  w = world(planner, 2, 0.01)
  start = planner.ready.expand(2, -1)
  tcp = planner.robot.tcp_pose(start)
  held = fixed(planner, [0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 2)
  w.object_poses["tape"] = compose(tcp, held)
  planner.update_world(w)
  planner.attach_object(held)
  near = compose(planner.robot.tcp_pose(start + torch.tensor(STEP, device=planner.device)), held)
  far = near.clone()
  far[:, 0] += 3.0
  goals = torch.stack((torch.stack((near[0], far[0])), torch.stack((far[1], near[1]))))
  active = torch.ones(2, dtype=torch.bool, device=planner.device)
  plan, chosen = plan_transport(planner, start, goals, active)
  assert plan.success.all() and chosen.tolist() == [0, 1]
  plan, _ = plan_transport(planner, start, goals[:, :1].expand(-1, 2, -1), active)
  assert plan.success.tolist() == [True, False] and plan.reason[1] == IK


@pytest.mark.parametrize(("symmetry", "count", "expected"), [("none", 8, 1), ("box", 8, 4), ("box", 2, 2), ("spin_z", 6, 6)])
def test_equivalent_destinations_come_closest_first(symmetry, count, expected):
  g = torch.Generator().manual_seed(0)
  quat = torch.nn.functional.normalize(torch.randn(20, 4, generator=g), dim=-1)
  now = torch.nn.functional.normalize(torch.randn(20, 4, generator=g), dim=-1)
  goal = torch.cat((torch.rand(20, 3, generator=g), quat), -1)
  goals = symmetric_goals(goal, now, symmetry, count)
  assert goals.shape == (20, expected, 7)
  assert (goals[..., :3] == goal[:, None, :3]).all()
  angle = rotation_angle(goals[..., 3:], now[:, None].expand(20, expected, 4))
  assert (angle.diff(dim=1) > -1e-3).all()
  if symmetry == "spin_z":
    # All of them point z where the goal does.
    from mjlab.utils.lab_api.math import quat_apply

    z = torch.tensor([0.0, 0.0, 1.0]).expand(120, 3)
    want = quat_apply(goal[:, None, 3:].expand(20, 6, 4).reshape(-1, 4), z)
    assert torch.allclose(quat_apply(goals[..., 3:].reshape(-1, 4), z), want, atol=1e-5)


def test_nearby_goals_turn_little_first():
  quat = torch.nn.functional.normalize(torch.randn(5, 4, generator=torch.Generator().manual_seed(0)), dim=-1)
  goals = nearby_goals(torch.ones(5, 3), quat)
  angle = torch.rad2deg(rotation_angle(goals[..., 3:], quat[:, None].expand(5, goals.shape[1], 4)))
  assert angle[:, 0].abs().max() < 0.1 and angle.max() == pytest.approx(60, abs=0.1)
  assert (angle.diff(dim=1) > -0.1).all() and (goals[..., :3] == 1).all()
