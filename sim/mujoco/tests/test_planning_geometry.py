"""The planner's robot and object models against MuJoCo, and the grasp sampling. CPU only."""

import math

import mujoco
import numpy as np
import pytest
import torch

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning.config import GraspEvaluationConfig, GraspSamplingConfig, PlannerConfig
from tabletop_sim.planning.geometry import ObjectGeometry, automatic_sphere_count, object_geometry, object_parts, pack_spheres
from tabletop_sim.planning.robot_model import BASE_LINK, FINGER_LINKS, compose, invert, pose_error, robot_model
from tabletop_sim.planning.sampling import Candidates, GeometricFilter, approach_rotation, grasp_grid, sample_candidates
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

SCENES = CONFIGS_DIR / "scenes"
TAPE = SCENES / "tape/tabletop_tape_box_ruler_wxai.yaml"
CUP = SCENES / "cup/tabletop_cup_wxai_friction_grip_base8mm.yaml"
ROBOTS = ("trossen_wxai_base_real_friction_grip", "menagerie_wxai_real")


def _random_joints(robot, n, seed=0):
  lo, hi = torch.tensor(robot.position_limits, dtype=torch.double).T
  return lo + (hi - lo) * torch.rand(n, 6, generator=torch.Generator().manual_seed(seed), dtype=torch.double)


@pytest.mark.parametrize("name", ROBOTS)
def test_forward_kinematics_match_mujoco(name):
  robot = robot_model(get_embodiment(name))
  q = _random_joints(robot, 100)
  model, data = robot.mj, mujoco.MjData(robot.mj)
  adr = [model.joint(n).qposadr[0] for n in robot.joint_names]
  site = model.site(robot.emb.tcp_site).id
  tcp = robot.tcp_pose(q)
  for row, pose in zip(q, tcp, strict=True):
    data.qpos[adr] = row.numpy()
    mujoco.mj_kinematics(model, data)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, data.site_xmat[site])
    truth = torch.tensor([*data.site_xpos[site], *quat])
    assert pose_error(pose[None], truth[None]).abs().max() < 1e-9


@pytest.mark.parametrize("name", ROBOTS)
def test_urdf_for_curobo_has_the_same_kinematics(name, tmp_path):
  yourdfpy = pytest.importorskip("yourdfpy")
  robot = robot_model(get_embodiment(name))
  path = tmp_path / "robot.urdf"
  path.write_text(robot.urdf())
  urdf = yourdfpy.URDF.load(str(path), load_meshes=False, build_scene_graph=True)
  q = _random_joints(robot, 20, 1)
  for row, pose in zip(q, robot.tcp_pose(q), strict=True):
    urdf.update_cfg(dict(zip(robot.joint_names, row.tolist(), strict=True)))
    T = urdf.get_transform("tcp")
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3]).ravel())
    assert pose_error(pose[None], torch.tensor([[*T[:3, 3], *quat]])).abs().max() < 1e-9


def test_curobo_config_uses_the_tasks_limits(tmp_path):
  robot = robot_model(get_embodiment(ROBOTS[0]))
  cfg = PlannerConfig()
  kin = robot.curobo_config(cfg, 40, tmp_path / "r.urdf")["robot_cfg"]["kinematics"]
  assert kin["tool_frames"] == ["tcp"]
  assert list(kin["extra_collision_spheres"].values()) == [40]
  low, high = np.array(robot.position_limits).T
  soft_low, soft_high = np.array(robot.soft_limits).T
  assert (soft_low > low).all() and (soft_high < high).all()  # The policies' soft limits.
  assert set(FINGER_LINKS) <= set(kin["collision_link_names"])
  assert (tmp_path / "r.urdf").is_file()


def _solver_radii(robot, tmp_path):
  """What cuRobo adds to each link's spheres: for the scene, and for self-collision."""
  kin = robot.curobo_config(PlannerConfig(), 40, tmp_path / "r.urdf")["robot_cfg"]["kinematics"]
  scene = kin["collision_sphere_buffer"]
  own = {n: scene.get(n, 0.0) + kin["self_collision_buffer"][n] for n in robot.spheres}
  return scene, own, kin["self_collision_ignore"]


@pytest.mark.parametrize(("name", "arm"), [*((n, "rule") for n in ROBOTS), (ROBOTS[0], "curobo")])
def test_the_solvers_padding_leaves_postures_free(name, arm, tmp_path):
  """Links that are always closer than the padding once made cuRobo refuse every posture."""
  robot = robot_model(get_embodiment(name), arm_spheres=arm)
  _, own, ignore = _solver_radii(robot, tmp_path)
  assert all(pad == pytest.approx(0.005) for pad in own.values())
  lo, hi = robot.soft_limits.T
  q = lo + (hi - lo) * np.random.default_rng(1).random((1000, 6))
  q = torch.tensor(np.concatenate((robot.ready[None], q)), dtype=torch.float)
  touching = torch.zeros(len(q), dtype=torch.bool)
  for (a, b), gap in robot.link_distances(q).items():
    if b not in ignore.get(a, ()) and a not in ignore.get(b, ()):
      touching |= gap < own[a] + own[b]
  assert not touching[0] and touching.float().mean() < 0.35


@pytest.mark.parametrize("path", sorted(SCENES.glob("*/*.yaml")), ids=lambda p: p.stem)
def test_the_solver_does_not_see_the_base_in_its_table(path, tmp_path):
  scene = load_scene_config(path)
  robot = robot_model(get_embodiment(scene.robot.embodiment))
  pad, _, _ = _solver_radii(robot, tmp_path)
  spheres = torch.tensor(robot.spheres[BASE_LINK], dtype=torch.float)
  base = torch.tensor(scene.robot.base_pose, dtype=torch.float)
  centers = base[:3] + quat_apply(base[3:].expand(len(spheres), 4), spheres[:, :3])
  for obj in (o for o in scene.objects if o.collides):
    pose = torch.tensor(obj.nominal_pose, dtype=torch.float)
    local = quat_apply_inverse(pose[3:].expand(len(spheres), 4), centers - pose[:3])
    gap = object_geometry(obj).signed_distance(local[None])[0] - spheres[:, 3] - pad[BASE_LINK]
    assert (gap > 0.001).all(), obj.name


def test_saved_arm_fit_covers_every_scenes_robot():
  names = {load_scene_config(p).robot.embodiment for p in SCENES.glob("*/*.yaml")}
  for name in names:
    rule, fitted = (robot_model(get_embodiment(name), arm_spheres=a) for a in ("rule", "curobo"))
    for link in rule.spheres:
      same = np.array_equal(rule.spheres[link], fitted.spheres[link])
      assert same == (link not in rule.fitted_links)
    for link in fitted.fitted_links:
      corners = np.concatenate([p.vertices for p in fitted.parts[link]])
      s = fitted.spheres[link]
      assert (np.linalg.norm(corners[:, None] - s[None, :, :3], axis=2) - s[:, 3]).min(1).max() < 0.009


def test_finger_spheres_stay_inside_and_cover_the_finger():
  emb = get_embodiment(ROBOTS[0])
  for robot, count in ((robot_model(emb), 40), (robot_model(emb, 30), 30)):
    for link in FINGER_LINKS:
      parts, spheres = tuple(robot.parts[link]), torch.tensor(robot.spheres[link], dtype=torch.float)
      assert len(spheres) == count
      assert (spheres[:, 3] <= -ObjectGeometry(parts).signed_distance(spheres[None, :, :3])[0] + 1e-4).all()
      if count == 40:
        corners = torch.tensor(np.concatenate([p.vertices for p in parts]), dtype=torch.float)
        assert (torch.cdist(corners, spheres[:, :3]) - spheres[:, 3]).amin(1).max() < 0.004


def test_fingers_open_by_the_total_gap():
  robot = robot_model(get_embodiment(ROBOTS[0]))
  shift = robot.finger_shift(torch.tensor([0.023]))[0]
  # Two carriages, each half of a 46 mm opening.
  assert (shift[0] - shift[1]).norm().item() == pytest.approx(0.046, abs=1e-6)


def test_hollow_objects_stay_hollow():
  scene = load_scene_config(TAPE)
  geometry = object_geometry(scene.manipulated)
  v = torch.tensor(geometry.vertices, dtype=torch.float)
  centre = (v.amin(0) + v.amax(0)) / 2
  radius = (v.amax(0) - v.amin(0))[:2].min().item() / 2
  wall = centre + torch.tensor([radius - 0.004, 0.0, 0.0])
  d = geometry.signed_distance(torch.stack((centre, wall))[None])[0]
  assert d[0] > 0.015 and d[1] < 0
  cup = object_geometry(load_scene_config(CUP).manipulated)
  v = torch.tensor(cup.vertices, dtype=torch.float)
  inside = (v.amin(0) + v.amax(0)) / 2 + torch.tensor([0, 0, 0.2 * (v[:, 2].max() - v[:, 2].min())])
  assert cup.signed_distance(inside[None, None])[0, 0] > 0.01


def test_signed_distance_scales_with_the_object():
  geometry: ObjectGeometry = object_geometry(load_scene_config(TAPE).manipulated)
  p = torch.rand(1, 200, 3) * 0.1 - 0.05
  assert torch.allclose(geometry.signed_distance(1.1 * p, torch.tensor([1.1])), 1.1 * geometry.signed_distance(p), atol=1e-6)


def test_carried_object_spheres_stay_near_the_surface():
  scene = load_scene_config(CUP)
  spheres = pack_spheres(object_parts(scene.manipulated), 96)
  used = torch.tensor(spheres[spheres[:, 3] > 0], dtype=torch.float)
  depth = -object_geometry(scene.manipulated).signed_distance(used[None, :, :3])[0]
  assert len(used) > 50
  assert (used[:, 3] <= depth + 0.0021).all()  # Inside, but for the growth of at most 2 mm.


def test_no_sphere_count_means_curobos_rule():
  parts = object_parts(load_scene_config(TAPE).manipulated)
  assert automatic_sphere_count(parts) == 28  # 9.1 x 9.1 x 5.1 cm, one per 15 cm^3.
  assert len(pack_spheres(parts, None)) == 28 and len(pack_spheres(parts, 100)) == 100


def test_the_grid_has_every_combination_once():
  robot, scene, cfg = robot_model(get_embodiment(ROBOTS[0])), load_scene_config(TAPE), GraspSamplingConfig()
  c, grid = sample_candidates(scene, robot, cfg, 0), grasp_grid(cfg)
  # 3 elevations x 8 sides x 4 rolls, and 8 different turns straight down; 5 x 5 x 5 positions, 3 gaps.
  assert len(c) == (3 * 8 * 4 + 8) * 125 * 3 == 39000 == len(grid["depth"])
  assert len(torch.unique(torch.cat((c.grasps, c.openings[:, None]), -1).round(decimals=5), dim=0)) == len(c)
  nominal = torch.tensor(scene.manipulated.nominal_pose, dtype=torch.float).expand(len(c), 7)
  world = compose(nominal, c.grasps)
  approach = quat_apply(world[:, 3:], torch.tensor([[1.0, 0, 0]]).expand(len(c), 3)).double()
  # The gripper comes from its azimuth and elevation, and points back at the object.
  a, e = torch.deg2rad(grid["azimuth_deg"]), torch.deg2rad(grid["elevation_deg"])
  assert torch.allclose(approach, -torch.stack((e.cos() * a.cos(), e.cos() * a.sin(), e.sin()), -1), atol=1e-5)
  some = sample_candidates(scene, robot, GraspSamplingConfig(num_candidates=500), 0)
  assert len(some) == 500 and torch.equal(some.grasps, c.grasps[some.ids]) and torch.equal(some.openings, c.openings[some.ids])


def test_sampled_positions_use_the_extent_along_each_grippers_axes():
  robot, scene = robot_model(get_embodiment(ROBOTS[0])), load_scene_config(CUP)
  cfg = GraspSamplingConfig(num_candidates=3000)
  c = sample_candidates(scene, robot, cfg, 0)
  v = torch.tensor(object_geometry(scene.manipulated).vertices, dtype=torch.float)
  shares = []
  for grasp in c.grasps[:300]:
    local = compose(invert(grasp[None]).expand(len(v), 7), torch.cat((v, torch.tensor([[1.0, 0, 0, 0]]).expand(len(v), 4)), -1))[:, :3]
    lo, hi = local.amin(0), local.amax(0)
    shares.append(-lo / (hi - lo))
  shares = torch.stack(shares)
  depth = shares[:, 0] * cfg.depth_samples
  assert torch.allclose(depth, depth.round(), atol=1e-2) and depth.round().min() == 1 and depth.round().max() == 5
  across = shares[:, 1:] * 5 - 0.5
  assert torch.allclose(across, across.round(), atol=1e-2)
  again = sample_candidates(scene, robot, cfg, 0)
  assert torch.equal(again.grasps, c.grasps) and torch.equal(again.openings, c.openings)


def test_roll_zero_closes_horizontally():
  R = approach_rotation(torch.tensor([0.3, 2.0]), torch.tensor([0.2, 1.2]), torch.zeros(2))
  assert R[:, 2, 1].abs().max() < 1e-6
  assert torch.allclose(R.transpose(1, 2) @ R, torch.eye(3).expand(2, 3, 3), atol=1e-6)
  assert torch.allclose(torch.linalg.det(R), torch.ones(2), atol=1e-6)


def _straight_down(scene, offset, opening):
  """A top grasp in the object's frame: approach world -z, closing along world y."""
  R = approach_rotation(torch.zeros(1), torch.tensor([math.pi / 2]), torch.zeros(1))
  from mjlab.utils.lab_api.math import quat_from_matrix

  nominal = torch.tensor(scene.manipulated.nominal_pose, dtype=torch.float)[None]
  world = torch.cat((nominal[:, :3] + torch.tensor([offset]), quat_from_matrix(R)), -1)
  return Candidates(torch.zeros(1, dtype=torch.long), compose(invert(nominal), world), torch.tensor([opening]))


def test_geometric_filter_keeps_a_wall_pinch_and_drops_the_hopeless():
  scene = load_scene_config(TAPE)
  robot = robot_model(get_embodiment(scene.robot.embodiment))
  check = GeometricFilter(scene, robot, GraspEvaluationConfig(), "cpu")
  v = torch.tensor(object_geometry(scene.manipulated).vertices)
  outer = float(v[:, 1].max())
  top = float(v[:, 2].max())
  wall = outer - 0.004  # Fingers inside and outside the roll.
  ok, _ = check(_straight_down(scene, [0.0, wall, top - 0.014], 0.024))
  assert ok[0]
  for offset, opening, why in (
    ([0.0, 0.0, top - 0.014], 0.024, "nothing_between_pads"),  # In the hole.
    ([0.0, wall, top + 0.03], 0.024, "nothing_between_pads"),  # Above it.
    ([0.0, wall, -scene.manipulated.nominal_pose[2] - 0.01], 0.024, "scene_collision"),  # Into the table.
    ([0.0, wall - 0.014, top - 0.014], 0.024, "overlap"),  # A finger through the wall.
  ):
    ok, dropped = check(_straight_down(scene, offset, opening))
    assert not ok[0], why
    assert dropped[why] == 1, (why, dropped)
