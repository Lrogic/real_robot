"""Distances between MuJoCo's own shapes, which judge the planner's paths (planning/contacts.py)."""

import mujoco
import numpy as np
import pytest

from tabletop_sim.planning.contacts import CUTOFF_M, RealShapes, distance_to_path, path_gaps
from tabletop_sim.planning.rendering import SceneRenderer
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

SCENE = load_scene_config(CONFIGS_DIR / "scenes/tape/tabletop_tape_box_ruler_wxai.yaml")


@pytest.fixture(scope="module")
def posed():
  view = SceneRenderer(SCENE, 64, 64)
  mujoco.mj_forward(view.model, view.data)
  shapes = RealShapes(SCENE, view.model)
  shapes.set_state(view.data.qpos, view.data.mocap_pos, view.data.mocap_quat)
  yield view, shapes
  view.close()


def test_parts_and_obstacles_are_named(posed):
  _, shapes = posed
  assert set(shapes.robot_parts) == {"link_2", "link_3", "link_4", "link_5", "gripper body", "left finger", "right finger"}
  assert shapes.obstacles == ("table", "box_ruler") and shapes.held == "tape"


def test_overlaps_are_mujocos_contacts(posed):
  """Over random postures: the same pairs touch, equally deep."""
  view, shapes = posed
  lo, hi = view.robot.soft_limits.T
  names = {"carriage_left": "left finger", "carriage_right": "right finger", "link_6": "gripper body"}
  seen = 0
  for q in np.random.default_rng(0).uniform(lo, hi, (150, 6)):
    shapes.set_arm(q, 0.02)
    mujoco.mj_collision(shapes.model, shapes.data)
    contacts: dict[tuple[str, str], float] = {}
    for c in shapes.data.contact[: shapes.data.ncon]:
      a, b = sorted((shapes.model.body(shapes.model.geom_bodyid[g]).name for g in (c.geom1, c.geom2)), key=lambda n: n.startswith("robot/"))
      if b.startswith("robot/") and not a.startswith("robot/") and b != "robot/base_link" and c.dist < 0:
        key = (names.get(b[6:], b[6:]), a.split("/")[0])
        contacts[key] = min(contacts.get(key, 0.0), c.dist)
    touching = {(g.part, g.obstacle): g.distance for g in shapes.gaps(held=False) if g.distance < 0}
    deep = {k for k, d in contacts.items() if d < -1e-3 and k[1] != "ground"}
    assert deep <= set(touching)
    for key in deep & {k for k in touching if k[1] == "table"}:
      assert touching[key] == pytest.approx(contacts[key], abs=2e-3)
      seen += 1
  assert seen > 20


def test_no_false_touches_above_the_table(posed):
  """MuJoCo's own query says 0 for some boxes several cm above the table; the gap must not."""
  view, shapes = posed
  m, d = shapes.model, shapes.data
  lo, hi = view.robot.soft_limits.T
  (table,) = shapes._shapes["table"]
  top = d.geom_xpos[table][2] + m.geom_size[table][2]
  corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
  raw_zeros, seen, segment = 0, 0, np.zeros(6)
  for q in np.random.default_rng(1).uniform(lo, hi, (1500, 6)):
    shapes.set_arm(q, 0.02)
    for a in shapes._shapes["left finger"] + shapes._shapes["right finger"]:
      points = d.geom_xpos[a] + (corners * m.geom_size[a]) @ d.geom_xmat[a].reshape(3, 3).T
      height = points[:, 2].min() - top
      inside = (np.abs(points[:, :2] - d.geom_xpos[table][:2]) < m.geom_size[table][:2]).all()
      if inside and 0.002 < height < 0.09:
        raw_zeros += mujoco.mj_geomDistance(m, d, a, table, CUTOFF_M, segment) == 0
        assert shapes._distance(a, table, CUTOFF_M, segment) == pytest.approx(height, abs=5e-4)
        seen += 1
  assert seen > 200 and raw_zeros > 0


def test_no_false_overlaps_of_the_tape_and_the_box(posed):
  """MuJoCo's query gives some shapes that are apart the distance of an overlap."""
  view, shapes = posed
  m, d, rng, segment = shapes.model, shapes.data, np.random.default_rng(0), np.zeros(6)
  box = d.body("box_ruler/box_ruler").xpos.copy()
  a, raw = shapes._object, 0
  before = d.qpos.copy()
  for _ in range(2500):
    q = rng.normal(size=4)
    d.qpos[a : a + 7] = np.r_[box + rng.uniform([-0.2, -0.2, -0.15], [0.2, 0.35, 0.25]), q / np.linalg.norm(q)]
    shapes._update()
    for g in shapes._shapes["tape"]:
      for o in shapes._shapes["box_ruler"]:
        between = d.geom_xpos[o] - d.geom_xpos[g]
        if shapes._apart(g, o, between) > 1e-3:  # Proven apart, without the query.
          raw += mujoco.mj_geomDistance(m, d, g, o, CUTOFF_M, segment) <= 0
          assert shapes._distance(g, o, CUTOFF_M, segment) > 0
  shapes.set_state(before, view.data.mocap_pos, view.data.mocap_quat)
  assert raw > 0


def test_path_gaps_find_where_a_path_comes_closest(posed):
  view, shapes = posed
  ready = np.asarray(view.robot.ready, dtype=float)
  shapes.set_arm(ready, 0.01)
  gaps = {(g.part, g.obstacle): (k, g.distance) for k, g in path_gaps(shapes, np.repeat(ready[None], 2, 0))}
  assert all(k == 0 and d > 0 for k, d in gaps.values())
  # The shoulder down: the gripper meets the table, and deepest at the end.
  path = ready + np.linspace(0, 1, 11)[:, None] * np.array([0, 0.6, 0, 0, 0, 0])
  k, d = min((v for (_, what), v in ((key, (k, g.distance)) for k, g in path_gaps(shapes, path) for key in [(g.part, g.obstacle)]) if what == "table"), key=lambda v: v[1])
  assert k == 10 and d < 0


def test_a_carried_object_moves_with_the_gripper(posed):
  view, shapes = posed
  ready = np.asarray(view.robot.ready, dtype=float)
  held = (np.array([0.02, 0.0, 0.0]), np.eye(3))
  shapes.set_arm(ready + [0.3, 0, 0, 0, 0, 0.2], 0.01)
  shapes.carry(held)
  position, turn = shapes.object_in_tcp()
  np.testing.assert_allclose(position, held[0], atol=1e-9)
  np.testing.assert_allclose(turn, np.eye(3), atol=1e-9)
  gaps = {(g.part, g.obstacle): g.distance for g in shapes.gaps(held=True)}
  assert ("tape", "box_ruler") in gaps and ("left finger", "tape") not in gaps
  assert max(gaps.values()) <= CUTOFF_M


def test_distance_to_a_path_is_to_the_line_between_its_samples():
  path = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0]])
  assert distance_to_path(np.array([0.05, 0.003, 0]), path) == pytest.approx(0.003)
  assert distance_to_path(np.array([-0.02, 0, 0]), path) == pytest.approx(0.02)
  assert distance_to_path(np.array([0.0, 0, 0.01]), path[:1]) == pytest.approx(0.01)
