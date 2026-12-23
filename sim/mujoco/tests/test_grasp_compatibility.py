"""The grasp compatibility reward (``tasks/common/mdp/grasp_compatibility.py``), its
conditional error metrics and its task config. CPU only: no env is built."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul
from tabletop_sim import CONFIGS_DIR
from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.scene import load_scene_config, load_task_config
from tabletop_sim.scene.config import GraspCompatibilityConfig
from tabletop_sim.tasks.common import env_cfg as common_cfg
from tabletop_sim.tasks.common.mdp import grasp_compatibility as gc
from tabletop_sim.tasks.grasp import env_cfg as grasp_env_cfg
from tabletop_sim.tasks.grasp.mdp import metrics as grasp_metrics

CUP_TASKS = CONFIGS_DIR / "grasp" / "tasks" / "cup"
CUP_SCENE = CONFIGS_DIR / "scenes" / "cup" / "tabletop_cup_wxai_friction_grip_base8mm.yaml"
VARIANTS = ("front", "near_rim", "left_rim", "right_rim")


def _cfg(name: str) -> GraspCompatibilityConfig:
  return load_task_config(CUP_TASKS / f"grasp_cup_10hz_{name}.yaml").grasp_compatibility


def _axis_quat(axis, deg, n=1) -> torch.Tensor:
  a = torch.tensor([axis], dtype=torch.float).expand(n, 3)
  return quat_from_angle_axis(torch.full((n,), math.radians(deg)), a / torch.linalg.norm(a, dim=-1, keepdim=True))


def _terms(
  cfg: GraspCompatibilityConfig, tcp_pos, tcp_quat, obj_pos, obj_quat, scale=None, symmetry=None
) -> gc.CompatibilityTerms:
  n = tcp_pos.shape[0]
  p = gc.config_params(cfg, load_scene_config(CUP_SCENE))
  assert p["symmetry"] == "spin_z"  # the cup's, from the scene
  p["symmetry"] = symmetry or p["symmetry"]
  return gc.compatibility_terms(
    tcp_pos, tcp_quat, obj_pos, obj_quat, torch.ones(n) if scale is None else scale,
    canonical_quat=torch.tensor(p["canonical_quat"]),
    target_position=torch.tensor(p["target_position"]),
    target_quaternion=torch.tensor(p["target_quaternion"]),
    **{k: v for k, v in p.items() if k not in ("canonical_quat", "target_position", "target_quaternion")},
  )


def _factor(error, fine_scale, coarse_scale, fine_fraction):
  """r_pos or r_rot by the documented formula, for a float or a tensor error."""
  tanh = torch.tanh if isinstance(error, torch.Tensor) else math.tanh
  return fine_fraction * (1 - tanh(fine_scale * error)) + (1 - fine_fraction) * (1 - tanh(coarse_scale * error))


def _r_pos(cfg, e):
  return _factor(e, cfg.fine_position_scale, cfg.coarse_position_scale, cfg.fine_fraction)


def _r_rot(cfg, e):
  return _factor(e, cfg.fine_rotation_scale, cfg.coarse_rotation_scale, cfg.fine_fraction)


def _target_pose(cfg, obj_pos, obj_quat, scale=1.0):
  """The TCP pose that matches ``cfg`` exactly for an upright-canonical object pose."""
  n = obj_pos.shape[0]
  target_p = torch.tensor(cfg.target_position).expand(n, 3) * scale
  target_q = torch.tensor(cfg.target_quaternion).expand(n, 4)
  return obj_pos + quat_apply(obj_quat, target_p), quat_mul(obj_quat, target_q)


OBJ_POS = torch.tensor([[0.36, 0.02, 0.046]])
IDENT = torch.tensor([[1.0, 0.0, 0.0, 0.0]])


@pytest.mark.parametrize("name", VARIANTS)
def test_perfect_alignment_gives_one(name):
  cfg = _cfg(name)
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  t = _terms(cfg, tcp_p, tcp_q, OBJ_POS, IDENT)
  assert float(t.reward) == pytest.approx(1.0, abs=1e-5)
  assert float(t.position_error) < 1e-6 and float(t.rotation_error) < 1e-3


def test_position_error_lowers_only_the_position_reward():
  cfg = _cfg("left_rim")
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  t = _terms(cfg, tcp_p + torch.tensor([[0.01, 0.0, 0.0]]), tcp_q, OBJ_POS, IDENT)
  assert float(t.position_error) == pytest.approx(0.01, abs=1e-6)
  assert float(t.position_reward) == pytest.approx(_r_pos(cfg, 0.01), abs=1e-5)
  assert float(t.rotation_reward) == pytest.approx(1.0, abs=1e-5)


def test_orientation_error_lowers_only_the_rotation_reward():
  cfg = _cfg("left_rim")
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  turned = quat_mul(tcp_q, _axis_quat([1, 0, 0], 20.0))  # about the TCP's own approach axis
  t = _terms(cfg, tcp_p, turned, OBJ_POS, IDENT)
  assert float(t.rotation_error) == pytest.approx(math.radians(20.0), abs=1e-4)
  assert float(t.rotation_reward) == pytest.approx(_r_rot(cfg, math.radians(20.0)), abs=1e-5)
  assert float(t.position_reward) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
  ("r_pos", "r_rot", "expected"),
  [(0, 0, 0), (1, 0, 0.25), (0, 1, 0.25), (0.5, 0.5, 0.375), (0.8, 0.8, 0.72), (1, 1, 1)],
)
def test_combination_matches_the_specified_table(r_pos, r_rot, expected):
  assert gc.combine(torch.tensor(r_pos, dtype=torch.float), torch.tensor(r_rot, dtype=torch.float)) == pytest.approx(expected)


def test_reward_matches_the_equation():
  cfg = _cfg("near_rim")
  gen = torch.Generator().manual_seed(0)
  n = 64
  tcp_p = OBJ_POS + 0.05 * torch.randn(n, 3, generator=gen)
  tcp_q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=-1)
  t = _terms(cfg, tcp_p, tcp_q, OBJ_POS.expand(n, 3), IDENT.expand(n, 4))
  r_pos = _r_pos(cfg, t.position_error)
  r_rot = _r_rot(cfg, t.rotation_error)
  torch.testing.assert_close(t.reward, 0.25 * r_pos + 0.25 * r_rot + 0.5 * r_pos * r_rot)
  assert bool(((t.reward >= 0) & (t.reward <= 1)).all())


def test_quaternion_signs_do_not_matter():
  cfg = _cfg("near_rim")
  obj_q = _axis_quat([0.3, 0.2, 1.0], 40.0)
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, obj_q)
  tcp_q = quat_mul(tcp_q, _axis_quat([0, 1, 0], 15.0))
  base = _terms(cfg, tcp_p, tcp_q, OBJ_POS, obj_q).reward
  flipped = _terms(cfg, tcp_p, -tcp_q, OBJ_POS, -obj_q).reward
  neg_target = replace(cfg, target_quaternion=tuple(-v for v in cfg.target_quaternion))
  torch.testing.assert_close(base, flipped)
  torch.testing.assert_close(base, _terms(neg_target, tcp_p, tcp_q, OBJ_POS, obj_q).reward)


@pytest.mark.parametrize("name", VARIANTS)
def test_spinning_the_cup_about_its_axis_does_not_change_the_reward(name):
  """The gripper stays put in the base frame; the cup spins about its own z by any angle."""
  cfg = _cfg(name)
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  tcp_p = tcp_p + torch.tensor([[0.004, -0.003, 0.002]])  # off the maximum, so a change would show
  angles = (0.0, 37.0, 90.0, 180.0, -120.0)
  r = [_terms(cfg, tcp_p, tcp_q, OBJ_POS, _axis_quat([0, 0, 1], a)).reward for a in angles]
  for x in r[1:]:
    torch.testing.assert_close(x, r[0], atol=1e-5, rtol=0)
  # Without the symmetry the same spin does change it.
  assert float(_terms(cfg, tcp_p, tcp_q, OBJ_POS, _axis_quat([0, 0, 1], 90.0), symmetry="none").reward) < float(r[0]) - 0.1


def test_translating_object_and_gripper_together_does_not_change_the_reward():
  cfg = _cfg("front")
  obj_q = _axis_quat([0, 0, 1], 25.0)
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, obj_q)
  tcp_p = tcp_p + torch.tensor([[0.01, 0.0, -0.005]])
  shift = torch.tensor([[-0.07, 0.11, 0.03]])
  torch.testing.assert_close(
    _terms(cfg, tcp_p, tcp_q, OBJ_POS, obj_q).reward,
    _terms(cfg, tcp_p + shift, tcp_q, OBJ_POS + shift, obj_q).reward,
  )


def test_tilting_the_cup_changes_the_reward():
  """Spin is removed by the symmetry, tilt is not: the target tilts with the cup."""
  cfg = _cfg("left_rim")
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  tilt = _axis_quat([1, 0, 0], 20.0)
  r_upright = float(_terms(cfg, tcp_p, tcp_q, OBJ_POS, IDENT).reward)
  r_tilted = float(_terms(cfg, tcp_p, tcp_q, OBJ_POS, tilt).reward)
  assert r_upright == pytest.approx(1.0, abs=1e-5) and r_tilted < 0.8
  # The gripper that tilts with the cup is again at the maximum.
  tcp_p2, tcp_q2 = _target_pose(cfg, OBJ_POS, tilt)
  assert float(_terms(cfg, tcp_p2, tcp_q2, OBJ_POS, tilt).reward) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("scale", [0.9, 1.1])
def test_size_scale_moves_the_target_position(scale):
  cfg = _cfg("near_rim")
  s = torch.tensor([scale])
  scaled_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT, scale)
  unscaled_p, _ = _target_pose(cfg, OBJ_POS, IDENT, 1.0)
  assert float(_terms(cfg, scaled_p, tcp_q, OBJ_POS, IDENT, s).reward) == pytest.approx(1.0, abs=1e-5)
  t = _terms(cfg, unscaled_p, tcp_q, OBJ_POS, IDENT, s)
  expected = abs(1 - scale) * math.dist((0, 0, 0), cfg.target_position)
  assert float(t.position_error) == pytest.approx(expected, abs=1e-6)


def test_batched_matches_per_row():
  cfg = _cfg("right_rim")
  gen = torch.Generator().manual_seed(1)
  n = 16
  obj_p = OBJ_POS + 0.03 * torch.randn(n, 3, generator=gen)
  obj_q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen) * torch.tensor([4.0, 0.3, 0.3, 1.0]), dim=-1)
  tcp_p = obj_p + 0.05 * torch.randn(n, 3, generator=gen)
  tcp_q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=-1)
  scale = 0.9 + 0.2 * torch.rand(n, generator=gen)
  batched = _terms(cfg, tcp_p, tcp_q, obj_p, obj_q, scale)
  for i in range(n):
    row = _terms(cfg, tcp_p[i : i + 1], tcp_q[i : i + 1], obj_p[i : i + 1], obj_q[i : i + 1], scale[i : i + 1])
    for a, b in zip(batched, row):
      torch.testing.assert_close(a[i : i + 1], b, atol=1e-6, rtol=1e-5)


def test_rim_targets_have_distinct_maxima():
  """Each rim target scores 1 at its own pose, and clearly less at another rim's. Left and
  right share an orientation, so there the rotation term stays 1 and the coarse position
  term (broad by design) keeps the score near 0.5; near (closing along x) differs from them
  by a 90-degree roll, so its cross scores are lower."""
  names = ("near_rim", "left_rim", "right_rim")
  cfgs = {n: _cfg(n) for n in names}
  for spin in (0.0, 73.0):  # any spin of the cup: the targets stay put relative to the base
    obj_q = _axis_quat([0, 0, 1], spin)
    for own in names:
      # The physical pose of ``own`` for this cup: built from the symmetry-corrected frame (identity).
      tcp_p, tcp_q = _target_pose(cfgs[own], OBJ_POS, IDENT)
      for other in names:
        t = _terms(cfgs[other], tcp_p, tcp_q, OBJ_POS, obj_q)
        if other == own:
          assert float(t.reward) == pytest.approx(1.0, abs=1e-5)
          continue
        e_p = math.dist(cfgs[own].target_position, cfgs[other].target_position)
        same_q = cfgs[own].target_quaternion == cfgs[other].target_quaternion
        e_r = 0.0 if same_q else math.pi / 2
        r_pos, r_rot = _r_pos(cfgs[other], e_p), _r_rot(cfgs[other], e_r)
        assert float(t.reward) == pytest.approx(0.25 * r_pos + 0.25 * r_rot + 0.5 * r_pos * r_rot, abs=1e-4)
        assert float(t.position_reward) < 0.5  # rim targets are 44.5-63 mm apart
        assert float(t.reward) < (0.6 if same_q else 0.3)


def test_fine_fraction_one_is_the_fine_reward_alone():
  cfg = replace(_cfg("left_rim"), fine_fraction=1.0)
  gen = torch.Generator().manual_seed(1)
  n = 32
  tcp_p = OBJ_POS + 0.1 * torch.randn(n, 3, generator=gen)
  tcp_q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=-1)
  t = _terms(cfg, tcp_p, tcp_q, OBJ_POS.expand(n, 3), IDENT.expand(n, 4))
  torch.testing.assert_close(t.position_reward, 1 - torch.tanh(30.0 * t.position_error))
  torch.testing.assert_close(t.rotation_reward, 1 - torch.tanh(1.5 * t.rotation_error))


def test_coarse_terms_keep_a_signal_far_from_the_target():
  """The fine terms are flat beyond about 10 cm and 60 deg; the blend still rises toward the
  target, so it can replace ``reach`` during the approach."""
  cfg = _cfg("left_rim")
  assert cfg.fine_fraction == 0.5
  tcp_p, tcp_q = _target_pose(cfg, OBJ_POS, IDENT)
  pos = [float(_terms(cfg, tcp_p + torch.tensor([[d, 0.0, 0.0]]), tcp_q, OBJ_POS, IDENT).position_reward) for d in (0.3, 0.2, 0.1, 0.05, 0.0)]
  assert all(a < b for a, b in zip(pos, pos[1:])) and pos[0] > 0.04 and pos[-1] == pytest.approx(1.0, abs=1e-5)
  assert pos[1] - pos[0] > 0.05  # 30 -> 20 cm: about 0.07 (fine only: 0)
  rot = []
  for deg in (180.0, 120.0, 90.0, 60.0, 0.0):
    rot.append(float(_terms(cfg, tcp_p, quat_mul(tcp_q, _axis_quat([1, 0, 0], deg)), OBJ_POS, IDENT).rotation_reward))
  assert all(a < b for a, b in zip(rot, rot[1:])) and rot[0] > 0.03 and rot[-1] == pytest.approx(1.0, abs=1e-5)
  assert rot[2] - rot[1] > 0.04  # 120 -> 90 deg (fine only: about 0.02)


# Config and registration.


def test_missing_block_is_disabled():
  data = {"lift_threshold": 0.02}
  from tabletop_sim.scene.config import TaskConfig

  assert TaskConfig.from_dict(data).grasp_compatibility == GraspCompatibilityConfig()
  assert not GraspCompatibilityConfig().enabled


@pytest.mark.parametrize(
  ("edit", "message"),
  [
    ({"symmetry": "spin_z"}, "scene"),
    ({"canonical_quat": [1.0, 0.0, 0.0, 0.0]}, "scene"),
    ({"target_position": [0.0, 0.0, 0.0]}, "together"),
    ({"target_position": [0.0, 0.0, 0.0], "target_quaternion": [1, 0, 0, 0], "target_file": "g.yaml"}, "not both"),
    ({"target_quaternion": [1.0, 1.0, 0.0, 0.0]}, "unit length"),
    ({"target_position": [0.0, 0.0]}, "list of 3"),
    ({"weight": -0.5}, "nonnegative"),
    ({"fine_position_scale": "30"}, "number"),
    ({"enabled": "yes"}, "must be a bool"),
    ({"bonus": 1.0}, "unknown keys"),
    ({"fine_fraction": 1.5}, "in \\[0, 1\\]"),
    ({"coarse_rotation_scale": -1.0}, "nonnegative"),
  ],
)
def test_invalid_block_raises(edit, message):
  from tabletop_sim.scene import ConfigError
  from tabletop_sim.scene.config import TaskConfig

  with pytest.raises(ConfigError, match=message):
    TaskConfig.from_dict({"grasp_compatibility": edit})


def test_old_scale_names_still_load():
  """Round-1 runs saved position_scale/rotation_scale in params/task.json."""
  old = GraspCompatibilityConfig.from_dict({"enabled": True, "position_scale": 20.0, "rotation_scale": 2.0})
  assert (old.fine_position_scale, old.fine_rotation_scale, old.fine_fraction) == (20.0, 2.0, 1.0)
  from tabletop_sim.scene import ConfigError
  with pytest.raises(ConfigError, match="both"):
    GraspCompatibilityConfig.from_dict({"position_scale": 20.0, "fine_position_scale": 30.0})


def test_quaternions_are_normalized_with_w_nonnegative():
  c = GraspCompatibilityConfig.from_dict({"target_position": [0, 0, 0], "target_quaternion": [-0.70710, 0.0, -0.70712, 0.0]})
  assert c.target_quaternion[0] > 0 and math.isclose(math.hypot(*c.target_quaternion), 1.0, abs_tol=1e-9)


def _terms_of(task):
  scene = load_scene_config(CUP_SCENE)
  ent = common_cfg.Entities(get_embodiment(scene.robot.embodiment), scene.manipulated.name)
  return grasp_env_cfg._rewards(task, scene, ent), grasp_env_cfg._metrics(task, scene, ent)


def test_the_target_is_required_and_can_come_from_a_file(tmp_path):
  from tabletop_sim.scene import ConfigError

  target = tmp_path / "best_grasp.yaml"
  cfg = GraspCompatibilityConfig.from_dict({"enabled": True, "target_file": "best_grasp.yaml"}, tmp_path)
  assert cfg.target_file == target.resolve()  # loads before discovery has written it
  with pytest.raises(ConfigError, match="does not exist"):
    cfg.resolve_target("cup")
  with pytest.raises(ConfigError, match="without a target"):
    GraspCompatibilityConfig(enabled=True).resolve_target("cup")
  target.write_text("object: cup\ntarget_position: [0.01, 0.02, 0.03]\ntarget_quaternion: [0.0, 1.0, 0.0, 0.0]\n")
  got = cfg.resolve_target("cup")
  assert got.target_position == (0.01, 0.02, 0.03) and got.target_quaternion == (0.0, 1.0, 0.0, 0.0)
  assert got.target_file is None
  with pytest.raises(ConfigError, match="manipulated object is 'mug'"):
    cfg.resolve_target("mug")


def test_a_target_file_gives_the_same_reward_as_the_same_target_by_hand(tmp_path):
  by_hand = load_task_config(CUP_TASKS / "grasp_cup_10hz_near_rim.yaml")
  c = by_hand.grasp_compatibility
  path = tmp_path / "best_grasp.yaml"
  path.write_text(f"object: cup\ntarget_position: {list(c.target_position)}\ntarget_quaternion: {list(c.target_quaternion)}\n")
  from_file = replace(c, target_position=None, target_quaternion=None, target_file=path)
  scene = load_scene_config(CUP_SCENE)
  make = lambda task: grasp_env_cfg.make_grasp_env_cfg_from_configs(scene, task, num_envs=1).rewards  # noqa: E731
  a, b = make(by_hand), make(replace(by_hand, grasp_compatibility=from_file))
  a, b = a["grasp_compatibility"], b["grasp_compatibility"]
  assert a.func is b.func and a.weight == b.weight and a.params.keys() == b.params.keys()
  numbers = lambda params: {k: v for k, v in params.items() if isinstance(v, (int, float, str, tuple))}  # noqa: E731
  assert numbers(a.params).keys() == numbers(b.params).keys() and len(numbers(a.params)) > 5
  for key, value in numbers(a.params).items():
    assert numbers(b.params)[key] == (pytest.approx(value) if not isinstance(value, str) else value), key


def _summary(terms: dict) -> dict:
  return {k: (getattr(v.func, "__name__", type(v.func).__name__), getattr(v, "weight", None)) for k, v in terms.items()}


def test_the_enabled_reward_replaces_reach_and_adds_its_metrics():
  """The baseline (block present, disabled) and a task without the block are the same; an
  enabled task has the compatibility reward in place of reach, whatever w_reach is."""
  baseline = load_task_config(CUP_TASKS / "grasp_cup_10hz.yaml")
  absent = replace(baseline, grasp_compatibility=GraspCompatibilityConfig())
  enabled = load_task_config(CUP_TASKS / "grasp_cup_10hz_left_rim.yaml")
  r_base, m_base = _terms_of(baseline)
  r_abs, m_abs = _terms_of(absent)
  r_en, m_en = _terms_of(enabled)
  assert _summary(r_base) == _summary(r_abs) and _summary(m_base) == _summary(m_abs)
  assert "grasp_compatibility" not in r_base and not {"grasp_compatibility", "grasp_position_error", "grasp_orientation_error"} & set(m_base)
  assert set(r_en) ^ set(r_base) == {"grasp_compatibility", "reach"} and "reach" in r_base
  assert set(m_en) - set(m_base) == {"grasp_compatibility", "grasp_position_error", "grasp_orientation_error"}
  extra = {k: v for k, v in _summary(r_en).items() if k != "grasp_compatibility"}
  assert extra == {k: v for k, v in _summary(r_base).items() if k != "reach"}
  assert r_base["reach"].weight == pytest.approx(0.5 / baseline.reward_normalization)
  assert r_en["grasp_compatibility"].weight == pytest.approx(enabled.grasp_compatibility.weight / enabled.reward_normalization)
  assert m_en["grasp_position_error"].reduce == "last" and m_en["grasp_compatibility"].reduce == "mean"


def test_cup_tasks_differ_only_in_the_compatibility_block():
  from dataclasses import asdict

  base = asdict(load_task_config(CUP_TASKS / "grasp_cup_10hz.yaml"))
  base.pop("grasp_compatibility")
  for name in VARIANTS:
    task = load_task_config(CUP_TASKS / f"grasp_cup_10hz_{name}.yaml")
    d = asdict(task)
    c = d.pop("grasp_compatibility")
    assert d == base, name
    assert c["enabled"] and c["weight"] == 0.5
    assert (c["fine_position_scale"], c["fine_rotation_scale"]) == (30.0, 1.5)
    assert (c["fine_fraction"], c["coarse_position_scale"], c["coarse_rotation_scale"]) == (0.5, 5.0, 0.5)
    assert (c["position_weight"], c["rotation_weight"], c["joint_weight"]) == (0.25, 0.25, 0.5)


# The conditional error metric, on a stand-in env.


class _FakeEnv:
  def __init__(self, n):
    self.num_envs, self.device = n, "cpu"
    self.reset_buf = torch.zeros(n, dtype=torch.bool)


def _metric(monkeypatch, env, errors, ok):
  """GraspedLiftedPoseError with the pose error and the grasped-and-lifted test stubbed."""
  state = {"err": errors, "ok": ok}
  monkeypatch.setattr(
    grasp_metrics.grasp_compatibility, "env_terms",
    lambda *a, **k: SimpleNamespace(position_error=state["err"] / 100.0, rotation_error=state["err"]),
  )
  monkeypatch.setattr(grasp_metrics.common_state, "is_grasped", lambda *a, **k: state["ok"])
  monkeypatch.setattr(grasp_metrics.task_state, "is_lifted", lambda *a, **k: torch.ones_like(state["ok"]))
  cfg = SimpleNamespace(params={"quantity": "position_cm"})
  term = grasp_metrics.GraspedLiftedPoseError(cfg, env)
  call = lambda: term(env, "position_cm", *([None] * 25))  # noqa: E731
  return term, state, call


def test_error_metric_averages_only_qualifying_steps_and_episodes(monkeypatch):
  env = _FakeEnv(3)
  term, state, call = _metric(monkeypatch, env, torch.tensor([1.0, 5.0, 9.0]), torch.tensor([True, False, True]))
  call()
  state["err"], state["ok"] = torch.tensor([3.0, 7.0, 100.0]), torch.tensor([True, True, False])
  # Env 0: mean of 1 and 3. Env 1: 7. Env 2: 9 (its 100 was not grasped and lifted).
  torch.testing.assert_close(call(), torch.tensor([2.0, 7.0, 9.0]))


def test_error_metric_never_reports_zero_for_episodes_without_samples(monkeypatch):
  """mjlab logs the mean over finishing envs: an env with no qualifying step must not pull
  it toward 0, and before any data the value is NaN."""
  env = _FakeEnv(3)
  term, state, call = _metric(monkeypatch, env, torch.tensor([4.0, 6.0, 1.0]), torch.tensor([False, False, False]))
  env.reset_buf[:] = torch.tensor([True, True, False])
  assert bool(torch.isnan(call()[:2]).all())  # no data yet
  term.reset(torch.tensor([0, 1]))
  state["ok"] = torch.tensor([True, False, False])
  out = call()
  # Finishing envs 0 (qualifying, 4) and 1 (none): both report 4, so their mean is 4, not 2.
  torch.testing.assert_close(out[:2], torch.tensor([4.0, 4.0]))
  term.reset(torch.tensor([0, 1]))
  state["ok"] = torch.tensor([False, False, False])
  # No finishing env qualifies: the last such mean is repeated.
  torch.testing.assert_close(call()[:2], torch.tensor([4.0, 4.0]))


def test_quat_angle_matches_the_acos_formula_and_is_accurate_near_zero():
  gen = torch.Generator().manual_seed(2)
  a = torch.nn.functional.normalize(torch.randn(200, 4, generator=gen, dtype=torch.float64), dim=-1)
  b = torch.nn.functional.normalize(torch.randn(200, 4, generator=gen, dtype=torch.float64), dim=-1)
  acos_form = 2 * torch.acos(torch.sum(a * b, dim=-1).abs().clamp(0, 1))
  torch.testing.assert_close(gc.quat_angle(a, b), acos_form)
  torch.testing.assert_close(gc.quat_angle(a, -b), acos_form)
  small = _axis_quat([0.2, 1.0, 0.3], 0.01)  # 1.7e-4 rad
  q = torch.nn.functional.normalize(torch.randn(1, 4, generator=gen), dim=-1)
  assert float(gc.quat_angle(quat_mul(q, small), q)) == pytest.approx(math.radians(0.01), rel=1e-2)
  assert float(gc.quat_angle(q, q)) < 1e-6
