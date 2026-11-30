"""Anchor composition, symmetric goals (box, spin_z) and the ball-cap sampler (CPU)."""

import math

import pytest
import torch

from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul
from tabletop_sim.tasks.release.mdp import placement


def _yaw(deg: float) -> torch.Tensor:
  return quat_from_angle_axis(torch.tensor([math.radians(deg)]), torch.tensor([[0.0, 0.0, 1.0]]))


def test_compose_turns_and_shifts_the_layout():
  # The worked example: anchor at (-0.30, 0.15) with yaw 90; a point 3 cm to the
  # anchor's -y lands 3 cm to the world's +x of the anchor.
  pos, quat = placement.compose(
    torch.tensor([[-0.30, 0.15, 0.0]]), _yaw(90.0), (0.0, -0.03, 0.0375, 1.0, 0.0, 0.0, 0.0)
  )
  assert torch.allclose(pos, torch.tensor([[-0.27, 0.15, 0.0375]]), atol=1e-6)
  assert torch.allclose(quat, _yaw(90.0), atol=1e-6)


def test_sample_anchor_stays_in_the_disk_and_yaw_range():
  pos, quat = placement.sample_anchor(4000, (-0.3, 0.15), 0.05, 20.0, 30.0, 0.0, "cpu")
  r = torch.linalg.norm(pos[:, :2] - torch.tensor([-0.3, 0.15]), dim=-1)
  assert float(r.max()) <= 0.05 + 1e-6
  # Uniform over the area: about a quarter of the samples inside half the radius.
  assert 0.2 < float((r < 0.025).float().mean()) < 0.3
  yaw = torch.rad2deg(2 * torch.atan2(quat[:, 3], quat[:, 0]))
  assert float(yaw.min()) >= -10.0 - 1e-3 and float(yaw.max()) <= 50.0 + 1e-3
  assert torch.all(pos[:, 2] == 0.0)


@pytest.mark.parametrize("k", range(4))
def test_box_flips_are_zero_distance(k):
  goal = _yaw(37.0)
  flipped = quat_mul(goal, placement.symmetry_quats("box", "cpu")[k : k + 1])
  assert float(placement.symmetric_rotation_distance(goal, flipped, "box")) < 1e-3
  if k > 0:
    assert float(placement.symmetric_rotation_distance(goal, flipped, "none")) == pytest.approx(math.pi, abs=1e-3)


def test_closest_symmetric_quat_picks_the_nearest_copy():
  goal = _yaw(0.0)
  current = _yaw(170.0)  # nearest copy is the 180-deg turn about z
  chosen = placement.closest_symmetric_quat(goal, current, "box")
  assert float(placement.rotation_angle(chosen, current)) == pytest.approx(math.radians(10.0), abs=1e-4)
  assert float(chosen[0, 0]) >= 0.0


def test_ball_cap_samples_obey_radius_and_height():
  d = placement.sample_ball_cap(5000, 0.04, 0.01, "cpu")
  assert float(torch.linalg.norm(d, dim=-1).max()) <= 0.04 + 1e-6
  assert float(d[:, 2].min()) >= 0.01
  # Horizontal spread reaches near the cap's edge, sqrt(r^2 - h^2) = 3.9 cm.
  assert float(torch.linalg.norm(d[:, :2], dim=-1).max()) > 0.035


def _axis_angle(axis, deg: float) -> torch.Tensor:
  a = torch.tensor([axis], dtype=torch.float)
  return quat_from_angle_axis(torch.tensor([math.radians(deg)]), a / torch.linalg.norm(a))


def test_spin_z_ignores_turns_about_the_goal_z_only():
  goal = _axis_angle([1.0, 0.0, 0.0], -90.0)  # the tape goal: roll axis along world +y
  for spin in (0.0, 45.0, 135.0, 180.0, -100.0):
    spun = quat_mul(goal, _axis_angle([0.0, 0.0, 1.0], spin))  # about the goal's own z
    assert float(placement.symmetric_rotation_distance(goal, spun, "spin_z")) < 1e-3
  # A tilt of the axis still counts in full, also combined with a spin.
  tilted = quat_mul(_axis_angle([0.0, 0.0, 1.0], 20.0), goal)  # world yaw: tilts the axis 20 deg
  assert float(placement.symmetric_rotation_distance(goal, tilted, "spin_z")) == pytest.approx(math.radians(20), abs=1e-3)
  both = quat_mul(tilted, _axis_angle([0.0, 0.0, 1.0], 70.0))
  assert float(placement.symmetric_rotation_distance(goal, both, "spin_z")) == pytest.approx(math.radians(20), abs=1e-3)


def test_spin_z_closest_copy_matches_a_search_over_spins():
  torch.manual_seed(0)
  n = 64
  goal = quat_from_angle_axis(torch.rand(n) * math.pi, torch.nn.functional.normalize(torch.randn(n, 3), dim=-1))
  current = quat_from_angle_axis(torch.rand(n) * math.pi, torch.nn.functional.normalize(torch.randn(n, 3), dim=-1))
  chosen = placement.closest_symmetric_quat(goal, current, "spin_z")
  best = placement.rotation_angle(chosen, current)
  spins = torch.linspace(-math.pi, math.pi, 721)
  z = torch.tensor([0.0, 0.0, 1.0]).expand(len(spins), 3)
  for i in range(n):
    cand = quat_mul(goal[i : i + 1].expand(len(spins), 4), quat_from_angle_axis(spins, z))
    brute = placement.rotation_angle(cand, current[i : i + 1].expand(len(spins), 4)).min()
    assert float(best[i]) <= float(brute) + 1e-4
  # Every chosen copy is a turn about the goal's own z (its z axis is the goal's).
  from mjlab.utils.lab_api.math import quat_apply
  zg = quat_apply(goal, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
  zc = quat_apply(chosen, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
  assert torch.allclose(zg, zc, atol=1e-5)
  assert bool((chosen[:, 0] >= 0).all())


def test_symmetry_quats_refuses_the_continuous_spin():
  with pytest.raises(ValueError, match="continuous"):
    placement.symmetry_quats("spin_z", "cpu")
