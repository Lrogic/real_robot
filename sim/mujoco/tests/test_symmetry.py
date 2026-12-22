"""Symmetric orientations (box, spin_z) and the goal and grasp transforms built on them (CPU)."""

import math

import pytest
import torch

from mjlab.utils.lab_api.math import quat_from_angle_axis, quat_mul
from tabletop_sim.tasks.common.mdp import symmetry


def _yaw(deg: float) -> torch.Tensor:
  return quat_from_angle_axis(torch.tensor([math.radians(deg)]), torch.tensor([[0.0, 0.0, 1.0]]))


def _goal(ref_pos, ref_quat, nominal, sym, pose):
  return symmetry.goal_in_world(
    ref_pos, ref_quat, nominal, sym, torch.tensor([pose[:3]]), torch.tensor([pose[3:]])
  )


def test_goal_turns_and_shifts_with_the_reference():
  # Reference at (-0.30, 0.15) with yaw 90: a goal 3 cm to its -y lands 3 cm to the world's +x.
  pos, quat = _goal(
    torch.tensor([[-0.30, 0.15, 0.0]]), _yaw(90.0), _yaw(0.0), "none", (0.0, -0.03, 0.0375, 1.0, 0.0, 0.0, 0.0)
  )
  assert torch.allclose(pos, torch.tensor([[-0.27, 0.15, 0.0375]]), atol=1e-6)
  assert torch.allclose(quat, _yaw(90.0), atol=1e-6)


def test_a_symmetric_reference_keeps_the_goal_near_its_nominal_side():
  ref, pose = torch.tensor([[0.1, 0.2, 0.0]]), (0.0, 0.05, 0.1, 1.0, 0.0, 0.0, 0.0)
  # A box turned 170 deg about z looks like one at -10 deg: the goal turns by -10 deg only.
  box = _goal(ref, _yaw(170.0), _yaw(0.0), "box", pose)
  want = _goal(ref, _yaw(-10.0), _yaw(0.0), "none", pose)
  assert torch.allclose(box[0], want[0], atol=1e-6) and torch.allclose(box[1], want[1], atol=1e-6)
  # A spin about z leaves a round reference's goal where it is; without symmetry it moves.
  spin = _goal(ref, _yaw(133.0), _yaw(20.0), "spin_z", pose)
  want = _goal(ref, _yaw(20.0), _yaw(20.0), "none", pose)
  assert torch.allclose(spin[0], want[0], atol=1e-6) and torch.allclose(spin[1], want[1], atol=1e-6)
  assert float(torch.linalg.norm(_goal(ref, _yaw(133.0), _yaw(20.0), "none", pose)[0] - want[0])) > 0.05


def test_grasp_position_scales_with_the_object():
  pos, quat = symmetry.grasp_in_world(
    torch.zeros(2, 3), _yaw(90.0).repeat(2, 1), _yaw(0.0), "none", torch.tensor([[0.02, 0.0, 0.01]]), _yaw(0.0),
    torch.tensor([1.0, 1.5]),
  )
  assert torch.allclose(pos, torch.tensor([[0.0, 0.02, 0.01], [0.0, 0.03, 0.015]]), atol=1e-6)
  assert torch.allclose(quat, _yaw(90.0).repeat(2, 1), atol=1e-6)


@pytest.mark.parametrize("k", range(4))
def test_box_flips_are_zero_distance(k):
  goal = _yaw(37.0)
  flipped = quat_mul(goal, symmetry.symmetry_quats("box", "cpu")[k : k + 1])
  assert float(symmetry.symmetric_rotation_distance(goal, flipped, "box")) < 1e-3
  if k > 0:
    assert float(symmetry.symmetric_rotation_distance(goal, flipped, "none")) == pytest.approx(math.pi, abs=1e-3)


def test_closest_symmetric_quat_picks_the_nearest_copy():
  goal = _yaw(0.0)
  current = _yaw(170.0)  # nearest copy is the 180-deg turn about z
  chosen = symmetry.closest_symmetric_quat(goal, current, "box")
  assert float(symmetry.rotation_angle(chosen, current)) == pytest.approx(math.radians(10.0), abs=1e-4)
  assert float(chosen[0, 0]) >= 0.0


def _axis_angle(axis, deg: float) -> torch.Tensor:
  a = torch.tensor([axis], dtype=torch.float)
  return quat_from_angle_axis(torch.tensor([math.radians(deg)]), a / torch.linalg.norm(a))


def test_spin_z_ignores_turns_about_the_goal_z_only():
  goal = _axis_angle([1.0, 0.0, 0.0], -90.0)  # the tape goal: roll axis along world +y
  for spin in (0.0, 45.0, 135.0, 180.0, -100.0):
    spun = quat_mul(goal, _axis_angle([0.0, 0.0, 1.0], spin))  # about the goal's own z
    assert float(symmetry.symmetric_rotation_distance(goal, spun, "spin_z")) < 1e-3
  # A tilt of the axis still counts in full, also combined with a spin.
  tilted = quat_mul(_axis_angle([0.0, 0.0, 1.0], 20.0), goal)  # world yaw: tilts the axis 20 deg
  assert float(symmetry.symmetric_rotation_distance(goal, tilted, "spin_z")) == pytest.approx(math.radians(20), abs=1e-3)
  both = quat_mul(tilted, _axis_angle([0.0, 0.0, 1.0], 70.0))
  assert float(symmetry.symmetric_rotation_distance(goal, both, "spin_z")) == pytest.approx(math.radians(20), abs=1e-3)


def test_spin_z_closest_copy_matches_a_search_over_spins():
  torch.manual_seed(0)
  n = 64
  goal = quat_from_angle_axis(torch.rand(n) * math.pi, torch.nn.functional.normalize(torch.randn(n, 3), dim=-1))
  current = quat_from_angle_axis(torch.rand(n) * math.pi, torch.nn.functional.normalize(torch.randn(n, 3), dim=-1))
  chosen = symmetry.closest_symmetric_quat(goal, current, "spin_z")
  best = symmetry.rotation_angle(chosen, current)
  spins = torch.linspace(-math.pi, math.pi, 721)
  z = torch.tensor([0.0, 0.0, 1.0]).expand(len(spins), 3)
  for i in range(n):
    cand = quat_mul(goal[i : i + 1].expand(len(spins), 4), quat_from_angle_axis(spins, z))
    brute = symmetry.rotation_angle(cand, current[i : i + 1].expand(len(spins), 4)).min()
    assert float(best[i]) <= float(brute) + 1e-4
  # Every chosen copy is a turn about the goal's own z (its z axis is the goal's).
  from mjlab.utils.lab_api.math import quat_apply
  zg = quat_apply(goal, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
  zc = quat_apply(chosen, torch.tensor([0.0, 0.0, 1.0]).expand(n, 3))
  assert torch.allclose(zg, zc, atol=1e-5)
  assert bool((chosen[:, 0] >= 0).all())


def test_symmetry_quats_refuses_the_continuous_spin():
  with pytest.raises(ValueError, match="continuous"):
    symmetry.symmetry_quats("spin_z", "cpu")
