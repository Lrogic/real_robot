"""Grasp episode metrics (logged as ``Episode_Metrics/<name>`` by mjlab's metrics
manager, which evaluates them after rewards, on the pre-reset state).

``mean_hold_score`` has no function here: it registers
:func:`rewards.stable_hold` itself with ``reduce="mean"``. Likewise
``table_contact_frac`` registers the common ``rewards.table_contact``, and
``gripper_switches`` the common ``rewards.gripper_switch`` with ``reduce="sum"``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import grasp_compatibility
from tabletop_sim.tasks.common.mdp import rewards as common_rewards
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.grasp.mdp import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def grasped_lifted_fraction(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, str],
  finger_cfg: SceneEntityCfg,
  finger_outward_axes: tuple[tuple[float, float, float], tuple[float, float, float]],
  min_force: float,
  max_angle_deg: float,
  gripper_cfg: SceneEntityCfg,
  open_pos: float,
  closed_pos: float,
  max_closure: float,
  command_name: str,
  object_cfg: SceneEntityCfg,
  lift_threshold: float,
) -> torch.Tensor:
  """Use with ``reduce="sum"``: steps both grasped and within ``lift_threshold``
  of the target / max episode length."""
  grasped = common_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
  )
  lifted = task_state.is_lifted(env, command_name, object_cfg, lift_threshold)
  return (grasped & lifted).float() / env.max_episode_length


def lift_height(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Use with ``reduce="max"``: height gained over the initial pose, floored at 0."""
  obj_pos, _ = common_state.object_pose_w(env, object_cfg)
  initial = task_state.goal(env, command_name).initial_object_pos
  return (obj_pos[:, 2] - initial[:, 2]).clamp(min=0.0)


def table_touched(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Use with ``reduce="max"``: 1 if the robot touched the table during this
  control step, so the episode value says whether it ever did."""
  return (common_rewards.table_contact(env, sensor_name) > 0).float()


class GraspedLiftedPoseError(ManagerTermBase):
  """Use with ``reduce="last"``: the TCP position (``quantity="position_cm"``, cm) or
  orientation (``"orientation_deg"``, deg) error to the desired grasp of
  ``task.grasp_compatibility``, averaged over the steps in which the object is grasped and
  lifted (as in ``grasped_lifted_frac``).

  mjlab averages a metric over the envs that reset on a step and has no notion of a missing
  value. So per env this keeps the error sum and count of qualifying steps and returns its
  episode mean; finishing envs (``env.reset_buf``, set before metrics are computed) with no
  qualifying step get the mean of the finishing envs that have one, so the logged value is
  the mean over qualifying episodes only. If no finishing env qualifies, the last such mean is
  repeated; before any episode has qualified the value is NaN (no data), never 0."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    if cfg.params["quantity"] not in ("position_cm", "orientation_deg"):
      raise ValueError(f"unknown quantity {cfg.params['quantity']!r}")
    self._sum = torch.zeros(env.num_envs, device=env.device)
    self._count = torch.zeros(env.num_envs, device=env.device)
    self._last = torch.full((), float("nan"), device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._sum[ids] = 0.0
    self._count[ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    quantity: str,
    tcp_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    symmetry: str,
    canonical_quat: tuple[float, ...],
    target_position: tuple[float, ...],
    target_quaternion: tuple[float, ...],
    fine_position_scale: float,
    fine_rotation_scale: float,
    position_weight: float,
    rotation_weight: float,
    joint_weight: float,
    fine_fraction: float,
    coarse_position_scale: float,
    coarse_rotation_scale: float,
    sensor_names: tuple[str, str],
    finger_cfg: SceneEntityCfg,
    finger_outward_axes: tuple[tuple[float, float, float], tuple[float, float, float]],
    min_force: float,
    max_angle_deg: float,
    gripper_cfg: SceneEntityCfg,
    open_pos: float,
    closed_pos: float,
    max_closure: float,
    command_name: str,
    lift_threshold: float,
  ) -> torch.Tensor:
    terms = grasp_compatibility.env_terms(
      env, tcp_cfg, object_cfg, symmetry, canonical_quat, target_position, target_quaternion,
      fine_position_scale, fine_rotation_scale, position_weight, rotation_weight, joint_weight,
      fine_fraction, coarse_position_scale, coarse_rotation_scale,
    )
    if quantity == "position_cm":
      err = terms.position_error * 100.0
    else:
      err = torch.rad2deg(terms.rotation_error)
    grasped = common_state.is_grasped(
      env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
      gripper_cfg, open_pos, closed_pos, max_closure,
    )
    ok = grasped & task_state.is_lifted(env, command_name, object_cfg, lift_threshold)
    self._sum += torch.where(ok, err, torch.zeros_like(err))
    self._count += ok.float()

    has = self._count > 0
    episode_mean = self._sum / self._count.clamp_min(1.0)
    finishing = env.reset_buf.bool() & has
    n = finishing.sum()
    batch_mean = torch.where(finishing, episode_mean, torch.zeros_like(episode_mean)).sum() / n.clamp_min(1)
    self._last = torch.where(n > 0, batch_mean, self._last)
    return torch.where(has, episode_mean, self._last.expand_as(episode_mean))
