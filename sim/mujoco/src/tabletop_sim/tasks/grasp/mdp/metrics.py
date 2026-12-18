"""Grasp episode metrics (logged as ``Episode_Metrics/<name>`` by mjlab's metrics
manager, which evaluates them after rewards, on the pre-reset state).

``mean_hold_score`` has no function here: it registers
:func:`rewards.stable_hold` itself with ``reduce="mean"``. Likewise
``table_contact_frac`` registers the common ``rewards.table_contact``, and
``gripper_switches`` the common ``rewards.gripper_switch`` with ``reduce="sum"``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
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
