"""Episode metrics shared by the tasks (logged as ``Episode_Metrics/<name>`` by mjlab's
metrics manager, which evaluates them after rewards, on the pre-reset state)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def grasped_fraction(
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
) -> torch.Tensor:
  """Use with ``reduce="sum"``: grasped steps / max episode length."""
  grasped = task_state.is_grasped(
    env, sensor_names, finger_cfg, finger_outward_axes, min_force, max_angle_deg,
    gripper_cfg, open_pos, closed_pos, max_closure,
  )
  return grasped.float() / env.max_episode_length
