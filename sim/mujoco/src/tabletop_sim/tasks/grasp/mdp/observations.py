"""Grasp observation terms: the object's displacement to the lift goal, in the robot base
frame. The other terms are shared (``tasks/common/mdp/observations.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.grasp.mdp import task_state

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def obj_to_goal_pos(
  env: ManagerBasedRlEnv,
  command_name: str,
  object_cfg: SceneEntityCfg,
  robot_name: str = "robot",
) -> torch.Tensor:
  obj_pos, _ = common_state.object_pose_w(env, object_cfg)
  delta = task_state.goal(env, command_name).target_pos - obj_pos
  return common_state.root_relative_vec(env, robot_name, delta)


def perceived_obj_to_goal_pos(
  env: ManagerBasedRlEnv, perception_name: str, robot_name: str = "robot"
) -> torch.Tensor:
  """Actor counterpart of :func:`obj_to_goal_pos`: the perceived object pose and actor goal."""
  p = common_state.perception(env, perception_name)
  return common_state.root_relative_vec(env, robot_name, p.actor_target_pos - p.pos_w)
