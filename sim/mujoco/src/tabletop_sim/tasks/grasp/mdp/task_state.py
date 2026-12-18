"""Stateless grasp checks shared by rewards, observations and metrics: the lift goal and the
distances to it. The checks release also uses are in ``tasks/common/mdp/task_state.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.grasp.mdp.commands import GraspGoalCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def goal(env: ManagerBasedRlEnv, command_name: str) -> GraspGoalCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, GraspGoalCommand)
  return term


def tcp_to_object_dist(
  env: ManagerBasedRlEnv, tcp_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  tcp_pos, _ = common_state.tcp_pose_w(env, tcp_cfg)
  obj_pos, _ = common_state.object_pose_w(env, object_cfg)
  return torch.linalg.norm(obj_pos - tcp_pos, dim=-1)


def object_to_target_dist(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg
) -> torch.Tensor:
  obj_pos, _ = common_state.object_pose_w(env, object_cfg)
  return torch.linalg.norm(obj_pos - goal(env, command_name).target_pos, dim=-1)


def is_lifted(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg, lift_threshold: float
) -> torch.Tensor:
  return object_to_target_dist(env, command_name, object_cfg) <= lift_threshold
