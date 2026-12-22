"""Release observation terms, in the robot base frame: the pose to the goal and the relative
objects' poses. The other terms are shared (``tasks/common/mdp/observations.py``, which also
gives the form of a relative pose)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.common.mdp import task_state as common_state
from tabletop_sim.tasks.common.mdp.observations import relative_pose_b
from tabletop_sim.tasks.common.mdp.symmetry import closest_symmetric_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from tabletop_sim.tasks.release.mdp.commands import PerceivedGoal, ReleaseGoalCommand


def goal(env: ManagerBasedRlEnv, command_name: str) -> ReleaseGoalCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


def obj_to_goal_pose(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg, robot_name: str = "robot"
) -> torch.Tensor:
  """Object to the clean goal, using the symmetric goal orientation closest to the object's."""
  obj_pos, obj_quat = common_state.object_pose_w(env, object_cfg)
  g = goal(env, command_name)
  return relative_pose_b(env, robot_name, obj_pos, obj_quat, g.goal_pos, g.closest_goal_quat(obj_quat))


def support_poses(
  env: ManagerBasedRlEnv, support_names: tuple[str, ...], robot_name: str = "robot"
) -> torch.Tensor:
  """Critic only: every reference object's pose in the base frame, concatenated."""
  out = []
  for name in support_names:
    data = env.scene[name].data
    out.append(common_state.root_relative_pose(env, robot_name, data.root_link_pos_w, data.root_link_quat_w))
  return torch.cat(out, dim=-1)


# Actor counterparts: the perceived object pose (PerceivedObjectPose)
# and the perceived goal (PerceivedGoal).


def perceived_obj_to_goal_pose(
  env: ManagerBasedRlEnv,
  perception_name: str,
  goal_perception_name: str,
  symmetry: str,
  robot_name: str = "robot",
) -> torch.Tensor:
  p = common_state.perception(env, perception_name)
  g: PerceivedGoal = env.command_manager.get_term(goal_perception_name)  # type: ignore[assignment]
  goal_quat = closest_symmetric_quat(g.quat_w, p.quat_w, symmetry)
  return relative_pose_b(env, robot_name, p.pos_w, p.quat_w, g.pos_w, goal_quat)
