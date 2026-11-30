"""Release observation terms, in the robot base frame. ``qpos``, ``qvel``,
``ee_pose``, ``gripper_width``, ``object_pose`` and ``is_grasped`` reuse grasp's
terms. Relative poses are 7 numbers: the position difference in base axes and
the rotation ``q_to * q_from^-1`` in the base frame, with w >= 0."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from tabletop_sim.tasks.grasp.mdp import task_state
# Shared with grasp (re-exported here for the release env config and the real-side parity tests).
from tabletop_sim.tasks.grasp.mdp.observations import (  # noqa: F401
  action_term_slice,
  last_action_clipped,
  perceived_tcp_to_obj_pose,
  relative_pose_b,
  tcp_to_obj_pose,
)
from tabletop_sim.tasks.release.mdp import placement

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from tabletop_sim.tasks.release.mdp.commands import PerceivedGoal, ReleaseGoalCommand


def goal(env: ManagerBasedRlEnv, command_name: str) -> ReleaseGoalCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


def obj_to_goal_pose(
  env: ManagerBasedRlEnv, command_name: str, object_cfg: SceneEntityCfg, robot_name: str = "robot"
) -> torch.Tensor:
  """Object to the clean goal, using the symmetric goal orientation closest to the object's."""
  obj_pos, obj_quat = task_state.object_pose_w(env, object_cfg)
  g = goal(env, command_name)
  return relative_pose_b(env, robot_name, obj_pos, obj_quat, g.goal_pos, g.closest_goal_quat(obj_quat))


def support_poses(
  env: ManagerBasedRlEnv, support_names: tuple[str, ...], robot_name: str = "robot"
) -> torch.Tensor:
  """Critic only: every relative object's pose in the base frame, concatenated."""
  out = []
  for name in support_names:
    data = env.scene[name].data
    out.append(task_state.root_relative_pose(env, robot_name, data.root_link_pos_w, data.root_link_quat_w))
  return torch.cat(out, dim=-1)


# Actor counterparts: the perceived object pose (grasp's PerceivedObjectPose)
# and the perceived goal (PerceivedGoal).


def perceived_obj_to_goal_pose(
  env: ManagerBasedRlEnv,
  perception_name: str,
  goal_perception_name: str,
  symmetry: str,
  robot_name: str = "robot",
) -> torch.Tensor:
  p = task_state.perception(env, perception_name)
  g: PerceivedGoal = env.command_manager.get_term(goal_perception_name)  # type: ignore[assignment]
  goal_quat = placement.closest_symmetric_quat(g.quat_w, p.quat_w, symmetry)
  return relative_pose_b(env, robot_name, p.pos_w, p.quat_w, g.pos_w, goal_quat)

