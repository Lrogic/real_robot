"""The release task's actor observation, from plain arrays.

Mirrors the actor group of tabletop_sim/tasks/release/env_cfg.py::_observations: grasp's
joint, TCP, gripper and object terms, then tcp_to_obj_pose and obj_to_goal_pose from
tabletop_sim/tasks/release/mdp/observations.py (observations.relative_pose). The goal
orientation is the box-symmetric copy closest to the object's (perceived_obj_to_goal_pose).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ... import observations as obs
from ...object_pose import ObjectPose

RELEASE_TERMS = (
    ("qpos", 8),
    ("qvel", 8),
    ("ee_pose", 7),
    ("gripper_width", 1),
    ("object_pose", 7),
    ("tcp_to_obj_pose", 7),
    ("obj_to_goal_pose", 7),
)


def closest_goal(T_base_goal: np.ndarray, T_base_obj: np.ndarray, pose: ObjectPose) -> np.ndarray:
    return pose.closest(T_base_goal, T_base_obj[:3, :3]).T


def release_terms(*, arm_q=None, arm_qd=None, gripper_q=None, gripper_qd=None, T_base_tcp=None,
                  T_base_obj=None, T_base_goal=None, pose: ObjectPose, gripper_open: float,
                  gripper_closed: float) -> Dict[str, np.ndarray]:
    """Every release actor term whose inputs are given (gripper_q: the hardware's one coordinate)."""
    carriage = None if gripper_q is None else obs.carriages_from_gripper(gripper_q)
    carriage_d = None if gripper_qd is None else obs.carriages_from_gripper(gripper_qd)
    terms = obs.actor_terms(arm_q=arm_q, arm_qd=arm_qd, carriage_q=carriage, carriage_qd=carriage_d,
                            T_base_tcp=T_base_tcp, T_base_obj=T_base_obj, gripper_open=gripper_open,
                            gripper_closed=gripper_closed)
    terms.pop("tcp_to_obj_pos", None)
    if T_base_obj is not None:
        if T_base_tcp is not None:
            terms["tcp_to_obj_pose"] = obs.relative_pose(T_base_tcp, T_base_obj)
        if T_base_goal is not None:
            terms["obj_to_goal_pose"] = obs.relative_pose(T_base_obj, closest_goal(T_base_goal, T_base_obj, pose))
    return terms


def build_release_obs(terms: Dict[str, np.ndarray], dtype=np.float32) -> Optional[np.ndarray]:
    return obs.build_actor_obs(terms, RELEASE_TERMS, dtype=dtype)
