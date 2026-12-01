"""The release task's actor observation, from plain arrays.

Mirrors the actor group of tabletop_sim/tasks/release/env_cfg.py::_observations: grasp's
joint, TCP, gripper and object terms, then tcp_to_obj_pose and obj_to_goal_pose from
tabletop_sim/tasks/release/mdp/observations.py (observations.relative_pose). The goal
orientation is the symmetric copy closest to the object's (perceived_obj_to_goal_pose): with
goal_symmetry "box" the tracked object's box copies, with "spin_z" the goal spun about its own z.

Two actor layouts exist; the checkpoint's params/env.yaml says which one it was trained with
(release_layout):
  RELEASE_TERMS_V1 (45): with object_pose, without last_action (e.g. release_bridge_wide model_800).
  RELEASE_TERMS (44): without object_pose, with last_action, the previous arm action clipped to
      [-1, 1] (last_action_clipped; zero at the start, as after a reset), since 16e6020.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ... import observations as obs
from ...object_pose import ObjectPose
from ...symmetry import spin_z_closest

RELEASE_TERMS_V1 = (
    ("qpos", 8),
    ("qvel", 8),
    ("ee_pose", 7),
    ("gripper_width", 1),
    ("object_pose", 7),
    ("tcp_to_obj_pose", 7),
    ("obj_to_goal_pose", 7),
)
RELEASE_TERMS = (
    ("qpos", 8),
    ("qvel", 8),
    ("ee_pose", 7),
    ("gripper_width", 1),
    ("tcp_to_obj_pose", 7),
    ("obj_to_goal_pose", 7),
    ("last_action", 6),
)
RELEASE_LAYOUTS = (RELEASE_TERMS, RELEASE_TERMS_V1)


def release_layout(checkpoint) -> tuple:
    """The layout whose term names match the actor terms the checkpoint's run saved."""
    from pathlib import Path

    from ...actor import load_run_yaml

    env = load_run_yaml(Path(checkpoint).parent / "params" / "env.yaml")
    names = list(env.get("observations", {}).get("actor", {}).get("terms", {}))
    for layout in RELEASE_LAYOUTS:
        if names == [n for n, _ in layout]:
            return layout
    raise ValueError(f"{checkpoint}: actor terms {names} match no release layout "
                     f"({[[n for n, _ in layout] for layout in RELEASE_LAYOUTS]})")


def closest_goal(T_base_goal: np.ndarray, T_base_obj: np.ndarray, pose: ObjectPose,
                 goal_symmetry: str = "box") -> np.ndarray:
    """The goal copy closest to the object's orientation (the release task's goal_symmetry)."""
    if goal_symmetry == "spin_z":
        return spin_z_closest(T_base_goal, T_base_obj[:3, :3])
    if goal_symmetry == "box":
        return pose.closest(T_base_goal, T_base_obj[:3, :3]).T
    raise ValueError(f"unknown goal_symmetry {goal_symmetry!r}")


def release_terms(*, arm_q=None, arm_qd=None, gripper_q=None, gripper_qd=None, T_base_tcp=None,
                  T_base_obj=None, T_base_goal=None, pose: ObjectPose, gripper_open: float,
                  gripper_closed: float, last_action=None, goal_symmetry: str = "box") -> Dict[str, np.ndarray]:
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
            terms["obj_to_goal_pose"] = obs.relative_pose(
                T_base_obj, closest_goal(T_base_goal, T_base_obj, pose, goal_symmetry))
    if last_action is not None:
        terms["last_action"] = np.clip(np.asarray(last_action, dtype=np.float64), -1.0, 1.0)
    return terms


def build_release_obs(terms: Dict[str, np.ndarray], layout=RELEASE_TERMS, dtype=np.float32) -> Optional[np.ndarray]:
    return obs.build_actor_obs(terms, layout, dtype=dtype)
