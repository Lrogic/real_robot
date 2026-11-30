"""Load options/release/config.yaml and derive the release training quantities from its task.
The goal itself is demonstrated on the real arm (options/goal.py), not taken from the task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...config import ArmConfig, SkillConfig
from ..grasp.config import manipulated_mesh


@dataclass(frozen=True)
class ReleaseConfig(SkillConfig):
    pos_tol: float                # release_pos_tol, m
    rot_tol_deg: float            # release_rot_tol_deg
    success_ticks: int            # consecutive passing ticks for success
    max_closure: float            # release_max_closure: the gripper counts as open at or below this closure
    clear_distance_m: float       # the TCP this far, in the block frame, from where it held the block
    mesh_path: Path               # the scene's manipulated-object mesh (a sequence's grasp must pick it up)
    # Where training episodes start (the task's start): the block within start_ball_radius of the
    # goal and at least start_min_height above it. Release starts there; transport ends there.
    start_ball_radius: float = 0.04
    start_min_height: float = 0.01

    def start_problem(self, T_obj, T_goal):
        """None if the block is in the start region of the goal, else why not."""
        import numpy as np

        d = np.asarray(T_obj)[:3, 3] - np.asarray(T_goal)[:3, 3]
        dist, height = float(np.linalg.norm(d)), float(d[2])
        if dist > self.start_ball_radius:
            return f"block {1000 * dist:.0f} mm from the goal (release starts within {1000 * self.start_ball_radius:.0f} mm)"
        if height < self.start_min_height:
            return (f"block {1000 * height:.0f} mm above the goal (release starts at least "
                    f"{1000 * self.start_min_height:.0f} mm above)")
        return None

    def closure(self, gripper_q: float) -> float:
        """Jaw closure as the sim's gripper_closure: 1 fully closed, 0 fully open."""
        opening = (gripper_q - self.gripper_closed) / (self.gripper_open - self.gripper_closed)
        return 1.0 - min(max(opening, 0.0), 1.0)

    @classmethod
    def load(cls, arm: ArmConfig, path: Optional[Path] = None) -> "ReleaseConfig":
        if path is None and "release" not in arm.options:
            raise ValueError(f"{arm.path}: options.release is not set")
        raw, scene, task, common = SkillConfig.read(path or arm.options["release"], arm)
        _name, mesh_path, _obj = manipulated_mesh(scene, common["scene_dir"], common["scene_path"])
        symmetry = task["relative_placement"].get("goal_symmetry", "box")
        if symmetry != "box":
            raise ValueError(f"{common['task_path']}: goal_symmetry {symmetry!r}; only 'box' is deployed")
        # The start region: the task's (training) values unless config.yaml's start section sets them.
        start = {**task.get("start", {}), **{k: v for k, v in (raw.get("start") or {}).items() if v is not None}}
        unknown = set(raw.get("start") or {}) - {"ball_radius", "min_height_above_goal"}
        if unknown:
            raise ValueError(f"{path or arm.options['release']}: unknown start keys {sorted(unknown)}")
        ball_radius = float(start.get("ball_radius", 0.04))
        min_height = float(start.get("min_height_above_goal", 0.01))
        if not 0.0 < ball_radius or min_height >= ball_radius:
            raise ValueError(f"start: need ball_radius > 0 and min_height_above_goal < ball_radius, got "
                             f"{ball_radius}, {min_height}")
        success = raw.get("success") or {}
        return cls(**common, pos_tol=float(task["release_pos_tol"]),
                   rot_tol_deg=float(task["release_rot_tol_deg"]),
                   success_ticks=int(success.get("success_ticks", 5)),
                   max_closure=float(task.get("release_max_closure", 0.5)),
                   clear_distance_m=float(success.get("clear_distance_m", 0.02)), mesh_path=mesh_path,
                   start_ball_radius=ball_radius, start_min_height=min_height)
