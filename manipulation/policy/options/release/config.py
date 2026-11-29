"""Load options/release/config.yaml and derive the release training quantities from its task.
The goal itself is demonstrated on the real arm (options/goal.py), not taken from the task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...config import ArmConfig, SkillConfig


@dataclass(frozen=True)
class ReleaseConfig(SkillConfig):
    pos_tol: float                # release_pos_tol, m
    rot_tol_deg: float            # release_rot_tol_deg
    eval_timeout_s: float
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

    @classmethod
    def load(cls, arm: ArmConfig, path: Optional[Path] = None) -> "ReleaseConfig":
        if path is None and "release" not in arm.options:
            raise ValueError(f"{arm.path}: options.release is not set")
        raw, _scene, task, common = SkillConfig.read(path or arm.options["release"], arm)
        symmetry = task["relative_placement"].get("goal_symmetry", "box")
        if symmetry != "box":
            raise ValueError(f"{common['task_path']}: goal_symmetry {symmetry!r}; only 'box' is deployed")
        start = task.get("start", {})
        return cls(**common, pos_tol=float(task["release_pos_tol"]),
                   rot_tol_deg=float(task["release_rot_tol_deg"]),
                   eval_timeout_s=float((raw.get("success") or {}).get("eval_timeout_s", 2.0)),
                   start_ball_radius=float(start.get("ball_radius", 0.04)),
                   start_min_height=float(start.get("min_height_above_goal", 0.01)))
