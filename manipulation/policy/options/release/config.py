"""Load a release option config.yaml (options/release/<object>/config.yaml) and derive the release
training quantities from its task. The goal itself is demonstrated on the real arm (options/goal.py),
not taken from the task.

The task's flags pick how the option and the transport before it behave, so a checkpoint runs as it
was trained (each defaults to the older behaviour when the task leaves it out):

  relative_placement.goal_symmetry  box: the goal's copy closest to the object among the tracked
                                    object's box symmetries; spin_z: the goal spun about its own z
                                    to the object's spin (a roll about its axis).
  start.arrival                     ball_cap: release starts in a ball cap above the goal and
                                    transport hovers above it; offset: release starts near goal +
                                    start.offset_m in the anchor frame (rebuilt from the goal:
                                    z up, the goal's symmetry axis giving the yaw, flipped to the
                                    trained yaw range: canonical_goal) and transport ends there.
  release_latch_open                the first open command is final (ReleaseOption).
  retreat_mode                      height: success needs the TCP clear_distance_m from where it
                                    held the object, in the object frame; distance: the TCP at
                                    least retreat_distance from the object's centre, as the sim's
                                    retreat reward.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ...config import ArmConfig, SkillConfig
from ...observations import quat_wxyz_to_matrix
from ...ready_path import ResetPath
from ...symmetry import GOAL_SYMMETRIES, rot_z
from ..grasp.config import manipulated_mesh
from .observations import closest_goal

ARRIVALS = ("ball_cap", "offset")
RETREAT_MODES = ("height", "distance")
# The start generator's offset-region check: each anchor-axis component within 2 std of the mean
# offset plus its noise move's tolerance (scripts/generate_release_starts.py).
OFFSET_REGION_SIGMA, OFFSET_REGION_TOL_M = 2.0, 0.015


@dataclass(frozen=True)
class ReleaseConfig(SkillConfig):
    pos_tol: float                # release_pos_tol, m
    rot_tol_deg: float            # release_rot_tol_deg
    success_ticks: int            # consecutive passing ticks for success
    max_closure: float            # release_max_closure: the gripper counts as open at or below this closure
    clear_distance_m: float       # retreat_mode height: the TCP this far, in the object frame, from its hold
    mesh_path: Path               # the scene's manipulated-object mesh (a sequence's grasp must pick it up)
    # Where training episodes start (the task's start): the block within start_ball_radius of the
    # goal and at least start_min_height above it. Release starts there; transport ends there.
    start_ball_radius: float = 0.04
    start_min_height: float = 0.01
    goal_symmetry: str = "box"
    arrival: str = "ball_cap"
    offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_noise_std_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal_in_anchor: Tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)   # the task's goal_pose
    anchor_yaw_deg: float = 0.0             # the task's anchor yaw range: anchor_yaw_deg +- anchor_yaw_range_deg
    anchor_yaw_range_deg: float = 180.0
    latch_open: bool = False
    retreat_mode: str = "height"
    retreat_distance: float = 0.10
    reset: Optional[ResetPath] = None       # config.yaml's reset: the staged ready move (ready_path.py)

    # ----- the goal ---------------------------------------------------------------------

    def goal_for(self, T_goal, T_obj, pose) -> np.ndarray:
        """The goal copy closest to the object's orientation (goal_symmetry)."""
        return closest_goal(self.canonical_goal(T_goal), np.asarray(T_obj, dtype=np.float64), pose,
                            self.goal_symmetry)

    def _anchor_yaw(self, T_goal) -> float:
        """Yaw (rad) of the anchor rebuilt from a goal: the turn about the vertical that puts the
        task's goal z axis (in the anchor frame) on the goal's z axis (in the base frame)."""
        a = quat_wxyz_to_matrix(self.goal_in_anchor[3:])[:, 2]      # goal z in the anchor frame
        g = np.asarray(T_goal, dtype=np.float64)[:3, 2]             # goal z in the base frame
        if np.hypot(a[0], a[1]) < 0.2 or np.hypot(g[0], g[1]) < 0.2:
            raise ValueError("the goal's axis is too close to vertical to give the anchor's yaw")
        return float(np.arctan2(g[1], g[0]) - np.arctan2(a[1], a[0]))

    def _yaw_off_deg(self, yaw_rad: float) -> float:
        """How far (deg) a yaw is from the middle of the task's anchor yaw range."""
        return abs((np.degrees(yaw_rad) - self.anchor_yaw_deg + 180.0) % 360.0 - 180.0)

    def canonical_goal(self, T_goal) -> np.ndarray:
        """spin_z: the demonstrated goal with its axis pointing the way the trained goals did. A roll
        looks the same flipped over, so its tracked axis may point either way along the ruler; of
        the goal and its flip (180 deg about its own x), the one whose rebuilt anchor yaw is nearer
        the task's anchor_yaw_deg. box: the goal as given."""
        T = np.asarray(T_goal, dtype=np.float64)
        if self.goal_symmetry != "spin_z":
            return T
        flipped = T.copy()
        flipped[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        return min((T, flipped), key=lambda G: self._yaw_off_deg(self._anchor_yaw(G)))

    def anchor_problem(self, T_goal) -> Optional[str]:
        """offset: why the goal's rebuilt anchor is outside the trained yaw range (with 10 deg to
        spare), or None. The policy only saw goals in that range."""
        if self.arrival != "offset":
            return None
        try:
            yaw = self._anchor_yaw(self.canonical_goal(T_goal))
        except ValueError as error:
            return str(error)
        off, allowed = self._yaw_off_deg(yaw), self.anchor_yaw_range_deg + 10.0
        if off > allowed:
            return (f"the goal's anchor yaw is {np.degrees(yaw):.0f} deg, {off:.0f} deg from the trained "
                    f"{self.anchor_yaw_deg:g} +- {self.anchor_yaw_range_deg:g} deg (turn the box)")
        return None

    def anchor_rotation(self, T_goal) -> np.ndarray:
        """The anchor frame's rotation in the base frame, rebuilt from a goal (canonical_goal): z up,
        yawed so the goal's z axis (its spin_z axis) points where the task's goal_pose puts it in
        the anchor frame. Any spin of the goal about its z gives the same anchor."""
        return rot_z(self._anchor_yaw(self.canonical_goal(T_goal)))

    def transport_object_target(self, T_goal_closest, hover_height_m: float) -> np.ndarray:
        """Where transport leaves the object: ball_cap, hover_height_m above the goal; offset, the
        goal moved by offset_m in the anchor frame. The orientation is the goal's."""
        T = np.asarray(T_goal_closest, dtype=np.float64).copy()
        if self.arrival == "offset":
            T[:3, 3] += self.anchor_rotation(T) @ np.asarray(self.offset_m)
        else:
            T[2, 3] += hover_height_m
        return T

    # ----- the start region ---------------------------------------------------------------

    def start_problem(self, T_obj, T_goal):
        """None if the object is where training episodes start, relative to the goal, else why not."""
        T_obj, T_goal = np.asarray(T_obj), np.asarray(T_goal)
        if self.arrival == "offset":
            R = self.anchor_rotation(T_goal)
            d = R.T @ (T_obj[:3, 3] - T_goal[:3, 3]) - np.asarray(self.offset_m)
            bound = OFFSET_REGION_SIGMA * np.asarray(self.offset_noise_std_m) + OFFSET_REGION_TOL_M
            if np.any(np.abs(d) > bound):
                return (f"object {np.round(1000 * d).astype(int).tolist()} mm from where release starts "
                        f"(anchor frame; within {np.round(1000 * bound).astype(int).tolist()} mm)")
            return None
        d = T_obj[:3, 3] - T_goal[:3, 3]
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
        where = path or arm.options["release"]
        raw, scene, task, common = SkillConfig.read(where, arm)
        _name, mesh_path, _obj = manipulated_mesh(scene, common["scene_dir"], common["scene_path"])
        if "relative_placement" not in task:
            raise ValueError(f"{common['task_path']}: the real arm only runs release tasks with a "
                             "relative_placement (trained before the sim's goals / reference_object layout)")
        placement = task["relative_placement"]
        symmetry = placement.get("goal_symmetry", "box")
        if symmetry not in GOAL_SYMMETRIES:
            raise ValueError(f"{common['task_path']}: goal_symmetry {symmetry!r}; the real arm runs {GOAL_SYMMETRIES}")
        task_start = task.get("start", {})
        arrival = task_start.get("arrival", "ball_cap")
        if arrival not in ARRIVALS:
            raise ValueError(f"{common['task_path']}: start.arrival {arrival!r}; the real arm runs {ARRIVALS}")
        if arrival == "offset" and symmetry != "spin_z":
            # The anchor's yaw comes from the goal's spin axis; a box goal has no single one.
            raise ValueError(f"{common['task_path']}: start.arrival offset needs goal_symmetry spin_z on the real arm")
        retreat_mode = task.get("retreat_mode", "height")
        if retreat_mode not in RETREAT_MODES:
            raise ValueError(f"{common['task_path']}: retreat_mode {retreat_mode!r}; the real arm runs {RETREAT_MODES}")
        # The ball-cap start region: the task's (training) values unless config.yaml's start section sets them.
        overrides = {k: v for k, v in (raw.get("start") or {}).items() if v is not None}
        unknown = set(raw.get("start") or {}) - {"ball_radius", "min_height_above_goal"}
        if unknown:
            raise ValueError(f"{where}: unknown start keys {sorted(unknown)}")
        if overrides and arrival != "ball_cap":
            raise ValueError(f"{where}: the start section only applies to start.arrival ball_cap")
        start = {**task_start, **overrides}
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
                   start_ball_radius=ball_radius, start_min_height=min_height,
                   goal_symmetry=symmetry, arrival=arrival,
                   offset_m=tuple(float(v) for v in task_start.get("offset_m", (0.0, 0.0, 0.0))),
                   offset_noise_std_m=tuple(float(v) for v in
                                            task_start.get("offset_position_noise_std_m", (0.0, 0.0, 0.0))),
                   goal_in_anchor=tuple(float(v) for v in placement["goal_pose"]),
                   anchor_yaw_deg=float(placement.get("anchor_yaw_deg", 0.0)),
                   anchor_yaw_range_deg=float(placement.get("anchor_yaw_range_deg", 30.0)),
                   latch_open=bool(task.get("release_latch_open", False)),
                   retreat_mode=retreat_mode, retreat_distance=float(task.get("retreat_distance", 0.10)),
                   reset=ResetPath.from_raw(raw.get("reset"), where))
