"""Load a grasp config (options/grasp/<object>/config.yaml, one per object as the sim's
configs/grasp/{scenes,tasks}/<object>/) and derive the grasp training quantities from its scene and
task. The grasp config also names the tracked object and its symmetry, which every option of the
session shares."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ...config import ArmConfig, SkillConfig, resolve_path
from ...observations import make_T, quat_wxyz_to_matrix
from ...symmetry import SYMMETRY_NAMES


def manipulated_mesh(scene: dict, scene_dir: Path, scene_path: Path) -> Tuple[str, Path, dict]:
    """(name, mesh file, object entry) of a scene's manipulated object, which must be an unscaled mesh."""
    name = scene["manipulated_object"]
    obj = next(o for o in scene["objects"] if o["name"] == name)
    if obj.get("primitive") != "mesh" or not obj.get("asset_path"):
        raise ValueError(f"{scene_path}: manipulated object {name!r} is not a mesh")
    if any(abs(s - 1.0) > 1e-12 for s in obj.get("mesh_scale", [1.0, 1.0, 1.0])):
        raise ValueError(f"{scene_path}: {name} mesh scale must be 1 to match FoundationPose's mesh")
    return name, resolve_path(scene_dir, obj["asset_path"]), obj


@dataclass(frozen=True)
class GraspConfig(SkillConfig):
    object_name: str              # the scene's manipulated object
    mesh_path: Path               # its mesh file (FoundationPose must track the same file)
    T_base_initial: np.ndarray    # training reset pose (no yaw/xy randomization), base frame
    target_lift_height: float
    lift_threshold: float         # success: the block within this of the lift goal
    success_ticks: int            # consecutive passing ticks for success
    tracked_name: Optional[str]   # object.tracked_name: vision object folder name, None = by mesh
    symmetry: str                 # object.symmetry: box | none (symmetry.SYMMETRY_NAMES)
    box_center: np.ndarray        # object.box_center (symmetry box), mesh frame

    @classmethod
    def load(cls, arm: ArmConfig, path: Optional[Path] = None) -> "GraspConfig":
        raw, scene, task, common = SkillConfig.read(path or arm.options["grasp"], arm)
        name, mesh_path, obj = manipulated_mesh(scene, common["scene_dir"], common["scene_path"])
        tracked = raw.get("object") or {}
        unknown = set(tracked) - {"tracked_name", "symmetry", "box_center"}
        if unknown:
            raise ValueError(f"{common['path']}: unknown object keys {sorted(unknown)}")
        symmetry = str(tracked.get("symmetry", "box"))
        if symmetry not in SYMMETRY_NAMES:
            raise ValueError(f"{common['path']}: object.symmetry must be one of {sorted(SYMMETRY_NAMES)}, "
                             f"got {symmetry!r}")
        box_center = np.asarray(tracked.get("box_center", [0.0, 0.0, 0.0]), dtype=np.float64)
        if box_center.shape != (3,):
            raise ValueError(f"{common['path']}: object.box_center must be 3 values")
        pose = np.asarray(obj["initial_poses"][0], dtype=np.float64)
        T_world_obj = make_T(quat_wxyz_to_matrix(pose[3:]), pose[:3])
        return cls(
            **common,
            object_name=name,
            mesh_path=mesh_path,
            T_base_initial=np.linalg.inv(common["T_world_base"]) @ T_world_obj,
            target_lift_height=float(task["target_lift_height"]),
            lift_threshold=float(task.get("lift_threshold", 0.02)),
            success_ticks=int((raw.get("success") or {}).get("success_ticks", 5)),
            tracked_name=tracked.get("tracked_name"),
            symmetry=symmetry,
            box_center=box_center,
        )
