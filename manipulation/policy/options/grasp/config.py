"""Load options/grasp/config.yaml and derive the grasp training quantities from its scene and task."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ...config import ArmConfig, SkillConfig, resolve_path
from ...observations import make_T, quat_wxyz_to_matrix


@dataclass(frozen=True)
class GraspConfig(SkillConfig):
    object_name: str              # the scene's manipulated object
    mesh_path: Path               # its mesh file (FoundationPose must track the same file)
    T_base_initial: np.ndarray    # training reset pose (no yaw/xy randomization), base frame
    target_lift_height: float
    lift_threshold: float         # success: the block within this of the lift goal
    success_ticks: int            # consecutive passing ticks for success

    @classmethod
    def load(cls, arm: ArmConfig, path: Optional[Path] = None) -> "GraspConfig":
        raw, scene, task, common = SkillConfig.read(path or arm.options["grasp"], arm)
        name = scene["manipulated_object"]
        obj = next(o for o in scene["objects"] if o["name"] == name)
        if obj.get("primitive") != "mesh" or not obj.get("asset_path"):
            raise ValueError(f"{common['scene_path']}: manipulated object {name!r} is not a mesh")
        if any(abs(s - 1.0) > 1e-12 for s in obj.get("mesh_scale", [1.0, 1.0, 1.0])):
            raise ValueError(f"{common['scene_path']}: {name} mesh scale must be 1 to match FoundationPose's mesh")
        pose = np.asarray(obj["initial_poses"][0], dtype=np.float64)
        T_world_obj = make_T(quat_wxyz_to_matrix(pose[3:]), pose[:3])
        return cls(
            **common,
            object_name=name,
            mesh_path=resolve_path(common["scene_dir"], obj["asset_path"]),
            T_base_initial=np.linalg.inv(common["T_world_base"]) @ T_world_obj,
            target_lift_height=float(task["target_lift_height"]),
            lift_threshold=float(task.get("lift_threshold", 0.02)),
            success_ticks=int((raw.get("success") or {}).get("success_ticks", 5)),
        )
