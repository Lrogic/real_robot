"""Load policy/config.yaml (the arm-level settings every option shares) and the common part of a
trained skill's config (its scene, task and checkpoint), which options/grasp (one config per object,
options/grasp/<object>/config.yaml) and options/release extend."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml

from .ik import IkParams
from .observations import make_T
from .policy_log import DEFAULT_SUMMARY_FIELDS

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.yaml"
ACTION_SPACE = "ee_delta_pose_binary_gripper"
CONTROL_MODES = ("shadow", "step", "slow", "full")
IK_SOLVERS = ("driver", "sim")
OPTION_NAMES = ("grasp", "transport", "release")


def resolve_path(base: Path, value) -> Optional[Path]:
    if value is None:
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def jsonable(value):
    """Dataclasses, arrays and paths as JSON-friendly values (for describe())."""
    if is_dataclass(value):
        return {f.name: jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def read_sim_config(path: Path) -> dict:
    """A sim scene or task file: YAML, or the JSON copy a training run saved."""
    text = Path(path).read_text()
    return json.loads(text) if Path(path).suffix == ".json" else yaml.safe_load(text)


@dataclass(frozen=True)
class ControlConfig:
    mode: str
    ik_solver: str
    ready_key: str
    kill_key: str
    step_key: str
    slow_time_dilation: int
    step_goal_time_s: float
    action_scale: float
    max_frame_age_s: float
    gripper_goal_time_s: float
    gripper_limit_margin_m: float
    ready_move_time_s: float
    ready_tolerance_rad: float
    ready_gripper_tolerance: float
    stop_goal_time_s: float
    driver_goal_time_s: Optional[float] = None

    @classmethod
    def from_raw(cls, raw: dict) -> "ControlConfig":
        driver_goal_time = raw.get("driver_goal_time_s")
        c = cls(
            mode=str(raw.get("mode", "shadow")),
            ik_solver=str(raw.get("ik_solver", "driver")),
            ready_key=str(raw.get("ready_key", "r")),
            kill_key=str(raw.get("kill_key", "k")),
            step_key=str(raw.get("step_key", "n")),
            slow_time_dilation=int(raw.get("slow_time_dilation", 4)),
            step_goal_time_s=float(raw.get("step_goal_time_s", 1.0)),
            action_scale=float(raw.get("action_scale", 1.0)),
            max_frame_age_s=float(raw.get("max_frame_age_s", 0.030)),
            gripper_goal_time_s=float(raw.get("gripper_goal_time_s", 0.5)),
            gripper_limit_margin_m=float(raw.get("gripper_limit_margin_m", 0.002)),
            ready_move_time_s=float(raw.get("ready_move_time_s", 4.0)),
            ready_tolerance_rad=float(raw.get("ready_tolerance_rad", 0.02)),
            ready_gripper_tolerance=float(raw.get("ready_gripper_tolerance", 0.003)),
            stop_goal_time_s=float(raw.get("stop_goal_time_s", 0.2)),
            driver_goal_time_s=None if driver_goal_time is None else float(driver_goal_time),
        )
        c.validate()
        return c

    def validate(self) -> None:
        if self.mode not in CONTROL_MODES:
            raise ValueError(f"control.mode must be one of {CONTROL_MODES}, got {self.mode!r}")
        if self.ik_solver not in IK_SOLVERS:
            raise ValueError(f"control.ik_solver must be one of {IK_SOLVERS}, got {self.ik_solver!r}")
        if self.slow_time_dilation < 1:
            raise ValueError("control.slow_time_dilation must be >= 1")
        if not 0.0 < self.action_scale <= 1.0:
            raise ValueError("control.action_scale must be in (0, 1]")
        if self.driver_goal_time_s is not None and self.driver_goal_time_s < 0:
            raise ValueError("control.driver_goal_time_s must be >= 0 or null")
        if self.gripper_limit_margin_m < 0:
            raise ValueError("control.gripper_limit_margin_m must be >= 0")
        for name in ("step_goal_time_s", "max_frame_age_s", "gripper_goal_time_s",
                     "ready_move_time_s", "ready_tolerance_rad", "ready_gripper_tolerance", "stop_goal_time_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"control.{name} must be > 0")

    def keys(self) -> dict:
        return {"ready": self.ready_key, "kill": self.kill_key, "step": self.step_key}


@dataclass(frozen=True)
class SimIkConfig:
    """control.ik_solver = sim: the robot model and loop of ik.DifferentialIK / ik_arm.SimIkPolicyArm."""
    model: Path
    site: str
    inner_hz: float
    goal_time_s: float
    params: IkParams
    interpolate_goal: bool = False

    @classmethod
    def from_raw(cls, raw: dict, base: Path) -> "SimIkConfig":
        c = cls(
            model=resolve_path(base, raw["model"]),
            site=str(raw.get("site", "ee_site")),
            inner_hz=float(raw.get("inner_hz", 500.0)),
            goal_time_s=float(raw.get("goal_time_s", 0.0)),
            params=IkParams(**{k: float(raw[k]) for k in IkParams.__dataclass_fields__}),
            interpolate_goal=raw.get("interpolate_goal", False),
        )
        if not isinstance(c.interpolate_goal, bool):
            raise ValueError(f"sim_ik.interpolate_goal must be true or false, got {c.interpolate_goal!r}")
        if not c.model.is_file():
            raise ValueError(f"sim_ik.model {c.model} does not exist")
        if not 0 < c.inner_hz <= 1000:
            raise ValueError("sim_ik.inner_hz must be in (0, 1000]")
        if c.goal_time_s < 0:
            raise ValueError("sim_ik.goal_time_s must be >= 0")
        return c


@dataclass(frozen=True)
class LoggingConfig:
    summary_fields: Tuple[str, ...] = DEFAULT_SUMMARY_FIELDS

    @classmethod
    def from_raw(cls, raw: dict) -> "LoggingConfig":
        fields_ = raw.get("summary_fields", DEFAULT_SUMMARY_FIELDS)
        if not isinstance(fields_, (list, tuple)) or not all(isinstance(f, str) for f in fields_):
            raise ValueError(f"logging.summary_fields must be a list of tick field names, got {fields_!r}")
        return cls(summary_fields=tuple(fields_))


@dataclass(frozen=True)
class ArmConfig:
    """policy/config.yaml: one arm and one IK, shared by every option. The tracked object is the grasp
    option's (options/grasp/<object>/config.yaml)."""
    path: Path
    robot: dict
    gripper_open: float
    gripper_closed: float
    ready_joint_pos: np.ndarray   # arm joints of EmbodimentCfg.ready_joint_pos, rad
    ready_gripper: float          # its carriage position, m
    episode_key: str
    control: ControlConfig
    sim_ik: SimIkConfig
    workspace_min: np.ndarray     # commanded TCP position box, base frame
    workspace_max: np.ndarray
    options: Dict[str, Path]      # option name -> its config.yaml
    goal_file: str = "release_goal.json"
    logging: LoggingConfig = LoggingConfig()

    def with_mode(self, mode: Optional[str]) -> "ArmConfig":
        if mode is None:
            return self
        control = replace(self.control, mode=mode)
        control.validate()
        return replace(self, control=control)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ArmConfig":
        path = Path(path or DEFAULT_CONFIG).resolve()
        raw = yaml.safe_load(path.read_text())
        base = path.parent
        emb = raw["embodiment"]
        ready = np.asarray(emb["ready_joint_pos"], dtype=np.float64)
        if ready.shape != (6,):
            raise ValueError("embodiment.ready_joint_pos must have 6 arm joint values")
        safety = raw.get("safety", {})
        workspace_min = np.asarray(safety["workspace_min"], dtype=np.float64)
        workspace_max = np.asarray(safety["workspace_max"], dtype=np.float64)
        if workspace_min.shape != (3,) or workspace_max.shape != (3,) or np.any(workspace_min >= workspace_max):
            raise ValueError("safety.workspace_min / workspace_max must be 3 values each, min < max")
        control = ControlConfig.from_raw(raw.get("control") or {})
        sim_ik = SimIkConfig.from_raw(raw["sim_ik"], base)
        if sim_ik.interpolate_goal and control.ik_solver != "sim":
            raise ValueError("sim_ik.interpolate_goal needs control.ik_solver: sim (the driver interpolates "
                             "its own Cartesian goals over the goal time)")
        episode_key = str(raw.get("episode", {}).get("key", "s"))
        keys = [episode_key, *control.keys().values()]
        if len(set(keys)) != len(keys) or any(len(k) != 1 or k == "q" for k in keys):
            raise ValueError(f"episode and control keys must be distinct single characters other than q: {keys}")
        if "object" in raw:
            raise ValueError(f"{path}: the object section is in the grasp option's config "
                             "(options/grasp/<object>/config.yaml), not the arm config")
        options = {name: resolve_path(base, p) for name, p in (raw.get("options") or {}).items()}
        unknown = set(options) - set(OPTION_NAMES)
        if unknown or "grasp" not in options:
            raise ValueError(f"options must name a config for grasp (and transport, release); got {sorted(options)}")
        return cls(
            path=path,
            robot={k: v for k, v in (raw.get("robot") or {}).items() if v},
            gripper_open=float(emb["gripper_open"]),
            gripper_closed=float(emb["gripper_closed"]),
            ready_joint_pos=ready,
            ready_gripper=float(emb["ready_gripper"]),
            episode_key=episode_key,
            control=control,
            sim_ik=sim_ik,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            options=options,
            goal_file=str(raw.get("release_goal", {}).get("file", "release_goal.json")),
            logging=LoggingConfig.from_raw(raw.get("logging") or {}),
        )

    def describe(self) -> dict:
        return jsonable(self)


# ----- the common part of a trained skill's config ------------------------------------


def _saved_with_checkpoint(checkpoint: Optional[Path], kind: str) -> Path:
    """<run>/params/<kind>.json that train.py saved beside the checkpoint (kind: scene | task)."""
    if checkpoint is None:
        raise ValueError(f"sim.{kind} is null and policy.checkpoint is not set: set sim.{kind}, or a "
                         f"checkpoint whose run saved params/{kind}.json")
    saved = checkpoint.parent / "params" / f"{kind}.json"
    if not saved.is_file():
        raise ValueError(f"sim.{kind} is null and the checkpoint's run has no saved {kind} ({saved}); "
                         f"set sim.{kind} to the {kind} file the policy was trained on")
    return saved


def _original_scene_dir(saved_scene: Path) -> Path:
    """Folder of the scene file a run was trained from, from the params/source.json beside its copy."""
    source = saved_scene.with_name("source.json")
    if not source.is_file():
        raise ValueError(f"{saved_scene} has no source.json beside it to resolve the scene's asset paths; "
                         "set sim.scene")
    return Path(json.loads(source.read_text())["scene"]).parent


@dataclass(frozen=True)
class SkillConfig:
    """What every trained skill brings: its scene, task and checkpoint, and the quantities the
    actor check (actor.check_run) and the action (actions.ee_delta_target) need."""
    path: Path
    scene_path: Path
    task_path: Path
    scene_dir: Path               # folder the scene's relative asset paths resolve against
    checkpoint: Optional[Path]
    embodiment: str
    action_space: str
    T_world_base: np.ndarray
    control_hz: float
    sim_dt: float                 # physics step; the sim's IK runs once per step
    episode_steps: int
    ee_pos_scale: float           # task ActionConfig
    ee_rot_scale: float
    gripper_open: float           # from the arm config (the embodiment)
    gripper_closed: float

    @property
    def control_period_s(self) -> float:
        return 1.0 / self.control_hz

    @staticmethod
    def read(path: Path, arm: ArmConfig) -> Tuple[dict, dict, dict, dict]:
        """(raw yaml, scene, task, SkillConfig fields) of a skill config.yaml."""
        path = Path(path).resolve()
        raw = yaml.safe_load(path.read_text())
        base = path.parent
        checkpoint = resolve_path(base, (raw.get("policy") or {}).get("checkpoint"))
        sim = raw.get("sim") or {}
        scene_path = resolve_path(base, sim.get("scene")) or _saved_with_checkpoint(checkpoint, "scene")
        task_path = resolve_path(base, sim.get("task")) or _saved_with_checkpoint(checkpoint, "task")
        # A scene's asset paths are relative to the folder it was written in; the copy a run
        # saves keeps them, so they resolve against the original scene's folder.
        scene_dir = scene_path.parent if sim.get("scene") else _original_scene_dir(scene_path)
        scene = read_sim_config(scene_path)
        task = read_sim_config(task_path)
        base_pose = np.asarray(scene["robot"].get("base_pose", [0, 0, 0, 1, 0, 0, 0]), dtype=np.float64)
        if not np.allclose(base_pose[3:], [1, 0, 0, 0]):
            # Heights along world z are base z only with an unrotated base.
            raise ValueError(f"{scene_path}: robot base_pose rotation must be identity, got {base_pose[3:]}")
        action_space = scene["robot"].get("action_space")
        if action_space != ACTION_SPACE:
            raise ValueError(f"{scene_path}: robot.action_space is {action_space!r}; only {ACTION_SPACE!r} "
                             "is deployed")
        timing, action = task["timing"], task.get("action", {})
        common = dict(
            path=path, scene_path=scene_path, task_path=task_path, scene_dir=scene_dir, checkpoint=checkpoint,
            embodiment=scene["robot"]["embodiment"], action_space=action_space,
            T_world_base=make_T(np.eye(3), base_pose[:3]),
            control_hz=float(timing["control_hz"]),
            # TimingConfig / ActionConfig defaults when the task leaves them out.
            sim_dt=float(timing.get("sim_dt", 0.002)),
            episode_steps=int(timing["episode_steps"]),
            ee_pos_scale=float(action.get("ee_pos_scale", 0.01)),
            ee_rot_scale=float(action.get("ee_rot_scale", 0.05)),
            gripper_open=arm.gripper_open, gripper_closed=arm.gripper_closed,
        )
        return raw, scene, task, common

    def describe(self) -> dict:
        return jsonable(self)

    def check_matches(self, other: "SkillConfig") -> None:
        """Skills share one arm and IK: refuse ones trained differently. control_hz may differ
        (each option ticks at its own rate; the session warns)."""
        for name in ("embodiment", "sim_dt", "action_space"):
            if getattr(self, name) != getattr(other, name):
                raise ValueError(f"{self.path}: {name} {getattr(self, name)!r} differs from {other.path}'s "
                                 f"{getattr(other, name)!r}")
        if not np.allclose(self.T_world_base, other.T_world_base):
            raise ValueError(f"{self.path}: robot base pose differs from {other.path}'s")
