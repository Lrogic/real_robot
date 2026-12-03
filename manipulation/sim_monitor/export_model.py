"""Export the grasp training scene for the sim monitor: <models_dir>/<object>/scene.mjb and meta.json.

Env wxai_mjlab (needs mjlab and CUDA to build the training env), run from real_robot/:
  python -m manipulation.sim_monitor.export_model [--manipulation-config policy/config.yaml]
      [--grasp-config manipulation/policy/options/grasp/<object>/config.yaml] [--config sim_monitor/config.yaml]

The grasp option's scene and task (its config.yaml, as the real session loads it) build the
training env with object size variants off. Its compiled MuJoCo model is saved as scene.mjb (the
vision env loads it with plain mujoco), and meta.json records what the CPU sim and the CPU domain
randomization (dr.py) need: the checkpoint and its sha256, the names of the robot joints, gripper
actuator, TCP site, object, fingers and table, the timing, action and success settings, the reset
qpos, and every randomized field with its indices and range, read from the env's own event terms.
Re-export after changing the grasp checkpoint, scene or task; the worker refuses a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np

from ..policy.config import ArmConfig
from ..policy.options.grasp.config import GraspConfig
from .config import SimMonitorConfig, model_dir

REPO = Path(__file__).resolve().parents[2]
UNSUPPORTED = {  # task options the CPU sim does not model, with the value it needs
    ("action", "command_delay_s"): 0.0,
    ("domain_randomization", "object_pose_delay_s"): 0.0,
    ("domain_randomization", "action_hold_probability"): 0.0,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ids(t) -> list:
    return [int(i) for i in np.asarray(t.cpu() if hasattr(t, "cpu") else t).reshape(-1)]


def _absolute_paths(value, base: Path):
    """The scene JSON with every relative *_path string resolved against base."""
    if isinstance(value, dict):
        return {k: (str((base / v).resolve()) if k.endswith("_path") and isinstance(v, str) and v
                    and not Path(v).is_absolute() else _absolute_paths(v, base)) for k, v in value.items()}
    if isinstance(value, list):
        return [_absolute_paths(v, base) for v in value]
    return value


def _event_func(env, name):
    for terms in env.event_manager.active_terms.values():
        if name in terms:
            return env.event_manager.get_term_cfg(name)
    return None


def export(grasp: GraspConfig, out: Path) -> dict:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from tabletop_sim.embodiments import get_embodiment
    from tabletop_sim.scene import load_scene_config
    from tabletop_sim.tasks.grasp import register_play_task

    task = json.loads(Path(grasp.task_path).read_text())
    problems = []
    for (section, key), need in UNSUPPORTED.items():
        value = task.get(section, {}).get(key, need)
        if value != need:
            problems.append(f"{section}.{key} = {value} (the CPU sim needs {need})")
    if not task.get("action", {}).get("ee_goal_interpolation", False):
        problems.append("action.ee_goal_interpolation is off (the CPU sim interpolates the IK goal)")
    if problems:
        raise SystemExit(f"{grasp.task_path}: not supported by the sim monitor:\n  " + "\n  ".join(problems))
    task["domain_randomization"]["object_size_variants"]["enabled"] = False
    out.mkdir(parents=True, exist_ok=True)
    task_path = out / "task_export.json"
    task_path.write_text(json.dumps(task, indent=1))
    # The scene may be the copy saved beside the checkpoint; its relative asset paths resolve
    # against the original scene folder (grasp.scene_dir), so the export's copy makes them absolute.
    scene = _absolute_paths(json.loads(Path(grasp.scene_path).read_text()), Path(grasp.scene_dir))
    scene_path = out / "scene_export.json"
    scene_path.write_text(json.dumps(scene, indent=1))
    emb = get_embodiment(load_scene_config(str(scene_path)).robot.embodiment)
    cfg = load_env_cfg(register_play_task(str(scene_path), str(task_path)), play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    m = env.sim.mj_model
    robot = env.scene["robot"]
    name = grasp.object_name

    dr = {}
    sd = _event_func(env, "randomize_stiffness_damping")
    if sd is not None:
        term = sd.func
        dr["stiffness_damping"] = {
            "kp_actuators": _ids(term._kp_ids), "damping_source": term.damping_source,
            "damping_ids": _ids(term._damping_ids),
            "stiffness_scale_range": list(sd.params["stiffness_scale_range"]),
            "damping_scale_range": list(sd.params["damping_scale_range"])}
    jf = _event_func(env, "randomize_joint_friction")
    if jf is not None:
        dr["joint_friction"] = {"dof_ids": _ids(jf.func._dof_ids), "scale_range": list(jf.params["scale_range"])}
    pf = _event_func(env, "randomize_pair_friction")
    if pf is not None:
        groups = []
        for key, label in (("gripper_cfg", "gripper"), ("table_cfg", "table")):
            ent = pf.params[key]
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, f"{ent.name}/{n}") for n in ent.pair_names]
            if -1 in ids:
                raise SystemExit(f"pair friction {label}: pairs {ent.pair_names} not found in the model")
            groups.append({"name": label, "pair_ids": ids})
        dr["pair_friction"] = {"groups": groups, **{k: list(pf.params[k]) for k in
                               ("sliding_scale_range", "torsional_scale_range", "rolling_scale_range")}}
    known = {"reset_scene_to_default", f"reset_{name}_xy", "randomize_stiffness_damping",
             "randomize_joint_friction", "randomize_pair_friction"}
    others = sorted(n for terms in env.event_manager.active_terms.values() for n in terms if n not in known)
    if others:
        raise SystemExit(f"event terms the CPU randomization does not model: {others}")

    carriages = {m.joint(f"robot/{n}").id for n in emb.gripper_joint_names}
    gripper_actuators = [m.actuator(a).name for a in range(m.nu) if m.actuator_trnid[a, 0] in carriages]
    if len(gripper_actuators) != 1:
        raise SystemExit(f"expected one actuator on the carriage joints, found {gripper_actuators}")
    gripper_actuator = gripper_actuators[0]
    site = emb.tcp_site if "/" in emb.tcp_site else f"robot/{emb.tcp_site}"
    mujoco.mj_saveModel(m, str(out / "scene.mjb"))
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git,
        "checkpoint": str(grasp.checkpoint), "checkpoint_sha256": sha256(grasp.checkpoint),
        "scene": str(grasp.scene_path), "task": str(grasp.task_path), "task_sha256": sha256(grasp.task_path),
        "object_name": name, "object_body": f"{name}/{name}", "table_body": "table/table",
        "finger_bodies": ["robot/carriage_left", "robot/carriage_right"],
        "robot_joints": [f"robot/{n}" for n in robot.joint_names],
        "gripper_actuator": gripper_actuator, "tcp_site": site,
        "T_world_base": np.asarray(grasp.T_world_base).tolist(),
        "control_hz": float(task["timing"]["control_hz"]), "episode_steps": int(task["timing"]["episode_steps"]),
        "sim_dt": float(m.opt.timestep), "decimation": int(cfg.decimation),
        "gripper_goal_time_s": float(task["action"].get("gripper_goal_time_s", 0.0)),
        "gripper_open": float(grasp.gripper_open), "gripper_closed": float(grasp.gripper_closed),
        "ee_pos_scale": float(grasp.ee_pos_scale), "ee_rot_scale": float(grasp.ee_rot_scale),
        "lift_threshold": float(grasp.lift_threshold), "success_ticks": int(grasp.success_ticks),
        "reset_qpos": env.sim.data.qpos[0].cpu().numpy().astype(float).tolist(),
        "dr": dr,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manipulation-config", type=Path, default=None)
    ap.add_argument("--grasp-config", type=Path, default=None, help="default: options.grasp of the arm config")
    ap.add_argument("--config", type=Path, default=None, help="sim monitor config (models_dir)")
    args = ap.parse_args()
    arm = ArmConfig.load(args.manipulation_config)
    grasp = GraspConfig.load(arm, args.grasp_config)
    cfg = SimMonitorConfig.load(args.config)
    out = model_dir(cfg, grasp.object_name)
    meta = export(grasp, out)
    print(f"wrote {out / 'scene.mjb'} and meta.json: {meta['object_name']}, checkpoint {meta['checkpoint']}, "
          f"{meta['control_hz']:g} Hz x {meta['episode_steps']} steps, randomized: {sorted(meta['dr'])}")


if __name__ == "__main__":
    main()
