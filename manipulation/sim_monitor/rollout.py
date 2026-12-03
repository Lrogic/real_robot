"""Sync CPU sim instances to a real tick and roll the grasp policy out in them.

TickTracker turns the stream of real tick records into sync states. Per tick it keeps what the
sim needs besides the measured state: the gripper action's last sent target and where and when
that move started (GripperAction restarts its quintic from the measured width when the target
changes), and whether the object is held. Held: the last sent gripper command is closed and
both fingers are within held_finger_distance_m of the tracked object (arm at the measured joints,
fingers at the measured width); it stays held until the gripper is commanded open or the option
or episode changes.

A sync state's instance: reset_qpos of the export, the measured arm joints and velocities, both
carriages at the measured gripper width and velocity, the tracked object pose (symmetry-corrected,
base frame) moved by the instance's xy offset with zero velocity, the option's lift goal, and one
domain randomization draw. With table_fix an object overlapping the table is raised straight up
until it no longer does. The rollout runs the actor on the sim's own observations until the
option's success rule passes (object within lift_threshold of the goal for success_ticks steps in a
row) or for horizon steps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from ..policy.actor import PolicyActor
from ..policy.config import ArmConfig
from ..policy.ik import DifferentialIK
from ..policy.observations import make_T, quat_wxyz_from_matrix, quat_wxyz_to_matrix
from ..policy.options.grasp.config import GraspConfig
from .dr import CpuDomainRandomization
from .sim import CpuGraspSim

GRASP = "grasp"
ACTIVE = "active"


def file_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MonitorModel:
    """An export (scene.mjb, meta.json) checked against the grasp option the session runs, and its actor."""

    def __init__(self, export_dir: Path, arm_config: Optional[Path], grasp_config: Optional[Path]):
        self.dir = Path(export_dir)
        meta_path = self.dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"no sim monitor export at {self.dir} "
                                    "(python -m manipulation.sim_monitor.export_model, env wxai_mjlab)")
        self.meta = json.loads(meta_path.read_text())
        self.arm = ArmConfig.load(arm_config)
        self.grasp = GraspConfig.load(self.arm, grasp_config)
        if self.grasp.checkpoint is None:
            raise ValueError("the grasp option has no checkpoint")
        if file_sha256(self.grasp.checkpoint) != self.meta["checkpoint_sha256"]:
            raise ValueError(f"{self.dir} was exported for checkpoint {self.meta['checkpoint']}, not "
                             f"{self.grasp.checkpoint}; re-export (manipulation.sim_monitor.export_model)")
        if file_sha256(self.grasp.task_path) != self.meta["task_sha256"]:
            raise ValueError(f"{self.dir} was exported from task {self.meta['task']}, which differs from "
                             f"{self.grasp.task_path}; re-export")
        self.actor = PolicyActor.load(self.grasp.checkpoint, self.grasp)

    def model(self) -> mujoco.MjModel:
        return mujoco.MjModel.from_binary_path(str(self.dir / "scene.mjb"))

    def instance(self, difficulty: float) -> "Instance":
        return Instance(self, difficulty)


class Instance:
    """One CPU sim with its own model copy (randomized per rollout)."""

    def __init__(self, mm: MonitorModel, difficulty: float):
        meta, k = mm.meta, mm.arm.sim_ik
        self.meta = meta
        m = mm.model()
        self.dr = CpuDomainRandomization(m, meta["dr"], difficulty)
        ik = DifferentialIK(k.model, k.site, k.params, mm.arm.ready_joint_pos)
        joints = meta["robot_joints"]
        self.sim = CpuGraspSim(m, ik, object_body=meta["object_body"], site=meta["tcp_site"],
                               T_world_base=np.asarray(meta["T_world_base"]), arm_joints=joints[:6],
                               carriage_joints=joints[6:], gripper_actuator=meta["gripper_actuator"],
                               gripper_open=meta["gripper_open"], gripper_closed=meta["gripper_closed"],
                               goal_time_s=meta["gripper_goal_time_s"], pos_scale=meta["ee_pos_scale"],
                               rot_scale=meta["ee_rot_scale"], decimation=meta["decimation"])
        self.table = m.body(meta["table_body"]).id
        self.reset_qpos = np.asarray(meta["reset_qpos"], dtype=np.float64)

    def table_overlap(self) -> float:
        """Deepest overlap of the object with the table (m), 0 if none."""
        s = self.sim
        m, d, worst = s.m, s.d, 0.0
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if c.dist < 0 and {b1, b2} == {s.ob, self.table}:
                worst = max(worst, -c.dist)
        return worst

    def sync(self, state: dict, xy_offset, rng: np.random.Generator, table_fix: bool) -> dict:
        """Set this instance to a sync state; returns what was done to place it."""
        s = self.sim
        drawn = self.dr.apply(s.m, rng)
        qpos = self.reset_qpos.copy()
        qvel = np.zeros(s.m.nv)
        qpos[s.arm_q], qvel[s.arm_v] = state["arm_q"], state["arm_qd"]
        qpos[s.car_q], qvel[s.car_v] = state["gripper_q"], state["gripper_qd"]
        p = np.asarray(state["object_pose"], dtype=np.float64)
        T_bo = make_T(quat_wxyz_to_matrix(p[3:]), p[:3])
        T_bo[:2, 3] += xy_offset
        T_wo = s.T_wb @ T_bo
        qpos[s.obj_qadr:s.obj_qadr + 3] = T_wo[:3, 3]
        qpos[s.obj_qadr + 3:s.obj_qadr + 7] = quat_wxyz_from_matrix(T_wo[:3, :3])
        if state["fresh"]:
            s.set_state(qpos, qvel, state["goal"])
        else:
            s.set_state(qpos, qvel, state["goal"], gripper_target=state["g_target"],
                        gripper_move_start=state["g_start"], gripper_move_substeps=state["g_sub"], fresh=False)
        overlap, raised = self.table_overlap(), 0.0
        if table_fix:
            for _ in range(5):          # a tilted object may need a second pass
                depth = self.table_overlap()
                if depth <= 1e-5:
                    break
                s.d.qpos[s.obj_qadr + 2] += depth
                raised += depth
                mujoco.mj_forward(s.m, s.d)
        return {"table_overlap_m": overlap, "raised_m": raised, "dr": drawn}

    def rollout(self, actor, horizon: int, lift_threshold: float, success_ticks: int) -> dict:
        s = self.sim
        streak = 0
        for k in range(horizon):
            s.step(actor(s.observe()))
            p = s.T_base_obj()[:3, 3]
            streak = streak + 1 if np.linalg.norm(p - s.goal) <= lift_threshold else 0
            if streak >= success_ticks:
                return {"success": True, "steps": k + 1, "end": p.tolist()}
        return {"success": False, "steps": horizon, "end": s.T_base_obj()[:3, 3].tolist()}


def geom_distance(m, d, a: int, b: int, distmax: float = 0.2) -> float:
    """Signed distance between two geoms (m). mj_geomDistance can return 0 for a mesh-box pair that
    is far apart while its closest points (fromto) are right, so the gap is their distance; the
    returned value only gives the sign of an overlap."""
    fromto = np.zeros(6)
    dist = mujoco.mj_geomDistance(m, d, a, b, distmax, fromto)
    if dist >= distmax:
        return dist
    return dist if dist < 0 else float(np.linalg.norm(fromto[3:] - fromto[:3]))


class TickTracker:
    """Real tick records in, sync states out (see the module docstring)."""

    def __init__(self, mm: MonitorModel, held_finger_distance_m: float):
        self.meta = mm.meta
        self.threshold = held_finger_distance_m
        m = mm.model()
        self.m, self.d = m, mujoco.MjData(m)
        joints = self.meta["robot_joints"]
        self.arm_q = [m.jnt_qposadr[m.joint(n).id] for n in joints[:6]]
        self.car_q = [m.jnt_qposadr[m.joint(n).id] for n in joints[6:]]
        ob = m.body(self.meta["object_body"]).id
        self.obj_qadr = m.jnt_qposadr[m.body_jntadr[ob]]
        collides = lambda g: m.geom_contype[g] or m.geom_conaffinity[g]
        self.obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob and collides(g)]
        self.finger_geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and collides(g)]
                             for b in self.meta["finger_bodies"]]
        self.T_wb = np.asarray(self.meta["T_world_base"])
        self.dt = self.meta["sim_dt"]
        self._key = None
        self._reset()

    def _reset(self) -> None:
        self.fresh, self.g_target, self.g_start, self.g_changed_at = True, None, None, None
        self.held = False

    def finger_distance(self, rec: dict) -> float:
        """Distance (m) from the object to the farther finger, from the measured state."""
        m, d, r = self.m, self.d, rec["robot"]
        d.qpos[:] = self.meta["reset_qpos"]
        d.qpos[self.arm_q] = r["arm_q_rad"]
        d.qpos[self.car_q] = r["gripper_q_m"]
        p = np.asarray(rec["object_pose_corrected"], dtype=np.float64)
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = p[:3] + self.T_wb[:3, 3]
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = p[3:]
        mujoco.mj_kinematics(m, d)
        return max(min(geom_distance(m, d, a, b) for a in self.obj_geoms for b in fingers)
                   for fingers in self.finger_geoms)

    def feed(self, rec: dict) -> dict:
        """One tick record; returns its sync state, with "skip" set when it cannot be simulated."""
        key = (rec.get("episode"), rec.get("option"))
        if key != self._key:
            self._key = key
            self._reset()
        state = {"episode": rec.get("episode"), "option": rec.get("option"), "step": rec.get("step"),
                 "frame_number": rec.get("frame_number"), "tick_at": rec["tick_at"], "trust": rec.get("trust"),
                 "skip": None}
        robot, pose, goal = rec.get("robot"), rec.get("object_pose_corrected"), rec.get("goal")
        closed = self.meta["gripper_closed"]
        if rec.get("option") != GRASP or rec.get("phase") != ACTIVE or rec.get("step") is None:
            state["skip"] = "not in the grasp option"
        elif robot is None or pose is None or goal is None:
            state["skip"] = "no robot state, object pose or goal"
        else:
            if self.fresh or self.g_target != closed:
                self.held = False
            elif not self.held:
                distance = self.finger_distance(rec)
                self.held = distance <= self.threshold
                state["finger_distance_m"] = distance
            if self.held:
                state["skip"] = "object held"
            else:
                state.update(
                    arm_q=robot["arm_q_rad"], arm_qd=robot["arm_qd_rad_s"], gripper_q=robot["gripper_q_m"],
                    gripper_qd=robot.get("gripper_qd_m_s", 0.0), object_pose=pose, goal=goal,
                    fresh=self.fresh, g_target=self.g_target, g_start=self.g_start,
                    g_sub=0 if self.fresh else int(round((rec["tick_at"] - self.g_changed_at) / self.dt)),
                    steps_left=int(self.meta["episode_steps"] - rec["step"]))
        # This tick's own command acts after the state it was observed in.
        target = rec.get("gripper_target")
        if rec.get("sent") and target is not None and robot is not None:
            if self.fresh or target != self.g_target:
                self.g_target, self.g_start, self.g_changed_at = target, robot["gripper_q_m"], rec["tick_at"]
            self.fresh = False
        return state
