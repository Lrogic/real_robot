"""The grasp training env's control loop on plain CPU MuJoCo (no mjlab).

CpuGraspSim is one env instance of the grasp task, stepped as mjlab's env.step steps it:

  step(action)   ee_delta_target (policy/actions.py) on the TCP after the last forward; the IK goal
                 interpolated from that TCP (ClippedDifferentialIKAction, interpolate_goal); the
                 binary gripper, whose carriage target restarts a quintic move over goal_time_s
                 when it changes (GripperAction with goal_time_s)
  decimation x   one damped least-squares solve toward the subgoal at i / decimation, arm ctrl =
                 its joint target, gripper ctrl = the ramped target, mj_step
  forward        so the next observation sees the new state (env.step's sim.forward)

The IK solve is mjlab's DifferentialIKAction.compute_dq: the TCP pose and Jacobian come from the
data as the last mj_step left them (its forward ran before integration, so they are one substep
old) while the joints are current. policy/ik.py recomputes them at the current joints; the two
agree on a static state but not during a move, and this module follows training.

Observations are policy/observations.py's GRASP_TERMS on the sim's own state (no noise). Not
modelled: observation noise, object pose delay, command delay, action hold (all off in the grasp
tasks this was checked on). Checked against the Warp env from identical states in tests/.
"""

from __future__ import annotations

from typing import Optional, Sequence

import mujoco
import numpy as np

from ..policy import observations as obs
from ..policy.actions import ee_delta_target, matrix_to_rotvec


class CpuGraspSim:
    def __init__(self, model: mujoco.MjModel, ik, *, object_body: str, site: str, T_world_base: np.ndarray,
                 arm_joints: Sequence[str], carriage_joints: Sequence[str], gripper_actuator: str,
                 gripper_open: float, gripper_closed: float, goal_time_s: float, pos_scale: float,
                 rot_scale: float, decimation: int):
        """ik: a policy/ik.py DifferentialIK (its params, soft limits, ctrl range and posture target
        are used; the solve runs on this model's data)."""
        self.m, self.d, self.ik = model, mujoco.MjData(model), ik
        m = model
        self.ob = m.body(object_body).id
        self.obj_qadr = m.jnt_qposadr[m.body_jntadr[self.ob]]
        self.obj_dofadr = m.jnt_dofadr[m.body_jntadr[self.ob]]
        self.site = m.site(site).id
        self.T_wb = np.asarray(T_world_base, dtype=np.float64)
        if not np.allclose(self.T_wb[:3, :3], np.eye(3)):
            raise ValueError("CpuGraspSim assumes a robot base translated from the world frame only")
        self.T_bw = np.linalg.inv(self.T_wb)
        self.arm_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in arm_joints])
        self.arm_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in arm_joints])
        self.car_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in carriage_joints])
        self.car_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in carriage_joints])
        self.arm_act = np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == m.joint(n).id)
                                 for n in arm_joints])
        self.grip_act = m.actuator(gripper_actuator).id
        self.grip_q = m.jnt_qposadr[m.actuator_trnid[self.grip_act, 0]]
        self.g_open, self.g_closed, self.goal_time = gripper_open, gripper_closed, goal_time_s
        self.pos_scale, self.rot_scale, self.N = pos_scale, rot_scale, decimation
        self._jacp, self._jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.goal = np.zeros(3)
        self.g_target = self.g_start = gripper_open
        self.g_sub, self.fresh = 0, True

    # ----- state -----------------------------------------------------------------------

    def set_state(self, qpos, qvel, goal_base, *, gripper_target: Optional[float] = None,
                  gripper_move_start: Optional[float] = None, gripper_move_substeps: int = 0,
                  fresh: bool = True) -> None:
        """The full sim state, the gripper action's state and the lift goal (base frame)."""
        self.d.qpos[:] = qpos
        self.d.qvel[:] = qvel
        self.d.act[:] = 0
        self.d.ctrl[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.goal = np.asarray(goal_base, dtype=np.float64)
        self.g_target = self.g_open if gripper_target is None else float(gripper_target)
        self.g_start = self.g_target if gripper_move_start is None else float(gripper_move_start)
        self.g_sub, self.fresh = int(gripper_move_substeps), bool(fresh)

    # ----- observations ------------------------------------------------------------------

    def T_base_tcp(self) -> np.ndarray:
        return self.T_bw @ obs.make_T(self.d.site_xmat[self.site].reshape(3, 3), self.d.site_xpos[self.site])

    def T_base_obj(self) -> np.ndarray:
        return self.T_bw @ obs.make_T(self.d.xmat[self.ob].reshape(3, 3), self.d.xpos[self.ob])

    def observe(self) -> np.ndarray:
        d = self.d
        terms = obs.actor_terms(arm_q=d.qpos[self.arm_q], arm_qd=d.qvel[self.arm_v], carriage_q=d.qpos[self.car_q],
                                carriage_qd=d.qvel[self.car_v], T_base_tcp=self.T_base_tcp(),
                                T_base_obj=self.T_base_obj(), goal_pos=self.goal, gripper_open=self.g_open,
                                gripper_closed=self.g_closed)
        return obs.build_actor_obs(terms, obs.GRASP_TERMS)

    # ----- one control step --------------------------------------------------------------

    def step(self, action) -> None:
        m, d = self.m, self.d
        target = ee_delta_target(self.T_base_tcp(), action, pos_scale=self.pos_scale, rot_scale=self.rot_scale,
                                 gripper_open=self.g_open, gripper_closed=self.g_closed)
        self.ik.set_goal(target.T_base_target, target.T_base_start)
        if target.gripper != self.g_target or self.fresh:
            self.g_start, self.g_sub = float(d.qpos[self.grip_q]), 0
        self.g_target, self.fresh = target.gripper, False
        timed = self.goal_time > 0.001
        for i in range(1, self.N + 1):
            d.ctrl[self.arm_act] = self._solve(i / self.N)
            self.g_sub += 1
            tau = min(self.g_sub * m.opt.timestep / self.goal_time, 1.0) if timed else 1.0
            s = tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau ** 2) if self.goal_time > 0.2 else tau
            d.ctrl[self.grip_act] = self.g_target if tau >= 1.0 else self.g_start + (self.g_target - self.g_start) * s
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)

    def _solve(self, alpha: float) -> np.ndarray:
        """One DifferentialIKAction.compute_dq on this data as it stands; returns the joint target."""
        ik, p, d = self.ik, self.ik.params, self.d
        q = d.qpos[self.arm_q].copy()
        goal_pos, goal_rot = ik.subgoal(alpha)
        pos_error = goal_pos + self.T_wb[:3, 3] - d.site_xpos[self.site]
        rot_error = matrix_to_rotvec(goal_rot @ d.site_xmat[self.site].reshape(3, 3).T)
        mujoco.mj_jacSite(self.m, d, self._jacp, self._jacr, self.site)
        jacp, jacr = self._jacp[:, self.arm_v], self._jacr[:, self.arm_v]
        wp2, wo2 = p.position_weight ** 2, p.orientation_weight ** 2
        JTJ = wp2 * jacp.T @ jacp + wo2 * jacr.T @ jacr
        JTdx = wp2 * jacp.T @ pos_error + wo2 * jacr.T @ rot_error
        r_limit = np.minimum(ik.soft_upper - q, 0.0) + np.maximum(ik.soft_lower - q, 0.0)
        violated = (r_limit != 0).astype(np.float64)
        wl2, wpost2, lam = p.joint_limit_weight ** 2, p.posture_weight ** 2, max(p.damping, 1e-6)
        JTJ[np.diag_indices_from(JTJ)] += wl2 * violated + wpost2 + lam * lam
        JTdx += wl2 * violated * r_limit + wpost2 * (ik.posture_target - q)
        dq = np.clip(np.linalg.solve(JTJ, JTdx), -p.max_dq, p.max_dq)
        return np.clip(q + dq, ik.ctrl_lower, ik.ctrl_upper)
