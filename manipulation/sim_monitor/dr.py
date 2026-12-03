"""The grasp task's reset-time domain randomization, on a plain MuJoCo model.

Mirrors tabletop_sim/tasks/grasp/mdp/events.py at one episode difficulty d (bounds interpolated
from [1, 1] at d = 0 to the task's range at d = 1, difficulty_scale_bounds):

  stiffness   RandomizeKp*: per actuator one uniform multiplier on kp, in actuator_gainprm[0]
              and actuator_biasprm[1] together
  damping     per target one uniform multiplier: dof_damping (source "joint") or
              actuator_biasprm[2] (source "actuator")
  joint       RandomizeJointFriction: per arm joint one uniform multiplier on dof_frictionloss
  pair        RandomizePairFriction: per group (gripper-object pairs, table-object pairs) one
              log-uniform multiplier each for sliding (axes 0, 1), torsional (2) and rolling (3, 4),
              shared by every pair of the group

Every value is the exported (compiled) nominal times its multiplier, so draws never compound.
What is randomized, the indices and the ranges come from meta.json (export_model.py), which reads
them from the training env's own event terms.
"""

from __future__ import annotations

import mujoco
import numpy as np


def _bounds(difficulty: float, scale_range) -> tuple:
    lo, hi = scale_range
    return 1.0 + difficulty * (lo - 1.0), 1.0 + difficulty * (hi - 1.0)


class CpuDomainRandomization:
    def __init__(self, model: mujoco.MjModel, dr: dict, difficulty: float):
        """model: the exported scene with its nominal values; dr: meta.json's "dr"."""
        self.dr, self.d = dr, float(difficulty)
        self.gainprm = model.actuator_gainprm.copy()
        self.biasprm = model.actuator_biasprm.copy()
        self.dof_damping = model.dof_damping.copy()
        self.dof_frictionloss = model.dof_frictionloss.copy()
        self.pair_friction = model.pair_friction.copy()

    def apply(self, model: mujoco.MjModel, rng: np.random.Generator) -> dict:
        """One reset's draw written into model; returns the multipliers drawn."""
        dr, drawn = self.dr, {}
        model.actuator_gainprm[:] = self.gainprm
        model.actuator_biasprm[:] = self.biasprm
        model.dof_damping[:] = self.dof_damping
        model.dof_frictionloss[:] = self.dof_frictionloss
        model.pair_friction[:] = self.pair_friction
        sd = dr.get("stiffness_damping")
        if sd:
            kp_ids = np.asarray(sd["kp_actuators"], dtype=int)
            kp = rng.uniform(*_bounds(self.d, sd["stiffness_scale_range"]), size=len(kp_ids))
            model.actuator_gainprm[kp_ids, 0] = self.gainprm[kp_ids, 0] * kp
            model.actuator_biasprm[kp_ids, 1] = self.biasprm[kp_ids, 1] * kp
            ids = np.asarray(sd["damping_ids"], dtype=int)
            damp = rng.uniform(*_bounds(self.d, sd["damping_scale_range"]), size=len(ids))
            if sd["damping_source"] == "joint":
                model.dof_damping[ids] = self.dof_damping[ids] * damp
            else:
                model.actuator_biasprm[ids, 2] = self.biasprm[ids, 2] * damp
            drawn.update(kp=kp.tolist(), damping=damp.tolist())
        jf = dr.get("joint_friction")
        if jf:
            ids = np.asarray(jf["dof_ids"], dtype=int)
            scale = rng.uniform(*_bounds(self.d, jf["scale_range"]), size=len(ids))
            model.dof_frictionloss[ids] = self.dof_frictionloss[ids] * scale
            drawn["joint_friction"] = scale.tolist()
        pf = dr.get("pair_friction")
        if pf:
            for group in pf["groups"]:
                ids = np.asarray(group["pair_ids"], dtype=int)
                s = {}
                for axis, key in ((0, "sliding_scale_range"), (2, "torsional_scale_range"), (3, "rolling_scale_range")):
                    lo, hi = _bounds(self.d, pf[key])
                    s[axis] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                # isotropic: tangent2 and roll2 take tangent1's and roll1's multiplier (their
                # compiled values are equal, which training checks)
                for axis, source in ((0, 0), (1, 0), (2, 2), (3, 3), (4, 3)):
                    model.pair_friction[ids, axis] = self.pair_friction[ids, axis] * s[source]
                drawn[f"pair_{group['name']}"] = [s[0], s[2], s[3]]
        return drawn
