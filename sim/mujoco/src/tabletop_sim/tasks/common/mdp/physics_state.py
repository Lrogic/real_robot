"""The per-env physics a start state was simulated with: actuator gains, joint damping and dry
friction, and the manipulated object's contact friction, each as a multiple of the compiled
model's value. The release start generator records it (:func:`capture`), and the release reset
puts it back (:class:`RestoreArmPhysics`, :class:`RestorePairFriction`), so a grasp continues
under the friction and squeeze it was made with.

A multiplier m is applied as 1 + d (m - 1), d the episode's curriculum difficulty: nominal
physics at d = 0, exactly the recorded one at d = 1. That is how the grasp task scales the
ranges the multipliers were drawn from.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.manager_base import ManagerTermBase
from tabletop_sim.tasks.common.mdp import curriculum

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

ARM_KEYS = ("kp_scale", "kv_scale", "joint_damping_scale", "joint_friction_scale")
"""``(N, A)``, ``(N, A)``, ``(N, J)``, ``(N, J)``: the robot's actuators and joints."""
PAIR_KEYS = {"gripper_friction_scale": "gripper_object", "table_friction_scale": "table_object"}
"""``(N, 3)`` sliding, torsional, rolling multipliers -> contact pair group name."""
KEYS = (*ARM_KEYS, *PAIR_KEYS)
_PAIR_AXES = (0, 2, 3)
_PAIR_COLUMNS = (0, 0, 1, 2, 2)
"""Multiplier of each of a pair's five friction coefficients."""


def _rows(env: ManagerBasedRlEnv, field: str) -> torch.Tensor:
  value = getattr(env.sim.model, field)
  return value.expand(env.num_envs, *value.shape[1:]) if value.shape[0] == 1 else value


def _ratio(value: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
  safe = torch.where(nominal != 0, nominal, torch.ones_like(nominal))
  return torch.where(nominal != 0, value / safe, torch.ones_like(value))


def robot_ids(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """(global actuator ids, global dof ids) of the robot, in its actuator and joint order."""
  robot = env.scene["robot"]
  return robot.indexing.ctrl_ids.to(torch.long), robot.indexing.joint_v_adr.to(torch.long)


def pair_ids(env: ManagerBasedRlEnv, object_name: str, group: str) -> list[int]:
  """Compiled ids of the object's contact pairs named ``<group>_<k>``."""
  m = env.sim.mj_model
  prefix = f"{object_name}/{group}_"
  return [i for i in range(m.npair) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i) or "").startswith(prefix)]


def capture(env: ManagerBasedRlEnv, object_name: str) -> dict[str, torch.Tensor]:
  """Every env's current multipliers, by ``KEYS``. Ones where nothing is randomized."""
  ctrl, dof = robot_ids(env)
  nominal = env.sim.get_default_field
  bias, bias0 = _rows(env, "actuator_biasprm"), nominal("actuator_biasprm")
  out = {
    "kp_scale": _ratio(_rows(env, "actuator_gainprm")[:, ctrl, 0], nominal("actuator_gainprm")[ctrl, 0]),
    "kv_scale": _ratio(bias[:, ctrl, 2], bias0[ctrl, 2]),
    "joint_damping_scale": _ratio(_rows(env, "dof_damping")[:, dof], nominal("dof_damping")[dof]),
    "joint_friction_scale": _ratio(_rows(env, "dof_frictionloss")[:, dof], nominal("dof_frictionloss")[dof]),
  }
  for key, group in PAIR_KEYS.items():
    ids = pair_ids(env, object_name, group)
    if ids:
      # One multiplier per group (RandomizePairFriction): any of its pairs shows it.
      value = _rows(env, "pair_friction")[:, ids[0]]
      out[key] = _ratio(value, nominal("pair_friction")[ids[0]])[:, list(_PAIR_AXES)]
    else:
      out[key] = torch.ones(env.num_envs, 3, device=env.device)
  return {k: v.clone() for k, v in out.items()}


class _Restore(ManagerTermBase):
  """``source(env, env_ids)`` returns the recorded multipliers (by key) of the starting episodes."""

  def _scales(self, env, env_ids, source: Callable, keys) -> dict[str, torch.Tensor]:
    recorded = source(env, env_ids)
    d = curriculum.episode_difficulty(env, env_ids)[:, None]
    return {k: 1.0 + d * (recorded[k] - 1.0) for k in keys}


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_frictionloss")
class RestoreArmPhysics(_Restore):
  """Actuator gains, joint damping and joint dry friction."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._ctrl, self._dof = robot_ids(env)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, source: Callable) -> None:
    ids = resolve_env_ids(env, env_ids).to(torch.long)
    s = self._scales(env, ids, source, ARM_KEYS)
    model, nominal = env.sim.model, env.sim.get_default_field
    rows, ctrl, dof = ids[:, None], self._ctrl, self._dof
    model.actuator_gainprm[rows, ctrl, 0] = nominal("actuator_gainprm")[ctrl, 0] * s["kp_scale"]
    bias0 = nominal("actuator_biasprm")
    model.actuator_biasprm[rows, ctrl, 1] = bias0[ctrl, 1] * s["kp_scale"]
    model.actuator_biasprm[rows, ctrl, 2] = bias0[ctrl, 2] * s["kv_scale"]
    model.dof_damping[rows, dof] = nominal("dof_damping")[dof] * s["joint_damping_scale"]
    model.dof_frictionloss[rows, dof] = nominal("dof_frictionloss")[dof] * s["joint_friction_scale"]


@requires_model_fields("pair_friction")
class RestorePairFriction(_Restore):
  """Friction of the gripper-object and table-object contact pairs."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    name = cfg.params["object_name"]
    self._pairs = {}
    for key, group in PAIR_KEYS.items():
      ids = pair_ids(env, name, group)
      if not ids:
        raise ValueError(f"{name!r} has no {group!r} contact pairs to restore the friction of")
      self._pairs[key] = torch.tensor(ids, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, source: Callable, object_name: str
  ) -> None:
    del object_name  # Resolved in __init__.
    ids = resolve_env_ids(env, env_ids).to(torch.long)
    nominal = env.sim.get_default_field("pair_friction")
    for key, scale in self._scales(env, ids, source, PAIR_KEYS).items():
      pairs = self._pairs[key]
      env.sim.model.pair_friction[ids[:, None], pairs] = (
        nominal[pairs] * scale[:, None, list(_PAIR_COLUMNS)]
      )
