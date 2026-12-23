"""Recordings of simulated attempts: the simulation state at every control step, enough to render
or replay them later with plain MuJoCo (``scripts/visualize_grasps.py``), without a GPU or cuRobo.

A few chosen attempts get a file each (``Recorder.save``). The tries of a whole test are kept together,
one file per wave (``Recorder.save_tries``), and are looked up with ``failed_tries`` and ``load_try``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.sim import PlanningSim

MODEL_FILE = "scene.mjb"
TRIES = Path("visualizations", "final_tries")
"""Where in a discovery's output folder the motion of every trial of its final is kept."""
GEOMETRY = ("geom_dataid", "geom_pos", "geom_quat")
"""Model fields that depend on the env's object size: the compiled model has one size's."""


class Recorder:
  """Collects the states of some envs while an executor runs, after every control step or every
  ``substeps`` physics steps. Use as a context manager."""

  def __init__(self, sim: PlanningSim, executor: TrajectoryExecutor, envs: torch.Tensor, substeps: int | None = None):
    self.sim, self.executor, self.envs, self.substeps = sim, executor, envs, substeps
    self.dt = sim.step_dt if substeps is None else substeps * sim.env.physics_dt
    self.frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    self._ticks = 0
    self._hooks = executor.observers if substeps is None else executor.physics_observers

  def __enter__(self) -> Recorder:
    self._hooks.append(self._observe)
    return self

  def __exit__(self, *_) -> None:
    self._hooks.remove(self._observe)

  def _observe(self) -> None:
    self._ticks += 1
    if self.substeps is not None and self._ticks % self.substeps:
      return
    d, e = self.sim.env.sim.data, self.envs
    self.frames.append(tuple(v[e].cpu().numpy().astype(np.float32) for v in (d.qpos, d.mocap_pos, d.mocap_quat)))  # type: ignore[arg-type]

  def states(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(frames, envs, ...)`` qpos, mocap positions and mocap quaternions for plain MuJoCo."""
    qpos, pos, quat = (np.stack([f[k] for f in self.frames]) for k in range(3))
    # Free objects and mocap bodies are placed in the world: take the env's origin out.
    origins = self.sim.env.scene.env_origins[self.envs].cpu().numpy()
    model = self.sim.env.sim.mj_model
    for j in range(model.njnt):
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        a = model.jnt_qposadr[j]
        qpos[..., a : a + 3] -= origins
    return qpos, pos - origins[:, None], quat

  def geometry(self) -> dict[str, np.ndarray]:
    """``GEOMETRY``, one row per env."""
    model, out = self.sim.env.sim.model, {}
    for name in GEOMETRY:
      v = getattr(model, name)
      out[name] = v[self.envs if v.shape[0] == self.sim.num_envs else torch.zeros_like(self.envs)].cpu().numpy()
    return out

  def save(self, folder: Path, names: list[str], info: list[dict]) -> None:
    """One ``<name>.npz`` per env, and the compiled model beside them."""
    folder.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(self.sim.env.sim.mj_model, str(folder / MODEL_FILE))
    qpos, pos, quat = self.states()
    geometry = self.geometry()
    for i, name in enumerate(names):
      np.savez_compressed(
        folder / f"{name}.npz", qpos=qpos[:, i], mocap_pos=pos[:, i], mocap_quat=quat[:, i], dt=self.dt,
        **{k: v[i] for k, v in geometry.items()}, **info[i],
      )  # fmt: skip

  def save_tries(self, folder: Path, name: str, info: dict[str, np.ndarray]) -> None:
    """All envs in one ``<name>.npz``. ``info``: one row per env, with ``candidate_id``, ``trial`` and
    ``success`` among them. Mocap bodies are the scene's static ones: their first pose is enough."""
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / MODEL_FILE).is_file():
      mujoco.mj_saveModel(self.sim.env.sim.mj_model, str(folder / MODEL_FILE))
    qpos, pos, quat = self.states()
    np.savez_compressed(
      folder / f"{name}.npz", qpos=qpos.swapaxes(0, 1), mocap_pos=pos[0], mocap_quat=quat[0], dt=self.dt, **self.geometry(), **info
    )


def failed_tries(folder: Path, candidate_id: int) -> list[int]:
  """The trials of a candidate that failed, of the ones ``Recorder.save_tries`` kept in ``folder``."""
  out: list[int] = []
  for path in folder.glob("*.npz"):
    with np.load(path, allow_pickle=False) as data:
      out += data["trial"][(data["candidate_id"] == candidate_id) & ~data["success"]].tolist()
  return sorted(out)


def load_try(folder: Path, candidate_id: int, trial: int) -> dict[str, Any] | None:
  """One try kept by ``Recorder.save_tries``, with the contents of a ``Recorder.save`` file. It ends one
  second after the last movement: the wave it ran in went on until its slowest try was done."""
  for path in folder.glob("*.npz"):
    with np.load(path, allow_pickle=False) as data:
      rows = np.flatnonzero((data["candidate_id"] == candidate_id) & (data["trial"] == trial))
      if len(rows) == 0:
        continue
      out = {k: data[k] if data[k].ndim == 0 else data[k][rows[0]] for k in data.files}
    moves = np.flatnonzero(np.abs(np.diff(out["qpos"], axis=0)).max(1) > 1e-3)
    end = (int(moves[-1]) + 2 if len(moves) else 1) + round(1.0 / float(out["dt"]))
    out["qpos"] = out["qpos"][:end]
    for k in ("mocap_pos", "mocap_quat"):
      out[k] = np.broadcast_to(out[k], (len(out["qpos"]), *out[k].shape))
    return out
  return None
