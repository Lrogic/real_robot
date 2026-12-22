"""Recordings of simulated attempts: the simulation state at every control step, enough to render
or replay them later with plain MuJoCo (``scripts/visualize_grasps.py``), without a GPU or cuRobo."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from tabletop_sim.planning.executor import TrajectoryExecutor
from tabletop_sim.planning.sim import PlanningSim

MODEL_FILE = "scene.mjb"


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

  def save(self, folder: Path, names: list[str], info: list[dict]) -> None:
    """One ``<name>.npz`` per env, and the compiled model beside them."""
    folder.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(self.sim.env.sim.mj_model, str(folder / MODEL_FILE))
    qpos, pos, quat = self.states()
    for i, name in enumerate(names):
      np.savez_compressed(
        folder / f"{name}.npz", qpos=qpos[:, i], mocap_pos=pos[:, i], mocap_quat=quat[:, i], dt=self.dt, **info[i]
      )
