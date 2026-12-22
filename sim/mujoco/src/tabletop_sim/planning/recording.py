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
  """Collects the states of some envs while an executor runs. Use as a context manager."""

  def __init__(self, sim: PlanningSim, executor: TrajectoryExecutor, envs: torch.Tensor):
    self.sim, self.executor, self.envs = sim, executor, envs
    self.frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

  def __enter__(self) -> Recorder:
    self.executor.observers.append(self._observe)
    return self

  def __exit__(self, *_) -> None:
    self.executor.observers.remove(self._observe)

  def _observe(self) -> None:
    d, e = self.sim.env.sim.data, self.envs
    self.frames.append(tuple(v[e].cpu().numpy().astype(np.float32) for v in (d.qpos, d.mocap_pos, d.mocap_quat)))  # type: ignore[arg-type]

  def save(self, folder: Path, names: list[str], info: list[dict]) -> None:
    """One ``<name>.npz`` per env, and the compiled model beside them."""
    folder.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(self.sim.env.sim.mj_model, str(folder / MODEL_FILE))
    qpos, pos, quat = (np.stack([f[k] for f in self.frames]) for k in range(3))
    origins = self.sim.env.scene.env_origins[self.envs].cpu().numpy()
    for i, name in enumerate(names):
      # Free objects and mocap bodies are placed in the world: take the env's origin out.
      q, p = qpos[:, i].copy(), pos[:, i] - origins[i]
      model = self.sim.env.sim.mj_model
      for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
          a = model.jnt_qposadr[j]
          q[:, a : a + 3] -= origins[i]
      np.savez_compressed(
        folder / f"{name}.npz", qpos=q, mocap_pos=p, mocap_quat=quat[:, i], dt=self.sim.step_dt, **info[i]
      )
