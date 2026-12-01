"""Roll out a policy like ``play.py``, logging arm/gripper joint |qvel|.

  python scripts/play_with_stats.py --checkpoint-file logs/rsl_rl/.../model_299.pt
  python scripts/play_with_stats.py --agent random --log-interval 0.25
  python scripts/play_with_stats.py --skill release --num-envs 16 --checkpoint-file logs/rsl_rl/.../model_N.pt

Remaining flags go to mjlab's PlayConfig (``--viewer viser``, ``--video`` ...).

The envs all sit at the same spot in the simulation, so the native viewer and, with
--video-envs, the recorded video draw them shifted onto a grid --visual-spacing apart (drawing
only). --video-envs N records N envs in one video (mjlab's own video shows env 0 alone), with the
camera aimed at the middle of the grid and backed off to fit it. The video is written to
<run>/videos/play/rl-video-step-0.mp4, beside the checkpoint. --video-zoom-out F starts close on
the env in the middle of the grid and pulls back to the whole grid over F frames. With --video the
script exits once the video is written (--keep-playing to go on):

  python scripts/play_with_stats.py --skill release --scene ... --task ... \
      --checkpoint-file logs/rsl_rl/<exp>/<run>/model_N.pt --num-envs 100 --video-envs 100 \
      --video True --video-length 300 --video-width 1280 --video-height 720 --video-zoom-out 240
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import mjlab
import mjlab.viewer as viewer_mod
import tyro
from mjlab.envs import manager_based_rl_env as rl_env_mod
from mjlab.scripts import play as play_mod
from mjlab.viewer.native.visualizer import MujocoNativeDebugVisualizer
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.scripts.play import PlayConfig, run_play
from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.scene import ACTION_SPACES, load_scene_config
from tabletop_sim.tasks.grasp import register_play_task
from tabletop_sim.tasks.grasp.env_cfg import DEFAULT_SCENE, DEFAULT_TASK
from tabletop_sim.tasks.release import env_cfg as release_env_cfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class _JointVelStatsLogger:
  arm_joint_names: tuple[str, ...]
  gripper_joint_names: tuple[str, ...]
  log_interval_s: float
  env_index: int

  _arm_ids: tuple[int, ...] | None = None
  _gripper_ids: tuple[int, ...] | None = None
  _last_log_time: float = 0.0
  _peak_arm: float = 0.0
  _peak_grip: float = 0.0
  _peak_arm_joint: str = ""
  _peak_grip_joint: str = ""

  def on_reset(self) -> None:
    self._peak_arm = 0.0
    self._peak_grip = 0.0
    self._peak_arm_joint = ""
    self._peak_grip_joint = ""

  def _resolve_ids(self, env: ManagerBasedRlEnv) -> None:
    if self._arm_ids is not None:
      return
    robot = env.scene["robot"]
    arm_ids, _ = robot.find_joints(self.arm_joint_names, preserve_order=True)
    grip_ids, _ = robot.find_joints(self.gripper_joint_names, preserve_order=True)
    self._arm_ids = tuple(int(i) for i in arm_ids)
    self._gripper_ids = tuple(int(i) for i in grip_ids)

  def on_step(self, env: ManagerBasedRlEnv, step_count: int) -> None:
    self._resolve_ids(env)
    assert self._arm_ids is not None and self._gripper_ids is not None

    qd = env.scene["robot"].data.joint_vel[self.env_index]
    arm_abs = qd[list(self._arm_ids)].abs()
    grip_abs = qd[list(self._gripper_ids)].abs()

    arm_max = float(arm_abs.max().item())
    grip_max = float(grip_abs.max().item())
    if arm_max >= self._peak_arm:
      self._peak_arm = arm_max
      self._peak_arm_joint = self.arm_joint_names[int(arm_abs.argmax().item())]
    if grip_max >= self._peak_grip:
      self._peak_grip = grip_max
      self._peak_grip_joint = self.gripper_joint_names[int(grip_abs.argmax().item())]

    now = time.perf_counter()
    if now - self._last_log_time < self.log_interval_s:
      return
    self._last_log_time = now

    arm_sorted = sorted(
      zip(self.arm_joint_names, arm_abs.tolist()), key=lambda x: x[1], reverse=True
    )
    grip_sorted = sorted(
      zip(self.gripper_joint_names, grip_abs.tolist()), key=lambda x: x[1], reverse=True
    )
    arm_line = ", ".join(f"{name}={speed:.4f}" for name, speed in arm_sorted)
    grip_line = ", ".join(f"{name}={speed:.4f}" for name, speed in grip_sorted)

    print(
      f"[joint_vel] step={step_count} env={self.env_index} "
      f"arm_max={arm_max:.4f} grip_max={grip_max:.4f} "
      f"session_peak_arm={self._peak_arm:.4f}({self._peak_arm_joint}) "
      f"session_peak_grip={self._peak_grip:.4f}({self._peak_grip_joint})"
    )
    print(f"  arm |qvel| sorted: {arm_line}")
    print(f"  grip |qvel| sorted: {grip_line}")


_LOGGER: _JointVelStatsLogger | None = None
_OrigNativeViewer = viewer_mod.NativeMujocoViewer
_OrigViserViewer = viewer_mod.ViserPlayViewer
# Viewer-only spacing (m) between envs drawn around the selected one.
_VISUAL_SPACING = 1.5


def _grid_xy(i: int, n: int, spacing: float) -> np.ndarray:
  """(x, y) of env ``i`` on the same grid mjlab uses for env origins."""
  rows = math.ceil(n / math.isqrt(n))
  cols = math.ceil(n / rows)
  ii, jj = divmod(i, cols)
  return np.array(
    [-(ii - (rows - 1) / 2) * spacing, (jj - (cols - 1) / 2) * spacing]
  )


class _SpreadNativeViewer(_OrigNativeViewer):
  """Native viewer that draws the other envs offset from the selected one.

  mjlab draws every env at its physical origin. This task has no per-env
  origin offset, so all envs overlap. Only the drawn geoms are shifted here;
  the simulation state is unchanged.
  """

  def _render_other_env_geoms(self, viewer, sim, sim_data) -> None:
    if self.vd is None:
      return
    assert self.mjm is not None and self.vopt is not None and self.pert is not None
    n = self.env.unwrapped.num_envs
    ref = _grid_xy(self.env_idx, n, _VISUAL_SPACING)
    for i in range(n):
      if i == self.env_idx:
        continue
      self._sync_env_state_to_mjdata(self.vd, sim_data, i)
      self._sync_model_fields(sim, i)
      mujoco.mj_forward(self.mjm, self.vd)
      dx, dy = _grid_xy(i, n, _VISUAL_SPACING) - ref
      self.vd.geom_xpos[:] += np.array([dx, dy, 0.0])
      mujoco.mjv_addGeoms(
        self.mjm, self.vd, self.vopt, self.pert, self.catmask, viewer.user_scn
      )
    self._sync_model_fields(sim, self.env_idx)


# --video-envs: how many envs the recorded video draws (None: mjlab's default, env 0 only).
_VIDEO_ENVS: int | None = None
# --video-zoom-out: frames over which the camera pulls back from one env to the grid (None: static).
_VIDEO_ZOOM: int | None = None


class _SpreadOffscreenRenderer(OffscreenRenderer):
  """mjlab's video renderer, drawing envs 0..n-1 shifted onto the viewer grid (as
  _SpreadNativeViewer does), with the camera aimed at the grid's middle and backed off to fit
  it. Only the drawn geoms move; the simulation state is unchanged."""

  def _video_env_ids(self, data) -> tuple[int, ...]:
    if self._env_ids is None:
      n = int(data.nworld)
      count = n if _VIDEO_ENVS is None else min(_VIDEO_ENVS, n)
      rows = math.ceil(count / math.isqrt(count))
      cols = math.ceil(count / rows)
      if _VIDEO_ZOOM is not None:
        # Start on the env in the middle of the grid, so the zoom out reveals the others all round.
        primary = min((rows // 2) * cols + cols // 2, count - 1)
      else:
        primary = max(0, min(int(self._cfg.env_idx), n - 1))
      self._env_ids = (primary, *(i for i in range(count) if i != primary))[:count]
      self._grid = (count, _grid_xy(primary, count, _VISUAL_SPACING))
      # Close: the scene's own camera on the primary env (drawn in place). Far: aimed at the
      # grid's middle and backed off to fit it.
      near_lookat = np.asarray(self._cfg.lookat, dtype=float)
      far_lookat = near_lookat.copy()
      far_lookat[:2] -= self._grid[1]
      self._shots = ((near_lookat, float(self._cfg.distance)),
                     (far_lookat, self._cfg.distance + 0.9 * max(rows, cols) * _VISUAL_SPACING))
      self._frame = 0
    return self._env_ids

  def _place_camera(self) -> None:
    """Static on the far shot, or (--video-zoom-out) eased from the near shot to the far one."""
    (near_at, near_d), (far_at, far_d) = self._shots
    if _VIDEO_ZOOM is None:
      s = 1.0
    else:
      t = min(self._frame / max(_VIDEO_ZOOM, 1), 1.0)
      s = t * t * (3.0 - 2.0 * t)                     # smoothstep: slow start and end
      self._frame += 1
    self._cam.lookat[:] = near_at + s * (far_at - near_at)
    # Interpolate the distance geometrically, so the pull-back feels even from close to far.
    self._cam.distance = near_d * (far_d / near_d) ** s

  def update(self, data, debug_vis_callback=None, camera=None) -> None:
    if _VIDEO_ENVS is None:
      return super().update(data, debug_vis_callback, camera)
    if self._renderer is None:
      raise ValueError("Renderer not initialized. Call 'initialize()' first.")
    if int(data.nworld) <= 0:
      return
    env_ids = self._video_env_ids(data)
    self._place_camera()
    count, ref = self._grid
    primary = env_ids[0]
    self._sync_model_fields(primary)
    self._sync_data_fields(data, primary)
    self._renderer.update_scene(self._data, camera=camera if camera is not None else self._cam,
                                scene_option=self._opt)
    if debug_vis_callback is not None:
      debug_vis_callback(MujocoNativeDebugVisualizer(self._renderer.scene, self._model, env_idx=primary))
    for env_id in env_ids[1:]:
      self._sync_model_fields(env_id)
      self._sync_data_fields(data, env_id)
      dx, dy = _grid_xy(env_id, count, _VISUAL_SPACING) - ref
      self._data.geom_xpos[:] += np.array([dx, dy, 0.0])
      mujoco.mjv_addGeoms(self._model, self._data, self._opt, self._pert, self._catmask, self._renderer.scene)
    self._sync_model_fields(primary)


def _install_spread_video() -> None:
  rl_env_mod.OffscreenRenderer = _SpreadOffscreenRenderer


def _exit_after_video() -> None:
  """With --video: stop once the video file is written (mjlab's play keeps stepping forever)."""
  import os

  from mjlab.utils.wrappers import video_recorder

  finish = video_recorder.VideoRecorder._finish_recording

  def _finish_then_exit(self) -> None:
    path = self.current_video_path      # finish() clears it
    finish(self)
    print(f"Saved the video to {path}; exiting (--keep-playing to continue).", flush=True)
    os._exit(0)

  video_recorder.VideoRecorder._finish_recording = _finish_then_exit


class _StatsNativeViewer(_SpreadNativeViewer):
  def reset_environment(self) -> None:
    if _LOGGER is not None:
      _LOGGER.on_reset()
    super().reset_environment()

  def _execute_step(self) -> bool:
    ok = super()._execute_step()
    if ok and _LOGGER is not None:
      _LOGGER.on_step(self.env.unwrapped, self._step_count)
    return ok


class _StatsViserViewer(_OrigViserViewer):
  def reset_environment(self) -> None:
    if _LOGGER is not None:
      _LOGGER.on_reset()
    super().reset_environment()

  def _execute_step(self) -> bool:
    ok = super()._execute_step()
    if ok and _LOGGER is not None:
      _LOGGER.on_step(self.env.unwrapped, self._step_count)
    return ok


def _install_stats_viewers() -> None:
  viewer_mod.NativeMujocoViewer = _StatsNativeViewer
  viewer_mod.ViserPlayViewer = _StatsViserViewer
  play_mod.NativeMujocoViewer = _StatsNativeViewer
  play_mod.ViserPlayViewer = _StatsViserViewer


def _disable_obs_normalization() -> None:
  """Make play build the policy without observation normalizers.

  Needed for checkpoints trained with ``--agent.actor.obs-normalization False``
  (and the matching critic flag), whose state_dict has no ``obs_normalizer`` keys.
  """
  orig_load_rl_cfg = play_mod.load_rl_cfg

  def _load_rl_cfg_no_obsnorm(task_id: str):
    cfg = orig_load_rl_cfg(task_id)
    return replace(
      cfg,
      actor=replace(cfg.actor, obs_normalization=False),
      critic=replace(cfg.critic, obs_normalization=False),
    )

  play_mod.load_rl_cfg = _load_rl_cfg_no_obsnorm


def main() -> None:
  global _LOGGER, _VISUAL_SPACING, _VIDEO_ENVS, _VIDEO_ZOOM

  parser = argparse.ArgumentParser(
    description=__doc__, add_help=False, formatter_class=argparse.RawDescriptionHelpFormatter,
    allow_abbrev=False,  # mjlab's --video must not be read as --video-envs
  )
  parser.add_argument("--skill", choices=("grasp", "release"), default="grasp")
  parser.add_argument("--scene", default=None, help="scene JSON (default: the skill's)")
  parser.add_argument("--task", default=None, help="task JSON (default: the skill's)")
  parser.add_argument("--action-space", choices=ACTION_SPACES, default=None)
  parser.add_argument(
    "--log-interval",
    type=float,
    default=0.5,
    help="seconds between |qvel| log lines (default: 0.5)",
  )
  parser.add_argument(
    "--log-env",
    type=int,
    default=0,
    help="which parallel env index to log (default: 0)",
  )
  parser.add_argument(
    "--visual-spacing",
    type=float,
    default=1.5,
    help="metres between envs drawn around the selected one, in the native viewer and the "
    "--video-envs video (does not change the simulation; default: 1.5)",
  )
  parser.add_argument(
    "--video-envs",
    type=int,
    default=None,
    help="with --video True: draw this many envs in the video, spread on the grid "
    "(default: env 0 only); --num-envs must be at least this",
  )
  parser.add_argument(
    "--video-zoom-out",
    type=int,
    default=None,
    help="with --video-envs: start close on the middle env and pull back to the whole grid over "
    "this many frames (eased; default: a static view of the grid)",
  )
  parser.add_argument(
    "--keep-playing",
    action="store_true",
    help="with --video: keep running after the video is written (default: exit then)",
  )
  parser.add_argument(
    "--no-obs-normalization",
    action="store_true",
    help="load a checkpoint trained with observation normalization disabled",
  )
  ours, rest = parser.parse_known_args()
  if "-h" in rest or "--help" in rest:
    parser.print_help()
    print("\nmjlab PlayConfig flags:\n")

  release = ours.skill == "release"
  ours.scene = ours.scene or str(release_env_cfg.DEFAULT_SCENE if release else DEFAULT_SCENE)
  ours.task = ours.task or str(release_env_cfg.DEFAULT_TASK if release else DEFAULT_TASK)
  _VISUAL_SPACING = ours.visual_spacing
  if ours.video_envs is not None:
    if ours.video_envs < 1:
      raise SystemExit("--video-envs must be at least 1")
    _VIDEO_ENVS = ours.video_envs
    _install_spread_video()
  if not ours.keep_playing:
    _exit_after_video()
  if ours.video_zoom_out is not None:
    if ours.video_envs is None:
      raise SystemExit("--video-zoom-out needs --video-envs")
    _VIDEO_ZOOM = ours.video_zoom_out
  scene_cfg = load_scene_config(ours.scene)
  emb = get_embodiment(scene_cfg.robot.embodiment)
  _LOGGER = _JointVelStatsLogger(
    arm_joint_names=emb.arm_joint_names,
    gripper_joint_names=emb.gripper_joint_names,
    log_interval_s=ours.log_interval,
    env_index=ours.log_env,
  )
  _install_stats_viewers()
  if ours.no_obs_normalization:
    _disable_obs_normalization()

  if release:
    from tabletop_sim.tasks.release import register_release_task

    task_id = register_release_task(ours.scene, ours.task, ours.action_space)
  else:
    task_id = register_play_task(ours.scene, ours.task, ours.action_space)
  args = tyro.cli(PlayConfig, args=rest, prog=sys.argv[0], config=mjlab.TYRO_FLAGS)
  print(
    f"[joint_vel] logging arm ({len(emb.arm_joint_names)} joints) and "
    f"gripper ({len(emb.gripper_joint_names)} joints); interval={ours.log_interval}s"
  )
  run_play(task_id, args)


if __name__ == "__main__":
  main()
