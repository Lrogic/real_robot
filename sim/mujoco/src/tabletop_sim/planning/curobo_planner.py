"""The motion planner on cuRobo V2 (needs CUDA; ``docs/grasp_planning.md`` has the installation).

One ``BatchMotionPlanner`` with ``multi_env`` serves every problem: it solves ``batch_size``
problems at a time, each with its own collision world and its own finger and held-object spheres.
Problems it does not solve are gathered into new batches for the next attempt.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from tabletop_sim.planning.config import PlannerConfig
from tabletop_sim.planning.planner import IK, OK, PATH, MotionPlanner
from tabletop_sim.planning.robot_model import FINGER_LINKS, HELD_LINK, TCP_LINK, pose_error
from tabletop_sim.scene.config import SceneConfig
from tabletop_sim.scene.validation import pose_matrix

INSTALL_HINT = (
  "cuRobo V2 is not usable here: {error}. It needs an NVIDIA GPU and an installation "
  "(docs/grasp_planning.md, 'Installing cuRobo'); check it with scripts/check_planner.py"
)


class CuroboPlanner(MotionPlanner):
  def __init__(self, scene: SceneConfig, cfg: PlannerConfig, device: str):
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
      raise RuntimeError(INSTALL_HINT.format(error=f"no CUDA device (asked for {device!r})"))
    try:
      from curobo.batch_motion_planner import BatchMotionPlanner, MotionPlannerCfg
      from curobo.logging import setup_logger
      from curobo.types import DeviceCfg
    except ImportError as error:
      raise RuntimeError(INSTALL_HINT.format(error=error)) from error
    super().__init__(scene, cfg, device)
    setup_logger("error")  # It warns for every mesh that is already on the GPU.
    self._device_cfg = DeviceCfg(device=torch.device(device), dtype=torch.float32)
    boxes = sum(p.box is not None for parts in self.parts.values() for p in parts)
    meshes = sum(p.box is None for parts in self.parts.values() for p in parts)
    if scene.ground_altitude is not None:
      boxes += 1
    b = cfg.batch_size
    lanes = 2 ** math.ceil(math.log2(b * cfg.trajopt_seeds))
    with tempfile.TemporaryDirectory() as folder:
      robot = self.robot.curobo_config(cfg, len(self._held_spheres), Path(folder) / f"{self.emb.name}.urdf")
      config = MotionPlannerCfg.create(
        robot=robot,
        # A scaled box becomes a box again, so the manipulated object needs no extra room.
        collision_cache={"cuboid": max(boxes, 1), "mesh": max(meshes, 1)},
        device_cfg=self._device_cfg,
        num_ik_seeds=cfg.ik_seeds,
        num_trajopt_seeds=cfg.trajopt_seeds,
        position_tolerance=cfg.position_tolerance_m,
        orientation_tolerance=math.radians(cfg.rotation_tolerance_deg),
        max_batch_size=b,
        multi_env=True,
        interpolation_dt=cfg.interpolation_dt_s,
        graph_planner_algorithm="rrt",  # The PRM shares one world between the problems.
        rrt_planner_config={"max_batched_lanes": max(lanes, 128)},
        enable_inverse_dynamics=False,  # The generated URDF has no inertias.
      )
      # cuRobo has no option for the longest motion (16 s by default) here, and reserves 1024 steps.
      trajopt = config.trajopt_solver_config
      trajopt.maximum_trajectory_dt = cfg.max_motion_s / (trajopt.native_horizon - 1)
      trajopt.interpolation_buffer_size = trajopt.minimum_interpolation_buffer_size
      self._planner = BatchMotionPlanner(config)
    self._params = self._planner.kinematics.config.kinematics_config
    for solver in (self._planner.ik_solver, self._planner.graph_planner):
      spheres = solver.kinematics.config.kinematics_config.link_spheres
      if spheres.data_ptr() != self._params.link_spheres.data_ptr() or len(spheres) < b:
        # Held objects would be written to only one of them.
        raise RuntimeError("cuRobo's solvers do not share one set of robot spheres per problem")
    names = list(self._planner.joint_names)
    if sorted(names) != sorted(self.robot.joint_names):
      raise RuntimeError(f"cuRobo plans joints {names}, the arm has {self.robot.joint_names}")
    self._to_curobo = [self.robot.joint_names.index(n) for n in names]
    self._from_curobo = [names.index(n) for n in self.robot.joint_names]
    self._names = names
    arm = [n for n in self.robot.link_names[1:] if n in self.robot.spheres]
    self._sphere_ids = {n: self._params.get_sphere_index_from_link_name(n) for n in (*arm, *FINGER_LINKS, HELD_LINK)}
    # One tensor in all solvers, or one each; either way read again at every check.
    solvers = (self._planner, self._planner.ik_solver, self._planner.trajopt_solver, self._planner.graph_planner)
    paddings = {p.data_ptr(): p for s in solvers for p in [s.kinematics.config.self_collision_config.sphere_padding]}
    self._paddings = [(p, p.clone()) for p in paddings.values()]
    """What cuRobo adds to each sphere against the arm itself: (in use, without a margin)."""
    self._meshes: dict[tuple[str, int, float], np.ndarray] = {}
    self.seconds = {"world": 0.0, "ik": 0.0, "plan": 0.0}
    """Time spent, for the throughput report."""
    self.problems = {"ik": 0, "plan": 0}
    self._warm_up()

  def close(self) -> None:
    self._planner.destroy()

  def _warm_up(self) -> None:
    from curobo.scene import Cuboid, Scene

    far = Scene(cuboid=[Cuboid(name="warmup", pose=[0, 0, -5.0, 1, 0, 0, 0], dims=[0.1, 0.1, 0.1])])
    for lane in range(self.cfg.batch_size):
      self._planner.update_world(far, env_idx=lane)
    self._planner.warmup(enable_graph=True, num_warmup_iterations=2)

  # Loading problems into cuRobo's lanes.

  def _obstacles_of(self, i: int, poses: dict[str, np.ndarray], scale: float):
    from curobo.scene import Cuboid, Mesh, Scene

    cuboids, meshes = [], []
    for name in self._obstacles:
      T = pose_matrix(tuple(poses[name][i]))
      size = scale if name == self.object_name else 1.0
      for k, part in enumerate(self.parts[name]):
        if part.box is not None:
          G, half = part.box
          at = T @ np.block([[G[:3, :3], size * G[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])
          cuboids.append(Cuboid(name=f"{name}/{k}", pose=pose_list(at), dims=(2 * size * half).tolist()))
          continue
        # cuRobo keeps meshes on the GPU by name, so every size needs a name of its own.
        key = (name, k, round(size, 6))
        if key not in self._meshes:
          self._meshes[key] = (part.vertices * size).astype(np.float32)
        meshes.append(
          Mesh(name=f"{name}/{k}@{size:.6f}", pose=pose_list(T), vertices=self._meshes[key], faces=part.faces)
        )
    if self.scene.ground_altitude is not None:
      base = np.linalg.inv(pose_matrix(self.scene.robot.base_pose))
      ground = np.eye(4)
      ground[2, 3] = self.scene.ground_altitude - 0.05
      cuboids.append(Cuboid(name="ground", pose=pose_list(base @ ground), dims=[4.0, 4.0, 0.1]))
    return Scene(cuboid=cuboids, mesh=meshes)

  def _load(self, ids: torch.Tensor, start: torch.Tensor | None) -> None:
    """Problem ``ids[k]``'s world and gripper into lane k."""
    assert self.world is not None
    t0 = time.perf_counter()
    poses = {n: self.world.object_poses[n][ids].double().cpu().numpy() for n in self._obstacles}
    scales = self.world.scale[ids].tolist()
    for lane, scale in enumerate(scales):
      self._planner.update_world(self._obstacles_of(lane, poses, scale), env_idx=lane)
    spheres = self.gripper_spheres(ids, start)
    lanes = torch.arange(len(ids), device=self.device)[:, None]
    for name in FINGER_LINKS:
      self._params.link_spheres[lanes, self._sphere_ids[name]] = spheres[name]
    always = self.cfg.collision_margin_m
    for name, s in self.arm_spheres(ids, start, always).items():
      self._params.link_spheres[lanes, self._sphere_ids[name], 3] = s[..., 3]
    # The margin is a distance from the scene: take it out again where the arm is checked against itself.
    for used, plain in self._paddings:
      used.copy_(plain)
      for name, k in self._sphere_ids.items():
        used[k] -= self.margin if name in (*FINGER_LINKS, HELD_LINK) else max(self.margin - always, 0.0)
    held = spheres.get("held")
    if held is None:
      self._params.link_spheres[:, self._sphere_ids[HELD_LINK], 3] = -100.0
    else:
      self._params.link_spheres[lanes, self._sphere_ids[HELD_LINK]] = held
    self.seconds["world"] += time.perf_counter() - t0

  def _batch(self, start: torch.Tensor, tcp_pose: torch.Tensor):
    """cuRobo's inputs, filled up to the batch size with a trivial problem."""
    from curobo.types import GoalToolPose, JointState, Pose

    extra = self.cfg.batch_size - len(start)
    ready = self.ready.expand(extra, -1)
    start = torch.cat((start, ready))[:, self._to_curobo].contiguous()
    pose = torch.cat((tcp_pose, self.robot.tcp_pose(ready))).float()
    goal = GoalToolPose.from_poses(
      {TCP_LINK: Pose(position=pose[:, :3].contiguous(), quaternion=pose[:, 3:].contiguous())},
      ordered_tool_frames=list(self._planner.tool_frames),
    )
    return JointState.from_position(start, joint_names=self._names), goal

  # The solver.

  def _solve_ik(self, ids, tcp_pose, seed):
    self._load(ids, None)
    state, goal = self._batch(seed, tcp_pose)
    torch.cuda.synchronize(self.device)  # Else the GPU's work is counted where it is waited for.
    t0 = time.perf_counter()
    result = self._planner.ik_solver.solve_pose(goal, current_state=state, return_seeds=1)
    n, dof = len(ids), len(self._names)
    success = result.success.reshape(self.cfg.batch_size, -1)[:n, 0].bool().clone()
    joints = result.solution.reshape(self.cfg.batch_size, -1, dof)[:n, 0][:, self._from_curobo].clone()
    torch.cuda.synchronize(self.device)
    self.seconds["ik"] += time.perf_counter() - t0
    self.problems["ik"] += n
    return success, joints

  def _plan_all(self, start, tcp_pose, todo):
    n, dof = len(start), len(self._names)
    success = torch.zeros(n, dtype=torch.bool, device=self.device)
    steps = torch.ones(n, dtype=torch.long, device=self.device)
    reason = np.full(n, OK, dtype=object)
    solved: dict[int, torch.Tensor] = {}
    pending = todo.nonzero().squeeze(-1)
    self.problems["plan"] += len(pending)
    chunks = max(1, math.ceil(len(pending) / self.cfg.batch_size))
    began = time.perf_counter()
    for attempt in range(self.cfg.max_attempts):
      left = []
      for ids in self._chunks(pending):
        self._load(ids, start[ids])
        state, goal = self._batch(start[ids], tcp_pose[ids])
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        # Straight joint-space seeds first; the graph search is for what they do not solve.
        result = self._planner.plan_pose(goal, state, max_attempts=1, enable_graph_attempt=0 if attempt else 1)
        found = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        if result is not None:
          b = self.cfg.batch_size
          ok = result.success.reshape(b, -1)
          best = ok.float().argmax(-1)
          rows = torch.arange(b, device=self.device)
          path = result.interpolated_trajectory.position
          path = path.reshape(b, -1, path.shape[-2], dof)[rows, best][:, :, self._from_curobo]
          last = result.interpolated_last_tstep.reshape(b, -1)[rows, best].long().clamp(2, path.shape[1])
          end = path[rows, last - 1]
          # Checked with the simulation's own kinematics.
          e = pose_error(self.robot.tcp_pose(end[: len(ids)]), tcp_pose[ids])
          arrived = (e[:, :3].norm(dim=-1) < 2 * self.cfg.position_tolerance_m + 1e-4) & (
            e[:, 3:].norm(dim=-1) < 2 * math.radians(self.cfg.rotation_tolerance_deg)
          )
          found = ok[rows, best][: len(ids)].bool() & arrived
          for k in found.nonzero().squeeze(-1).tolist():
            solved[int(ids[k])] = path[k, : int(last[k])].clone()
          steps[ids[found]] = last[: len(ids)][found]
        success[ids[found]] = True
        left.append(ids[~found])
        self.seconds["plan"] += time.perf_counter() - t0
      pending = torch.cat(left) if left else pending[:0]
      if len(pending) == 0 or (time.perf_counter() - began) / chunks > self.cfg.timeout_s:
        break
    if len(pending):
      # Was the goal itself out of reach, or only the way to it?
      reachable = torch.zeros(n, dtype=torch.bool, device=self.device)
      for ids in self._chunks(pending):
        reachable[ids] = self._solve_ik(ids, tcp_pose[ids], start[ids])[0]
      for i in pending.tolist():
        reason[i] = PATH if reachable[i] else IK
    return success, reason, solved, steps


def pose_list(T: np.ndarray) -> list[float]:
  from tabletop_sim.planning.robot_model import _pose

  return [float(v) for v in _pose(T)]
