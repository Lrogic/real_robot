"""The physical simulation planned motions run in: the grasp training env of a scene and grasp task
(same robot, controller, contact model and randomization), with the scene's reference objects and
sensors for contacts that should not happen. Nothing in it is attached or teleported once an
attempt has begun.

An attempt starts from a row of a :class:`Trials` table: object poses, physics and the error of the
perceived object pose, drawn once and then shared by every grasp candidate that is tested on it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import nan_detection
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from tabletop_sim.embodiments import get_embodiment
from tabletop_sim.planning.planner import World
from tabletop_sim.planning.robot_model import compose, invert, robot_model
from tabletop_sim.scene.config import (
  ConfigError,
  DomainRandomizationConfig,
  FrictionRandomizationConfig,
  SceneConfig,
  TaskConfig,
)
from tabletop_sim.scene.release_config import ReleaseDomainRandomizationConfig
from tabletop_sim.tasks.common import env_cfg as common_cfg
from tabletop_sim.tasks.common.mdp import curriculum, object_size, physics_state, task_state
from tabletop_sim.tasks.common.mdp.symmetry import goal_in_world, grasp_in_world
from tabletop_sim.tasks.common.mdp.perception import clipped_gaussian, perturb_pose
from tabletop_sim.tasks.grasp.env_cfg import COMMAND_NAME, make_grasp_env_cfg_from_configs

_START_ATTR = "_planning_start"
ROBOT_CONTACT, OBJECT_CONTACT = "planning_robot", "planning_object"
PERCEPTION_DRAWS = 3
"""Per-step noise draws of an attempt: at the grasp, the lift and the transport."""


def _place_start(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Reset event: the objects at their row's poses (after the training env's own placement)."""
  start = getattr(env, _START_ATTR, None)
  if start is None:
    return
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(torch.long)
  for name, pose in start.object_poses.items():
    state = torch.zeros(len(ids), 13, device=env.device)
    state[:, :7] = pose[ids]
    state[:, :3] += env.scene.env_origins[ids]
    entity = env.scene[name]
    if entity.is_fixed_base:
      entity.write_mocap_pose_to_sim(state[:, :7], env_ids=ids)
    else:
      entity.write_root_state_to_sim(state, env_ids=ids)


def _start_physics(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
  start = getattr(env, _START_ATTR)
  return {k: v[env_ids] for k, v in start.physics.items()}


class _SetArmPhysics(physics_state.RestoreArmPhysics):
  def __call__(self, env, env_ids, source) -> None:
    if getattr(env, _START_ATTR, None) is not None:
      super().__call__(env, env_ids, source)


class _SetPairFriction(physics_state.RestorePairFriction):
  def __call__(self, env, env_ids, source, object_name) -> None:
    if getattr(env, _START_ATTR, None) is not None:
      super().__call__(env, env_ids, source, object_name)


@dataclass
class Trials:
  """Starting conditions, one per row. Poses are relative to the env origin (world axes)."""

  object_poses: dict[str, torch.Tensor]
  """``(M, 7)`` per scene object, the static ones included."""
  scale: torch.Tensor
  """``(M,)`` size factor of the manipulated object."""
  physics: dict[str, torch.Tensor]
  """Multipliers, by ``physics_state.KEYS``."""
  bias: torch.Tensor
  """``(M, 6)`` persistent error of the perceived object pose: translation (m), rotation vector
  (rad), robot base axes."""
  step_noise: torch.Tensor
  """``(M, PERCEPTION_DRAWS, 6)``."""

  def __len__(self) -> int:
    return len(self.scale)

  def __getitem__(self, rows: torch.Tensor) -> Trials:
    return Trials(
      {k: v[rows] for k, v in self.object_poses.items()},
      self.scale[rows],
      {k: v[rows] for k, v in self.physics.items()},
      self.bias[rows],
      self.step_noise[rows],
    )

  def state_dict(self) -> dict[str, torch.Tensor]:
    out = {"scale": self.scale, "bias": self.bias, "step_noise": self.step_noise}
    out |= {f"pose/{k}": v for k, v in self.object_poses.items()}
    return {k: v.cpu() for k, v in (out | {f"physics/{k}": v for k, v in self.physics.items()}).items()}

  @classmethod
  def from_state_dict(cls, data: dict[str, torch.Tensor], device: str) -> Trials:
    data = {k: v.to(device) for k, v in data.items()}
    named = lambda prefix: {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}  # noqa: E731
    return cls(named("pose/"), data["scale"], named("physics/"), data["bias"], data["step_noise"])

  @classmethod
  def cat(cls, parts: list[Trials]) -> Trials:
    return cls(
      {k: torch.cat([p.object_poses[k] for p in parts]) for k in parts[0].object_poses},
      torch.cat([p.scale for p in parts]),
      {k: torch.cat([p.physics[k] for p in parts]) for k in parts[0].physics},
      torch.cat([p.bias for p in parts]),
      torch.cat([p.step_noise for p in parts]),
    )


def release_physics(task: TaskConfig, dr: ReleaseDomainRandomizationConfig) -> TaskConfig:
  """The grasp task with the physics ranges and size variants of a release task."""
  friction = FrictionRandomizationConfig(
    **{f: getattr(dr.friction, f) for f in FrictionRandomizationConfig.__dataclass_fields__}
  )
  own: DomainRandomizationConfig = task.domain_randomization
  sizes = replace(own.object_size_variants, enabled=dr.object_size_variants.enabled, scales=dr.object_size_variants.scales)
  return replace(
    task,
    domain_randomization=replace(
      own,
      stiffness_damping_enabled=dr.stiffness_damping_enabled,
      stiffness_scale_range=dr.stiffness_scale_range,
      damping_scale_range=dr.damping_scale_range,
      joint_friction=dr.joint_friction,
      friction=friction,
      object_size_variants=sizes,
    ),
  )


class PlanningSim:
  """``randomize``: with the task's size variants (each env keeps one) and physics ranges; else
  every env has the nominal object and physics. ``difficulty`` scales the noise and the ranges."""

  def __init__(
    self,
    scene: SceneConfig,
    task: TaskConfig,
    num_envs: int,
    device: str,
    seed: int,
    randomize: bool = True,
    difficulty: float = 1.0,
  ):
    self.scene, self.device, self.num_envs = scene, device, num_envs
    # A target file may not exist yet, and rewards are not used here.
    task = replace(task, grasp_compatibility=replace(task.grasp_compatibility, enabled=False))
    sizes = task.domain_randomization.object_size_variants
    if not randomize:
      sizes = replace(sizes, enabled=False)
    elif sizes.enabled and num_envs < len(sizes.scales):
      # Too few envs for every size (debug runs): an even choice of them.
      keep = torch.linspace(0, len(sizes.scales) - 1, num_envs).round().long().tolist()
      sizes = replace(sizes, scales=tuple(sorted({sizes.scales[k] for k in keep})))
    task = replace(task, domain_randomization=replace(task.domain_randomization, object_size_variants=sizes))
    self.task, self.randomize, self.difficulty = task, randomize, difficulty
    self.emb = get_embodiment(scene.robot.embodiment)
    self.robot = robot_model(self.emb)
    self.object_name = scene.manipulated_object
    self.reference_names = scene.reference.members if scene.reference is not None else ()

    cfg = make_grasp_env_cfg_from_configs(scene, task, num_envs=num_envs)
    cfg.seed = seed
    cfg.auto_reset = False
    cfg.episode_length_s = 1.0e6
    cfg.rewards, cfg.metrics, cfg.curriculum = {}, {}, {}
    cfg.terminations = {"nan_detection": TerminationTermCfg(func=nan_detection)}
    cfg.events["planning_place"] = EventTermCfg(func=_place_start, mode="reset")
    cfg.events["planning_arm_physics"] = EventTermCfg(
      func=_SetArmPhysics, mode="reset", params={"source": _start_physics}
    )
    if task.domain_randomization.friction.enabled:
      cfg.events["planning_pair_friction"] = EventTermCfg(
        func=_SetPairFriction, mode="reset", params={"source": _start_physics, "object_name": self.object_name}
      )
    support = scene.support_surface.object if scene.support_surface is not None else None
    self._watched = [n for n in (support, *scene.touchable_reference) if n is not None]
    decimation = task.timing.decimation
    cfg.scene.sensors = (
      *cfg.scene.sensors,
      *(common_cfg.robot_contact_sensor(f"{ROBOT_CONTACT}_{n}", self.emb, n, decimation) for n in self._watched),
      *(
        ContactSensorCfg(
          name=f"{OBJECT_CONTACT}_{n}",
          primary=ContactMatch(mode="body", pattern=self.object_name, entity=self.object_name),
          secondary=ContactMatch(mode="body", pattern=n, entity=n),
          fields=("found", "force"),
          reduce="netforce",
          history_length=decimation,
        )
        for n in self._watched
      ),
    )
    self.support_name = support
    self.env = ManagerBasedRlEnv(cfg, device=device)
    ent = common_cfg.Entities(self.emb, self.object_name)
    self._tcp, self._arm, self._gripper = ent.tcp(), ent.arm(), ent.gripper()
    self._grasp_params = ent.grasp_params(task)
    for c in (self._tcp, self._arm, self._gripper, self._grasp_params["finger_cfg"], self._grasp_params["gripper_cfg"]):
      c.resolve(self.env.scene)
    self._set_difficulty(difficulty)
    self.scale = object_size.assigned_scale(self.env, self.object_name)
    """``(num_envs,)`` size factor each env has for good."""
    self.base = torch.tensor(scene.robot.base_pose, dtype=torch.float, device=device)
    """Robot base pose relative to the env origin."""
    self.step_dt = self.env.step_dt

  def close(self) -> None:
    self.env.close()

  def _set_difficulty(self, d: float) -> None:
    curriculum.get_curriculum_state(self.env).episode_difficulty.fill_(d)

  # Trials.

  def _noise(self, source: str, shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    src = common_cfg.pose_noise(getattr(self.task.domain_randomization.object_pose_noise, source))
    z = torch.randn((*shape, 6), generator=generator).to(self.device)
    if not src.enabled:
      return z * 0.0
    d = self.difficulty
    std = lambda v: d * torch.tensor(v, dtype=torch.float, device=self.device)  # noqa: E731
    return torch.cat(
      (
        clipped_gaussian(z[..., :3], std(src.translation_std), src.translation_clip_sigma),
        clipped_gaussian(z[..., 3:], std(src.rotation_std), src.rotation_clip_sigma),
      ),
      -1,
    )

  def idle_trials(self) -> Trials:
    """Something to put in envs that have no attempt to run."""
    trials = self.nominal_trials(self.num_envs)
    trials.scale = self.scale.clone()
    return trials

  def nominal_trials(self, count: int) -> Trials:
    """Every object at its nominal pose, seen without error, nominal physics and size."""
    ones = physics_state.capture(self.env, self.object_name)
    return Trials(
      {o.name: torch.tensor(o.nominal_pose, dtype=torch.float, device=self.device).repeat(count, 1) for o in self.scene.objects},
      torch.ones(count, device=self.device),
      {k: torch.ones(count, *v.shape[1:], device=self.device) for k, v in ones.items()},
      torch.zeros(count, 6, device=self.device),
      torch.zeros(count, PERCEPTION_DRAWS, 6, device=self.device),
    )

  def sample_trials(self, count: int, seed: int, poses: bool, perception: bool) -> Trials:
    """``count`` starts reproducible from ``seed``. ``poses``: the object placement of the training
    env's own reset events, and with ``randomize`` its physics and sizes. ``perception``: the grasp
    task's pose noise."""
    generator = torch.Generator().manual_seed(seed)
    if poses:
      parts, have = [], 0
      while have < count:
        self.free_reset(seed + len(parts))
        parts.append(self._capture())
        have += self.num_envs
      trials = Trials.cat(parts)
      # Rows of one reset are ordered by env: shuffle, so that any part of them has every size.
      trials = trials[torch.randperm(len(trials), generator=generator)[:count].to(self.device)]
      if not self.randomize:
        trials.physics = {k: torch.ones_like(v) for k, v in trials.physics.items()}
    else:
      trials = self.nominal_trials(count)
    if perception:
      trials.bias = self._noise("persistent_bias", (count,), generator)
      trials.step_noise = self._noise("per_step", (count, PERCEPTION_DRAWS), generator)
    return trials

  def _capture(self) -> Trials:
    n = self.num_envs
    zeros = torch.zeros(n, 6, device=self.device)
    return Trials(
      {o.name: self.entity_pose(o.name) for o in self.scene.objects},
      self.scale.clone(),
      physics_state.capture(self.env, self.object_name),
      zeros,
      torch.zeros(n, PERCEPTION_DRAWS, 6, device=self.device),
    )

  def start(self, trials: Trials) -> None:
    """Begin an attempt in every env, the robot at its ready pose. Row k of ``trials`` goes to env
    k and must have that env's object size."""
    if len(trials) != self.num_envs:
      raise ValueError(f"{len(trials)} starts for {self.num_envs} envs")
    if not torch.allclose(trials.scale, self.scale, atol=1e-5):
      raise ValueError("a start was given to an env whose object has another size")
    self.trials = trials
    setattr(self.env, _START_ATTR, trials)
    # The multipliers are already scaled by the difficulty they were drawn at.
    self._set_difficulty(1.0)
    self.env.reset()

  def free_reset(self, seed: int) -> None:
    """A reset drawn by the training env's own events instead of a trial."""
    setattr(self.env, _START_ATTR, None)
    self._set_difficulty(self.difficulty)
    self.env.reset(seed=seed)

  # State. Call refresh() after stepping: derived quantities lag one physics step.

  def refresh(self) -> None:
    self.env.sim.forward()

  def entity_pose(self, name: str) -> torch.Tensor:
    """``(N, 7)`` relative to the env origin."""
    pose = self.env.scene[name].data.root_link_pose_w.clone()
    pose[:, :3] -= self.env.scene.env_origins
    return pose

  def to_base(self, pose: torch.Tensor) -> torch.Tensor:
    return compose(invert(self.base), pose)

  @property
  def object_pose(self) -> torch.Tensor:
    """In the robot base frame, as every pose the planner sees."""
    return self.to_base(self.entity_pose(self.object_name))

  @property
  def tcp_pose(self) -> torch.Tensor:
    pos, quat = task_state.tcp_pose_w(self.env, self._tcp)
    return self.to_base(torch.cat((pos - self.env.scene.env_origins, quat), -1))

  @property
  def arm_joints(self) -> torch.Tensor:
    return self.env.scene["robot"].data.joint_pos[:, self._arm.joint_ids].clone()

  @property
  def carriage(self) -> torch.Tensor:
    """Mean position of the two gripper carriages: half the finger gap (m)."""
    return self.env.scene["robot"].data.joint_pos[:, self._gripper.joint_ids].mean(-1)

  @property
  def lift_goal(self) -> torch.Tensor:
    """``(N, 3)`` where the grasp task wants the object, in the base frame."""
    goal = self.env.command_manager.get_term(COMMAND_NAME).target_pos - self.env.scene.env_origins
    pose = torch.cat((goal, torch.tensor([1.0, 0, 0, 0], device=self.device).expand(len(goal), 4)), -1)
    return self.to_base(pose)[:, :3]

  @property
  def grasped(self) -> torch.Tensor:
    """The grasp task's own grasp detection."""
    return task_state.is_grasped(self.env, **self._grasp_params)

  @property
  def finite(self) -> torch.Tensor:
    data = self.env.sim.data
    return torch.isfinite(data.qpos).all(-1) & torch.isfinite(data.qvel).all(-1)

  def perceived(self, true_pose: torch.Tensor, draw: int) -> torch.Tensor:
    """The object pose (base frame) a perception with the trial's errors reports."""
    b, s = self.trials.bias, self.trials.step_noise[:, draw]
    base = torch.zeros(len(b), 4, device=self.device)
    base[:, 0] = 1.0  # The errors are along the base axes, and so are the poses here.
    pos, quat = perturb_pose(true_pose[:, :3], true_pose[:, 3:], base, (b[:, :3], s[:, :3]), (b[:, 3:], s[:, 3:]))
    return torch.cat((pos, quat), -1)

  @property
  def reference_pose(self) -> torch.Tensor:
    """``(N, 7)`` frame of the reference object or group, relative to the env origin."""
    ref = self.scene.reference
    assert ref is not None
    first = ref.members[0]
    fixed = lambda pose: torch.tensor(pose, dtype=torch.float, device=self.device).expand(self.num_envs, 7)  # noqa: E731
    member_in_frame = compose(invert(fixed(ref.nominal_pose)), fixed(self.scene.object(first).nominal_pose))
    return compose(self.entity_pose(first), invert(member_in_frame))

  def goal_pose(self, nominal_goal: tuple[float, ...] | torch.Tensor) -> torch.Tensor:
    """``(N, 7)`` object pose (base frame) of a goal given in the reference object's frame, at the
    reference's present pose and after its symmetry adjustment."""
    ref = self.scene.reference
    assert ref is not None
    pose = self.reference_pose
    goal = torch.as_tensor(nominal_goal, dtype=torch.float, device=self.device).expand(self.num_envs, 7)
    nominal = torch.tensor(ref.nominal_pose[3:], dtype=torch.float, device=self.device).expand(self.num_envs, 4)
    pos, quat = goal_in_world(pose[:, :3], pose[:, 3:], nominal, ref.symmetry, goal[:, :3], goal[:, 3:])
    return self.to_base(torch.cat((pos, quat), -1))

  def grasp_pose(self, object_pose: torch.Tensor, grasp: torch.Tensor) -> torch.Tensor:
    """``(N, 7)`` TCP pose (base frame) of object-relative grasps ``(N, 7)`` on an object at
    ``object_pose`` (base frame), after its symmetry adjustment and at each env's size."""
    obj = self.scene.manipulated
    nominal = torch.tensor(obj.nominal_pose, dtype=torch.float, device=self.device).expand(self.num_envs, 7)
    pos, quat = grasp_in_world(
      object_pose[:, :3], object_pose[:, 3:], self.to_base(nominal)[:, 3:], obj.symmetry, grasp[:, :3], grasp[:, 3:],
      self.scale,
    )
    return torch.cat((pos, quat), -1)

  def world(self, object_pose: torch.Tensor, carriage: torch.Tensor) -> World:
    """The planner's world: the manipulated object where it is thought to be, everything else where
    it is."""
    poses = {o.name: self.to_base(self.entity_pose(o.name)) for o in self.scene.objects}
    poses[self.object_name] = object_pose
    return World(poses, self.scale, carriage)

  # Contacts.

  def _peak_force(self, sensor: str) -> torch.Tensor:
    history = self.env.scene[sensor].data.force_history
    return torch.linalg.norm(history, dim=-1).flatten(1).amax(1)

  def robot_contact(self, names: tuple[str, ...] | None = None) -> torch.Tensor:
    """``(N,)`` largest force (N) of the last control step between the moving robot and the support
    surface or the reference objects. A marker among ``names`` cannot be touched."""
    names = tuple(n for n in self._watched if names is None or n in names)
    if not names:
      return torch.zeros(self.num_envs, device=self.device)
    return torch.stack([self._peak_force(f"{ROBOT_CONTACT}_{n}") for n in names]).amax(0)

  def object_contact(self, names: tuple[str, ...]) -> torch.Tensor:
    """The same for the manipulated object and ``names`` of those."""
    names = tuple(n for n in self._watched if n in names)
    if not names:
      return torch.zeros(self.num_envs, device=self.device)
    return torch.stack([self._peak_force(f"{OBJECT_CONTACT}_{n}") for n in names]).amax(0)


def check_reference(scene: SceneConfig) -> None:
  if scene.reference is None:
    raise ConfigError("the scene needs a reference_object: transport goals are relative to it")


__all__ = ["PlanningSim", "Trials", "check_reference", "release_physics"]
