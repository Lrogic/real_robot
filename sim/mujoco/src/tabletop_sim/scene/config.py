"""Scene and grasp task configuration files (YAML; older JSON files still load) and their
validation.

The scene is the single source of truth for the physical setup, and the same file serves
grasp planning, grasp training, release start generation and release training::

  scene_name: str
  robot: {embodiment: str, action_space: str, base_pose: [x, y, z, qw, qx, qy, qz]}
  camera: {render_eye: [x, y, z], render_target: [x, y, z]}      # optional
  ground_altitude: float | null                                   # optional
  support_surface: {object: str} | {height: float}               # optional
  manipulated_object: str
  reference_object: str           # optional: an object or an object group; goals are relative to it
  object_groups: [ObjectGroupConfig, ...]   # optional: objects that share one frame and move together
  objects: [ObjectConfig, ...]

Poses are ``[x, y, z, qw, qx, qy, qz]`` in the world frame, units m. An object's nominal pose
is its first ``initial_poses`` entry; ``pose_randomization`` moves it around that at every
reset. An object with several ``initial_poses`` instead starts at one drawn uniformly.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

import yaml

Pose = tuple[float, float, float, float, float, float, float]
Primitive = Literal["box", "sphere", "cylinder", "capsule", "mesh"]
PRIMITIVES = ("box", "sphere", "cylinder", "capsule", "mesh")

ACTION_SPACES = (
  "ee_delta_pose_binary_gripper",
  "delta_joint_abs_gripper",
  "ee_delta_pose_delta_gripper",
  "delta_joint_delta_gripper",
)
RESERVED_ENTITY_NAMES = ("robot", "ground", "terrain")
SYMMETRIES = ("none", "box", "spin_z")
"""Object symmetries, about the object's own axes: ``box`` the 180 deg turns about x, y and z,
``spin_z`` any turn about z."""


class ConfigError(ValueError):
  pass


def _check_keys(where: str, data: dict[str, Any], cls: type, extra: tuple[str, ...] = ()) -> None:
  allowed = {f.name for f in fields(cls)} | set(extra)
  unknown = set(data) - allowed
  if unknown:
    raise ConfigError(f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(allowed)}")


def _vec(where: str, value: Any, n: int) -> tuple[float, ...]:
  if not isinstance(value, (list, tuple)) or len(value) != n:
    raise ConfigError(f"{where}: expected a list of {n} numbers, got {value!r}")
  out = tuple(float(v) for v in value)
  if not all(math.isfinite(v) for v in out):
    raise ConfigError(f"{where}: values must be finite, got {value!r}")
  return out


def _number(where: str, value: Any) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
    raise ConfigError(f"{where} must be a finite number, got {value!r}")
  return float(value)


def _pose(where: str, value: Any) -> Pose:
  pose = _vec(where, value, 7)
  norm = math.sqrt(sum(q * q for q in pose[3:]))
  if abs(norm - 1.0) > 1e-3:
    raise ConfigError(f"{where}: quaternion must be unit length (|q|={norm:.4f})")
  q = tuple(v / norm for v in pose[3:])
  return (*pose[:3], *q)  # type: ignore[return-value]


@dataclass(frozen=True)
class RobotConfig:
  embodiment: str = "menagerie_wxai"
  action_space: str = "ee_delta_pose_binary_gripper"
  base_pose: Pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> RobotConfig:
    _check_keys("robot", data, cls)
    action_space = data.get("action_space", cls.action_space)
    if action_space not in ACTION_SPACES:
      raise ConfigError(f"robot.action_space must be one of {ACTION_SPACES}, got {action_space!r}")
    return cls(
      embodiment=str(data.get("embodiment", cls.embodiment)),
      action_space=action_space,
      base_pose=_pose("robot.base_pose", data.get("base_pose", cls.base_pose)),
    )


@dataclass(frozen=True)
class CameraConfig:
  render_eye: tuple[float, float, float] = (0.45, 0.5, 0.5)
  render_target: tuple[float, float, float] = (-0.2, 0.0, 0.2)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> CameraConfig:
    _check_keys("camera", data, cls)
    return cls(
      render_eye=_vec("camera.render_eye", data.get("render_eye", cls.render_eye), 3),  # type: ignore[arg-type]
      render_target=_vec(
        "camera.render_target", data.get("render_target", cls.render_target), 3
      ),  # type: ignore[arg-type]
    )


COLLISION_MESH_EXTENSIONS = (".obj", ".stl")


def _resolve_collision_mesh_dir(where: str, directory: Path) -> tuple[Path, ...]:
  """Sorted convex-part mesh files inside ``directory``."""
  parts = tuple(
    sorted(
      p for p in directory.iterdir()
      if p.is_file() and p.suffix.lower() in COLLISION_MESH_EXTENSIONS
    )
  )
  if not parts:
    raise ConfigError(
      f"{where}: collision mesh directory has no {COLLISION_MESH_EXTENSIONS} files: {directory}"
    )
  return parts


@dataclass(frozen=True)
class PoseRandomizationConfig:
  """How a nominal pose is randomized at every reset. The defaults leave it fixed."""

  xy_radius: float = 0.0
  """Radius (m) of the disk about the nominal xy; positions are uniform over its area."""
  yaw_range_deg: float = 0.0
  """Yaw ~ U[-range, range] (deg) about the world z axis, applied on top of the nominal
  orientation (left-multiplied)."""

  @property
  def enabled(self) -> bool:
    return self.xy_radius > 0 or self.yaw_range_deg > 0

  @classmethod
  def from_dict(cls, data: Any, where: str) -> PoseRandomizationConfig:
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be a mapping")
    _check_keys(where, data, cls)
    kwargs = {k: _number(f"{where}.{k}", v) for k, v in data.items()}
    for k, v in kwargs.items():
      if v < 0:
        raise ConfigError(f"{where}.{k} must be nonnegative, got {v}")
    if kwargs.get("yaw_range_deg", 0.0) > 180:
      raise ConfigError(f"{where}.yaw_range_deg must be at most 180, got {kwargs['yaw_range_deg']}")
    return cls(**kwargs)


def _symmetry(where: str, value: Any) -> str:
  if value not in SYMMETRIES:
    raise ConfigError(f"{where}.symmetry must be one of {SYMMETRIES}, got {value!r}")
  return value


@dataclass(frozen=True)
class ObjectConfig:
  """One scene object.

  ``size`` depends on the primitive: box = full extents [x, y, z];
  sphere = [radius]; cylinder / capsule = [radius, full height]. Meshes use
  ``asset_path`` (visual) and optional ``collision_asset_path`` (a single mesh
  file, or a directory of convex-part mesh files) or ``collision_asset_paths``
  (an explicit list of convex-part mesh files) with ``scale``; each mesh geom
  collides as its convex hull. Optional ``collision_size`` replaces that hull
  with a box of those full extents, in the mesh frame. Optional ``texture_path``
  is a diffuse image for the visual mesh. When it is set it replaces ``color``;
  otherwise the geom uses ``color``. Optional ``solref`` / ``solimp`` set the
  collision geom's MuJoCo contact parameters (None keeps MuJoCo's defaults,
  solref [0.02, 1], whose ~20 ms time constant lets a light object sink several
  mm into what it lands on). Explicit contact pairs mix them from the two geoms
  like dynamic contacts.
  """

  name: str
  primitive: Primitive
  initial_poses: tuple[Pose, ...]
  dynamic: bool = True
  size: tuple[float, ...] = ()
  asset_path: Path | None = None
  collision_asset_path: Path | None = None
  collision_asset_paths: tuple[Path, ...] = ()
  """Resolved collision mesh file(s) for mesh objects without ``collision_size``."""
  texture_path: Path | None = None
  collision_size: tuple[float, ...] = ()
  """Full box extents [x, y, z] used instead of the mesh convex hull."""
  scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
  density: float = 1000.0
  mass: float | None = None
  friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
  color: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
  solref: tuple[float, float] | None = None
  solimp: tuple[float, float, float, float, float] | None = None
  symmetry: str = "none"
  """One of ``SYMMETRIES``, in the object's local frame. It selects equivalent orientations for
  grasp targets and goals; it never changes the simulated state."""
  pose_randomization: PoseRandomizationConfig = field(default_factory=PoseRandomizationConfig)
  collides: bool = True
  """False: a marker, drawn and placed like any object, that nothing can touch and the planner
  ignores. As the ``reference_object`` it makes goals relative to a place on the table. It must be
  static. The start layout check still keeps the other objects off it."""

  @property
  def nominal_pose(self) -> Pose:
    return self.initial_poses[0]

  @property
  def num_collision_geoms(self) -> int:
    """Number of collision geoms ``object_spec`` creates for this object."""
    if not self.collides:
      return 0
    if self.primitive == "mesh" and not self.collision_size:
      return len(self.collision_asset_paths) or 1
    return 1

  @classmethod
  def from_dict(cls, data: dict[str, Any], base_dir: Path) -> ObjectConfig:
    name = data.get("name")
    where = f"objects[{name!r}]"
    if not isinstance(name, str) or not name:
      raise ConfigError(f"{where}: 'name' must be a non-empty string")
    if name in RESERVED_ENTITY_NAMES:
      raise ConfigError(f"{where}: name is reserved ({RESERVED_ENTITY_NAMES})")
    if "trajectory" in data:
      raise ConfigError(
        f"{where}: 'trajectory' was replaced by 'initial_poses' (list of reset poses)"
      )
    _check_keys(where, data, cls)

    primitive = data.get("primitive", "box")
    if primitive not in PRIMITIVES:
      raise ConfigError(f"{where}: primitive must be one of {PRIMITIVES}")

    poses = data.get("initial_poses")
    if not isinstance(poses, list) or not poses:
      raise ConfigError(f"{where}: 'initial_poses' must be a non-empty list of poses")
    initial_poses = tuple(
      _pose(f"{where}.initial_poses[{i}]", p) for i, p in enumerate(poses)
    )

    size_dims = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2}
    size: tuple[float, ...] = ()
    asset_path = collision_asset_path = texture_path = None
    collision_asset_paths: tuple[Path, ...] = ()
    collision_size: tuple[float, ...] = ()
    raw_texture = data.get("texture_path")
    raw_collision_size = data.get("collision_size")
    raw_collision_path = data.get("collision_asset_path")
    raw_collision_paths = data.get("collision_asset_paths")
    if raw_texture is not None and primitive != "mesh":
      raise ConfigError(f"{where}: 'texture_path' is only valid for mesh objects")
    if raw_collision_size is not None and primitive != "mesh":
      raise ConfigError(f"{where}: 'collision_size' is only valid for mesh objects")
    if raw_collision_path is not None and primitive != "mesh":
      raise ConfigError(f"{where}: 'collision_asset_path' is only valid for mesh objects")
    if raw_collision_paths is not None and primitive != "mesh":
      raise ConfigError(f"{where}: 'collision_asset_paths' is only valid for mesh objects")
    if raw_collision_path is not None and raw_collision_paths is not None:
      raise ConfigError(
        f"{where}: specify at most one of 'collision_asset_path' and 'collision_asset_paths'"
      )
    if raw_collision_size is not None and (
      raw_collision_path is not None or raw_collision_paths is not None
    ):
      raise ConfigError(
        f"{where}: 'collision_size' cannot be combined with "
        "'collision_asset_path' or 'collision_asset_paths'"
      )
    if primitive == "mesh":
      if "asset_path" not in data:
        raise ConfigError(f"{where}: mesh objects need 'asset_path'")
      asset_path = (base_dir / data["asset_path"]).resolve()
      if not asset_path.is_file():
        raise ConfigError(f"{where}: mesh file not found: {asset_path}")
      if raw_collision_paths is not None:
        if (
          not isinstance(raw_collision_paths, list)
          or not raw_collision_paths
          or any(not isinstance(p, str) or not p for p in raw_collision_paths)
        ):
          raise ConfigError(
            f"{where}: 'collision_asset_paths' must be a non-empty list of path strings"
          )
        resolved = tuple((base_dir / p).resolve() for p in raw_collision_paths)
        for p in resolved:
          if not p.is_file():
            raise ConfigError(f"{where}: collision mesh file not found: {p}")
        collision_asset_paths = resolved
        collision_asset_path = resolved[0] if len(resolved) == 1 else None
      elif raw_collision_path is not None:
        if not isinstance(raw_collision_path, str) or not raw_collision_path:
          raise ConfigError(f"{where}: 'collision_asset_path' must be a non-empty string")
        collision_asset_path = (base_dir / raw_collision_path).resolve()
        if collision_asset_path.is_dir():
          collision_asset_paths = _resolve_collision_mesh_dir(where, collision_asset_path)
        elif collision_asset_path.is_file():
          collision_asset_paths = (collision_asset_path,)
        else:
          raise ConfigError(f"{where}: mesh file not found: {collision_asset_path}")
      else:
        collision_asset_path = asset_path
        collision_asset_paths = (asset_path,)
      if raw_texture is not None:
        if not isinstance(raw_texture, str) or not raw_texture:
          raise ConfigError(f"{where}: 'texture_path' must be a non-empty string")
        texture_path = (base_dir / raw_texture).resolve()
        if not texture_path.is_file():
          raise ConfigError(f"{where}: texture file not found: {texture_path}")
      if raw_collision_size is not None:
        collision_size = _vec(f"{where}.collision_size", raw_collision_size, 3)
        if any(s <= 0 for s in collision_size):
          raise ConfigError(f"{where}: collision_size entries must be positive")
    else:
      size = _vec(f"{where}.size", data.get("size"), size_dims[primitive])
      if any(s <= 0 for s in size):
        raise ConfigError(f"{where}: size entries must be positive")

    scale_raw = data.get("scale", 1.0)
    scale = (
      (float(scale_raw),) * 3
      if isinstance(scale_raw, (int, float))
      else _vec(f"{where}.scale", scale_raw, 3)
    )
    friction_raw = data.get("friction", cls.friction)
    friction = (
      (float(friction_raw), cls.friction[1], cls.friction[2])
      if isinstance(friction_raw, (int, float))
      else _vec(f"{where}.friction", friction_raw, 3)
    )
    collides = data.get("collides", True)
    if not isinstance(collides, bool):
      raise ConfigError(f"{where}.collides must be a bool, got {collides!r}")
    if not collides and data.get("dynamic", True):
      raise ConfigError(f"{where}: an object that does not collide needs 'dynamic: false', or it falls")
    mass = data.get("mass")
    randomization = PoseRandomizationConfig.from_dict(
      data.get("pose_randomization", {}), f"{where}.pose_randomization"
    )
    if randomization.enabled and len(initial_poses) > 1:
      raise ConfigError(f"{where}: pose_randomization needs exactly one entry in initial_poses")
    solref = solimp = None
    if data.get("solref") is not None:
      solref = _vec(f"{where}.solref", data["solref"], 2)
      if not ((solref[0] > 0 and solref[1] > 0) or (solref[0] < 0 and solref[1] <= 0)):
        raise ConfigError(
          f"{where}.solref must be [timeconst > 0, dampratio > 0] or [-stiffness, -damping], got {list(solref)}"
        )
    if data.get("solimp") is not None:
      solimp = _vec(f"{where}.solimp", data["solimp"], 5)
      if not (0 < solimp[0] <= solimp[1] < 1 and solimp[2] > 0):
        raise ConfigError(f"{where}.solimp needs 0 < dmin <= dmax < 1 and width > 0, got {list(solimp)}")
    return cls(
      name=name,
      primitive=primitive,
      initial_poses=initial_poses,
      dynamic=bool(data.get("dynamic", True)),
      size=size,
      asset_path=asset_path,
      collision_asset_path=collision_asset_path,
      collision_asset_paths=collision_asset_paths,
      texture_path=texture_path,
      collision_size=collision_size,
      scale=scale,  # type: ignore[arg-type]
      density=float(data.get("density", cls.density)),
      mass=None if mass is None else float(mass),
      friction=friction,  # type: ignore[arg-type]
      color=_vec(f"{where}.color", data.get("color", cls.color), 4),  # type: ignore[arg-type]
      solref=solref,  # type: ignore[arg-type]
      solimp=solimp,  # type: ignore[arg-type]
      symmetry=_symmetry(where, data.get("symmetry", "none")),
      pose_randomization=randomization,
      collides=collides,
    )


@dataclass(frozen=True)
class ObjectGroupConfig:
  """Objects with fixed relative poses that share one frame and are randomized together (for
  example the two supports of a bridge)."""

  name: str
  members: tuple[str, ...]
  frame_pose: Pose
  """Nominal world pose of the shared frame. The members keep the pose they have in it
  nominally (from their ``initial_poses``); yaw randomization turns the group about its origin."""
  symmetry: str = "none"
  """Of the whole group, in the shared frame."""
  pose_randomization: PoseRandomizationConfig = field(default_factory=PoseRandomizationConfig)

  @classmethod
  def from_dict(cls, data: Any) -> ObjectGroupConfig:
    if not isinstance(data, dict) or not isinstance(data.get("name"), str) or not data["name"]:
      raise ConfigError("scene.object_groups: every entry needs a non-empty 'name'")
    where = f"object_groups[{data['name']!r}]"
    _check_keys(where, data, cls)
    members = data.get("members")
    if not isinstance(members, list) or not members or not all(isinstance(m, str) for m in members):
      raise ConfigError(f"{where}.members must be a non-empty list of object names")
    if len(set(members)) != len(members):
      raise ConfigError(f"{where}.members has duplicates: {members}")
    if "frame_pose" not in data:
      raise ConfigError(f"{where}.frame_pose is required")
    return cls(
      name=data["name"],
      members=tuple(members),
      frame_pose=_pose(f"{where}.frame_pose", data["frame_pose"]),
      symmetry=_symmetry(where, data.get("symmetry", "none")),
      pose_randomization=PoseRandomizationConfig.from_dict(
        data.get("pose_randomization", {}), f"{where}.pose_randomization"
      ),
    )


@dataclass(frozen=True)
class PlacementUnit:
  """What is placed as one rigid piece at a reset: a single object, or an object group."""

  name: str
  members: tuple[str, ...]
  nominal_pose: Pose
  """World pose of the unit's frame: the object's own frame, or the group's shared one."""
  symmetry: str
  pose_randomization: PoseRandomizationConfig


@dataclass(frozen=True)
class SupportSurfaceConfig:
  """The horizontal plane the manipulated object rests on at reset: the top face
  of a static box ``object``, or an explicit world-frame ``height`` (relative to
  each env origin). Exactly one is set."""

  object: str | None = None
  height: float | None = None

  @classmethod
  def from_dict(cls, data: Any) -> SupportSurfaceConfig:
    where = "scene.support_surface"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    if len(data) != 1:
      raise ConfigError(f"{where} needs exactly one of 'object' or 'height', got {sorted(data)}")
    if "object" in data:
      if not isinstance(data["object"], str) or not data["object"]:
        raise ConfigError(f"{where}.object must be a non-empty string")
      return cls(object=data["object"])
    height = data["height"]
    if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height):
      raise ConfigError(f"{where}.height must be a finite number, got {height!r}")
    return cls(height=float(height))


def _box_top_height(obj: ObjectConfig) -> float:
  """World z of the upward-facing face of a static, horizontally placed box."""
  where = f"scene.support_surface: object {obj.name!r}"
  if obj.primitive != "box" or obj.dynamic or not obj.collides or len(obj.initial_poses) != 1:
    raise ConfigError(f"{where} must be a static, colliding box with exactly one initial pose")
  pose = obj.initial_poses[0]
  w, x, y, z = pose[3:]
  # Bottom row of the rotation matrix: world z of each box axis.
  up = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
  axis = max(range(3), key=lambda i: abs(up[i]))
  if abs(abs(up[axis]) - 1.0) > 1e-6:
    raise ConfigError(f"{where} has no horizontal face (one box axis must be vertical)")
  return pose[2] + obj.size[axis] * obj.scale[axis] / 2


@dataclass(frozen=True)
class SceneConfig:
  scene_name: str
  robot: RobotConfig
  manipulated_object: str
  objects: tuple[ObjectConfig, ...]
  camera: CameraConfig = field(default_factory=CameraConfig)
  ground_altitude: float | None = None
  support_surface: SupportSurfaceConfig | None = None
  reference_object: str | None = None
  """Object or object group the transport and release goals are relative to."""
  object_groups: tuple[ObjectGroupConfig, ...] = ()

  @property
  def manipulated(self) -> ObjectConfig:
    return self.object(self.manipulated_object)

  def object(self, name: str) -> ObjectConfig:
    return next(o for o in self.objects if o.name == name)

  @property
  def placement_units(self) -> tuple[PlacementUnit, ...]:
    """The groups, then every object outside a group, each in config order."""
    grouped = {m for g in self.object_groups for m in g.members}
    groups = tuple(
      PlacementUnit(g.name, g.members, g.frame_pose, g.symmetry, g.pose_randomization)
      for g in self.object_groups
    )
    return groups + tuple(
      PlacementUnit(o.name, (o.name,), o.nominal_pose, o.symmetry, o.pose_randomization)
      for o in self.objects
      if o.name not in grouped
    )

  @property
  def reference(self) -> PlacementUnit | None:
    if self.reference_object is None:
      return None
    return next(u for u in self.placement_units if u.name == self.reference_object)

  @property
  def touchable_reference(self) -> tuple[str, ...]:
    """The reference's members that can be touched: none for a marker."""
    return tuple(m for m in self.reference.members if self.object(m).collides) if self.reference else ()

  def _check_reference(self) -> None:
    names = [o.name for o in self.objects]
    support = self.support_surface.object if self.support_surface else None
    fixed = {self.manipulated_object: "the manipulated object", support: "the support surface"}
    seen: dict[str, str] = {}
    for g in self.object_groups:
      where = f"object_groups[{g.name!r}]"
      if g.name in names or g.name in RESERVED_ENTITY_NAMES:
        raise ConfigError(f"{where}: name is already used by an object or reserved")
      for m in g.members:
        if m not in names:
          raise ConfigError(f"{where}.members: no object {m!r} (have {names})")
        if m in fixed:
          raise ConfigError(f"{where}.members: {m!r} is {fixed[m]}")
        if m in seen:
          raise ConfigError(f"{where}.members: {m!r} is already in group {seen[m]!r}")
        seen[m] = g.name
        o = self.object(m)
        if len(o.initial_poses) != 1 or o.pose_randomization.enabled:
          raise ConfigError(
            f"{where}.members: {m!r} needs exactly one initial pose and no pose_randomization of "
            "its own (the group is randomized as one piece)"
          )
    group_names = [g.name for g in self.object_groups]
    if len(set(group_names)) != len(group_names):
      raise ConfigError(f"scene.object_groups: names must be unique, got {group_names}")
    if support is not None and self.object(support).pose_randomization.enabled:
      raise ConfigError(f"objects[{support!r}]: the support surface cannot have pose_randomization")
    ref = self.reference_object
    if ref is None:
      return
    if ref in fixed:
      raise ConfigError(f"scene.reference_object: {ref!r} is {fixed[ref]}")
    if ref in seen:
      raise ConfigError(f"scene.reference_object: {ref!r} is in group {seen[ref]!r}; use the group")
    if ref not in names and ref not in group_names:
      raise ConfigError(
        f"scene.reference_object {ref!r} is not in objects {names} or object_groups {group_names}"
      )
    if ref in names and len(self.object(ref).initial_poses) != 1:
      raise ConfigError(f"scene.reference_object: {ref!r} needs exactly one initial pose")

  def support_height(self) -> float:
    """z of the support plane relative to each env origin."""
    s = self.support_surface
    if s is None:
      raise ConfigError("scene: 'support_surface' is not set")
    if s.height is not None:
      return s.height
    obj = next((o for o in self.objects if o.name == s.object), None)
    if obj is None:
      raise ConfigError(f"scene.support_surface: object {s.object!r} is not in objects")
    if obj.name == self.manipulated_object:
      raise ConfigError("scene.support_surface: object must not be the manipulated object")
    return _box_top_height(obj)

  @classmethod
  def from_dict(cls, data: dict[str, Any], base_dir: Path) -> SceneConfig:
    _check_keys("scene", data, cls)
    objects = tuple(ObjectConfig.from_dict(o, base_dir) for o in data.get("objects", []))
    if not objects:
      raise ConfigError("scene: 'objects' must be a non-empty list")
    names = [o.name for o in objects]
    if len(set(names)) != len(names):
      raise ConfigError(f"scene: object names must be unique, got {names}")
    manipulated = data.get("manipulated_object", names[0])
    if manipulated not in names:
      raise ConfigError(f"scene: manipulated_object {manipulated!r} not in objects {names}")
    if not next(o for o in objects if o.name == manipulated).dynamic:
      raise ConfigError(f"scene: manipulated_object {manipulated!r} must be dynamic")
    ground = data.get("ground_altitude")
    support = data.get("support_surface")
    groups = data.get("object_groups") or []
    if not isinstance(groups, list):
      raise ConfigError("scene.object_groups must be a list")
    reference = data.get("reference_object")
    if reference is not None and not isinstance(reference, str):
      raise ConfigError(f"scene.reference_object must be a name or null, got {reference!r}")
    scene = cls(
      scene_name=str(data.get("scene_name", "scene")),
      robot=RobotConfig.from_dict(data.get("robot", {})),
      manipulated_object=manipulated,
      objects=objects,
      camera=CameraConfig.from_dict(data.get("camera", {})),
      ground_altitude=None if ground is None else float(ground),
      support_surface=None if support is None else SupportSurfaceConfig.from_dict(support),
      reference_object=reference,
      object_groups=tuple(ObjectGroupConfig.from_dict(g) for g in groups),
    )
    if scene.support_surface is not None:
      scene.support_height()  # validates the selected object
    scene._check_reference()
    return scene


@dataclass(frozen=True)
class TimingConfig:
  sim_dt: float = 0.002
  control_hz: float = 20.0
  episode_steps: int = 300

  @property
  def decimation(self) -> int:
    exact = 1.0 / (self.control_hz * self.sim_dt)
    rounded = round(exact)
    if rounded < 1 or abs(exact - rounded) > 1e-6:
      raise ConfigError(
        f"timing: control_hz={self.control_hz} must divide 1/sim_dt={1 / self.sim_dt:g}"
      )
    return rounded

  @property
  def step_dt(self) -> float:
    return self.sim_dt * self.decimation


@dataclass(frozen=True)
class ActionConfig:
  ee_pos_scale: float = 0.01
  """Metres of TCP translation per step at |action| = 1."""
  ee_rot_scale: float = 0.05
  """Radians of TCP rotation per step at |action| = 1."""
  joint_delta_scale: float = 0.1
  """Radians of arm joint target change per step at |action| = 1."""
  gripper_delta_scale: float = 0.01
  """Metres of carriage target change per step at |action| = 1 (delta gripper
  only). Each finger moves this much, so the gap changes by twice as much."""
  gripper_goal_time_s: float = 0.0
  """Binary gripper only. Seconds over which each new open/close command moves
  the carriage target, as the Trossen driver does with a position goal time:
  from the carriage position at the command, a quintic (zero end velocity and
  acceleration) above 0.2 s, linear down to 0.001 s, and immediate at or below
  that. A command that changes mid-move starts a new move from where the
  carriage is. 0 sets the target at once."""
  ee_goal_interpolation: bool = False
  """End-effector action spaces only. Off: IK solves toward the step's TCP goal
  on every physics substep. On: IK solves toward a subgoal that moves linearly
  (constant linear and angular velocity) from the TCP pose at the start of the
  control step to the goal, and reaches it on the step's last substep."""
  command_delay_s: float = 0.0
  """End-effector action spaces only. Seconds between an IK joint target being
  computed and the arm acting on it; a whole number of ``timing.sim_dt``."""

  def __post_init__(self) -> None:
    for name in ("gripper_goal_time_s", "command_delay_s"):
      value = getattr(self, name)
      if not (math.isfinite(value) and value >= 0):
        raise ConfigError(f"task.action.{name} must be finite and nonnegative, got {value}")
    if not isinstance(self.ee_goal_interpolation, bool):
      raise ConfigError(
        f"task.action.ee_goal_interpolation must be a bool, got {self.ee_goal_interpolation!r}"
      )


DEFAULT_SIZE_SCALES = tuple(round(0.90 + 0.01 * i, 2) for i in range(21))


@dataclass(frozen=True)
class ObjectSizeVariantsConfig:
  """Fixed per-env size variants of the manipulated (mesh) object.

  Each env is assigned one isotropic factor from ``scales``, applied on top of
  the object's configured ``scale``, once at simulation start (seeded by the
  env seed); it never changes on reset. At constant density mass scales by s^3
  and inertia by s^5; an explicit ``mass`` is the s = 1 mass. Every reset
  re-seats the object so its lowest collision point is ``clearance`` above the
  scene's ``support_surface``. Independent of the curriculum difficulty.
  """

  enabled: bool = False
  scales: tuple[float, ...] = DEFAULT_SIZE_SCALES
  clearance: float = 0.0
  """Gap (m) between the lowest collision point and the support surface at reset."""

  def __post_init__(self) -> None:
    where = "domain_randomization.object_size_variants"
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    if not self.scales or not all(math.isfinite(s) and s > 0 for s in self.scales):
      raise ConfigError(f"{where}.scales must be a non-empty list of positive numbers")
    if len(set(self.scales)) != len(self.scales):
      raise ConfigError(f"{where}.scales must be unique, got {list(self.scales)}")
    if not (math.isfinite(self.clearance) and self.clearance >= 0):
      raise ConfigError(f"{where}.clearance must be finite and nonnegative, got {self.clearance}")

  @classmethod
  def from_dict(cls, data: Any) -> ObjectSizeVariantsConfig:
    where = "task.domain_randomization.object_size_variants"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    if "enabled" in data:
      kwargs["enabled"] = data["enabled"]
    if "scales" in data:
      value = data["scales"]
      if not isinstance(value, list) or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
      ):
        raise ConfigError(f"{where}.scales must be a list of numbers, got {value!r}")
      kwargs["scales"] = tuple(float(v) for v in value)
    if "clearance" in data:
      value = data["clearance"]
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}.clearance must be a number, got {value!r}")
      kwargs["clearance"] = float(value)
    return cls(**kwargs)


FrictionCoefficients = tuple[float, float, float]
"""(sliding, torsional, rolling)."""


@dataclass(frozen=True)
class FrictionRandomizationConfig:
  """Explicit condim-6 contact pairs between the manipulated object and the
  fingers / support surface, with curriculum-scaled friction at every reset.

  Each interface's compiled pair friction is ``gripper_object`` or
  ``table_object``. At every reset each env draws one log-uniform multiplier
  per component (sliding, torsional, rolling) and per interface, shared by all
  of that interface's pairs, within the component's ``*_scale_range`` at
  episode difficulty 1. At difficulty d each bound is 1 + d * (bound - 1), so
  d = 0 keeps the baselines exactly. When disabled no pairs exist and the
  object / robot geom friction applies as before.
  """

  enabled: bool = False
  gripper_object: FrictionCoefficients = (1.0, 0.005, 0.0005)
  table_object: FrictionCoefficients = (1.0, 0.005, 0.0001)
  sliding_scale_range: tuple[float, float] = (0.7, 1.3)
  torsional_scale_range: tuple[float, float] = (0.7, 1.3)
  rolling_scale_range: tuple[float, float] = (0.7, 1.3)

  def __post_init__(self) -> None:
    where = "domain_randomization.friction"
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    for name in ("gripper_object", "table_object"):
      value = getattr(self, name)
      if len(value) != 3 or not all(math.isfinite(v) and v > 0 for v in value):
        raise ConfigError(
          f"{where}.{name} must be 3 finite positive coefficients "
          f"(sliding, torsional, rolling), got {list(value)}"
        )
    for name in ("sliding_scale_range", "torsional_scale_range", "rolling_scale_range"):
      lower, upper = getattr(self, name)
      if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
        raise ConfigError(
          f"{where}.{name} must be finite with 0 < lower <= upper, got [{lower}, {upper}]"
        )

  @classmethod
  def from_dict(cls, data: Any) -> FrictionRandomizationConfig:
    where = "task.domain_randomization.friction"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    if "enabled" in data:
      kwargs["enabled"] = data["enabled"]
    sizes = {
      "gripper_object": 3,
      "table_object": 3,
      "sliding_scale_range": 2,
      "torsional_scale_range": 2,
      "rolling_scale_range": 2,
    }
    for name, n in sizes.items():
      if name in data:
        value = data[name]
        if not isinstance(value, list) or any(
          isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
        ):
          raise ConfigError(f"{where}.{name} must be a list of {n} numbers, got {value!r}")
        kwargs[name] = _vec(f"{where}.{name}", value, n)
    return cls(**kwargs)


Axes3 = tuple[float, float, float]

_MOVED_DR = {
  "object_reset_radius": "pose_randomization.xy_radius",
  "object_reset_yaw_range_deg": "pose_randomization.yaw_range_deg",
}
_MOVED_COMPAT = {"symmetry": "symmetry", "canonical_quat": "initial_poses[0]"}
"""Task keys that became fields of the scene's manipulated object. Old files that still have
them load through :func:`load_grasp_configs`."""


def _moved_to_scene(where: str, data: dict[str, Any], moved: dict[str, str]) -> None:
  for name, new in moved.items():
    if name in data:
      raise ConfigError(
        f"{where}.{name} is now the scene's manipulated object's {new}. An older scene and task "
        "file load together with load_grasp_configs(scene, task)"
      )


@dataclass(frozen=True)
class PoseNoiseSourceConfig:
  """One Gaussian error source on the actor's view of the object pose, in the
  robot base frame.

  ``translation_std_m`` (m) and ``rotation_std_deg`` (deg, components of a
  rotation vector) are per-axis (x, y, z) standard deviations at episode
  difficulty 1, before clipping; at difficulty d they are d times these. Each
  sampled component is clamped to +-``*_clip_sigma`` current standard deviations.
  """

  enabled: bool = False
  translation_std_m: Axes3 = (0.0, 0.0, 0.0)
  rotation_std_deg: Axes3 = (0.0, 0.0, 0.0)
  translation_clip_sigma: float = 2.0
  rotation_clip_sigma: float = 2.0

  def validate(self, where: str) -> None:
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    for name in ("translation_std_m", "rotation_std_deg"):
      value = getattr(self, name)
      if len(value) != 3 or not all(math.isfinite(v) and v >= 0 for v in value):
        raise ConfigError(f"{where}.{name} must be 3 finite nonnegative numbers, got {list(value)}")
    for name in ("translation_clip_sigma", "rotation_clip_sigma"):
      value = getattr(self, name)
      if not (math.isfinite(value) and value > 0):
        raise ConfigError(f"{where}.{name} must be finite and positive, got {value}")

  @classmethod
  def from_dict(cls, data: Any, where: str, defaults: PoseNoiseSourceConfig) -> PoseNoiseSourceConfig:
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    if "enabled" in data:
      kwargs["enabled"] = data["enabled"]
    for name in ("translation_std_m", "rotation_std_deg"):
      if name in data:
        value = data[name]
        if not isinstance(value, list) or any(
          isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
        ):
          raise ConfigError(f"{where}.{name} must be a list of 3 numbers, got {value!r}")
        kwargs[name] = _vec(f"{where}.{name}", value, 3)
    for name in ("translation_clip_sigma", "rotation_clip_sigma"):
      if name in data:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
          raise ConfigError(f"{where}.{name} must be a number, got {value!r}")
        kwargs[name] = float(value)
    return replace(defaults, **kwargs)


def _default_pose_bias() -> PoseNoiseSourceConfig:
  return PoseNoiseSourceConfig(
    translation_std_m=(0.0005, 0.0005, 0.0005), rotation_std_deg=(0.1, 0.1, 0.1)
  )


def _default_pose_step_noise() -> PoseNoiseSourceConfig:
  return PoseNoiseSourceConfig(
    translation_std_m=(0.01, 0.01, 0.01), rotation_std_deg=(5.0, 5.0, 5.0)
  )


@dataclass(frozen=True)
class ObjectPoseNoiseConfig:
  """Curriculum-scaled corruption of the object pose the actor observes; the
  simulated pose, critic, rewards and metrics stay clean.

  ``persistent_bias`` (b) is drawn once per episode at reset, ``per_step`` (e)
  once per control step. In the robot base frame::

    observed_position = true_position + b_p + e_p
    observed_rotation = Exp(e_r) @ Exp(b_r) @ true_rotation

  Defaults are the difficulty-1 values; both sources are off unless enabled.
  With the curriculum disabled every episode has d = 0, so nothing is added.
  """

  persistent_bias: PoseNoiseSourceConfig = field(default_factory=_default_pose_bias)
  per_step: PoseNoiseSourceConfig = field(default_factory=_default_pose_step_noise)

  def __post_init__(self) -> None:
    self.persistent_bias.validate("domain_randomization.object_pose_noise.persistent_bias")
    self.per_step.validate("domain_randomization.object_pose_noise.per_step")

  @classmethod
  def from_dict(cls, data: Any) -> ObjectPoseNoiseConfig:
    where = "task.domain_randomization.object_pose_noise"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    defaults = {"persistent_bias": _default_pose_bias(), "per_step": _default_pose_step_noise()}
    for name, default in defaults.items():
      if name in data:
        kwargs[name] = PoseNoiseSourceConfig.from_dict(data[name], f"{where}.{name}", default)
    return cls(**kwargs)


@dataclass(frozen=True)
class JointFrictionConfig:
  """Randomization of the arm joints' dry friction (MuJoCo ``frictionloss``)."""

  enabled: bool = False
  scale_range: tuple[float, float] = (0.7, 1.3)
  """Per-joint multiplier of the robot model's value, drawn at every reset. The
  range is for episode difficulty 1 and is interpolated from [1, 1] at
  difficulty 0."""

  def __post_init__(self) -> None:
    where = "domain_randomization.joint_friction"
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    lower, upper = self.scale_range
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
      raise ConfigError(
        f"{where}.scale_range must be finite with 0 < lower <= upper, got [{lower}, {upper}]"
      )

  @classmethod
  def from_dict(cls, data: Any) -> JointFrictionConfig:
    where = "task.domain_randomization.joint_friction"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    if "enabled" in data:
      kwargs["enabled"] = data["enabled"]
    if "scale_range" in data:
      kwargs["scale_range"] = _vec(f"{where}.scale_range", data["scale_range"], 2)
    return cls(**kwargs)


@dataclass(frozen=True)
class DomainRandomizationConfig:
  stiffness_damping_enabled: bool = False
  """Scale the embodiment's actuator kp and its damping (joint damping or
  actuator kv, see ``StiffnessDampingTargets``) at every reset."""
  stiffness_scale_range: tuple[float, float] = (0.8, 1.2)
  """kp multiplier range [lower, upper] at episode difficulty 1. At difficulty d
  each bound is 1 + d * (bound - 1), so d = 0 gives the nominal gains."""
  damping_scale_range: tuple[float, float] = (0.8, 1.2)
  """Damping multiplier range at difficulty 1, interpolated the same way."""
  object_size_variants: ObjectSizeVariantsConfig = field(default_factory=ObjectSizeVariantsConfig)
  friction: FrictionRandomizationConfig = field(default_factory=FrictionRandomizationConfig)
  object_pose_noise: ObjectPoseNoiseConfig = field(default_factory=ObjectPoseNoiseConfig)
  joint_friction: JointFrictionConfig = field(default_factory=JointFrictionConfig)
  object_pose_delay_s: float = 0.0
  """Age (s) of the object pose the actor observes: the true pose this long
  before the control step, with the pose noise applied to it. A whole number of
  ``timing.sim_dt``; applies at every difficulty. The critic is not delayed."""
  action_hold_probability: float = 0.0
  """Probability at episode difficulty 1 (p = d * value) that a control step
  discards the policy's action and keeps the previous absolute arm goal and
  gripper target, drawn independently per step. Never on an episode's first
  step."""

  def __post_init__(self) -> None:
    where = "domain_randomization"
    delay = self.object_pose_delay_s
    if not (math.isfinite(delay) and delay >= 0):
      raise ConfigError(f"{where}.object_pose_delay_s must be finite and nonnegative, got {delay}")
    hold = self.action_hold_probability
    if not (math.isfinite(hold) and 0 <= hold <= 1):
      raise ConfigError(f"{where}.action_hold_probability must be in [0, 1], got {hold}")
    if not isinstance(self.stiffness_damping_enabled, bool):
      raise ConfigError(
        f"{where}.stiffness_damping_enabled must be a bool, "
        f"got {self.stiffness_damping_enabled!r}"
      )
    for name in ("stiffness_scale_range", "damping_scale_range"):
      lower, upper = getattr(self, name)
      if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
        raise ConfigError(
          f"{where}.{name} must be finite with 0 < lower <= upper, got [{lower}, {upper}]"
        )

  @classmethod
  def from_dict(cls, data: Any) -> DomainRandomizationConfig:
    where = "task.domain_randomization"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    _moved_to_scene(where, data, _MOVED_DR)
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    for name in (
      "object_pose_delay_s",
      "action_hold_probability",
    ):
      if name in data:
        kwargs[name] = float(data[name])
    if "stiffness_damping_enabled" in data:
      kwargs["stiffness_damping_enabled"] = data["stiffness_damping_enabled"]
    for name in ("stiffness_scale_range", "damping_scale_range"):
      if name in data:
        value = data[name]
        if not isinstance(value, list) or any(
          isinstance(v, bool) or not isinstance(v, (int, float)) for v in value
        ):
          raise ConfigError(f"{where}.{name} must be a list of 2 numbers, got {value!r}")
        kwargs[name] = _vec(f"{where}.{name}", value, 2)
    if "object_size_variants" in data:
      kwargs["object_size_variants"] = ObjectSizeVariantsConfig.from_dict(
        data["object_size_variants"]
      )
    if "friction" in data:
      kwargs["friction"] = FrictionRandomizationConfig.from_dict(data["friction"])
    if "object_pose_noise" in data:
      kwargs["object_pose_noise"] = ObjectPoseNoiseConfig.from_dict(data["object_pose_noise"])
    if "joint_friction" in data:
      kwargs["joint_friction"] = JointFrictionConfig.from_dict(data["joint_friction"])
    return cls(**kwargs)


@dataclass(frozen=True)
class CurriculumConfig:
  """Performance-based difficulty curriculum. A global difficulty d in
  [initial_difficulty, max_difficulty] steps up when the mean completed-episode
  score at the current stage beats ``performance_threshold``; each episode keeps
  the d it started with."""

  enabled: bool = False
  metric_name: str = "grasped_lifted_frac"
  """Episode metric (``reduce="sum"``) whose per-episode total is the score."""
  initial_difficulty: float = 0.0
  max_difficulty: float = 1.0
  difficulty_increment: float = 0.05
  """Difficulty added per promotion (capped at ``max_difficulty``)."""
  performance_threshold: float = 0.70
  """Promote when the window's mean score is strictly greater than this."""
  min_completed_episodes: int = 5000
  """Eligible completed episodes needed before the window is evaluated."""

  def __post_init__(self) -> None:
    where = "task.curriculum"
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    if not isinstance(self.metric_name, str) or not self.metric_name:
      raise ConfigError(f"{where}.metric_name must be a non-empty string")
    for name in ("initial_difficulty", "max_difficulty", "performance_threshold"):
      value = getattr(self, name)
      if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ConfigError(f"{where}.{name} must be in [0, 1], got {value}")
    if self.initial_difficulty > self.max_difficulty:
      raise ConfigError(
        f"{where}.initial_difficulty ({self.initial_difficulty}) must not exceed "
        f"max_difficulty ({self.max_difficulty})"
      )
    if not (math.isfinite(self.difficulty_increment) and self.difficulty_increment > 0):
      raise ConfigError(
        f"{where}.difficulty_increment must be positive, got {self.difficulty_increment}"
      )
    count = self.min_completed_episodes
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
      raise ConfigError(f"{where}.min_completed_episodes must be an integer >= 1, got {count!r}")

  @classmethod
  def from_dict(cls, data: Any) -> CurriculumConfig:
    if not isinstance(data, dict):
      raise ConfigError("task.curriculum must be an object")
    _check_keys("task.curriculum", data, cls)
    kwargs: dict[str, Any] = {}
    for name in ("enabled", "metric_name"):
      if name in data:
        kwargs[name] = data[name]
    for name in ("initial_difficulty", "max_difficulty", "difficulty_increment",
                 "performance_threshold"):
      if name in data:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
          raise ConfigError(f"task.curriculum.{name} must be a number, got {value!r}")
        kwargs[name] = float(value)
    if "min_completed_episodes" in data:
      value = data["min_completed_episodes"]
      if isinstance(value, float) and value.is_integer():
        value = int(value)
      kwargs["min_completed_episodes"] = value
    return cls(**kwargs)


def _unit_quat(where: str, value: Any) -> tuple[float, float, float, float]:
  """A unit quaternion (w, x, y, z), normalized and with w >= 0."""
  q = _vec(where, value, 4)
  norm = math.sqrt(sum(v * v for v in q))
  if abs(norm - 1.0) > 1e-3:
    raise ConfigError(f"{where}: quaternion must be unit length (|q|={norm:.4f})")
  sign = -1.0 if q[0] < 0 else 1.0
  return tuple(sign * v / norm for v in q)  # type: ignore[return-value]


_COMPAT_RENAMED = {"position_scale": "fine_position_scale", "rotation_scale": "fine_rotation_scale"}
"""Old grasp_compatibility keys still accepted, so the first round's params/task.json load."""


@dataclass(frozen=True)
class GraspCompatibilityConfig:
  """Optional dense reward for a desired TCP pose relative to the manipulated object
  (grasp-conditioned training). Enabled, it replaces the ``reach`` reward.

  The object's orientation is first replaced by its symmetric copy (the scene's ``symmetry``)
  closest to its nominal orientation (``closest_symmetric_quat``), so e.g. a cup's random spin
  about its own z does not move the target around it. Then, in the robot base frame,
  ``p_rel = R^T (p_tcp - p_obj)`` and ``q_rel = R^-1 q_tcp``, and

    e_p = |p_rel - s * target_position|   (s: the env's object size variant scale)
    e_R = 2 acos(|<q_rel, target_quaternion>|)
    r_pos = f (1 - tanh(fine_position_scale * e_p)) + (1 - f) (1 - tanh(coarse_position_scale * e_p))
    r_rot = f (1 - tanh(fine_rotation_scale * e_R)) + (1 - f) (1 - tanh(coarse_rotation_scale * e_R))
    r = position_weight * r_pos + rotation_weight * r_rot + joint_weight * r_pos * r_rot

  with f = ``fine_fraction`` (1: the fine scales only), added every step, ungated, with weight
  ``weight / reward_normalization``.

  The target is either given here (``target_position`` and ``target_quaternion``) or read from
  a grasp discovery result (``target_file``), never both. Loading accepts an enabled block with
  no target, so that discovery can read the task before a target exists; :meth:`resolve_target`,
  which the training env calls, does not."""

  enabled: bool = False
  weight: float = 0.5
  target_position: tuple[float, float, float] | None = None
  """Desired TCP position (m) in the symmetry-adjusted object frame, at size scale 1."""
  target_quaternion: tuple[float, float, float, float] | None = None
  """Desired TCP orientation (w, x, y, z) in the symmetry-adjusted object frame."""
  target_file: Path | None = None
  """``best_grasp.yaml`` written by ``scripts/discover_grasps.py``, relative to the task file."""
  fine_position_scale: float = 30.0
  """k_p, per metre."""
  fine_rotation_scale: float = 1.5
  """k_R, per radian."""
  fine_fraction: float = 1.0
  """Share of the fine scales in r_pos and r_rot, in [0, 1]; the rest uses the coarse ones."""
  coarse_position_scale: float = 5.0
  """Per metre: broad, so the reward pulls from far away (5 is ``reach_scale``'s value)."""
  coarse_rotation_scale: float = 0.5
  """Per radian: keeps a gradient up to 180 deg."""
  position_weight: float = 0.25
  rotation_weight: float = 0.25
  joint_weight: float = 0.5

  def __post_init__(self) -> None:
    where = "task.grasp_compatibility"
    if not isinstance(self.enabled, bool):
      raise ConfigError(f"{where}.enabled must be a bool, got {self.enabled!r}")
    for name in (
      "weight", "fine_position_scale", "fine_rotation_scale", "position_weight", "rotation_weight", "joint_weight",
      "fine_fraction", "coarse_position_scale", "coarse_rotation_scale",
    ):
      value = getattr(self, name)
      if not (math.isfinite(value) and value >= 0):
        raise ConfigError(f"{where}.{name} must be finite and nonnegative, got {value}")
    if self.fine_fraction > 1:
      raise ConfigError(f"{where}.fine_fraction must be in [0, 1], got {self.fine_fraction}")
    if (self.target_position is None) != (self.target_quaternion is None):
      raise ConfigError(f"{where}: target_position and target_quaternion must be given together")
    if self.target_file is not None and self.target_position is not None:
      raise ConfigError(
        f"{where}: give either target_position and target_quaternion or target_file, not both"
      )

  def resolve_target(self, object_name: str) -> GraspCompatibilityConfig:
    """This block with an explicit target: read from ``target_file`` if that is the source.
    Raises when enabled without a target. ``object_name`` is the scene's manipulated object,
    which a target file must have been made for."""
    if not self.enabled or self.target_position is not None:
      return self
    where = "task.grasp_compatibility"
    if self.target_file is None:
      raise ConfigError(
        f"{where} is enabled without a target: give target_position and target_quaternion, or "
        "target_file (written by scripts/discover_grasps.py), or set enabled to false"
      )
    if not self.target_file.is_file():
      raise ConfigError(
        f"{where}.target_file {self.target_file} does not exist; run scripts/discover_grasps.py"
      )
    data = read_config(self.target_file)
    made_for = data.get("object")
    if made_for != object_name:
      raise ConfigError(
        f"{where}.target_file {self.target_file} is a grasp of {made_for!r}, but the scene's "
        f"manipulated object is {object_name!r}"
      )
    for key in ("target_position", "target_quaternion"):
      if key not in data:
        raise ConfigError(f"{self.target_file}: '{key}' is missing")
    return replace(
      self,
      target_file=None,
      target_position=_vec(f"{self.target_file}: target_position", data["target_position"], 3),  # type: ignore[arg-type]
      target_quaternion=_unit_quat(f"{self.target_file}: target_quaternion", data["target_quaternion"]),
    )

  @classmethod
  def from_dict(cls, data: Any, base_dir: Path | None = None) -> GraspCompatibilityConfig:
    where = "task.grasp_compatibility"
    if not isinstance(data, dict):
      raise ConfigError(f"{where} must be an object")
    data = dict(data)
    for old, new in _COMPAT_RENAMED.items():  # runs trained before the coarse terms
      if old in data:
        if new in data:
          raise ConfigError(f"{where} has both {old} and {new}")
        data[new] = data.pop(old)
    _moved_to_scene(where, data, _MOVED_COMPAT)
    _check_keys(where, data, cls)
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
      if name == "enabled":
        kwargs[name] = value
      elif name.startswith("target_") and value is None:
        continue
      elif name == "target_file":
        if not isinstance(value, str) or not value:
          raise ConfigError(f"{where}.target_file must be a path or null, got {value!r}")
        kwargs[name] = ((base_dir or Path.cwd()) / value).resolve()
      elif name == "target_quaternion":
        kwargs[name] = _unit_quat(f"{where}.{name}", value)
      elif name == "target_position":
        kwargs[name] = _vec(f"{where}.{name}", value, 3)
      else:
        kwargs[name] = _number(f"{where}.{name}", value)
    return cls(**kwargs)


def check_smoothness_curriculum(
  w_joint_vel: float, w_action_rate: float, curriculum: CurriculumConfig
) -> None:
  """Both penalties are scaled by the curriculum difficulty, which is 0 without a curriculum."""
  if (w_joint_vel or w_action_rate) and not curriculum.enabled:
    raise ConfigError(
      "task.w_joint_vel and task.w_action_rate need curriculum.enabled: they are scaled by "
      "the curriculum difficulty, which is 0 without it"
    )


@dataclass(frozen=True)
class TaskConfig:
  """Reward, metric and observation parameters of the grasp-lift-hold task."""

  lift_threshold: float = 0.01
  """Object-to-target distance (m) within which the object counts as lifted."""
  reach_scale: float = 5.0
  w_reach: float = 0.5
  """Weight of ``reach``, which pulls the TCP to the object. Only used without
  ``grasp_compatibility``: an enabled compatibility reward replaces it."""
  w_grasp: float = 1.0
  target_lift_height: float = 0.03
  lift_target_scale: float = 30.0
  w_lift_target: float = 1.0
  w_hold: float = 1.0
  gripper_speed_threshold: float = 0.5
  """Per-joint gripper carriage speed (m/s) above which the gripper speed
  penalty applies. A tuning value, not a hardware limit."""
  w_gripper_speed: float = 0.0
  """Gripper speed penalty weight (nonpositive)."""
  w_joint_pos_limits: float = -10.0
  """Weight (nonpositive) of the penalty on arm joint positions outside their
  soft limits (the embodiment's ``soft_joint_pos_limit_factor`` of each model
  range). The gripper is not penalized."""
  w_table_contact: float = 0.0
  """Weight (nonpositive) of the penalty on any moving robot part touching the
  support surface object: the fraction of the control step's physics substeps
  in contact. 0 disables it, together with the ``table_contact_frac`` and
  ``table_collision`` metrics; a negligible weight (e.g. -1e-9) logs those
  without penalizing."""
  w_gripper_switch: float = 0.0
  """Binary gripper only. Weight (nonpositive) of the penalty on a control step
  whose open/close command differs from the previous step's; an episode's
  first command and held steps do not count. 0 disables it, together with the
  ``gripper_switches`` metric (switches per episode)."""
  w_joint_vel: float = 0.0
  """Weight (nonpositive) of the sum of squared arm joint velocities (rad/s)^2, every step,
  times the episode's curriculum difficulty: the penalty starts at 0 and reaches full weight
  with the curriculum, so a nonzero weight needs ``curriculum.enabled``. 0 leaves the term out."""
  w_action_rate: float = 0.0
  """Weight (nonpositive) of the change in the arm actions from the previous control step,
  both clipped to [-1, 1] as the action term applies them: sum over the six arm actions of
  (a_t - a_{t-1})^2, up to 24, times the curriculum difficulty as ``w_joint_vel``. Penalizes
  reversals and jumps, not steady motion; the gripper action is left out. The policy sees
  a_{t-1} through the ``last_action`` observation. 0 leaves the term out."""
  reward_normalization: float = 10.0
  include_is_grasped_obs: bool = True
  """Adds ``is_grasped`` to the critic observations (never the actor)."""
  grasp_min_force: float = 0.2
  grasp_max_angle_deg: float = 110.0
  grasp_max_closure: float = 1.0
  """A grasp needs the gripper at most this closed, on the scale of the ``gripper_width``
  observation (closed = 1, open = 0): 0.9375 is a 5 mm gap of the 80 mm opening. 1 turns the
  test off. The gap must be below the gripped thickness of the smallest size variant."""
  timing: TimingConfig = field(default_factory=TimingConfig)
  action: ActionConfig = field(default_factory=ActionConfig)
  domain_randomization: DomainRandomizationConfig = field(default_factory=DomainRandomizationConfig)
  curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
  grasp_compatibility: GraspCompatibilityConfig = field(default_factory=GraspCompatibilityConfig)
  """Optional object-relative TCP pose reward (off when absent)."""

  @property
  def object_pose_delay_substeps(self) -> int:
    """``domain_randomization.object_pose_delay_s`` in physics substeps."""
    delay = self.domain_randomization.object_pose_delay_s
    exact = delay / self.timing.sim_dt
    if abs(exact - round(exact)) > 1e-6:
      raise ConfigError(
        f"task.domain_randomization.object_pose_delay_s={delay} must be a multiple of "
        f"timing.sim_dt={self.timing.sim_dt}"
      )
    return round(exact)

  @property
  def command_delay_substeps(self) -> int:
    """``action.command_delay_s`` in physics substeps."""
    delay = self.action.command_delay_s
    exact = delay / self.timing.sim_dt
    if abs(exact - round(exact)) > 1e-6:
      raise ConfigError(
        f"task.action.command_delay_s={delay} must be a multiple of "
        f"timing.sim_dt={self.timing.sim_dt}"
      )
    return round(exact)

  def __post_init__(self) -> None:
    threshold = self.gripper_speed_threshold
    if not (math.isfinite(threshold) and threshold >= 0):
      raise ConfigError(
        f"task.gripper_speed_threshold must be finite and nonnegative, got {threshold}"
      )
    if not 0 < self.grasp_max_closure <= 1:
      raise ConfigError(f"task.grasp_max_closure must be in (0, 1], got {self.grasp_max_closure}")
    for name in (
      "w_gripper_speed",
      "w_joint_pos_limits",
      "w_table_contact",
      "w_gripper_switch",
      "w_joint_vel",
      "w_action_rate",
    ):
      value = getattr(self, name)
      if not (math.isfinite(value) and value <= 0):
        raise ConfigError(f"task.{name} must be finite and nonpositive, got {value}")
    check_smoothness_curriculum(self.w_joint_vel, self.w_action_rate, self.curriculum)

  @classmethod
  def from_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> TaskConfig:
    """``base_dir``: what a relative ``target_file`` resolves against (default: the cwd)."""
    _check_keys("task", data, cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
      if f.name not in data:
        continue
      value = data[f.name]
      if f.name == "timing":
        _check_keys("task.timing", value, TimingConfig)
        kwargs[f.name] = TimingConfig(
          sim_dt=float(value.get("sim_dt", TimingConfig.sim_dt)),
          control_hz=float(value.get("control_hz", TimingConfig.control_hz)),
          episode_steps=int(value.get("episode_steps", TimingConfig.episode_steps)),
        )
      elif f.name == "action":
        _check_keys("task.action", value, ActionConfig)
        kwargs[f.name] = ActionConfig(
          **{k: v if k == "ee_goal_interpolation" else float(v) for k, v in value.items()}
        )
      elif f.name == "domain_randomization":
        kwargs[f.name] = DomainRandomizationConfig.from_dict(value)
      elif f.name == "curriculum":
        kwargs[f.name] = CurriculumConfig.from_dict(value)
      elif f.name == "grasp_compatibility":
        kwargs[f.name] = GraspCompatibilityConfig.from_dict(value, base_dir)
      elif f.type in ("bool",):
        kwargs[f.name] = bool(value)
      else:
        kwargs[f.name] = float(value)
    cfg = cls(**kwargs)
    if cfg.reward_normalization <= 0:
      raise ConfigError("task.reward_normalization must be positive")
    _ = cfg.timing.decimation  # validates timing
    _ = cfg.object_pose_delay_substeps  # validates the delay against sim_dt
    _ = cfg.command_delay_substeps
    return cfg


class _Loader(yaml.SafeLoader):
  """Safe YAML that rejects repeated keys and reads ``1e-3`` as a number (YAML 1.1 needs
  ``1.0e-3``, and silently gives a string otherwise)."""

  def construct_mapping(self, node, deep=False):
    keys = [k.value for k, _ in node.value if isinstance(k, yaml.ScalarNode)]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
      raise ConfigError(f"repeated keys {repeated}, line {node.start_mark.line + 1}")
    return super().construct_mapping(node, deep)


_Loader.add_implicit_resolver(
  "tag:yaml.org,2002:float", re.compile(r"^[-+]?[0-9]+(\.[0-9]*)?[eE][-+]?[0-9]+$"), list("-+0123456789")
)


def read_config(path: str | Path) -> dict[str, Any]:
  """The mapping in a YAML or (by its ``.json`` suffix) JSON file."""
  path = Path(path)
  text = path.read_text(encoding="utf-8")
  try:
    data = json.loads(text) if path.suffix.lower() == ".json" else yaml.load(text, Loader=_Loader)
  except (yaml.YAMLError, json.JSONDecodeError, ConfigError) as error:
    raise ConfigError(f"{path}: {error}") from error
  if not isinstance(data, dict):
    raise ConfigError(f"{path}: the top level must be a mapping")
  return data


def load_scene_config(path: str | Path) -> SceneConfig:
  path = Path(path).resolve()
  return SceneConfig.from_dict(read_config(path), base_dir=path.parent)


def load_task_config(path: str | Path) -> TaskConfig:
  path = Path(path).resolve()
  return TaskConfig.from_dict(read_config(path), base_dir=path.parent)


def upgrade_grasp_dicts(scene: dict[str, Any], task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
  """The scene and task data of a run from before the reset placement and the object symmetry
  moved into the scene, in today's layout. Data already in it comes back equal. The inputs are
  not modified."""
  dr = dict(task.get("domain_randomization", {}))
  compat = dict(task.get("grasp_compatibility", {}))
  legacy = [k for k in _MOVED_DR if k in dr] + [k for k in _MOVED_COMPAT if k in compat]
  if not legacy:
    return scene, task
  name = scene.get("manipulated_object", scene["objects"][0]["name"])
  objects = [dict(o) for o in scene["objects"]]
  obj = next(o for o in objects if o["name"] == name)
  if "symmetry" in obj or "pose_randomization" in obj:
    raise ConfigError(
      f"the task still has {legacy}, but the scene already gives {name!r} a symmetry or "
      "pose_randomization; remove them from the task"
    )
  # Before the move, files that left these out got a 0.05 m, 20 deg reset.
  radius, yaw = dr.pop("object_reset_radius", 0.05), dr.pop("object_reset_yaw_range_deg", 20.0)
  obj["pose_randomization"] = {"xy_radius": radius, "yaw_range_deg": yaw}
  symmetry, canonical = compat.pop("symmetry", "none"), compat.pop("canonical_quat", None)
  obj["symmetry"] = symmetry
  if compat.get("enabled", False) and canonical is not None:
    nominal = _unit_quat("initial_poses[0]", list(obj["initial_poses"][0][3:]))
    given = _unit_quat("task.grasp_compatibility.canonical_quat", canonical)
    if abs(sum(a * b for a, b in zip(nominal, given))) < 1 - 1e-6:
      raise ConfigError(
        f"task.grasp_compatibility.canonical_quat {canonical} is not {name!r}'s nominal "
        f"orientation {list(nominal)}, which is what the scene now provides"
      )
  task = {**task, "domain_randomization": dr}
  if compat:
    if not compat.get("enabled", False):  # an unused target was written out as zeros
      compat.pop("target_position", None), compat.pop("target_quaternion", None)
    task["grasp_compatibility"] = compat
  return {**scene, "objects": objects}, task


def grasp_configs_from_dicts(
  scene: dict[str, Any], task: dict[str, Any], scene_dir: str | Path, task_dir: str | Path | None = None
) -> tuple[SceneConfig, TaskConfig]:
  """A scene and a grasp task that go together, also in an older run's layout (see
  :func:`upgrade_grasp_dicts`). Relative paths resolve against the two folders."""
  scene, task = upgrade_grasp_dicts(scene, task)
  return (
    SceneConfig.from_dict(scene, base_dir=Path(scene_dir)),
    TaskConfig.from_dict(task, base_dir=None if task_dir is None else Path(task_dir)),
  )


def load_grasp_configs(scene_path: str | Path, task_path: str | Path) -> tuple[SceneConfig, TaskConfig]:
  """:func:`grasp_configs_from_dicts` of two files."""
  scene_path, task_path = Path(scene_path).resolve(), Path(task_path).resolve()
  return grasp_configs_from_dicts(
    read_config(scene_path), read_config(task_path), scene_path.parent, task_path.parent
  )
