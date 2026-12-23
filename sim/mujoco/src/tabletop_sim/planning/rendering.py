"""Pictures and videos of planning results with plain MuJoCo rendering (no GPU, no cuRobo)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from mjlab.scene import Scene, SceneCfg
from tabletop_sim.embodiments import build_entity_cfg, get_embodiment
from tabletop_sim.planning.geometry import ConvexPart
from tabletop_sim.planning.recording import GEOMETRY
from tabletop_sim.planning.robot_model import FINGER_LINKS, RobotModel, compose, robot_model
from tabletop_sim.scene import scene_entity_cfgs
from tabletop_sim.scene.config import SceneConfig

Color = tuple[float, float, float, float]
# Lines are opaque: with see-through ones the renderer sometimes tints the whole picture.
GREEN, BLUE, ORANGE, GREY = (0.1, 0.8, 0.2, 1.0), (0.15, 0.4, 0.95, 1.0), (1.0, 0.55, 0.0, 1.0), (0.6, 0.6, 0.6, 1.0)


class SceneRenderer:
  """The scene of a config, posed by hand, with extra shapes drawn on top."""

  def __init__(self, scene: SceneConfig, width: int = 640, height: int = 480, model: mujoco.MjModel | None = None):
    self.cfg = scene
    self.emb = get_embodiment(scene.robot.embodiment)
    self.robot: RobotModel = robot_model(self.emb)
    if model is None:
      entities = scene_entity_cfgs(scene, build_entity_cfg(self.emb))
      model = Scene(SceneCfg(num_envs=1, entities=entities), device="cpu").compile()
    self.model, self.data = model, mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = max(width, 640), max(height, 480)
    self.renderer = mujoco.Renderer(model, height, width, max_geom=20000)
    self.camera = mujoco.MjvCamera()
    self.look_at(scene.manipulated.nominal_pose[:3], 0.7)
    self.base = torch.tensor(scene.robot.base_pose, dtype=torch.float)
    self._joints = [model.jnt_qposadr[model.joint(f"robot/{j}").id] for j in self.emb.arm_joint_names]
    self._carriages = [model.jnt_qposadr[model.joint(f"robot/{j}").id] for j in self.emb.gripper_joint_names]
    for o in scene.objects:
      self.place(o.name, o.nominal_pose)
    self.set_arm(self.robot.ready, 0.02)
    self.hidden: set[str] = set()

  def close(self) -> None:
    self.renderer.close()

  def look_at(self, point, distance: float, azimuth: float = 140.0, elevation: float = -25.0) -> None:
    self.camera.lookat[:] = point
    self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation

  def place(self, name: str, pose) -> None:
    body = self.model.body(f"{name}/{name}")
    pose = np.asarray(pose, dtype=float)
    if body.jntnum[0]:
      a = self.model.jnt_qposadr[body.jntadr[0]]
      self.data.qpos[a : a + 7] = pose
    else:
      k = int(self.model.body_mocapid[body.rootid[0]])  # mjlab puts a static object under a mocap body.
      self.data.mocap_pos[k], self.data.mocap_quat[k] = pose[:3], pose[3:]

  def set_arm(self, joints, carriage: float) -> None:
    self.data.qpos[self._joints] = np.asarray(joints)
    self.data.qpos[self._carriages] = carriage

  # Shapes in world coordinates, drawn on the next frame.

  def _add(self, kind, size, pos, mat, color: Color) -> mujoco.MjvGeom | None:
    scn = self.renderer.scene
    if scn.ngeom >= scn.maxgeom:
      return None
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).ravel(), np.asarray(color, np.float32))  # fmt: skip
    scn.ngeom += 1
    return geom

  def sphere(self, center, radius: float, color: Color) -> None:
    self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], center, np.eye(3), color)

  def line(self, a, b, color: Color, width: float = 0.0008) -> None:
    geom = self._add(mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3), color)
    if geom is not None:
      mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))

  def path(self, points, color: Color, width: float = 0.0015) -> None:
    for a, b in zip(points[:-1], points[1:], strict=True):
      self.line(a, b, color, width)

  def gripper_glyph(self, pose: torch.Tensor, opening: float, color: Color) -> None:
    """A fork: the two fingertips and the wrist line of a TCP pose (world)."""
    y, back, wrist = opening / 2, -0.04, -0.07
    local = torch.tensor([[0, y, 0], [back, y, 0], [back, -y, 0], [0, -y, 0], [back, 0, 0], [wrist, 0, 0]], dtype=torch.float)  # fmt: skip
    p = compose(pose.expand(len(local), 7), torch.cat((local, torch.tensor([[1.0, 0, 0, 0]]).expand(len(local), 4)), -1))
    p = p[:, :3].numpy()
    for i, j in ((0, 1), (1, 2), (2, 3), (4, 5)):
      self.line(p[i], p[j], color)

  def convex_part(self, part: ConvexPart, pose: torch.Tensor, color: Color, scale: float = 1.0) -> None:
    """The edges of a collision part."""
    v = torch.tensor(part.vertices * scale, dtype=torch.float)
    v = compose(pose.expand(len(v), 7), torch.cat((v, torch.tensor([[1.0, 0, 0, 0]]).expand(len(v), 4)), -1))[:, :3].numpy()
    normals = np.cross(part.vertices[part.faces[:, 1]] - part.vertices[part.faces[:, 0]],
                       part.vertices[part.faces[:, 2]] - part.vertices[part.faces[:, 0]])  # fmt: skip
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-15)
    sides: dict[tuple[int, int], list[int]] = {}
    for f, face in enumerate(part.faces):
      for a, b in ((0, 1), (1, 2), (2, 0)):
        sides.setdefault(tuple(sorted((int(face[a]), int(face[b])))), []).append(f)
    for (a, b), faces in sides.items():
      if len(faces) < 2 or normals[faces[0]] @ normals[faces[1]] < 0.999:  # Not the diagonals of flat faces.
        self.line(v[a], v[b], color, 0.0004)

  def robot_spheres(self, joints, carriage: float, color: Color = ORANGE) -> None:
    """The planner's stand-in for the robot."""
    q = torch.tensor(np.asarray(joints), dtype=torch.float)[None]
    centers = self.robot.sphere_centers(q, torch.tensor([carriage]))
    for name, c in centers.items():
      radii = np.asarray(self.robot.spheres[name])[:, 3]
      identity = torch.tensor([[1.0, 0, 0, 0]]).expand(c.shape[1], 4)
      world = compose(self.base.expand(c.shape[1], 7), torch.cat((c[0], identity), -1))[:, :3].numpy()
      for p, r in zip(world, radii, strict=True):
        self.sphere(p, float(r), BLUE if name in FINGER_LINKS else color)

  def frame(self, draw=None, forward: bool = True) -> np.ndarray:
    """Render; ``draw(self)`` adds shapes."""
    if forward:
      mujoco.mj_forward(self.model, self.data)
    self.renderer.update_scene(self.data, self.camera)
    if draw is not None:
      draw(self)
    return self.renderer.render().copy()


def label(image: np.ndarray, text: str) -> np.ndarray:
  from PIL import Image, ImageDraw, ImageFont

  picture = Image.fromarray(image)
  font = ImageFont.load_default(size=max(12, image.shape[0] // 24))
  draw = ImageDraw.Draw(picture)
  box = draw.multiline_textbbox((8, 6), text, font=font)
  draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(255, 255, 255))
  draw.multiline_text((8, 6), text, fill=(20, 20, 20), font=font)
  return np.asarray(picture)


def montage(images: list[np.ndarray], columns: int = 3) -> np.ndarray:
  h, w, _ = images[0].shape
  rows = (len(images) + columns - 1) // columns
  out = np.full((rows * h, min(columns, len(images)) * w, 3), 255, dtype=np.uint8)
  for k, image in enumerate(images):
    i, j = divmod(k, columns)
    out[i * h : (i + 1) * h, j * w : (j + 1) * w] = image
  return out


def save_image(path: Path, image: np.ndarray) -> None:
  from PIL import Image

  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(image).save(path)


def recording_video(
  scene: SceneConfig, data: Mapping[str, Any], model_file: Path, output: Path, width: int = 640, height: int = 480
) -> None:
  """Render a recording of ``recording.py`` with the model saved beside it. The green line is the path
  of the TCP."""
  import mediapy

  model = mujoco.MjModel.from_binary_path(str(model_file))
  for name in GEOMETRY:
    if name in data:  # Older recordings do not have it, and show the smallest object.
      getattr(model, name)[:] = data[name]
  view = SceneRenderer(scene, width, height, model)
  site = model.site(f"robot/{view.emb.tcp_site}").id
  view.look_at(np.asarray(scene.manipulated.nominal_pose[:3]) + [0, 0, 0.08], 1.0)
  stage = str(data["stage"])
  text = f"candidate {int(data['candidate_id'])}: " + ("success" if data["success"] else f"{stage}: {data['reason']}")
  trail: list[np.ndarray] = []
  frames = []
  for k in range(len(data["qpos"])):
    view.data.qpos[:], view.data.mocap_pos[:], view.data.mocap_quat[:] = data["qpos"][k], data["mocap_pos"][k], data["mocap_quat"][k]  # fmt: skip
    mujoco.mj_forward(view.model, view.data)
    trail.append(view.data.site_xpos[site].copy())
    frames.append(label(view.frame(lambda v: v.path(trail, GREEN), forward=False), text))
  view.close()
  output.parent.mkdir(parents=True, exist_ok=True)
  mediapy.write_video(str(output), frames, fps=round(1 / float(data["dt"])))
