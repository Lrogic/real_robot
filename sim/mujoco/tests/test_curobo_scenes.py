"""The fast way of giving cuRobo its scenes against cuRobo's own. Needs cuRobo, but no GPU."""

import numpy as np
import pytest
import torch

pytest.importorskip("curobo")

from curobo._src.geom.data.data_scene import SceneData
from curobo.types import DeviceCfg

from tabletop_sim.planning.curobo_scenes import LaneScenes, difference
from tabletop_sim.planning.geometry import object_parts
from tabletop_sim.planning.robot_model import compose, invert
from tabletop_sim.scene.config import load_scene_config
from tabletop_sim.scene.validation import pose_matrix
from tabletop_sim.tasks.grasp.env_cfg import CONFIGS_DIR

LANES = 4


def _scenes(name):
  scene = load_scene_config(CONFIGS_DIR / "scenes" / name)
  parts = {o.name: object_parts(o) for o in scene.objects}
  ground = np.linalg.inv(pose_matrix(scene.robot.base_pose))
  ground[2, 3] = -0.97
  boxes = sum(p.box is not None for v in parts.values() for p in v) + 1
  meshes = sum(p.box is None for v in parts.values() for p in v)
  data = SceneData.create_cache(LANES, DeviceCfg(device=torch.device("cpu")), cuboid_cache=boxes, mesh_cache=max(meshes, 1))
  return scene, LaneScenes(data, parts, scene.manipulated_object, ground)


@pytest.mark.parametrize("name", ["tape/tabletop_tape_box_ruler_wxai.yaml", "jenga/tabletop_jenga_tower_wxai.yaml", "cup/tabletop_cup_wxai_friction_grip_base8mm.yaml"])
def test_moved_scenes_equal_rebuilt_ones(name):
  scene, lanes = _scenes(name)
  g = torch.Generator().manual_seed(0)
  base = invert(torch.tensor(scene.robot.base_pose, dtype=torch.float)[None])
  # Other objects, poses, sizes and numbers of lanes each time, over what the time before left there.
  for n, held in ((LANES, False), (LANES, True), (2, False), (LANES, False)):
    names = [o.name for o in scene.objects if not (held and o.name == scene.manipulated_object)]
    nominal = torch.tensor([scene.object(m).nominal_pose for m in names], dtype=torch.float)
    move = torch.cat((0.1 * torch.randn(n, len(names), 3, generator=g), torch.randn(n, len(names), 4, generator=g)), -1)
    move[..., 3:] = torch.nn.functional.normalize(move[..., 3:], dim=-1)
    poses = compose(base.expand(n, len(names), 7), compose(nominal.expand(n, -1, -1), move))
    scales = torch.tensor([1.0, 0.9, 1.1, 1.05])[torch.randperm(LANES, generator=g)[:n]]
    lanes.move(names, poses, scales)
    fast, labels = lanes.contents(), [list(x) for x in lanes.data.meshes.names]
    for i in range(n):
      lanes.rebuild(i, names, {m: poses[i, k].double().numpy() for k, m in enumerate(names)}, float(scales[i]))
    worst, where = difference(fast, lanes.contents())
    assert worst < 2e-6, where
    assert labels == lanes.data.meshes.names
    assert fast["boxes/enable"].any()
