"""Check a scene config: print a model summary, then either run the task env
with a zero / random agent, or open the plain MuJoCo viewer on the reset state.

  python scripts/view_scene.py [--skill grasp|release] [--scene JSON] [--task JSON] [--agent zero|random]
                               [--viewer auto|native|viser] [--static [--show-collision]] [--no-viewer]

--show-collision (with --static) draws what collides instead of what is seen: every geom with a
nonzero contype or conaffinity gets a colour (cycling per geom, so convex parts stand apart) and
is shown by default, and the visual-only geoms are hidden. The scene builder makes object
collision geoms fully transparent, so the viewer's group toggles alone cannot show them.
"""

from __future__ import annotations

import argparse

import mujoco
from mjlab.scene import Scene, SceneCfg
from mjlab.scripts.play import PlayConfig, run_play
from tabletop_sim.embodiments import build_entity_cfg, get_embodiment
from tabletop_sim.scene import ACTION_SPACES, load_scene_config, scene_entity_cfgs
from tabletop_sim.tasks.grasp import register_play_task
from tabletop_sim.tasks.grasp.env_cfg import DEFAULT_SCENE, DEFAULT_TASK
from tabletop_sim.tasks.release import env_cfg as release_env_cfg


_COLLISION_COLORS = (
  (0.90, 0.30, 0.25), (0.25, 0.60, 0.90), (0.35, 0.80, 0.35), (0.95, 0.75, 0.20),
  (0.70, 0.40, 0.85), (0.20, 0.80, 0.80), (0.95, 0.50, 0.70), (0.60, 0.60, 0.60),
)


def _show_collision_geoms(model: mujoco.MjModel) -> None:
  """Colour every colliding geom and put it in group 0 (shown by default); hide the visual-only
  geoms. Only rendering fields change, so the physics is the same."""
  colliding = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
  for i, g in enumerate(colliding.nonzero()[0]):
    model.geom_rgba[g] = (*_COLLISION_COLORS[i % len(_COLLISION_COLORS)], 0.8)
    model.geom_group[g] = 0
  model.geom_rgba[~colliding, 3] = 0.0
  print(f"  showing {int(colliding.sum())} collision geoms, hiding {int((~colliding).sum())} visual ones")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--skill", choices=("grasp", "release"), default="grasp")
  parser.add_argument("--scene", default=None, help="scene JSON (default: the skill's)")
  parser.add_argument("--task", default=None, help="task JSON (default: the skill's)")
  parser.add_argument("--action-space", choices=ACTION_SPACES, default=None)
  parser.add_argument("--agent", choices=("zero", "random"), default="zero")
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--viewer", choices=("auto", "native", "viser"), default="auto")
  parser.add_argument("--static", action="store_true", help="plain MuJoCo viewer, no env")
  parser.add_argument(
    "--show-collision", action="store_true",
    help="with --static: show the collision geoms, coloured per geom, and hide the visual ones",
  )
  parser.add_argument("--no-viewer", action="store_true", help="only print the summary")
  args = parser.parse_args()
  release = args.skill == "release"
  args.scene = args.scene or str(release_env_cfg.DEFAULT_SCENE if release else DEFAULT_SCENE)
  args.task = args.task or str(release_env_cfg.DEFAULT_TASK if release else DEFAULT_TASK)

  scene_cfg = load_scene_config(args.scene)
  emb = get_embodiment(scene_cfg.robot.embodiment)
  entities = scene_entity_cfgs(scene_cfg, build_entity_cfg(emb))
  model = Scene(SceneCfg(num_envs=1, entities=entities), device="cpu").compile()

  print(f"scene '{scene_cfg.scene_name}' with embodiment '{emb.name}'")
  print(f"  entities: {list(entities)}")
  print(f"  nbody={model.nbody} njnt={model.njnt} ngeom={model.ngeom} nu={model.nu} ncam={model.ncam}")
  for obj in scene_cfg.objects:
    body = model.body(f"{obj.name}/{obj.name}")
    print(f"  {obj.name}: mass={float(body.mass[0]):.4f} kg, {len(obj.initial_poses)} initial pose(s)")

  if args.show_collision and not args.static:
    parser.error("--show-collision needs --static")
  if args.no_viewer:
    return
  if args.static:
    if args.show_collision:
      _show_collision_geoms(model)
    import mujoco.viewer

    data = mujoco.MjData(model)
    if model.nkey > 0:
      mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    mujoco.viewer.launch(model, data)
    return

  if release:
    from tabletop_sim.tasks.release import register_release_task

    task_id = register_release_task(args.scene, args.task, args.action_space, args.num_envs)
  else:
    task_id = register_play_task(args.scene, args.task, args.action_space)
  run_play(task_id, PlayConfig(agent=args.agent, num_envs=args.num_envs, viewer=args.viewer))


if __name__ == "__main__":
  main()
