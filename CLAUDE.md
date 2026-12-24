# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

This repo is sim-to-real work for a Trossen WidowX AI (WXAI) arm. A grasp/lift/hold PPO policy is trained in MuJoCo (mjlab 1.6.0 with MuJoCo Warp) and deployed on the real arm. On the real arm, the object pose comes from FoundationPose tracking a RealSense D405. The camera is mounted on a second, parked "follower" arm. The current target object is a jenga block, and the current work is closing the sim-vs-real gap in arm control.

## Workspace outside this repo

The repo lives at `/home/luka/research/real_robot`. Code reaches sibling directories of `/home/luka/research` by relative path:

- `FoundationPose/` is a checkout imported at runtime by `vision/pipeline/foundationpose/multi_object_fp_tracker.py` (`--foundationpose-dir`).
- `assets/meshes/` holds the object meshes used by the setup stage's `--meshes-dir`.
- `trossen_arm/` is the driver source (Python package `trossen_arm`).
- HF SAM weights load offline from `/bigdata/luka/models/hf`.
- `sim/mujoco/logs/rsl_rl/` (git-ignored) holds the training runs. `manipulation/policy/options/grasp/<object>/config.yaml` and `options/release/<object>/config.yaml` point at checkpoints there.

The sim's object meshes (`jenga`, `tape_adjusted`, `box_ruler`) are copies inside the repo at `real_robot/assets/`, which every scene file's `asset_path` points at, so `sim/mujoco` trains from a plain clone (for example on a cluster).

## Conda environments

No single environment runs everything. Each script's docstring or `run.sh` names the env it needs. Interpreters are at `/opt/conda-envs/<env>/bin/python`.

| Env | Key packages | Used for |
|---|---|---|
| `wxai_mjlab` | mjlab, mujoco, torch, pytest | Sim training/play, sim tests, policy parity tests, sim-side experiments (`sim/mujoco/environment.yml`) |
| `wxai_planning` | `wxai_mjlab` + cuRobo V2 (Linux, CUDA) | Grasp discovery and release start generation (`sim/mujoco/environment_planning.yml`) |
| `wxai_mjlab_hw` | `wxai_mjlab` + `trossen-arm` | `sim2real/experiments/hardware_control`, `test_ik_arm.py` |
| `vision` | FoundationPose, HF SAM, pyrealsense2, trossen_arm, mujoco. **No mjlab, no pytest.** | `vision/run.sh` (camera pipeline and on-robot policy), vision unittests |
| `fp_robot` | trossen_arm, pyrealsense2, OpenCV 5 | Calibration capture, hardware-side sim2real experiments |
| `sam3` | OpenCV 4.x | Offline calibration (`review`/`calibrate` need `calibrateHandEye`, which OpenCV 5 dropped) |

## Commands

### Simulation (run from `sim/mujoco`, env `wxai_mjlab`)

```bash
python scripts/train.py --scene configs/scenes/jenga/tabletop_jenga_wxai.yaml \
    --task configs/grasp/tasks/jenga/grasp_wxai.yaml \
    --agent.experiment-name NAME [--agent.max-iterations N] [--agent.logger wandb]
python scripts/play.py --scene ... --task ... --checkpoint-file logs/rsl_rl/<exp>/<run>/model_N.pt
python scripts/view_scene.py --scene ... --task ... --agent zero|random [--static]
python -m pytest tests                                  # tests that build the env skip without CUDA
python -m pytest tests/test_reward_terms.py -k NAME     # single test

# Grasp-aware motion planning (env wxai_planning, needs CUDA; docs/grasp_planning.md). Both continue an interrupted run.
python scripts/check_planner.py                         # cuRobo against MuJoCo; exit 1 on a failure
python scripts/check_transport.py --output results/check_transport --variant default|full_speed|small_margin   # what carrying touches; --report compares
python scripts/discover_grasps.py --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --grasp-task configs/grasp/tasks/tape/grasp_tape_10hz.yaml --release-task configs/release/tasks/tape/release_tape.yaml \
    --output results/tape_hang [--debug]                # writes best_grasp.yaml, for a grasp task's grasp_compatibility.target_file
python scripts/visualize_grasps.py results/tape_hang    # pictures and videos of the run
# Release skill: generate start states once per (scene, task, grasp checkpoint), then train.
python scripts/generate_release_starts.py --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --task configs/release/tasks/tape/release_tape.yaml --grasp-checkpoint logs/rsl_rl/<exp>/<run>/model_N.pt
python scripts/view_goals.py --scene ... --task ...         # start poses, transport and release goal of a release task; R draws a new start
python scripts/view_release_starts.py --scene ... --task ... [--dataset PT] [--shuffle]   # step through the starts (arrow keys)
python scripts/train.py --skill release --scene ... --task ... --agent.experiment-name NAME
python scripts/play.py --skill release --scene ... --task ... --checkpoint-file ...
```

Each script parses its own flags first. The remaining flags go to mjlab's `TrainConfig`/`PlayConfig` (tyro). Logs are written to `logs/rsl_rl/<experiment_name>/` under the cwd. `--skill` (default `grasp`) picks the task; the grasp default scene and task are the jenga scene and `grasp_wxai.yaml`, the original policy's configuration. Configs are YAML files with comments: scenes in `configs/scenes/<object>/` (shared by grasp and release; `jenga`, `cube`, `cup`, `tape`), tasks in `configs/grasp/tasks/<object>/` and `configs/release/tasks/<object>/`, planning in `configs/planning/default.yaml`. The cube scene uses the jenga tasks; `cup` is the grasp compatibility experiment (`docs/grasp_compatibility.md`); `tabletop_tape_box_ruler_wxai.yaml` is the tape hung on a ruler taped to a box.

### Vision pipeline and on-robot policy (`vision/run.sh`, env `vision`)

```bash
cd vision
./run.sh --setup-track --save-path foundationpose_runs/run1 --camera parked --recovery   # mask objects on one frame, then track live
./run.sh --setup-track --save-path foundationpose_runs/run1 --camera move --recovery     # guide the camera arm by hand first
./run.sh --track --save-path foundationpose_runs/run1 --camera parked --recovery --manipulation grasp \
    --policy-control shadow [--manipulation-logging]
./run.sh --track --save-path foundationpose_runs/run1 --camera parked --recovery --manipulation sequence \
    --pick-goal [--sequence-safe] --policy-control shadow [--manipulation-logging]
```

`run.sh` activates the env, sets `PYTHONPATH=real_robot:real_robot/vision`, and forwards every flag to `pipeline.run_stages`, which runs the setup and/or track stage in one process. Its header comment is the flag reference. `--camera` is required and runs before anything else (`pipeline/robot_arm/camera_arm.py`). The follower is then held in position mode until the process exits. `parked` moves it to the parked calibration's joints. `move` puts it in gravity compensation with a live camera window; Enter or space locks it, and `T_base_camera = T_base_fbase @ F @ T_fee_camera` comes from the two-arm calibration. At exit, `move` returns the follower to the parked joints before it goes idle. `pipeline/camera_arm.yaml` points at both calibration files. Since 2026-11-26 those are the `*_joint_offsets_both_arms` re-solves, valid only while both arms' driver `position_offset` is set (`python -m calibration.joint_offsets`, `docs/arm_joint_offsets.md`); the previous entries are commented out beside them. The run folder's `camera_pose.json` records the mode and `T_base_camera`; `--track` must use the same mode, and `move` drives the follower back to the setup's joints. The manipulation sessions take `T_base_camera` from this pose. `--manipulation grasp` and `sequence` require `--recovery`, because pose trust comes from the SAM verdicts. Every invocation also copies what it ran with into `<run>/configs/<time>_<stage>/` (`pipeline/run_configs.py`): the command line and resolved options, git commit and diff, the camera arm and calibration files, the recovery config and, for `--manipulation`, its config and, for grasp and sequence, each option's config, resolved scene and task, and policy checkpoint with its `params/`. Run folders (`vision/foundationpose_runs/`) are git-ignored. Their layout is in `pipeline/run_folder.py`. With `--manipulation-logging`, the run folder also gets `policy_log.jsonl`, which `sim2real/experiments/smooth_control_test` analyzes.

### Calibration (`vision/calibration/run.sh`)

This is a ChArUco eye-to-hand calibration of the D405 against the manipulator base. `verify`, `record-follower` and `collect` touch hardware and run in `fp_robot`. `review`, `calibrate` and `generate` run offline in `sam3`. The result is `data/sessions/<name>/T_base_camera.json` (parked) or, from `collect-dual`/`calibrate-dual`, `T_follower_camera.json` (moving follower). The pipeline uses the two files named in `vision/pipeline/camera_arm.yaml`. Only `sessions/20261009_combined/session.json` is tracked in git.

### Other tests

```bash
# manipulation/policy: pytest. The tests add real_robot/ to sys.path themselves.
cd /home/luka/research && /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/policy/tests
#   test_ik_arm.py skips without trossen_arm (use wxai_mjlab_hw). test_obs_parity.py needs CUDA.
#   test_actor.py skips if the checkpoint of the grasp config named in policy/config.yaml is missing; test_release_obs.py's checkpoint
#   test likewise for options/release/config.yaml's release. test_options.py covers the goal, transport, the sequence, and the
#   jenga and tape releases (options/release/{jenga,tape}/config.yaml).

# sim monitor: the CPU sim and randomization against the Warp env (CUDA), and the tracker, rollouts and worker
# process on vision/foundationpose_runs/robust_grasp_tape_move_during. Needs the export (below); each test skips otherwise.
cd /home/luka/research && /opt/conda-envs/wxai_mjlab/bin/python -m pytest real_robot/manipulation/sim_monitor/tests

# vision: unittest, since the vision env has no pytest. Run from vision/.
cd vision && /opt/conda-envs/vision/bin/python -m unittest tests.test_recovery tests.test_tracking_loop -v
#   GPU + FoundationPose checks on a saved run folder: python -m tests.gpu_checks.check_recovery --save-path RUN

# hardware_control experiment: no hardware needed. Run from its directory.
cd sim2real/experiments/hardware_control && /opt/conda-envs/wxai_mjlab/bin/python -m pytest tests -q
```

The repo has no lint or format config. Don't run `ruff format` on `sim/mujoco`: it would reindent the 2-space code.

## Architecture

### Real-robot loop

Everything runs in one process: `pipeline.run_stages` (camera arm setup, then setup and/or `pipeline.track_stage`) → `pipeline.tracking_loop.track_live`. Each loop iteration does the following:

1. Read the newest RealSense frameset.
2. FoundationPose tracks every object (`multi_object_fp_tracker`: one estimator per object, shared networks; `--fp-mode` picks sequential or batched).
3. The optional `before_recovery` manipulation hook. The policy ticks here, so a SAM stall cannot age the frame it observes.
4. Optionally, SAM recovery (`pipeline/recovery/`) runs at `sam_fps`. It compares each SAM mask with the FP mesh silhouette and re-registers an object after `failure_limit` consecutive mismatches. Both block the loop (SAM about 60 ms, re-registration about 550 ms).
5. The other manipulation hooks (`pipeline/robot_arm/manipulation_hooks.py`: `on_mouse`, `after_recovery`, `on_key`, `draw`, `close`) plug in `manipulation/basic_manipulation` (click-to-follow test) or `manipulation/policy`. The policy's `after_recovery` takes the frame's SAM verdict into the pose trust that the next tick uses.

`manipulation/policy/session.py` runs a sequence of options one at a time (`options/sequence.py`), each at its own rate: a policy option at its task's `control_hz`, transport and hold at grasp's. The tick schedule, the step time (the sim-IK goal ramp) and the driver goal time switch when an option starts; startup warns when the rates differ. `--manipulation grasp` runs `[grasp]`; `--manipulation sequence` runs `[grasp, transport, release, hold]`. Each option (`options/base.py`) has a start condition, runs, and ends with success or failure. Success is checked on every tick with a not-untrusted pose and needs `success_ticks` (default 5, in each option's config) passing ticks in a row, so an option can end before its episode does; a policy option that uses up `episode_steps` without that fails:
- **grasp** (`options/grasp/`): the grasp policy. Its config is per object, like the sim configs: `options/grasp/jenga/config.yaml` and `options/grasp/tape/config.yaml`, and `options.grasp` in `policy/config.yaml` picks one. Each also names the tracked object (`object.tracked_name`) and its symmetry (`object.symmetry`: `box` for jenga, `none` for the tape, which uses the tracked pose as given). A sequence refuses a grasp whose object is not the release's. It succeeds when the object is within the task's `lift_threshold` of the lift goal.
- **transport** (`options/transport/`): IK waypoints with the gripper closed (lift, turn to the goal's symmetric copy closest to the held object, across, down). Where it ends follows the release task's `start.arrival`: `ball_cap` (jenga), `hover_height_m` above the goal; `offset` (tape), the goal moved by `start.offset_m` in the anchor frame (rebuilt from the goal: z up, yaw from its spin axis), carried across `carry_extra_m` above that point.
- **release** (`options/release/`): the release policy. Its config is per object (`options/release/jenga/config.yaml`, `options/release/tape/config.yaml`; `options.release` picks one), and its behaviour follows the checkpoint's task flags (`options/release/config.py`): `goal_symmetry` (`box`, or `spin_z`: the goal spun about its own z to the object's), `start.arrival` (the start region), `release_latch_open` (the first sent open is final) and `retreat_mode`. It succeeds when the object is within `release_pos_tol`/`release_rot_tol_deg` of the goal, the measured gripper is open (`release_max_closure`) and the TCP is clear: `clear_distance_m` from where it held the object, in the object frame (`retreat_mode` height), or `retreat_distance` from the object's centre (`distance`). The real arm has no finger contacts.
- **hold** (`options/hold/`): sends the last target (TCP and gripper) as a fixed absolute goal every tick. It never ends; `s` or `k` does.

The ready move (`s`) after a stopped sequence normally moves every joint at once. With a `reset` section in the release config (the tape's), it goes in stages instead (`ready_path.py`): the TCP straight up `lift_m`, then `joint_0` alone to the ready pose's, then the rest. That way the arm does not sweep through the released roll and its box.

Episodes count sent steps. Normally the next option starts on its own; with `--sequence-safe` the controller waits in `await_next` until `r`. A failure, or the last success, stops the arm at its measured pose (`holding`). The release goal is demonstrated with `--pick-goal` (`options/goal.py`): put the block at the goal and click it, so its tracked pose is saved to `<run>/release_goal.json`; then move it back and press Enter before arming. Later runs read that file. `policy/config.yaml` holds the arm-level settings (robot, embodiment, control, `sim_ik`, safety, the option config paths); each option has its own `config.yaml`. Each tick goes through these modules:

- `trust.py`: pose trust from the SAM verdicts.
- `object_pose.py`: the box-symmetry choice, against the training reset orientation when the grasp starts and the last trusted pose after that. It is shared across options.
- The active option. A policy option builds its own observation (`observations.py` for the shared terms and grasp's `GRASP_TERMS`, `options/release/observations.py` for the release layouts: `RELEASE_TERMS` (no `object_pose`, with `last_action`, the previous sent step's clipped arm action) or the older `RELEASE_TERMS_V1`, chosen from the checkpoint's `params/env.yaml`), then runs `actor.py` (the rsl_rl MLP and normalizer, evaluated in numpy, checked against the option's layout).
- `actions.py`: the absolute TCP goal.
- `controller.py`: the state machine and command gate (shadow/step/slow/full, holds on stale frames or untrusted poses).
- The arm. `control.ik_solver` picks how the goal reaches it:
  - `driver`: `arm.py` sends the goal to the driver's Cartesian IK.
  - `sim`: `ik_arm.py` re-solves the training IK from the measured joints at `sim_ik.inner_hz` and sends joint positions. With `sim_ik.interpolate_goal` the solves aim at a subgoal that moves from the step's start TCP to its goal over one policy step.

The object pose in the base frame is `T_base_camera @ center_pose @ to_origin`.

### Sim monitor (`manipulation/sim_monitor`, `--sim-monitor`)

A separate process predicts whether the grasp will succeed from the arm's current state. It displays and logs; it never commands the arm.
- **The real loop's side, `client.py`:** receives every policy tick through `PolicySession.tick_listeners` and writes it to the worker over a pipe. Before FoundationPose each iteration, it takes the worker's new results. It draws the newest in a strip under the policy's and logs each one to `<save-path>/sim_monitor.jsonl`, plus a `sim_monitor` event in `policy_log.jsonl`.
- **The worker, `worker.py`:** a child process running the same Python. At `rate_hz` (`config.yaml`, default 1, `--sim-monitor-hz`) it syncs `instances` CPU MuJoCo copies of the grasp env to the newest tick. Each copy gets:
  - one draw of the training randomization;
  - the tracked object pose shifted by a random ±`xy_jitter_m` in x and y;
  - the object raised out of the table if it overlaps it.

  It then rolls the grasp policy out in each on a fork pool of `workers` processes, up to `horizon_s`, and sends back the fraction that pass the grasp option's success rule.
- **Skipped ticks:** those outside the grasp option, and those where the object is held. Held means the gripper was last commanded closed and both fingers are within `held.finger_distance_m` of the tracked object; it lasts until the gripper is commanded open. The CPU sim cannot rebuild a grasp.
- **Plain mujoco and numpy, so the worker runs in the `vision` env:** `sim.py` (the training control loop, including mjlab's one-substep-old IK kinematics), `dr.py` (the randomization) and `rollout.py` (sync and rollout).
- **The model:** comes from `python -m manipulation.sim_monitor.export_model` (env `wxai_mjlab`, from `real_robot/`). It writes `models/<object>/scene.mjb` and `meta.json` (git-ignored) for the configured grasp option. Re-export after changing its checkpoint or task; the worker refuses a mismatch.
- **Testing without the arm:** `python -m manipulation.sim_monitor.replay RUN --episodes N` feeds a saved run's `policy_log.jsonl` through the same client and worker.

### Sim ↔ real parity (the key invariant)

The deployment re-implements the trained env's interface in plain numpy/mujoco instead of importing mjlab, because the `vision` env has no mjlab. Parity tests check each copy against the real mjlab code:

| Real side (`manipulation/policy/`) | Mirrors (`sim/mujoco/src/tabletop_sim/`) | Checked by |
|---|---|---|
| `observations.py` | Actor group of `tasks/grasp/env_cfg.py::_observations` and `mdp/observations.py`, as they were on branch `pre-grasp-release-unification` (37 values; see below) | `test_obs_parity.py` |
| `options/release/observations.py` | Actor group of `tasks/release/env_cfg.py::_observations` (relative poses, symmetric goal of `mdp/placement.py`: box or spin_z) | `test_release_obs.py` |
| `actions.py` | `ClippedDifferentialIKAction` (relative mode) and binary `GripperAction` in `tasks/common/mdp/actions.py` | `test_actions.py` |
| `ik.py` | mjlab `DifferentialIKAction.apply_actions`: one damped least-squares solve per 2 ms substep, 25 per policy step. Also the interpolated subgoal of `ClippedDifferentialIKAction` (`interpolate_goal`) | `test_ik_parity.py` |
| `actor.py` | rsl_rl `MLPModel`. It refuses to load if the run's `params/env.yaml`/`agent.yaml` disagree with the deployment. | `test_actor.py` |
| `config.yaml` `embodiment`/`sim_ik` | `EmbodimentCfg`/`IkDefaults` of `trossen_wxai_base_real` | `test_obs_parity.py`, `test_ik_parity.py` |

**The real side does not have the 2026-12-17 grasp layout yet.** The sim's grasp actor is now 40 values (`qpos, qvel, ee_pose, gripper_width, tcp_to_obj_pose, obj_to_goal_pos, last_action`); `manipulation/` still builds the older 37-value one. Older checkpoints still deploy, new grasp checkpoints are refused at load. `test_obs_parity.py` and the `manipulation/` tests and sim-monitor export that build the sim from an old run's `params/task.json` fail on main until it is ported; branch `pre-grasp-release-unification` has the matching sim, and is also where to play old grasp checkpoints.

A change to sim observations, actions, action scales, control rate, embodiment or IK settings needs the matching change on the real side, and the parity tests rerun in `wxai_mjlab`. `config.py` (`SkillConfig`) and each skill's config (`options/grasp/config.py`, `options/release/config.py`) derive control_hz, action scales, episode length, lift height, reset pose and the release placement from the same scene and task JSONs the policy was trained on. Skills must share the embodiment, base pose, `sim_dt` and action space; their control rates and action scales (`ee_pos_scale`, `ee_rot_scale`) may differ, and each option uses its own. `sim.scene` and `sim.task` in a skill's `config.yaml` are each either a path or null; null reads the copy the checkpoint's run saved (`params/scene.json`, `params/task.json`) and fails at load when the run has none (`tests/test_config_sources.py`).

### Simulation package (`sim/mujoco/src/tabletop_sim`)

- Environments are built from config files: a **scene file** plus a **task file** (YAML), passed to `tasks/grasp/env_cfg.py::make_grasp_env_cfg`, which returns an mjlab `ManagerBasedRlEnvCfg`.
  - The scene file sets the embodiment, action space, base pose, support surface and objects, each with its nominal pose, `symmetry` and `pose_randomization` (the reset ranges), and names the `manipulated_object` and the `reference_object` (an object or an `object_groups` entry) that goals are relative to. Its schema is in the docstring of `scene/config.py`.
  - The task file sets timing, action scales, rewards, domain randomization, curriculum, pose noise and size variants. `configs/grasp/tasks/jenga/grasp_wxai.yaml` is the default task: `train.py` uses it without `--task`, the tests build their variants from it, and on branch `pre-grasp-release-unification` it is the task the original (best) policy was trained on (since then it has the new observations and smoothness penalties). The other task files (variants and other objects' tasks, under `configs/grasp/tasks/<object>/`) are edited copies of it. Every task file, grasp and release, writes out every option (`test_config.py`, `test_release_config.py`). A training run saves its task as `params/task.json`. `docs/sim2real_control.md` lists the edits for each past run, and `sim/mujoco/tests/task_files.py` builds the tests' variants the same way. The options that model the real loop are off in that file: `object_pose_delay_s` (age of the pose the actor sees), `action_hold_probability` (control steps that keep the previous absolute goal), `w_table_contact` (robot-table contact penalty), `action.ee_goal_interpolation` (the IK tracks a subgoal that moves linearly from the TCP pose at the start of the control step to the goal; the real `sim_ik.interpolate_goal` for `ik_solver: sim`, with a startup warning when it differs from the checkpoint), `action.gripper_goal_time_s` (moves the binary gripper's target over that time as the driver does; the real `control.gripper_goal_time_s`), `w_gripper_switch` (penalty per open/close change), `action.command_delay_s` (delay of the IK joint targets) and `domain_randomization.joint_friction` (scales the model's arm joint dry friction at reset). The joint goal time the real loop sends (`sim_ik.goal_time_s`) has no sim model.
  - Unknown keys raise `ConfigError`.
  - The optional `grasp_compatibility` block (`GraspCompatibilityConfig`; enabled in the four cup compatibility tasks, whose targets are by hand, and in the seven tasks of `sbatch/train_grasp_all.sh`, whose `target_file` is a discovery result in `configs/grasp/targets/`; where enabled it replaces the `reach` reward, whatever `w_reach` says) adds a dense reward for a desired TCP pose relative to the object, a blend of sharp and broad `tanh` terms (`fine_fraction`), after the object's symmetric copy closest to a canonical orientation is chosen (`tasks/common/mdp/grasp_compatibility.py`, `symmetry.py`), and the `grasp_compatibility`, `grasp_position_error` and `grasp_orientation_error` metrics. Disabled, the rewards and metrics are unchanged. `scripts/view_grasp_targets.py` (plain mujoco) checks a target's IK, soft joint limits, collisions and a physical close-and-lift, and renders it. See `docs/grasp_compatibility.md`.
- `tasks/common/` holds everything grasp and release share: `env_cfg.py` (entities, actions, robot observations, smoothness and limit rewards, sensors, friction pairs, randomization events, sim settings), `mdp/` and `rl_cfg.py`. `tasks/grasp/` and `tasks/release/` import from it and never from each other (`test_config.py`). In both, the actor sees no object pose in the base frame, but `tcp_to_obj_pose` and `last_action`; the smoothness penalties `w_joint_vel` and `w_action_rate` are scaled by the curriculum difficulty, so a nonzero weight needs `curriculum.enabled`.
- Importing `tabletop_sim.tasks` registers one mjlab task per action space (`TASK_IDS` in `tasks/grasp/__init__.py`). `play.py` registers `WXAI-Grasp-Play` from any scene/task pair.
- The release skill (`tasks/release/`, task schema in `scene/release_config.py`) places a grasped object at `goals.release_goal_pose`, in the scene's reference object's frame, opens and backs away. It shares `tasks/common` with grasp. Every episode restores a row of a start-state dataset (`data/release_starts/`, git-ignored) that `scripts/generate_release_starts.py` makes: a grasp checkpoint picks the object up, cuRobo carries it to a perturbed `goals.transport_goal_pose`. The env refuses a dataset whose `.meta.json` was made with other goals, start settings, scene or size scales. Nothing registers at import: the scripts call `register_release_task`. The jenga tower and bridge tasks have `transport_goal_pose: null` until someone chooses one, and then need new datasets. The real side's release option reads only the older task layout (`start.arrival`), so a release trained now cannot be deployed yet.
- `planning/` is the motion planning shared by grasp discovery and start generation (`docs/grasp_planning.md`): `planner.py` is the interface, `curobo_planner.py` the only production planner (Linux, CUDA), `robot_model.py` derives the planner's robot from the MuJoCo model, `sim.py` wraps the grasp env, `executor.py` follows joint trajectories through the simulated actuators and `transport.py::transport_held_object` is the one way a held object is carried. `tests/joint_space_planner.py` and `tests/scripted_grasp_policy.py` are stand-ins for tests on a machine without CUDA; never use them for results. `tests/test_planning_sim.py` runs the physics on the CPU with `TABLETOP_TEST_CPU=1`.
- Embodiments (`embodiments/registry.py`) are the menagerie and Trossen WXAI models. Each has a `_real` variant whose `*_real_robot.xml` carries measured position-mode gains. The jenga scene uses `trossen_wxai_base_real`. `trossen_wxai_base_real_friction` (`wxai_base_real_robot_friction.xml`, scene `tabletop_jenga_wxai_friction.yaml`) is the same model with the arm joints' dry friction fitted by `sim2real/experiments/joint_step`. `trossen_wxai_base_real_friction_grip` (`wxai_base_real_robot_friction_grip.xml`, scene `tabletop_jenga_wxai_friction_grip.yaml`) adds the real gripper's 83 N squeeze, stiffer finger contacts and carriage mimic, and elliptic friction cones with impratio 10, so a gripped block does not creep or get slid down; train it with `action.gripper_goal_time_s: 0.5` (`docs/sim2real_control.md`, "The gripper's grip"). `tabletop_jenga_wxai_friction_grip_base8mm.yaml` is that scene with the robot base 8.1 mm above the table, so the table is at base z = -8.1 mm as on the real arm once its joint offsets are set (`docs/arm_joint_offsets.md`, section 7).

### sim2real experiments (`sim2real/experiments`)

These are standalone scripts. Each docstring says which env to launch from. `joint_step/` steps single joints on the arm (`run_hardware.py`) and in a model of it (`run_sim.py`); `fit.py` fits joint friction, command delay and how the driver treats a re-sent joint goal time, and `summarize.py` prints the comparison tables. Its `results/*.npz` sample logs are git-ignored. `gripper_force/` measures the real gripper's squeeze on a block (`run_hardware.py`, env `fp_robot`, moves only the gripper) and compares how a gripped block holds and slides across the sim models in the Warp training env (`run_sim.py`, env `wxai_mjlab`). `common/` holds shared driver, pose, prompt and IO helpers. `hardware_control/README.md` describes in detail what the training controller actually does: IK once per substep with no trajectory, the PD actuator response, and the `joint_3` soft limit at the ready pose. Read it before changing arm control. `hardware_control/results/` and the `object_frame` renders are git-ignored. The other experiments commit their result JSONs. Outside `experiments/`, `sim2real/sag_test/hold_z_sweep.py` (env `vision`, needs mujoco) holds a commanded height in position mode along +x with IK joint targets on the MuJoCo model, logs joint errors and compensation efforts, and asks for a ruler height at each stop; its findings are in `docs/arm_joint_offsets.md` section 2 and `docs/sim2real_control.md` ("Holding a position"). `sag_map.py` (same env) maps that height error over base direction (0 to -90 deg, the clear side), reach, height and tool pitch against a ruler, and `analyze_sag.py` fits reach-line, tilt, joint-compliance and joint-zero models with held-out errors; its dry run checks that the grid can tell the models apart. `refit_calibration_offsets.py` refits the parked and moving camera calibrations with joint offsets (reads the sessions only).

## Findings to read first

- `docs/sim2real_control.md`: what was tried to get smooth full-speed control on the real arm, the joint-step measurements (joint friction, command delay, goal-time behaviour), which policies worked, and definitions of the control settings (joint versus Cartesian goal time, IK goal interpolation, re-sent versus send-once commands).
- `docs/camera_calibration.md`: how the follower-mounted camera is calibrated. The parked calibration is about 1 mm. Letting the follower move (`run.sh collect-dual` / `calibrate-dual`) gives about 6 to 10 mm, because gear play in its joints moves the camera 0.5 to 1 deg without the joint readings changing. Idle mode drops a loaded arm.
- `docs/block_height_offset.md`: why the tracked block read about 13 mm high. The D405 depth read short, about 7 mm of height at the block. A tare calibration on 2026-11-13 (`python -m calibration.tare`, written to the camera's flash) fixed that to under 1 mm; check with `python -m calibration.check_depth` from `vision/`.
- `docs/arm_joint_offsets.md`: the arm reports its fingertip higher as reach and height grow (about 26 mm per metre of reach). It is a constant angle error on both arms, shoulder +1.71 deg and elbow -0.55 deg (true = reading + o), not gravity bending; with it corrected the table sits at a constant -8.6 mm. Evidence (ruler map, calibration refits, the bases' layout), what the offsets could be, and how to apply them with the driver's `position_offset`.

- `docs/grasp_planning.md`: grasp discovery and start generation with cuRobo: the workflow, installing cuRobo, adding a task, how a grasp is scored and chosen, and what replaced the old release config fields.
- `docs/grasp_compatibility.md`: the grasp compatibility reward and the five-policy cup experiment (`sbatch/train_grasp_cup_compat.sh`): the cup's geometry and 25 g mass, the four targets and why the front grasp is pitched 30°, `grasp_max_closure` 0.99 for thin-wall rim pinches, and the pre-training physics check.
- `docs/release_training.md`: the release skill. Why the bridge failed with the upright grasp (IK reachability), the tower test, the stiff-contact fix (`solref` [0.004, 1] in every scene), the flat-block grasp and its real-arm test (the real arm descends faster than sim, so large wrist turns flip the block), how the training pose noise compares with FoundationPose (per-step about 10× too large, persistent error underestimated), and the stable-release ideas not yet implemented.

`python -m pipeline.view_camera` (from `vision/`, env `vision`) shows the plain live camera feed.

## Conventions

- Quaternions are `(w, x, y, z)` with `w >= 0`. Pose JSON is `[x, y, z, qw, qx, qy, qz]`.
- Poses are in the robot base frame unless the name says otherwise. The table top is nominally base z = 0; on the real arm it is not exactly (`docs/arm_joint_offsets.md`).
- Transforms are named `T_<to>_<from>` (for example, `T_base_camera`). Units are m, rad and s.
- `sim/mujoco` uses 2-space indentation (mjlab style). Everything else uses 4 spaces.
- Relative paths inside YAML configs resolve against the YAML file's own directory.
- The manipulator is at `192.168.1.2` and the follower (camera) arm at `192.168.1.3` (`vision/calibration/config.yaml`).
- Hardware experiments are dry runs unless `--execute` is passed. The policy session starts in gravity compensation and moves only on the `s`/`r` keys. But `policy/config.yaml` sets `control.mode: full`, so pass `--policy-control shadow` or `--manipulation-dry-run` to never command the arm. Run anything that commands an arm only when the user asks for it and is at the arm.
