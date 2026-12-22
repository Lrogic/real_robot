# Grasp-aware motion planning

Grasp (RL) → transport (motion planner) → release (RL). A motion planner, cuRobo V2, carries the
object between the two policies. The same planner searches, offline, for the grasp that the grasp
policy should learn, and generates the states the release policy starts from. A new task needs
meshes and config files, no code.

```
scene + grasp task + release task + planning config
   │
   ├─ discover_grasps.py ──► best_grasp.yaml ──► grasp task: grasp_compatibility.target_file ──► train.py
   │                                                                                             │ checkpoint
   └─ generate_release_starts.py ◄───────────────────────────────────────────────────────────────┘
          └─► release start dataset ──► train.py --skill release
```

Code: `sim/mujoco/src/tabletop_sim/planning/`. None of this runs on the real arm yet.

**Status (2026-12-22).** Everything around the planner was tested physically on a machine without a
GPU, with a small stand-in planner from the tests (`tests/joint_space_planner.py`). cuRobo itself
needs CUDA and runs on Sockeye's V100s: a small discovery finished there, but carrying still touches
the scene too often ("Known limits"). No discovery has been run at full scale, and no policy trained
from its result.

## The workflow

From `sim/mujoco`, env `wxai_planning`. The tape is the example.

```bash
# 0. Once per machine: does cuRobo work, and agree with MuJoCo?
python scripts/check_planner.py

# 1. Search for the grasp (--debug: a small run first)
python scripts/discover_grasps.py \
    --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --grasp-task configs/grasp/tasks/tape/grasp_tape_10hz.yaml \
    --release-task configs/release/tasks/tape/release_tape.yaml \
    --output results/tape_hang

# 2. Look at it: pictures and videos in results/tape_hang/visualizations (no GPU needed)
python scripts/visualize_grasps.py results/tape_hang

# 3. Train the grasp towards it. In a copy of the grasp task:
#      grasp_compatibility:
#        enabled: true
#        target_file: ../../../../results/tape_hang/best_grasp.yaml   # relative to the task file
python scripts/train.py --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --task configs/grasp/tasks/tape/<the copy>.yaml --agent.experiment-name grasp_tape_hang

# 4. Start states for the release, from the trained grasp
python scripts/generate_release_starts.py \
    --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --task configs/release/tasks/tape/release_tape.yaml \
    --grasp-checkpoint logs/rsl_rl/grasp_tape_hang/<run>/model_N.pt
python scripts/visualize_grasps.py results/tape_hang starts --dataset data/release_starts/tape_wxai.pt

# 5. Train the release
python scripts/train.py --skill release --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --task configs/release/tasks/tape/release_tape.yaml --agent.experiment-name release_tape_hang
```

On the cluster: `sbatch/check_planning.sh`, `check_transport.sh` (why carrying touches things), `discover_grasps.sh` and `generate_release_starts.sh`.
Discovery and start generation save as they go: started again with the same settings, they continue.
With other settings they refuse, unless `--restart` discards the old run.

## Installing cuRobo

Linux, an NVIDIA GPU newer than Turing, driver 580.65.06 or later (`nvidia-smi`). A separate env
leaves the existing ones alone:

```bash
cd sim/mujoco
conda env create -f environment_planning.yml          # cluster: --prefix /arc/project/st-sdutta10-1/$USER/conda_envs/wxai_planning
conda activate wxai_planning
python -c "import curobo; print(curobo.__version__)"
python scripts/check_planner.py                       # or sbatch sbatch/check_planning.sh
```

cuRobo is pinned to the commit the wrapper was written against (after v0.9.0). `check_planner.py`
should print `PASS` on every line: FK errors far below 0.1 mm and 0.05 deg, most random reachable
goals planned, no path through the scene, both kinds of unreachable goal refused.

## Adding a task

1. **Meshes** in `assets/<object>/`: a visual mesh and convex collision parts
   (`scripts/decompose_mesh.py`, `view_collision.py`). The planner uses exactly the parts MuJoCo
   collides with, so a hole that the decomposition closes is closed for both.
2. **Scene** (`configs/scenes/<object>/`): all objects at nominal poses, `manipulated_object`,
   `reference_object` (what goals are relative to; an `object_groups` entry for several objects that
   move together), and per object `symmetry` and `pose_randomization`.
3. **Grasp task** (`configs/grasp/tasks/<object>/`): a copy of an existing one. Leave
   `grasp_compatibility` disabled until there is a target.
4. **Release task** (`configs/release/tasks/<object>/`): `goals.release_goal_pose` (after the release) and
   `goals.transport_goal_pose` (held, just before it), both in the reference object's frame, with a
   tolerance; `start.transport_goal_noise`.
5. `visualize_grasps.py RUN collision` after a `--debug` run shows the planner's geometry.

Symmetry must leave the task unchanged, not just the shape. `spin_z`: any turn about the object's
own z (bowl, cup, mug tree with a single post). `box`: half turns about its axes. `none`: anything
with a handle, a front or an opening on one side.

## How a grasp is chosen

`configs/planning/default.yaml` lists every setting. The numbers are first guesses, not calibrated.

| Stage | What | Where |
|---|---|---|
| sample | Approach uniform over the area of the configured part of the sphere, uniform roll. The object's vertices projected onto the gripper's axes give a 10 × 10 grid across and 5 fingertip depths; one cell each. A random gap from the list. | `sampling.py` |
| geometry | Open gripper against the object, table and reference: no overlap beyond 1 mm, some object between the pads. | `sampling.py` |
| IK | A collision-free arm posture within the policies' soft joint limits. Optional: one at the transport goal too (`preliminary_transport_ik`). | cuRobo |
| plan | Ready pose → open gripper at the grasp. No pre-grasp point, approach direction or straight line. The object stays an obstacle. | cuRobo |
| nominal | Close, lift to the grasp task's goal, hold, transport, all physical. | MuJoCo + cuRobo |
| perception | 20 trials with the grasp task's pose noise. The planner aims at the perceived object. | |
| workspace | 50 trials with the scene's placement ranges. | |
| disturbance | 20 trials of shaking after the lift, then transport. | |
| combined | 100 trials with everything, plus the physics ranges and size variants. | |
| finalists | The best 5 again on 200 combined trials of their own. | |

- A trial succeeds if the object was grasped, lifted, held and transported. Failed plans and grasps
  count as failures. Every candidate gets the same trials.
- A candidate goes on after perception and workspace with at least `min_progress_rate`, and after the
  disturbance test with at least `min_success_rate` (0.90). If none is left, the run says so,
  writes no `best_grasp.yaml` and exits with an error.
- The winner has the highest combined success rate on the finalists' own trials. Among those within
  one standard error of it, the one that slipped least wins.
- A disturbance the arm cannot perform (joint limits, speed, acceleration, collision) is drawn again
  up to `max_resamples` times, then the trial is left out: outcome 2 in `trial_results.npz`. A rate from fewer than
  `min_valid_fraction` valid trials does not qualify.
- More than `max_candidates` nominal successes are thinned to a spread of different grasps.
- The scores never enter the PPO reward. It only gets the target pose.

**What the planner knows:** the object's size, the poses of the reference objects, and the object's
pose as perceived (noisy in the perception and combined trials, at the grasp, the lift and the
transport). **What it does not:** the perception error, mass, friction, actuator gains, joint friction.
The mass follows the size variant. Object-relative grasp positions scale with the object's size, as in the reward.

Two differences from what the trained policy will do: the search closes from the candidate's gap,
the policy always from fully open (`initial_gripper_opening_m` in the result is information, and a
grasp that needs a narrow gap may not suit the policy); and the search approaches along planned
paths. `grasp_compatibility`'s target is the intended TCP pose. The achieved one, which shifts as
the fingers close, is reported beside it.

### Results

- `best_grasp.yaml`: object, `target_position`, `target_quaternion`, opening, success rates and how
  far the achieved grasps were from the target. Nothing is written into a task config.
- `ranked_grasps.json`: every candidate that reached the robustness tests.
- `trial_results.npz`: every trial: `<test>/outcome` (-1 not run, 0 failed, 1 succeeded, 2 infeasible
  disturbance), `<test>/stage` and `reason` of the failure, slip, errors, achieved grasps.
- `summary.json`: the funnel, failure counts and throughput. `resolved_configs/`: copies that load.
- `visualizations/`. One trial again, as a video (needs the GPU):
  `python scripts/visualize_grasps.py RUN replay --candidate ID --test combined --trial 3`.
  It has the same start, noise and physics, but plans anew: a borderline trial can end differently.

## Release starts

`release_starts.py`. One wave: reset the whole scene with the release task's physics and sizes → run
the grasp policy through its own action interface until the objects are held steadily → draw
destinations around the transport goal → plan and execute the transport → wait a random number of
steps → check → save. The checks: grasped, moved at most 10 mm / 10 deg in the grip, within
`transport_goal_tolerance` of the destination it was sent to, no contact between the robot or the
object and the table or reference, reference not displaced.

The end of a run counts every attempt as `grasp policy`, `planning`, `transport` or `settling`
failure with its reason, so a weak policy and an unreachable goal look different. A grasp gets
`goal_attempts` destinations; a run gets `max_waves` waves, and stops after five without a single row.

The dataset holds the joints, their velocities and last position targets, the object's and references'
poses and velocities, the physics multipliers and size, the release goal (unperturbed), and the
destination. The release env restores all of it and refuses a dataset made with other goals, noise,
scene or physics ranges.

## How the pieces work

- **`robot_model.py`** derives the robot for the planner from the embodiment's MuJoCo model: a URDF,
  collision spheres, joint limits (the policies' soft limits), the speed limits of the Trossen URDF. TCP: `ee_site`, x is the approach,
  the fingers close along y. Its FK agrees with MuJoCo to 1e-15 m. Acceleration limits are published nowhere: `max_acceleration` is a guess.
  Its spheres fill the MuJoCo collision shapes: 40 per finger (`finger_spheres` overrides it), 54 for the
  rest. cuRobo grows them by 5 mm for self-collision, so link pairs that are always closer than that are ignored; and the base's
  are 5 mm smaller for the scene, because it stands on the table.
- **cuRobo's own sphere fit** (MorphIt; runs on the CPU too) takes the count as a maximum and prefers few large spheres. Compared on
  2026-12-22, tape scene, 6000 random postures against MuJoCo's contacts: for the arm links it misses 1 of 1809 collisions
  with 43 spheres, the rule 12 with 54; it refuses 1.3% of the free postures, the rule 0.7%. `arm_spheres: curobo` uses it. On a finger
  it gives 6 spheres that stick out 10 mm on each side, on the tape 26 that stick out 14 mm, and it fills the cup, so those keep ours.
- **GPU memory.** Measured on a 32 GB V100 (2026-12-22): `batch_size` 8 took 9.1 GiB, 16 took 16.7, 32 did not fit, and 16
  was no faster than 8, so 8 is the default. What holds it is not known yet: `check_planner.py --memory` lists it by the
  lines of cuRobo that asked. `max_motion_s: 10` gives paths of 521 steps of 0.02 s; a motion that needs longer is refused.
- **`contacts.py`** measures distances between MuJoCo's own collision shapes, and says what touched what in a motion: the
  force, the overlap, when, and whether the plan already touched there or the arm left a clear plan. `check_planner.py`
  judges the plans with it, not with the planner's spheres. MuJoCo's `mj_geomDistance` returns 0 for about 2% of the box pairs
  that are really centimetres apart; `RealShapes._distance` works around it.
- **`geometry.py`**: objects as the convex parts of their decomposition, never one hull. A carried object
  becomes 100 spheres in the gripper (`held_object_spheres`), because cuRobo takes only obstacles as meshes, not
  what moves with the arm. They are up to 2 mm larger than the object in places, and leave up to 8 mm of
  the tape roll out in others (5 mm with 200 spheres). `null` takes as many as cuRobo's own rule, one per 15 cm³ of
  the bounding box, 3 to 100. For the tape that is 28, which leave out up to 19 mm: more than the margin.
- **`planner.py`** is the interface (`update_world`, `solve_ik`, `plan_to_tcp_pose`, `attach_object`,
  `plan_to_object_pose`, `detach_object`, `validate_trajectory`), **`curobo_planner.py`** the solver.
  Every problem has its own world, so `batch_size` (8) different scenes are solved together. The arm and the
  gripper's body keep a 5 mm margin, the fingers none, or no grasp could be planned. The carried object
  keeps `held_object_margin_m` (10 mm) in the transport, none in the lift and the shaking. `finger_margin_m` (0) does the
  same for the fingers.
  Spheres already in contact at the start of a motion (an object standing on the table) shrink until
  they are clear.
- **`executor.py`** writes joint position targets every physics step (`command_hz` for a slower rate),
  where the policies' IK writes them: gains, friction, encoder bias, command delay and the timed
  gripper act as in training. It takes over from the policy's last targets without a jump. At the
  end of a motion the target goes a little past the goal, because joint friction makes the arm creep.
- **`transport.py`**: `transport_held_object`, the only way an object is carried: lifts, transports and
  release starts. It measures `T_EO = T_WE⁻¹ T_WO`, tries the goal's symmetric copies from the closest, plans, executes, and
  judges the result by the actual pose. A lift has only a goal position: the object turns as little
  as the arm can manage, since joint 3's soft limit does not let a gripper pointing down rise far.

Nothing attaches the object to the gripper in MuJoCo.

## Known limits

- **Some transports planned by cuRobo touch the scene, and the cause is open.** On Sockeye (2026-12-22, `check_planning.sh`)
  the small discovery found 5 robust grasps of 2000 candidates, but the two physics tests failed: in the start generation 13 of
  36 transports ended in `robot_collision`. `sbatch/check_transport.sh` carries the tape through the same situations as now, with
  5 mm for the fingers, with that and cuRobo's arm spheres, and with 5 mm at half the speed, and reports every contact. Not run yet.
- **Contact on the way to the transport goal.** In a small run with the stand-in planner, the tape touching the box or
  ruler (`transport: object_collision`) was the most common failure of the grasps that worked. The one looked at passed
  within 1 mm of the ruler's tip. That was before `held_object_margin_m` and with 96 spheres; no run has been made
  since with that planner.
- **The arm does not stay on its planned path.** In three transports with the stand-in planner (2026-12-22, `velocity_scale` 0.5)
  joints 0 to 2 lagged their targets by up to 0.1 rad, the others less, so the TCP ran 7, 15 and 18 mm beside the path while it
  moved, and was back on it at the end. That is more than any margin here. `check_transport.py` prints it for cuRobo's plans.
- **A transport goal must be clear of the scene by `held_object_margin_m`**, or no plan exists. The tape's is 27 mm
  clear; about 3% of its perturbed goals (`transport_goal_noise`) are not clear enough, so start generation uses
  another draw for those.
- **Most grasps of the tape do not hold it.** 19 of 26 in the small run failed before the transport. The three that
  worked slip 3 to 9 mm and 5 to 9 deg, near the limits of 10 mm and 10 deg.
- **Zero actions let a held roll sink** at about 6 mm/s in the release env: the relative IK action
  starts each step from the measured pose, so nothing holds the weight. This is the existing
  controller, not the start states, which are at rest.
- Selection uses the planner's grasps, not a trained policy's. Whether the policy reproduces
  the target is only known after training.

## Migrating a release task

Tasks from before 2026-12 described an anchor and a scripted approach. Now:

| Before | Now |
|---|---|
| `scenes/` under `configs/grasp` and `configs/release`, JSON | one `configs/scenes/<object>/`, YAML with comments |
| `placement.relative_objects`, anchor disk and yaw | scene: `reference_object` (or a group), each object's `pose_randomization` |
| `goal_symmetry` in the task | scene: `symmetry` of the object |
| goal in the anchor frame | `goals.release_goal_pose` in the reference object's frame |
| `start.arrival`: `ball_cap`, `offset` | `goals.transport_goal_pose` and `start.transport_goal_noise` |
| reset disk and yaw in the grasp task | scene: `pose_randomization` |

The two jenga release tasks have no `transport_goal_pose` yet (null): the old configs described a
region, not a pose. Discovery and start generation refuse them until it is set. The bridge also needs
care: at the extremes of its randomization the block clears a support by only 1.4 mm.

Old datasets have to be generated again. Old checkpoints keep their own copy of the configs and deploy
as before, but the real arm's release option does not know the new goals yet, so a release
trained with them cannot be deployed.

## Tests

```bash
cd sim/mujoco
python -m pytest tests                                       # physics and cuRobo tests skip without a GPU
TABLETOP_TEST_CPU=1 python -m pytest tests/test_planning_sim.py -n 3 --dist loadscope   # physics on the CPU, slow
```
