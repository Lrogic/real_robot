# Grasp compatibility reward (cup experiment)

The question: can a dense reward on the object-relative TCP pose make the existing PPO grasp
policy learn distinct, physically successful grasps of the same object without prescribing
the approach? Five cup grasp policies are trained, identical except for this reward and its
target (and, in the four with it, `reach` turned off). The baseline is trained without it, and four are trained with it: front, near rim,
left rim and right rim. Later work is meant to find compatible grasps automatically; here the
targets are specified by hand.

## The reward

The optional `grasp_compatibility` block of a grasp task JSON configures it; the schema and its
defaults are in `scene/config.py::GraspCompatibilityConfig`. The code is in
`tasks/common/mdp/grasp_compatibility.py`, which is object-agnostic. All quantities are
ground-truth sim poses in the robot base frame:

```
R_c   = closest_symmetric_quat(q_obj, canonical_quat, symmetry)   # tasks/common/mdp/symmetry.py
p_rel = R_c^T (p_tcp - p_obj),   q_rel = R_c^-1 q_tcp
e_p   = |p_rel - s p*|                     s: the env's size-variant scale
e_R   = 2 acos(clamp(|<q_rel, q*>|, 0, 1)) computed as 2 atan2(|v|, |w|) of q*^-1 q_rel
r_pos = f (1 - tanh(30 e_p))  + (1 - f) (1 - tanh(5 e_p))      fine + coarse
r_rot = f (1 - tanh(1.5 e_R)) + (1 - f) (1 - tanh(0.5 e_R))
r     = 0.25 r_pos + 0.25 r_rot + 0.5 r_pos r_rot
gate  = 1                               if the object is grasped (is_grasped)
        c + (1 - c) (1 - closure)       otherwise; closure 0 open, 1 closed
reward = gate r                         (the grasp_compatibility metric is the ungated r)
```

c is `closed_gripper_factor` (1, no gate, in every task; round 4 used 0.25 in the cup variants). For a
parallel-jaw gripper the object sits between the fingers at any grasp pose, so a closed gripper
holding nothing is never at a grasp, whatever the object: it keeps only the share c. The gate
scales with the opening instead of a threshold, so it needs no tuning to the object's width
(the cup's front grasp needs about 65 mm, a rim pinch 4 mm). c > 0 leaves a closed gripper
some approach signal, and closing on the object loses nothing once the grasp registers.
`reach` is not gated.

f is `fine_fraction` (0.5 in the cup tasks; the default 1 is the fine terms alone), and the
scales are `fine_position_scale`, `fine_rotation_scale`, `coarse_position_scale` and
`coarse_rotation_scale`. The fine terms give the sharp peak at the target but are flat beyond
about 10 cm and 60°. The coarse terms keep a slope out to about 30 cm and 180°, so the reward
also guides the approach. In the cup's grasp variants they replace `reach` (`w_reach` 0).
`reach` pulls the TCP toward the cup's centre, the likely reason the first round's right-rim
policy settled on a grasp about 4 cm from its target (see "Round 1" below).

| Error | r_pos fine only | r_pos blend | | Error | r_rot fine only | r_rot blend |
|---|---|---|---|---|---|---|
| 1 cm | 0.71 | 0.83 | | 15° | 0.63 | 0.75 |
| 5 cm | 0.10 | 0.43 | | 30° | 0.34 | 0.54 |
| 10 cm | 0.005 | 0.27 | | 60° | 0.08 | 0.30 |
| 20 cm | 0.000 | 0.12 | | 90° | 0.02 | 0.18 |
| 30 cm | 0.000 | 0.05 | | 180° | 0.000 | 0.04 |

The coarse position scale is `reach_scale`'s 5. The coarse rotation scale keeps 0.5 × π ≈ 1.6
inside tanh's sloped range. f = 0.5 is an even split, not tuned. From the ready pose the TCP
starts 8–22 cm and 2–90° from the targets: 62° for front, 90° for near rim and 2° for left and
right, since the ready pose already points the tool down. Fine only, the reward there is
0.004–0.02 (0.24 for left and right, all from the rotation term); blended it is 0.10–0.43.

The atan2 form is used because the float32 `acos` is off by about 1e-3 rad near zero error,
which is exactly where the reward peaks.

- The reward is added every step with weight `weight / reward_normalization` (1.0 / 10 in the cup tasks; the config default is 0.5). It is
  not gated on contact, grasp or lift.
- Every other reward term is unchanged. `reach` is off (`w_reach` 0) in the four grasp
  variants, whose coarse terms replace it, and kept (0.5) in the baseline.
- With the block absent or `enabled: false`, the reward and metric terms are exactly the
  existing ones (`test_grasp_compatibility.py`). Every grasp task file now writes the block out,
  disabled, as `test_checked_in_tasks_list_every_option` requires.
- The symmetry helpers (`closest_symmetric_quat` and the others) moved from
  `tasks/release/mdp/placement.py` to `tasks/common/mdp/symmetry.py`. `placement` re-exports
  them, so the release code is unchanged.

Metrics, only when the reward is enabled:

| Metric | Meaning |
|---|---|
| `grasp_compatibility` | Mean unweighted reward over all steps. |
| `grasp_position_error` | TCP position error to the target, in cm, averaged over grasped-and-lifted steps only. |
| `grasp_orientation_error` | TCP orientation error to the target, in degrees, averaged the same way. |

The two error metrics are computed by `GraspedLiftedPoseError` (`tasks/grasp/mdp/metrics.py`).
mjlab logs a metric as the mean over the envs that finish on a step, so this term keeps a
per-env sum and count of qualifying steps. A finishing env without any qualifying step reports
the mean of the finishing envs that have one, which leaves the logged value equal to the mean
over qualifying episodes only, never 0. Until the first grasped-and-lifted episode the value
is NaN, meaning no data yet. After that, a step on which no finishing env qualifies repeats the
last mean.

## The cup

- **Asset:** `assets/cup` (scene `configs/grasp/scenes/cup/tabletop_cup_wxai_friction_grip_base8mm.json`).
  The cup is 92 mm tall with its origin at mid-height. Its outer radius is 27 mm at the base,
  30.7 mm at mid-height and 35 mm at the rim. It has no handle, and its axis is about 1.1 mm off
  the origin.
- **Wall:** the visual mesh's wall is 1.2–1.5 mm thick and the base 1.8 mm. The 20 CoACD
  collision staves keep the interior hollow (no ray passes through them below the top 1 mm),
  and their wall is 1.4–3.7 mm thick (median 2.0–2.3 mm), because a convex stave fills in the
  wall's curve.
- **Mass:** the welded visual mesh is watertight with a material volume of 24.7 cm³. At about
  1.0 g/cm³ (a plastic or paper cup) that gives **25 g**, set as the scene's `mass`. The
  builder spreads it over the stave hulls (42.9 cm³) and scales it by s³ per size variant.
- **Pose:** upright, `[-0.25, 0, 0.0461]` with identity orientation, so the canonical
  orientation is `[1, 0, 0, 0]` with `symmetry: spin_z`.

## Changes from the jenga 10 Hz task

All five cup tasks start from `grasp_jenga_10hz.json` with these changes:

- **`grasp_max_closure` 0.9375 → 0.99** (a 0.8 mm tip gap). The finger tips close to a gap of
  0 at q = 0. A rim pinch stops at closure 0.952–0.967 (gaps of 2.7–3.8 mm on the collision
  wall, sizes 0.9–1.1), which the old threshold rejects. At 0.99 every pinch counts, and a
  gripper that closes on nothing still fails, since it reaches closure 1.
- **`object_reset_yaw_range_deg` 30 → 180.** The cup is symmetric about its axis.
- **`grasp_min_force` (0.2 N) and `grasp_max_angle_deg` (60°) are kept.** In the physics check
  every target passes both: rim pinches push each finger with 6–10 N, and front grasps with
  42 N.

Each of the four compatibility tasks differs from the baseline only in its enabled block and
`w_reach` 0 (`test_cup_tasks_differ_only_in_the_compatibility_block_and_reach`).

## Targets

The TCP (`ee_site`) is at the very fingertip. Its x axis is the approach direction and its y
axis the closing direction. The finger-tip boxes span 14.6 mm back from it. Targets are given
in the symmetry-corrected cup frame at size 1, and scaled by s.

| Variant | p* (m) | q* (w, x, y, z) | Notes |
|---|---|---|---|
| front | (0.015, 0, 0.010) | Ry(30°) = (0.9659, 0, 0.2588, 0) | Approach +x, pitched 30° down; closes across the diameter, TCP 15 mm past the axis. |
| near_rim | (−0.0315, 0, 0.016) | (0.5, 0.5, 0.5, −0.5) = Ry(90°)·Rx(90°) | Pointing down, closing along x, on the robot's side. |
| left_rim | (0, +0.0315, 0.016) | Ry(90°) = (0.7071, 0, 0.7071, 0) | Pointing down, closing along y. |
| right_rim | (0, −0.0315, 0.016) | Ry(90°) | Pointing down, closing along y. |

- **Rim targets:** straight down, with the TCP 30 mm below the rim top (z = +16 mm), at the
  middle of the wall there (r = 31.4 mm; the cup tapers, so the wall is 2 mm further in than at
  the rim). One finger is inside the cup (open tip at r = 8.5 mm) and one outside (r = 71.5 mm).
- **Front pitch:** horizontal is infeasible. At pitch 0 the IK does not converge near the
  table, because `joint_2` reaches its hard limit. From 17.5–20° every cell is within the hard
  limits. But at the near edge of the reset disk, 0.315 m from the base, `joint_2` stays below
  its soft limit (85 % of the range, which the `joint_pos_limits` penalty uses) until 30° with
  the TCP 10 mm above mid-height, or 32.5° at mid-height. 30° at +10 mm is the smallest
  inclination that keeps every cell inside the soft limits.
- **Rim depth and joint limits:** the limiting joint for the vertical rim grasps is `joint_3`,
  the wrist pitch (soft limit −76.5°, hard −90°), worst at the far edge of the disk with the
  largest cups. At 10 mm below the rim the left and right rims went up to 2.1° past it. At
  30 mm the shoulder and elbow fold more and the wrist bends less, so every cell is inside, by
  2.9° for left/right and 7.3° for near. Compared on 2026-12-21 against a 10° lean
  (80° pitch) at 10 mm and at 30 mm depth: the lean gave more joint margin (+14° to +22°), but
  the cup swung more in the left/right pinches (up to 16°), and at 30 mm the fully open inside
  finger touched the opposite wall of the smallest cups. Vertical at 30 mm held the cup best.

## Pre-training check

Run `scripts/view_grasp_targets.py` (plain mujoco: env `wxai_mjlab`, or locally
`mesh_collision`):

```bash
cd sim/mujoco
python scripts/view_grasp_targets.py --scene configs/grasp/scenes/cup/tabletop_cup_wxai_friction_grip_base8mm.json \
    --tasks configs/grasp/tasks/cup/grasp_cup_10hz_{front,near_rim,left_rim,right_rim}.json \
    --physics --png grasp_targets.png [--viewer grasp_cup_10hz_near_rim]
python scripts/view_grasp_targets.py --scene ... --sweep-pitch configs/grasp/tasks/cup/grasp_cup_10hz_front.json
```

It checks each target over the reset disk's centre and four edge points at sizes 0.9, 1.0 and
1.1:

- **IK:** damped least squares, reaching the target to within 1 mm and 1°, with every joint
  inside the soft limits.
- **Collisions** with the gripper open: none with the table or the cup for any target.
- **Physics:** the gripper closes over 0.5 s through its position actuator, then the arm lifts
  3 cm by following interpolated IK joint targets.

Physics results on 2026-12-21: training's `is_grasped` held before and after the lift in all
60 cases.

| Target | Lift (of 30 mm) | Slip | Tilt |
|---|---|---|---|
| front | 28.6–29.6 mm | 1.7–3.0 mm | 3–5° |
| near_rim | 25.6–26.7 mm | 2.9–4.3 mm | 5° |
| left_rim | 25.5–26.5 mm | 3.5–4.6 mm | 5–7° |
| right_rim | 26.5–27.5 mm | 2.0–4.9 mm | 3–7° |

The thin-wall pinches let the 25 g cup pivot a little in the grip. This is only a sanity check
that the targets and thresholds are achievable, not an evaluation.

## Round 1 (fine terms only, `reach` on)

Trained on 2026-12-21 at 4096 envs × 16 steps, gamma 0.98, seed 42, with `fine_fraction` 1
and `w_reach` 0.5 (commit f95dfa3). Front, near rim and left rim converged to their targets.
The right rim grasped and lifted as often, but somewhere else:

| | Left rim | Right rim |
|---|---|---|
| `grasped_lifted_frac` | 0.91 | 0.91 |
| `grasp_position_error` | 0.9 cm | 4.1 cm |
| `grasp_orientation_error` | 7° | 18° |
| `grasp_compatibility` | 0.66 | 0.23 |
| `Episode_Reward/reach` | 0.41 | 0.46 |
| `Train/mean_reward` | 49.4 | 44.0 |

Its higher `reach` puts the TCP nearer the cup's centre than the rim target. The target grasp
is worth more (left rim 49.4 against 44.0), but reaching it means letting go of a grasp that
already pays the grasp, lift and hold rewards, so PPO stayed: a local optimum. The fine terms
gave no signal beyond about 10 cm, so `reach`, centred on the cup, steered the approach. The
coarse terms and `w_reach` 0 are the change for round 2.

Round 3 (2026-12-22): the right rim with `weight` 0.5 (the other three keep 1.0). In round 2 the
near rim hovered at its target without grasping until iteration 100-200, and the right rim was
still at `grasped_frac` 0 at iteration 280, while a descent check (approach from 6 cm with the
gripper open, then close and lift) found the left and right rims physically identical. Halving
the weight makes hovering pay less against the grasp, lift and hold rewards. Trained with seeds
42 and 1, next to a seed-1 round-2 run at weight 1.0.

Rounds 2 and 3 on the right rim: one of five runs grasped (round 3, seed 42, 4096 envs: 0.96 cm,
7.7°, `grasped_lifted_frac` 0.91). The other four (round 2 seeds 42 and 1, round 3 seeds 1 and 42 at
8192 envs) never grasped. The outcome was set by iteration 50: the successes had `grasped_frac`
above 0.5 there, the failures 0, after which they settled at `grasp_compatibility` 0.77 (about
2 cm off) with the gripper closed and both fingers outside the right wall, and their entropy
collapsed. A closed gripper cannot reach a rim target (the wall would be between its closed
fingertips), and getting there takes opening, rising, crossing the wall and descending, each of
which lowers the reward on its own. Neither the weight nor 8192 envs changed this.

Round 4 (2026-12-22): `closed_gripper_factor` 0.25 in all four variants, `weight` 0.5 in all four
(the right rim's round-3 value). At the round-3 hover the gated reward is 0.19 closed against 0.77
open. All five tasks once, plus two more right-rim seeds.

Round 4 result: the gate kept the gripper open (mean gate about 0.998) and the rims hovered at
their targets open (left rim and right rim seed 1 at `grasp_compatibility` 0.89, about 0.6 cm
off) but never closed: all three right-rim seeds, the left rim and the near rim had
`grasped_frac` 0 at iteration 200, with entropy collapsing. Closing cost up to 75% of the
compatibility reward until a grasp registered, so the random closes that found the grasp in
round 2 were punished away. Front (0.90) and the baseline (0.92) grasped.

Round 5 (2026-12-23): the round-2 reward (coarse + fine, `w_reach` 0, no gate) with `weight` 0.5
in all four variants.

## Training and playback

```bash
# Cluster: all five, one GPU each (array 0-4: baseline, front, near_rim, left_rim, right_rim)
sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_cup_compat.sh
sbatch --array=2 .../train_grasp_cup_compat.sh        # one variant
sbatch --array=0,3 .../train_grasp_cup_compat.sh      # several

# Locally, from sim/mujoco (env wxai_mjlab), one variant:
python scripts/train.py --scene configs/grasp/scenes/cup/tabletop_cup_wxai_friction_grip_base8mm.json \
    --task configs/grasp/tasks/cup/grasp_cup_10hz_near_rim.json --agent.experiment-name grasp_cup_10hz_compat_near_rim

# Playback (VARIANT = baseline | front | near_rim | left_rim | right_rim; the baseline's task is grasp_cup_10hz.json):
python scripts/play.py --scene configs/grasp/scenes/cup/tabletop_cup_wxai_friction_grip_base8mm.json \
    --task configs/grasp/tasks/cup/grasp_cup_10hz_${VARIANT}.json \
    --checkpoint-file logs/rsl_rl/grasp_cup_10hz_compat_${VARIANT}/<run>/model_N.pt
```

Every variant uses seed 42 and the same hyperparameters. Its logs go to
`logs/rsl_rl/grasp_cup_10hz_compat_<variant>/<date>_<variant>/`. Compare the runs on
`grasped_lifted_frac`, `mean_hold_score` and the three metrics above.
