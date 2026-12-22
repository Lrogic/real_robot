#!/bin/bash
# Grasp compatibility experiment: five 10 Hz cup grasps, one per array index, identical except
# for the task's grasp_compatibility block (docs/grasp_compatibility.md).
#
#   index  variant    task (sim/mujoco/configs/grasp/tasks/cup/)
#   0      baseline   grasp_cup_10hz.json            (existing rewards only)
#   1      front      grasp_cup_10hz_front.json
#   2      near_rim   grasp_cup_10hz_near_rim.json
#   3      left_rim   grasp_cup_10hz_left_rim.json
#   4      right_rim  grasp_cup_10hz_right_rim.json
#
#   conda activate wxai_mjlab      # so the job can find conda
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_cup_compat.sh               # all five
#   sbatch --array=2 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_cup_compat.sh     # near rim only
#   sbatch --array=0,3 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_cup_compat.sh   # several
#   tail -f /scratch/st-sdutta10-1/$USER/real_robot/sbatch/grasp_cup_compat-<jobid>_<index>.out
#
# Every run uses the same seed and hyperparameters (overridable for all of them at once, as in
# train_grasp_tape.sh: NUM_ENVS=8192 STEPS=16 sbatch ...; TAG=round2 suffixes the run names). Each variant has its own experiment
# folder, sim/mujoco/logs/rsl_rl/grasp_cup_10hz_compat_<variant>/<run>/, so no two runs share a
# checkpoint or log directory; the offline W&B runs go to sim/mujoco/wandb/ (upload them with
# `wandb sync` from a login node).
#
# The jobs run whatever branch is checked out when each starts, not when it is submitted.

#SBATCH --job-name=grasp_cup_compat
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --mail-user=rogluka@gmail.com
#SBATCH --mail-type=ALL
# stdout and stderr, next to this script (%u user, %x job name, %A array job id, %a index).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%A_%a.out

VARIANTS=(baseline front near_rim left_rim right_rim)
TASKS=(
    grasp_cup_10hz.json
    grasp_cup_10hz_front.json
    grasp_cup_10hz_near_rim.json
    grasp_cup_10hz_left_rim.json
    grasp_cup_10hz_right_rim.json
)
INDEX=${SLURM_ARRAY_TASK_ID:?run this as an array job (sbatch, not bash)}
if [ "$INDEX" -lt 0 ] || [ "$INDEX" -ge ${#VARIANTS[@]} ]; then
    echo "array index $INDEX out of range 0-$((${#VARIANTS[@]} - 1))" >&2
    exit 1
fi
VARIANT=${VARIANTS[$INDEX]}
TASK=configs/grasp/tasks/cup/${TASKS[$INDEX]}

NUM_ENVS=${NUM_ENVS:-4096}
STEPS=${STEPS:-32}             # policy steps per environment per iteration
ITERATIONS=${ITERATIONS:-1000}
SEED=${SEED:-42}               # mjlab's default; the same for every variant
GAMMA=${GAMMA:-0.99}           # reward discount per policy step
EXPERIMENT=grasp_cup_10hz_compat_${VARIANT}  # folder under logs/rsl_rl
TAG=${TAG:-}                   # optional run-name suffix, e.g. TAG=round2: <date>_<variant>_round2
RUN_NAME=${VARIANT}${TAG:+_$TAG}
SAVE_EVERY=100                 # iterations between checkpoints, and between videos

ALLOC=st-sdutta10-1
REPO=/scratch/$ALLOC/$USER/real_robot

if [ -z "$CONDA_EXE" ]; then
    echo "conda not found: run 'conda activate wxai_mjlab' before sbatch" >&2
    exit 1
fi
source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
conda activate /arc/project/$ALLOC/$USER/conda_envs/wxai_mjlab || exit 1
set -eo pipefail

# Home is read-only on batch nodes, so every cache goes to scratch.
CACHE=/scratch/$ALLOC/$USER/cache
export WARP_CACHE_PATH=$CACHE/warp XDG_CACHE_HOME=$CACHE/xdg MPLCONFIGDIR=$CACHE/matplotlib
export WANDB_MODE=offline WANDB_CONFIG_DIR=$CACHE/wandb_config WANDB_DATA_DIR=$CACHE/wandb_data
mkdir -p "$WARP_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR"

cd "$REPO/sim/mujoco"
echo "job $SLURM_ARRAY_JOB_ID index $INDEX ($VARIANT) on $(hostname), started $(date)"
echo "branch $(git branch --show-current), commit $(git rev-parse --short HEAD)"
echo "experiment $EXPERIMENT, run $RUN_NAME, task $TASK"
echo "$NUM_ENVS envs x $STEPS steps, $ITERATIONS iterations, seed $SEED, gamma $GAMMA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --video-interval counts policy steps, hence the multiplication.
python -u scripts/train.py \
    --scene configs/grasp/scenes/cup/tabletop_cup_wxai_friction_grip_base8mm.json \
    --task "$TASK" \
    --num-envs "$NUM_ENVS" \
    --agent.experiment-name "$EXPERIMENT" \
    --agent.run-name "$RUN_NAME" \
    --agent.num-steps-per-env "$STEPS" \
    --agent.max-iterations "$ITERATIONS" \
    --agent.seed "$SEED" \
    --agent.algorithm.gamma "$GAMMA" \
    --agent.save-interval "$SAVE_EVERY" \
    --agent.logger wandb \
    --video True --video-interval $((SAVE_EVERY * STEPS)) --video-length 300 \
    --env.viewer.width 640 --env.viewer.height 480

echo "finished $(date)"
