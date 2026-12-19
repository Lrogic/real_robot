#!/bin/bash
# Train the 10 Hz jenga grasp (flat block) on a Sockeye batch GPU.
#
#   conda activate wxai_mjlab      # so the job can find conda
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_jenga.sh
#   tail -f /scratch/st-sdutta10-1/$USER/real_robot/sbatch/grasp_jenga-<jobid>.out
#
# Other sizes, without editing the file:
#   NUM_ENVS=8192 STEPS=16 sbatch .../train_grasp_jenga.sh
#
# The job runs whatever branch is checked out when it starts, not when it is submitted.
# Checkpoints, videos and params go to sim/mujoco/logs/rsl_rl/<experiment>/<run>/, the
# offline W&B run to sim/mujoco/wandb/ (upload it with `wandb sync` from a login node).

#SBATCH --job-name=grasp_jenga
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --mail-user=rogluka@gmail.com
#SBATCH --mail-type=ALL
# stdout and stderr, next to this script (%u user, %x job name, %j job id).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%j.out

NUM_ENVS=${NUM_ENVS:-4096}
STEPS=${STEPS:-32}             # policy steps per environment per iteration
ITERATIONS=${ITERATIONS:-1000}
SEED=${SEED:-42}                # mjlab's default
GAMMA=${GAMMA:-0.99}             # reward discount per policy step
EXPERIMENT=${EXPERIMENT:-grasp_jenga_10hz_unified}  # folder under logs/rsl_rl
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
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "branch $(git branch --show-current), commit $(git rev-parse --short HEAD)"
echo "experiment $EXPERIMENT"
echo "$NUM_ENVS envs x $STEPS steps, $ITERATIONS iterations, seed $SEED, gamma $GAMMA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --video-interval counts policy steps, hence the multiplication.
python -u scripts/train.py \
    --scene configs/grasp/scenes/jenga/tabletop_jenga_flat_wxai_friction_grip_base8mm.json \
    --task configs/grasp/tasks/jenga/grasp_jenga_10hz.json \
    --num-envs "$NUM_ENVS" \
    --agent.experiment-name "$EXPERIMENT" \
    --agent.num-steps-per-env "$STEPS" \
    --agent.max-iterations "$ITERATIONS" \
    --agent.seed "$SEED" \
    --agent.algorithm.gamma "$GAMMA" \
    --agent.save-interval "$SAVE_EVERY" \
    --agent.logger wandb \
    --video True --video-interval $((SAVE_EVERY * STEPS)) --video-length 300 \
    --env.viewer.width 640 --env.viewer.height 480

echo "finished $(date)"
