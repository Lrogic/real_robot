#!/bin/bash
# Train the grasp of every task at once on Sockeye, one job per array index, each towards the best grasp that
# discovery found for it: the task's grasp_compatibility.target_file, in configs/grasp/targets/.
#
#   index  name               what
#   0      mug_tree           the mug, to hang on the mug tree
#   1      cup_pour           the cup, to pour (found with a placeholder pouring goal)
#   2      apple_basket       the apple
#   3      pear_basket        the pear
#   4      cup_stack          the cup, to put inside another
#   5      cup_pyramid_base   the cup, as a base of the pyramid
#   6      cup_pyramid_top    the cup, as the top of the pyramid
#
#   conda activate wxai_mjlab      # so the job can find conda
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_all.sh                # all seven
#   sbatch --array=4 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_all.sh      # one
#   sbatch --array=2,3 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_all.sh    # several
#   tail -f /scratch/st-sdutta10-1/$USER/real_robot/sbatch/train_grasp_all-<jobid>_<index>.out
#
# Every run uses the same seed and hyperparameters (overridable for all of them at once: NUM_ENVS=2048 STEPS=16
# sbatch ...; TAG=round2 suffixes the run names). Each task has its own folder,
# sim/mujoco/logs/rsl_rl/FIVE_TASK_GRASP/<name>/<run>/; FOLDER=NAME sbatch ... puts them all under
# logs/rsl_rl/NAME/ instead. The offline W&B runs go to sim/mujoco/wandb/ (upload them with `wandb sync` from a login
# node).
#
# The jobs run whatever branch is checked out when each starts, not when it is submitted.

#SBATCH --job-name=train_grasp_all
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --array=0-6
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

# name | scene (configs/scenes/) | grasp task (configs/grasp/tasks/)
TASKS=(
    "mug_tree|mug/tabletop_mug_tree_wxai.yaml|mug/grasp_mug_10hz.yaml"
    "cup_pour|cup/tabletop_cup_pour_wxai.yaml|cup/grasp_cup_pour_10hz.yaml"
    "apple_basket|fruit/tabletop_apple_basket_wxai.yaml|fruit/grasp_apple_10hz.yaml"
    "pear_basket|fruit/tabletop_pear_basket_wxai.yaml|fruit/grasp_pear_10hz.yaml"
    "cup_stack|cup/tabletop_cup_stack_wxai.yaml|cup/grasp_cup_stack_10hz.yaml"
    "cup_pyramid_base|cup/tabletop_cup_pyramid_base_wxai.yaml|cup/grasp_cup_pyramid_base_10hz.yaml"
    "cup_pyramid_top|cup/tabletop_cup_pyramid_top_wxai.yaml|cup/grasp_cup_pyramid_top_10hz.yaml"
)
INDEX=${SLURM_ARRAY_TASK_ID:?run this as an array job (sbatch, not bash)}
if [ "$INDEX" -lt 0 ] || [ "$INDEX" -ge ${#TASKS[@]} ]; then
    echo "array index $INDEX out of range 0-$((${#TASKS[@]} - 1))" >&2
    exit 1
fi
IFS='|' read -r NAME SCENE TASK <<< "${TASKS[$INDEX]}"
SCENE=configs/scenes/$SCENE
TASK=configs/grasp/tasks/$TASK

NUM_ENVS=${NUM_ENVS:-4096}
STEPS=${STEPS:-32}             # policy steps per environment per iteration
ITERATIONS=${ITERATIONS:-1000}
SEED=${SEED:-42}               # mjlab's default; the same for every task
GAMMA=${GAMMA:-0.99}           # reward discount per policy step
FOLDER=${FOLDER:-FIVE_TASK_GRASP}  # under logs/rsl_rl, with a folder per task in it
EXPERIMENT=$FOLDER/$NAME
TAG=${TAG:-}                   # optional run-name suffix, e.g. TAG=round2: <date>_<name>_round2
RUN_NAME=${NAME}${TAG:+_$TAG}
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
echo "job $SLURM_ARRAY_JOB_ID index $INDEX ($NAME) on $(hostname), started $(date)"
echo "branch $(git branch --show-current), commit $(git rev-parse --short HEAD)"
echo "experiment $EXPERIMENT, run $RUN_NAME, task $TASK"
echo "$NUM_ENVS envs x $STEPS steps, $ITERATIONS iterations, seed $SEED, gamma $GAMMA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --video-interval counts policy steps, hence the multiplication.
python -u scripts/train.py \
    --scene "$SCENE" \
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
