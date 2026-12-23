#!/bin/bash
# Find the best grasp for a downstream task on a Sockeye GPU (docs/grasp_planning.md).
#
#   conda activate wxai_planning
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps.sh
#
# Defaults to the tape. Another task, without editing the file:
#   SCENE=configs/scenes/... GRASP_TASK=configs/grasp/tasks/... RELEASE_TASK=configs/release/tasks/... \
#       OUTPUT=results/<name> sbatch .../discover_grasps.sh
# CARRYING_MARGIN=0.015 (m) replaces the planning file's where the transport goal leaves less room; EXTRA adds
# other options of the script, e.g. EXTRA=--debug for a small run.
#
# To start it only if the check of the planner passes:
#   sbatch --dependency=afterok:$(sbatch --parsable .../check_planning.sh) .../discover_grasps.sh
#
# A job that ran out of time continues where it stopped when it is submitted again. Results go to
# sim/mujoco/$OUTPUT: report.txt, best_grasp.yaml, ranked_grasps.json, trial_results.npz, visualizations/.

#SBATCH --job-name=discover_grasps
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --mail-user=rogluka@gmail.com
#SBATCH --mail-type=ALL
# stdout and stderr, next to this script (%u user, %x job name, %j job id).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%j.out

SCENE=${SCENE:-configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml}
GRASP_TASK=${GRASP_TASK:-configs/grasp/tasks/tape/grasp_tape_10hz.yaml}
RELEASE_TASK=${RELEASE_TASK:-configs/release/tasks/tape/release_tape.yaml}
PLANNING=${PLANNING:-configs/planning/default.yaml}
OUTPUT=${OUTPUT:-results/tape_hang}
NUM_ENVS=${NUM_ENVS:-1024}
CANDIDATES=${CANDIDATES:-}      # empty: the planning file's
CARRYING_MARGIN=${CARRYING_MARGIN:-}
EXTRA=${EXTRA:-}

ALLOC=st-sdutta10-1
REPO=/scratch/$ALLOC/$USER/real_robot

if [ -z "$CONDA_EXE" ]; then
    echo "conda not found: run 'conda activate wxai_planning' before sbatch" >&2
    exit 1
fi
source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
conda activate /arc/project/$ALLOC/$USER/conda_envs/wxai_planning || exit 1
set -eo pipefail

# Home is read-only on batch nodes, so every cache goes to scratch. cuRobo always uses ~/.cache.
CACHE=/scratch/$ALLOC/$USER/cache
export WARP_CACHE_PATH=$CACHE/warp XDG_CACHE_HOME=$CACHE/xdg MPLCONFIGDIR=$CACHE/matplotlib HOME=$CACHE/home
export MUJOCO_GL=egl
mkdir -p "$WARP_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$HOME"

cd "$REPO/sim/mujoco"
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "branch $(git branch --show-current), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python -u scripts/discover_grasps.py \
    --scene "$SCENE" --grasp-task "$GRASP_TASK" --release-task "$RELEASE_TASK" --planning "$PLANNING" \
    --output "$OUTPUT" --num-envs "$NUM_ENVS" ${CANDIDATES:+--candidates "$CANDIDATES"} \
    ${CARRYING_MARGIN:+--carrying-margin "$CARRYING_MARGIN"} $EXTRA
python scripts/visualize_grasps.py "$OUTPUT"

echo "finished $(date)"
