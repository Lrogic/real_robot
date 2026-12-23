#!/bin/bash
# Check cuRobo and the planning pipeline on a Sockeye GPU, before any long run.
#
#   conda activate wxai_planning      # docs/grasp_planning.md, "Installing cuRobo"
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/check_planning.sh
#
# These steps, each reported as PASSED or FAILED at the end of the log:
#   planner     scripts/check_planner.py: scenes moved against scenes rebuilt, FK against MuJoCo, IK, plans, carried object, throughput,
#               GPU memory (results/check_planner: every path, and why the ones that touch something do)
#   tests       the planner tests on the real cuRobo, and the physics tests of the planning modules
#               (results/test_collisions: pictures and videos of what touched something in them)
#   discovery   a small grasp discovery for the tape (results/check_tape)
#   pictures    its pictures and videos
#   carrying    its working grasps carried from 12 random starts each: what touches, and how far the arm
#               runs beside its plan (results/check_tape_carrying)
# If something fails, send back this log, results/check_planner and results/check_tape/summary.json.

#SBATCH --job-name=check_planning
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --mail-user=rogluka@gmail.com
#SBATCH --mail-type=ALL
# stdout and stderr, next to this script (%u user, %x job name, %j job id).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%j.out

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

SUMMARY=""
step() {
    local name=$1
    shift
    echo; echo "=== $name: $*"
    if "$@"; then SUMMARY+="PASSED  $name\n"; else SUMMARY+="FAILED  $name\n"; fi
}

python -c "import curobo, torch, warp; print('curobo', curobo.__version__, 'torch', torch.__version__, 'warp', warp.__version__)"
step planner python -u scripts/check_planner.py
step tests python -m pytest -q tests/test_planning_config.py tests/test_planning_geometry.py \
    tests/test_planner_interface.py tests/test_curobo_scenes.py tests/test_discovery_logic.py tests/test_planning_sim.py
step discovery python -u scripts/discover_grasps.py --debug --restart \
    --scene configs/scenes/tape/tabletop_tape_box_ruler_wxai.yaml \
    --grasp-task configs/grasp/tasks/tape/grasp_tape_10hz.yaml \
    --release-task configs/release/tasks/tape/release_tape.yaml \
    --output results/check_tape
step pictures python scripts/visualize_grasps.py results/check_tape
step carrying python -u scripts/check_transport.py --output results/check_tape_carrying --variant default --report \
    --grasps results/check_tape

echo; echo "finished $(date)"
printf "$SUMMARY"
[[ $SUMMARY != *FAILED* ]]
