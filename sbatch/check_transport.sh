#!/bin/bash
# Why does the arm touch things while it carries the object? Carries the tape through the same
# situations four times: A as now, B with 5 mm clearance for the fingers, C with that and cuRobo's own
# spheres for the arm, D as B at half the speed. Uses the good grasps of the discovery in results/check_tape (check_planning.sh).
#
#   conda activate wxai_planning
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/check_transport.sh
#
# Send back this log. results/check_transport has report.txt, and per variant hits.png and videos of
# the collisions; results/test_collisions has those of the two physics tests that failed.

#SBATCH --job-name=check_transport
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
GRASPS=()
if [ -f results/check_tape/ranked_grasps.json ]; then
    GRASPS=(--grasps results/check_tape)
else
    echo "no results/check_tape/ranked_grasps.json: only the fixed grasp of the tests is used"
fi
OUT=results/check_transport
for variant in now fingers fingers_arm fingers_slow; do
    step $variant python -u scripts/check_transport.py --output $OUT --variant $variant "${GRASPS[@]}"
done
step report python scripts/check_transport.py --output $OUT --report
step planner python -u scripts/check_planner.py --memory
step tests python -m pytest -q -rA tests/test_planner_interface.py tests/test_planning_contacts.py \
    tests/test_planning_sim.py -k "not TestNominalSim and not TestPolicyCheckpoint"

echo; echo "finished $(date)"
printf "$SUMMARY"
[[ $SUMMARY != *FAILED* ]]
