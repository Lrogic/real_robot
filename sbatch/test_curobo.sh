#!/bin/bash
# Does cuRobo V2 run on a Sockeye V100 at all? NVIDIA asks for a GPU newer than Turing, but nothing
# in its code checks. This runs cuRobo's own planner tests; it needs no other file of this repo.
#
# Once, on a login node (batch nodes have no internet). The clone leaves the training env alone:
#   ENVS=/arc/project/st-sdutta10-1/$USER/conda_envs
#   conda create --prefix $ENVS/wxai_planning --clone $ENVS/wxai_mjlab
#   conda activate $ENVS/wxai_planning
#   pip install pytest "nvidia-curobo[cu12] @ git+https://github.com/NVlabs/curobo@6ff3042601382963acbd98f73a60f12a4540786c"
# Then:
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/test_curobo.sh
#
# The log ends with PASSED or FAILED for each step. Send back the whole log.

#SBATCH --job-name=test_curobo
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
# stdout and stderr, next to this script (%u user, %x job name, %j job id).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%j.out

ALLOC=st-sdutta10-1

if [ -z "$CONDA_EXE" ]; then
    echo "conda not found: activate the env before sbatch" >&2
    exit 1
fi
source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
conda activate /arc/project/$ALLOC/$USER/conda_envs/wxai_planning || exit 1

# Home is read-only on batch nodes, so every cache goes to scratch. cuRobo always uses ~/.cache.
CACHE=/scratch/$ALLOC/$USER/cache
export WARP_CACHE_PATH=$CACHE/warp XDG_CACHE_HOME=$CACHE/xdg MPLCONFIGDIR=$CACHE/matplotlib HOME=$CACHE/home
mkdir -p "$WARP_CACHE_PATH" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$HOME"
cd "$HOME"

echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

SUMMARY=""
step() {
    local name=$1
    shift
    echo; echo "=== $name: $*"
    if "$@"; then SUMMARY+="PASSED  $name\n"; else SUMMARY+="FAILED  $name\n"; fi
}

step versions python -c "
import sys, torch, warp, mujoco, curobo
print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'mujoco', mujoco.__version__)
print('torch was built for', torch.cuda.get_arch_list())
print('gpu', torch.cuda.get_device_name(0), 'sm_%d%d' % torch.cuda.get_device_capability(0))
print('sum on the gpu', float(torch.ones(1000, device='cuda').sum()))
warp.init()
print('warp', warp.__version__, 'curobo', curobo.__version__)
"
# Without CUDA these tests skip, which would look like a pass: the step above fails then.
TESTS=curobo.tests._src.motion
step batch_planner python -m pytest -q -rs -p no:cacheprovider --durations=5 --pyargs $TESTS.test_motion_planner_batch
step rrt python -m pytest -q -rs -p no:cacheprovider --durations=5 --pyargs $TESTS.test_motion_planner_rrt

echo; echo "finished $(date)"
printf "$SUMMARY"
[[ $SUMMARY != *FAILED* ]]
