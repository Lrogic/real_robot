#!/bin/bash
# Find the best grasp for every task at once on Sockeye: one job per array index, each on its own GPU.
# Every job runs sbatch/discover_grasps.sh, whose header lists the options (docs/grasp_planning.md).
#
#   index  name               what
#   0      mug_tree           hang the mug on the mug tree
#   1      cup_pour           carry the cup to a tipped pose over the bowl (a placeholder goal; no rice)
#   2      apple_basket       put the apple in its basket
#   3      pear_basket        put the pear in its basket
#   4      cup_stack          put a cup inside another
#   5      cup_pyramid_base   put a base cup of the pyramid down
#   6      cup_pyramid_top    put the top cup on the two base cups
#
#   conda activate wxai_planning
#   sbatch /scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps_all.sh                # all seven
#   sbatch --array=4 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps_all.sh      # one
#   sbatch --array=2,3 /scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps_all.sh    # several
#   tail -f /scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps_all-<jobid>_<index>.out
#
# Results go to sim/mujoco/results/<name>/; TAG=v2 sbatch ... makes that results/<name>_v2/. A job that ran out
# of time continues where it stopped when it is submitted again with the same TAG. EXTRA=--debug: small runs.
#
# The jobs run whatever branch is checked out when each starts, not when it is submitted.

#SBATCH --job-name=discover_grasps_all
#SBATCH --account=st-sdutta10-1-gpu
#SBATCH --partition=gpu
#SBATCH --constraint=gpu_mem_32
#SBATCH --array=0-6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --mail-user=rogluka@gmail.com
#SBATCH --mail-type=ALL
# stdout and stderr, next to this script (%u user, %x job name, %A array job id, %a index).
#SBATCH --output=/scratch/st-sdutta10-1/%u/real_robot/sbatch/%x-%A_%a.out

# name | scene (configs/scenes/) | grasp task (configs/grasp/tasks/) | release task (configs/release/tasks/)
TASKS=(
    "mug_tree|mug/tabletop_mug_tree_wxai.yaml|mug/grasp_mug_10hz.yaml|mug/release_mug_tree.yaml"
    "cup_pour|cup/tabletop_cup_pour_wxai.yaml|cup/grasp_cup_pour_10hz.yaml|cup/release_cup_pour.yaml"
    "apple_basket|fruit/tabletop_apple_basket_wxai.yaml|fruit/grasp_apple_10hz.yaml|fruit/release_apple_basket.yaml"
    "pear_basket|fruit/tabletop_pear_basket_wxai.yaml|fruit/grasp_pear_10hz.yaml|fruit/release_pear_basket.yaml"
    "cup_stack|cup/tabletop_cup_stack_wxai.yaml|cup/grasp_cup_stack_10hz.yaml|cup/release_cup_stack.yaml"
    "cup_pyramid_base|cup/tabletop_cup_pyramid_base_wxai.yaml|cup/grasp_cup_pyramid_base_10hz.yaml|cup/release_cup_pyramid_base.yaml"
    "cup_pyramid_top|cup/tabletop_cup_pyramid_top_wxai.yaml|cup/grasp_cup_pyramid_top_10hz.yaml|cup/release_cup_pyramid_top.yaml"
)
INDEX=${SLURM_ARRAY_TASK_ID:?run this as an array job (sbatch, not bash)}
if [ "$INDEX" -lt 0 ] || [ "$INDEX" -ge ${#TASKS[@]} ]; then
    echo "array index $INDEX out of range 0-$((${#TASKS[@]} - 1))" >&2
    exit 1
fi
IFS='|' read -r NAME SCENE GRASP_TASK RELEASE_TASK <<< "${TASKS[$INDEX]}"

export SCENE=configs/scenes/$SCENE
export GRASP_TASK=configs/grasp/tasks/$GRASP_TASK
export RELEASE_TASK=configs/release/tasks/$RELEASE_TASK
export OUTPUT=results/$NAME${TAG:+_$TAG}
echo "index $INDEX: $NAME, results in sim/mujoco/$OUTPUT"
exec bash "/scratch/st-sdutta10-1/$USER/real_robot/sbatch/discover_grasps.sh"
