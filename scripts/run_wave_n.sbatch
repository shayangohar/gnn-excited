#!/bin/bash
#SBATCH --job-name=wave_n
#SBATCH --output=runs/wave_n/%x.%A_%a.%N.out
#SBATCH --error=runs/wave_n/%x.%A_%a.%N.err
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --account=bhzu-delta-gpu
#SBATCH --constraint="projects&work"
#SBATCH --no-requeue
#SBATCH --time=01:30:00

# Wave N (TASK-392): one run per array task. Task i trains line i+1 of $LIST (scripts/build_wave_n.py).
# The trainer is the main checkout's scripts/train_uma_qm9gwbse.py, the file frozen for TASK-376, so these
# runs use the same training code as waves F, I and J. KEEP=1 keeps the checkpoint (the source models);
# otherwise the 1.1 GB checkpoint is deleted after a successful run and only the predictions stay.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/wave_n checkpoints/wave_n
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
source /etc/profile.d/modules.sh
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/bhzu/gnn-excited/envs/uma-fairchem
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
CONFIG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${LIST:?set LIST}")
[ -n "$CONFIG" ] || { echo "no config for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "config $CONFIG, trainer at $(git rev-parse --short HEAD)"
python scripts/train_uma_qm9gwbse.py --config "$CONFIG"
CKPT=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['training']['checkpoint_path'])" "$CONFIG")
[ -n "${KEEP:-}" ] || rm -f "$CKPT"
echo WAVE_N_RUN_DONE
