#!/bin/bash
#SBATCH --job-name=wave_m
#SBATCH --output=runs/wave_m/%x.%A_%a.%N.out
#SBATCH --error=runs/wave_m/%x.%A_%a.%N.err
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --account=bhzu-delta-gpu
#SBATCH --constraint="projects&work"
#SBATCH --no-requeue
#SBATCH --time=08:30:00

# Wave M (TASK-388): one pilot run per array task. Task i trains line i+1 of runs/wave_m/configs/configs.txt
# (scripts/build_wave_m.py). Data and outputs live in the main checkout; the training code is read from
# $CODE (see scripts/run_wave_m_cpu.sbatch). Checkpoints are kept: an arm that passes its gate is scored
# on the test split from its checkpoint.
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
mkdir -p runs/wave_m checkpoints/wave_m
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
source /etc/profile.d/modules.sh
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $MAIN/envs/uma-fairchem
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
CONFIG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${LIST:-runs/wave_m/configs/configs.txt})
[ -n "$CONFIG" ] || { echo "no config for task $SLURM_ARRAY_TASK_ID"; exit 1; }
echo "config $CONFIG, code $CODE at $(git -C $CODE rev-parse --short HEAD)"
python -c 'import torch; assert torch.cuda.is_available(); print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")'
python $CODE/scripts/train_uma_qm9gwbse.py --config "$CONFIG"
echo WAVE_M_RUN_DONE
