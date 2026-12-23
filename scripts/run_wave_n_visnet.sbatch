#!/bin/bash
#SBATCH --job-name=wn_visnet
#SBATCH --output=runs/wave_n/visnet/%x.%A_%a.%N.out
#SBATCH --error=runs/wave_n/visnet/%x.%A_%a.%N.err
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=bhzu-delta-gpu
#SBATCH --constraint="projects&work"
#SBATCH --no-requeue
#SBATCH --time=01:30:00

# Wave N, second backbone (TASK-392 N5): ViSNet few-shot runs on QM8 CC2 (scripts/build_wave_n_visnet.py).
# Array task i runs configs i*PER .. i*PER+PER-1 of runs/wave_n/visnet/configs/visnet.txt, one after another
# (each takes a few minutes). The trainer is the main checkout's ViSNet trainer (scripts/train_dimenet.py).
# Checkpoints are deleted after each run unless KEEP=1 (source encoders that later runs load); the
# development-half predictions stay.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/wave_n/visnet checkpoints/wave_n
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /etc/profile.d/modules.sh
module purge
source /projects/bhzu/gnn-excited/envs/gnn-excited-delta/bin/activate
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")'
LIST=${LIST:-runs/wave_n/visnet/configs/visnet.txt}
PER=${PER:-6}
first=$((SLURM_ARRAY_TASK_ID * PER + 1))
failed=0
for config in $(sed -n "${first},$((first + PER - 1))p" "$LIST"); do
  echo "config $config"
  if python scripts/train_dimenet.py --config "$config"; then
    [ "${KEEP:-0}" = 1 ] || rm -f "$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['training']['checkpoint_path'])" "$config")"
  else
    echo "FAILED $config"; failed=$((failed + 1))
  fi
done
[ "$failed" = 0 ] || { echo "$failed runs failed"; exit 1; }
echo WAVE_N_VISNET_DONE
