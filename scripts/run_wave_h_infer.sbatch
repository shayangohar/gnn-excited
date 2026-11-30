#!/bin/bash
#SBATCH --job-name=wave_h_infer
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=bhzu-delta-gpu
#SBATCH --constraint="projects&work"
#SBATCH --no-requeue
#SBATCH --time=01:30:00
#SBATCH --mail-user=shayangohar@mail.fresnostate.edu
#SBATCH --mail-type=END,FAIL

# TASK-344 wave H (GPU inference, no training):
#   H2  the B3LYP-trained, SMILES-xTB-trained and mixed single models predict the same-conformer xTB pool
#   H3  the twelve production members predict the dimer pool; then scripts/separability_report.py
set -euo pipefail
cd /projects/bhzu/gnn-excited
P=data/processed/separability/pool.npz
R=runs/separability
mkdir -p $R/configs runs/cheap_geometry
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
source /etc/profile.d/modules.sh
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/bhzu/gnn-excited/envs/uma-fairchem
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python scripts/train_uma_qm9gwbse.py --config configs/uma_xtbsc_pool_inference.yaml
for fam in he_heads st_he_heads he_delta; do
  args=()
  for s in 17 18 19; do args+=(--checkpoint checkpoints/uma_qm9gwbse_richind_${fam}_s$s.pt --out $R/${fam}_s$s.csv); done
  python scripts/make_inference_config.py --config configs/uma_qm9gwbse_richind_${fam}_s17.yaml --pool $P \
    --out-config $R/configs/$fam.yaml "${args[@]}"
  python scripts/train_uma_qm9gwbse.py --config $R/configs/$fam.yaml
done
conda deactivate
export LD_LIBRARY_PATH=$ORIG_LD_LIBRARY_PATH
module purge
source envs/gnn-excited-delta/bin/activate
args=()
for s in 17 18 19; do args+=(--checkpoint checkpoints/distill_enc_qm9gwbse_finetune_s$s.pt --out $R/distill_s$s.csv); done
python scripts/predict_packed_visnet.py --pool $P "${args[@]}"
python scripts/separability_report.py
echo WAVE_H_INFER_DONE
