#!/bin/bash
#SBATCH --job-name=wave_i_prep
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"
#SBATCH --mail-user=shayangohar@mail.fresnostate.edu
#SBATCH --mail-type=END,FAIL

# Wave I (CPU prep; TASK-350, TASK-351). Every other wave I job waits on this one with afterok.
#   1. tests
#   2. QM8 CC2 control files and configs (scripts/build_qm8_controls.py)
#   3. frozen raw UMA-S features of the QM8 pool, for the probe_uma and feature_ridge_uma arms
#   4. CPU smoke runs of one control config of each learning rate and of the two full-data configs
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
use_venv() { module purge; source envs/gnn-excited-delta/bin/activate; }
use_uma() {
  module load miniforge3-python
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate /projects/bhzu/gnn-excited/envs/uma-fairchem
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${ORIG_LD_LIBRARY_PATH:+:$ORIG_LD_LIBRARY_PATH}
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
}
smoke() {  # smoke NAME CONFIG
  local name=$1 config=$2
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $config --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  test -s $S/$name/pool_0.csv
  echo "SMOKE_OK $name"
}
S=runs/wave_i_smoke
C=runs/fewshot_qm8/configs_i
mkdir -p $S runs/fewshot_qm8

use_venv
python -m pytest tests/test_wave_i.py tests/test_wave_h.py tests/test_uma_finetune.py -q -p no:cacheprovider
python scripts/build_qm8_controls.py
deactivate

use_uma
python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 --pretrained --readout-layers 1 \
  --packed data/processed/qm8_fewshot/pool.npz --checkpoint checkpoints/uma/checkpoints/uma-s-1p2p1.pt \
  --out data/processed/uma_features/qm8pool_uma_s
smoke ctrl_lo $C/ctrl_lo_d0_k25.yaml
smoke ctrl_hi $C/ctrl_hi_d0_k1600.yaml
smoke full_gw $C/full_gw.yaml
test -s $S/full_gw/pool_1.csv
smoke full_uma $C/full_uma.yaml
echo WAVE_I_PREP_DONE
