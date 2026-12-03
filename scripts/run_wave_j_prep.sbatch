#!/bin/bash
#SBATCH --job-name=wave_j_prep
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave J (CPU prep; TASK-363, TASK-364). Every wave J GPU job waits on this one with afterok.
#   1. tests
#   2. the wave J files and configs (scripts/build_wave_j.py)
#   3. CPU smoke runs: a long control, a no-replay fine-tune, every source model, one stage B run per arm
#      (started from the source model's smoke checkpoint), and feature extraction from a source checkpoint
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
smoke() {  # smoke NAME CONFIG [INIT_CHECKPOINT]
  local name=$1 config=$2 init=${3:-}
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $config --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8 ${init:+--init-checkpoint $init}
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  test -s $S/$name/pool_0.csv
  echo "SMOKE_OK $name"
}
S=runs/wave_j_smoke
CJ=runs/fewshot_qm8/configs_j
CM=runs/multifid_qm8/configs
mkdir -p $S runs/fewshot_qm8 runs/multifid_qm8

use_venv
python -m pytest tests/test_wave_j.py tests/test_wave_i.py tests/test_wave_h.py tests/test_uma_finetune.py -q -p no:cacheprovider
python scripts/build_wave_j.py
deactivate

use_uma
smoke ctrlx $CJ/ctrlx_hi_d0_k400.yaml
smoke nr $CJ/nr_d0_k25.yaml
test -s $S/nr/pool_1.csv
grep -q '"shots_only": true' $S/nr/smoke.summary.json
for name in src_rep src_cam src_pbe src_all; do smoke $name $CM/$name.yaml; done
test -s $S/src_all/pool_3.csv
smoke cc2_all $CM/cc2_all_d0_k25.yaml $S/src_all/smoke.pt
smoke cam_pbe $CM/cam_pbe_d0_k25.yaml $S/src_pbe/smoke.pt
smoke cam_gw $CM/cam_gw_d0_k25.yaml
python scripts/extract_uma_features.py --device cpu --num-workers 2 --batch-size 8 --limit 16 \
  --packed data/processed/qm8_fewshot/pool.npz --checkpoint $S/src_all/smoke.pt --config $S/src_all.yaml \
  --out $S/features_src_all
test -s $S/features_src_all.meta.npz
rm -f $S/*/smoke.pt
echo WAVE_J_PREP_DONE
