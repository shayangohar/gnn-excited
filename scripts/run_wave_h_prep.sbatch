#!/bin/bash
#SBATCH --job-name=wave_h_prep
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"
#SBATCH --mail-user=shayangohar@mail.fresnostate.edu
#SBATCH --mail-type=END,FAIL

# TASK-344 wave H (CPU prep). Every GPU job of the wave waits on this job with afterok.
#   1. tests
#   2. QM8 CC2 few-shot sets, pool, labels and configs (H1); the dimer pool (H3)
#   3. frozen he_heads_s17 features of the QM8 pool, for the feature-ridge baseline
#   4. CPU smoke runs of the few-shot config (separate CC2 head) and of the three dimer-inference configs
#   5. same-conformer GFN2-xTB geometries of QM9GWBSE and the pool_xtbsc pool (H2); FORCE_XTB=1 rebuilds
#   6. CPU smoke run of the same-conformer training config
# The smoke runs fail this job, and so hold the GPU jobs, if a config and the trainer do not fit together.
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
  export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
}
leave_uma() { conda deactivate; export LD_LIBRARY_PATH=$ORIG_LD_LIBRARY_PATH; unset OMP_NUM_THREADS MKL_NUM_THREADS; }
smoke() {  # smoke NAME CONFIG [make_inference_config.py arguments]
  local name=$1 config=$2; shift 2
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $config --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8 "$@"
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  echo "SMOKE_OK $name"
}
S=runs/wave_h_smoke
mkdir -p $S runs/fewshot_qm8 runs/separability

use_venv
python -m pytest tests/test_wave_h.py tests/test_wave_g.py tests/test_wave_f.py tests/test_uma_finetune.py \
  tests/test_audit_followups.py -q -p no:cacheprovider
python scripts/build_qm8_shots.py
python scripts/build_dimer_pool.py
deactivate

use_uma
python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 \
  --packed data/processed/qm8_fewshot/pool.npz --checkpoint checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt \
  --config configs/uma_qm9gwbse_richind_he_heads_s17.yaml --out data/processed/uma_features/qm8pool_he_heads_s17
smoke fewshot runs/fewshot_qm8/configs/d0_k25.yaml
test -s $S/fewshot/pool_0.csv && test -s $S/fewshot/pool_1.csv
smoke fewshot_k0 runs/fewshot_qm8/configs/k0.yaml
for fam in he_heads st_he_heads he_delta; do
  smoke dimer_$fam configs/uma_qm9gwbse_richind_${fam}_s17.yaml --pool data/processed/separability/pool.npz \
    --checkpoint checkpoints/uma_qm9gwbse_richind_${fam}_s17.pt --out unused.csv --pool-tail
  test -s $S/dimer_$fam/inference.csv
done
leave_uma

use_venv
X=data/processed/qm9gwbse_xtbsc/qm9gwbse_xtbsc_packed.npz
if [ -n "${FORCE_XTB:-}" ] || [ ! -f $X ] || [ ! -f data/processed/cheap_geometry/pool_xtbsc.npz ]; then
  export TMPDIR=/tmp/$USER/xtbsc_$SLURM_JOB_ID && mkdir -p $TMPDIR
  python scripts/build_xtb_packed.py --start b3lyp --xtb $HOME/software/xtb/bin/xtb --workers 64 --out $X \
    --pool-keys data/processed/cheap_geometry/pool_b3lyp.npz --pool-out data/processed/cheap_geometry/pool_xtbsc.npz
  rm -rf $TMPDIR
  unset TMPDIR
fi
deactivate

use_uma
smoke xtbsc configs/uma_qm9gwbse_richind_xtbsc_s17.yaml
test -s $S/xtbsc/pool_0.csv
leave_uma
echo WAVE_H_PREP_DONE
