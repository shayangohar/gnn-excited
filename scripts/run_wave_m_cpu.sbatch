#!/bin/bash
#SBATCH --job-name=wave_m_cpu
#SBATCH --output=runs/wave_m/%x.%j.%N.out
#SBATCH --error=runs/wave_m/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave M (TASK-388), CPU parts. Data and outputs live in the main checkout; the code is read from $CODE,
# which may be a separate worktree of the wave-m branch: the main checkout's files stay as frozen for the
# few-shot test report (TASK-376) until that report has run.
#   prep    tests; the six configs (scripts/build_wave_m.py); a CPU smoke run of each config; the freeze check.
#           Every GPU job waits on it with afterok.
#   report  scripts/wave_m_report.py: the written predictions and gates, on validation predictions only
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
source /etc/profile.d/modules.sh
ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
use_venv() { module purge; source envs/gnn-excited-delta/bin/activate; }
use_uma() {
  module load miniforge3-python
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate $MAIN/envs/uma-fairchem
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${ORIG_LD_LIBRARY_PATH:+:$ORIG_LD_LIBRARY_PATH}
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 MPLBACKEND=Agg
}
R=runs/wave_m
S=$R/smoke
mkdir -p $R/configs $S checkpoints/wave_m
echo "code $CODE at $(git -C $CODE rev-parse --short HEAD)"
case "${PART:?set PART}" in
  prep)
    use_venv
    (cd $CODE && python -m pytest tests/test_wave_m.py tests/test_uma_finetune.py tests/test_qm9gwbse_transfer.py \
      tests/test_multi_fidelity.py tests/test_wave_h.py tests/test_wave_i.py tests/test_wave_j.py -q -p no:cacheprovider)
    python $CODE/scripts/build_wave_m.py --out $R/configs --base-dir $CODE
    python scripts/freeze_recipe.py verify   # the main checkout is still the frozen recipe
    deactivate
    use_uma
    for arm in m1a_ospin m1b_ogspin m2c_mse m2h_huber m3d_contract m3w_wide; do
      rm -rf $S/$arm
      python $CODE/scripts/make_inference_config.py --config $R/configs/$arm.yaml --smoke $S/$arm --out-config $S/$arm.yaml \
        --molecules 8 --pool-molecules 8
      python $CODE/scripts/train_uma_qm9gwbse.py --config $S/$arm.yaml
      grep -q '"status": "completed"' $S/$arm/smoke.summary.json
      test -s $S/$arm/smoke.val_predictions.csv
      test ! -e $S/$arm/smoke.test_predictions.csv   # evaluation.skip_test: the test split stays unread
      rm -f $S/$arm/smoke.pt
      echo "SMOKE_OK $arm"
    done
    grep -q '"energy_loss": "huber"' $S/m2h_huber/smoke.summary.json
    grep -q '"top_1pct_share_of_squared_energy_error"' $S/m2c_mse/smoke.summary.json ;;
  report)
    use_venv
    python $CODE/scripts/wave_m_report.py --run-dir $R --report runs/wave_m_report.json ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_M_${PART}_DONE
