#!/bin/bash
#SBATCH --job-name=wave_j_cpu
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave J CPU steps, one per PART:
#   features         TASK-364: frozen features of the four source models on the QM8 pool
#   report_controls  TASK-363: the QM8 CC2 dev report with the long-control and no-replay arms (the locked
#                    test report is not touched)
#   report_multifid  TASK-364: the simulator-count pilot report and its gate (dev half)
#   hygiene          TASK-365: QM8 geometry mismatch list, production metrics with coverage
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
case "${PART:?set PART}" in
  features)
    use_uma
    for m in rep cam pbe all; do
      python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 \
        --packed data/processed/qm8_fewshot/pool.npz --checkpoint checkpoints/multifid_qm8/src_$m.pt \
        --config runs/multifid_qm8/configs/src_$m.yaml --out data/processed/uma_features/qm8pool_src_$m
    done ;;
  report_controls)
    use_venv
    python scripts/fewshot_qm8_report.py ;;
  report_multifid)
    use_venv
    python scripts/multifid_qm8_report.py ;;
  hygiene)
    use_venv
    python -m pytest tests/test_wave_j.py -q -p no:cacheprovider -k "part_metrics or geometry"
    python scripts/qm8_geometry_mismatch.py
    python scripts/production_metrics.py ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_J_${PART}_DONE
