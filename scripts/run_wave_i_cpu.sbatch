#!/bin/bash
#SBATCH --job-name=wave_i_cpu
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"
#SBATCH --mail-user=shayangohar@mail.fresnostate.edu
#SBATCH --mail-type=END,FAIL

# Wave I CPU analysis, one per PART:
#   separability  TASK-351: production S1 error vs separate pi-systems, external dev half
#                 -> runs/separability_real_report.json
#   report        TASK-350: QM8 CC2 report on dev with the control arms, then the locked test half once
#                 (fewshot_qm8_report.py refuses the test half unless every run's output exists)
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
module purge
source envs/gnn-excited-delta/bin/activate
case "${PART:?set PART}" in
  separability)
    python scripts/separability_real_report.py --workers 16 ;;
  report)
    python scripts/fewshot_qm8_report.py
    python scripts/fewshot_qm8_report.py --half test --confirm-test || echo TEST_HALF_NOT_SCORED ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_I_${PART}_DONE
