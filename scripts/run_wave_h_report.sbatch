#!/bin/bash
#SBATCH --job-name=wave_h_report
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"
#SBATCH --mail-user=shayangohar@mail.fresnostate.edu
#SBATCH --mail-type=END,FAIL

# TASK-344 wave H reports, one per PART (each submitted afterany its GPU jobs):
#   fewshot   QM8 CC2 few-shot fine-tune vs trivial recalibration, dev half -> runs/fewshot_qm8_report.json
#   geometry  same-conformer xTB-trained model vs the B3LYP-trained, SMILES-xTB-trained and mixed models on
#             the five geometry pools (xtbsc = same-conformer xTB) -> runs/geometry_training_report_h.json
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
module purge
source envs/gnn-excited-delta/bin/activate
C=runs/cheap_geometry
case "${PART:?set PART}" in
  fewshot)
    python scripts/fewshot_qm8_report.py ;;
  geometry)
    python scripts/geometry_training_report.py --reference b3lyp_trained --report runs/geometry_training_report_h.json \
      --sources b3lyp xtbsc xtb uma etkdg \
      --model "b3lyp_trained=$C/{source}.uma_richind_s17.csv" --model "xtb_trained=$C/{source}.uma_richind_xtb_s17.csv" \
      --model "mixed=$C/{source}.uma_richind_mixed_s17.csv" --model "xtbsc_trained=$C/{source}.uma_richind_xtbsc_s17.csv" \
      --summary b3lyp_trained=runs/uma_qm9gwbse_richind_s17.summary.json \
      --summary xtb_trained=runs/uma_qm9gwbse_richind_xtb_s17.summary.json \
      --summary mixed=runs/uma_qm9gwbse_richind_mixed_s17.summary.json \
      --summary xtbsc_trained=runs/uma_qm9gwbse_richind_xtbsc_s17.summary.json ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_H_REPORT_${PART}_DONE
