#!/bin/bash
# TASK-344 wave H: submit the whole chain from the Delta checkout. The CPU prep job runs the tests and the
# CPU smoke runs; every GPU job waits on it with afterok. Job ids go to runs/wave_h.jobs.txt.
#   PREP=<job id> reuses a prep job that is already submitted or finished.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/fewshot_qm8 runs/separability runs/cheap_geometry checkpoints/fewshot_qm8
PREP=${PREP:-$(sbatch --parsable scripts/run_wave_h_prep.sbatch)}
dep="--dependency=afterok:$PREP"
FEW=$(sbatch --parsable $dep --array=0-12%7 --export=ALL,LIST=runs/fewshot_qm8/configs/configs.txt \
  --job-name=fewshot_qm8 --output=runs/fewshot_qm8/%x.%A_%a.%N.out --error=runs/fewshot_qm8/%x.%A_%a.%N.err \
  scripts/run_fewshot_oe62h.sbatch)
TRAIN=$(sbatch --parsable $dep --partition=gpuA40x4 --mem=32G --time=10:00:00 --job-name=uma_xtbsc_s17 \
  --export=ALL,CONFIG_PATH=configs/uma_qm9gwbse_richind_xtbsc_s17.yaml scripts/run_uma_qm9gwbse.sbatch)
INFER=$(sbatch --parsable $dep scripts/run_wave_h_infer.sbatch)
RF=$(sbatch --parsable --dependency=afterany:$FEW --export=ALL,PART=fewshot --job-name=wave_h_report_fewshot \
  scripts/run_wave_h_report.sbatch)
RG=$(sbatch --parsable --dependency=afterany:$TRAIN:$INFER --export=ALL,PART=geometry --job-name=wave_h_report_geometry \
  scripts/run_wave_h_report.sbatch)
echo "prep=$PREP fewshot=$FEW(13) xtbsc_s17=$TRAIN infer=$INFER report_fewshot=$RF report_geometry=$RG commit=$(git rev-parse --short HEAD)" \
  | tee runs/wave_h.jobs.txt
