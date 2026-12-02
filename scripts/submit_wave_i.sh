#!/bin/bash
# Wave I: submit the whole chain from the Delta checkout. The CPU prep job runs the tests, builds the QM8
# control files and the raw UMA-S features, and smoke-tests the configs; every other job waits on it.
# Job ids go to runs/wave_i.jobs.txt.
#   PREP=<job id> reuses a prep job that is already submitted or finished.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/fewshot_qm8 checkpoints/fewshot_qm8
C=runs/fewshot_qm8/configs_i
PREP=${PREP:-$(sbatch --parsable scripts/run_wave_i_prep.sbatch)}
dep="--dependency=afterok:$PREP"
gpu="--output=runs/fewshot_qm8/%x.%A_%a.%N.out --error=runs/fewshot_qm8/%x.%A_%a.%N.err"
CTRL=$(sbatch --parsable $dep --array=0-23%8 --time=00:30:00 --export=ALL,LIST=$C/ctrl.txt --job-name=qm8_ctrl $gpu \
  scripts/run_fewshot_oe62h.sbatch)
FULL=$(sbatch --parsable $dep --array=0-1 --time=01:30:00 --export=ALL,LIST=$C/full.txt --job-name=qm8_full $gpu \
  scripts/run_fewshot_oe62h.sbatch)
SEP=$(sbatch --parsable $dep --export=ALL,PART=separability --job-name=wave_i_separability scripts/run_wave_i_cpu.sbatch)
REP=$(sbatch --parsable --dependency=afterany:$CTRL:$FULL --export=ALL,PART=report --job-name=wave_i_report \
  scripts/run_wave_i_cpu.sbatch)
echo "prep=$PREP ctrl=$CTRL(24) full=$FULL(2) separability=$SEP report=$REP commit=$(git rev-parse --short HEAD)" \
  | tee runs/wave_i.jobs.txt
