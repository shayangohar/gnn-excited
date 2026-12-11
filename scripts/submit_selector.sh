#!/bin/bash
# TASK-380: submit the conformer-selector chain from the Delta checkout (CPU only).
#   build (96 cores) -> work array 0-8 (features and sel_dev predictions) -> report
# Job ids go to runs/conformer_selector.jobs.txt.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/conformer_selector
s=scripts/run_selector.sbatch
BUILD=$(sbatch --parsable --export=ALL,PART=build --job-name=selector_build --cpus-per-task=96 --mem=128G --time=04:00:00 $s)
WORK=$(sbatch --parsable --dependency=afterok:$BUILD --array=0-8 --export=ALL,PART=work --job-name=selector_work \
  --output=runs/conformer_selector/%x.%A_%a.%N.out --error=runs/conformer_selector/%x.%A_%a.%N.err $s)
REP=$(sbatch --parsable --dependency=afterok:$WORK --export=ALL,PART=report --job-name=selector_report --time=01:00:00 $s)
echo "build=$BUILD work=$WORK(9) report=$REP commit=$(git rev-parse --short HEAD)" | tee runs/conformer_selector.jobs.txt
