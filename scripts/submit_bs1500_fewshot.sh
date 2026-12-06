#!/bin/bash
# Wave K (TASK-370): submit the BenchmarkSet1500 few-shot chain from the Delta checkout. The CPU prep job runs
# the tests, builds the files, predicts the pool zero-shot, extracts the features and smoke-tests the configs;
# the GPU arrays wait on it. Job ids go to runs/wave_k.jobs.txt.
#   PREP=<job id> reuses a prep job that is already submitted or finished.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/fewshot_bs1500 checkpoints/fewshot_bs1500
C=runs/fewshot_bs1500/configs
PREP=${PREP:-$(sbatch --parsable --export=ALL,PART=prep --job-name=wave_k_prep scripts/run_bs1500_fewshot_cpu.sbatch)}
dep="--dependency=afterok:$PREP"
out="--output=runs/fewshot_bs1500/%x.%A_%a.%N.out --error=runs/fewshot_bs1500/%x.%A_%a.%N.err"
run=scripts/run_fewshot_oe62h.sbatch
GW=$(sbatch --parsable $dep --array=0-8 --time=01:30:00 --export=ALL,LIST=$C/gw.txt --job-name=bs_gw $out $run)
RAW=$(sbatch --parsable $dep --array=0-8 --time=01:30:00 --export=ALL,LIST=$C/raw.txt --job-name=bs_raw $out $run)
REP=$(sbatch --parsable --dependency=afterany:$GW:$RAW --export=ALL,PART=report --job-name=wave_k_report \
  scripts/run_bs1500_fewshot_cpu.sbatch)
echo "prep=$PREP gw=$GW(9) raw=$RAW(9) report=$REP commit=$(git rev-parse --short HEAD)" | tee runs/wave_k.jobs.txt
