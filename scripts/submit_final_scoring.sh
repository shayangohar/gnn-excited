#!/bin/bash
# TASK-376: submit the freeze, the zero-shot rehearsal and the final few-shot chain from the Delta checkout.
# The `final` part (scores QUEST 2025 and the BenchmarkSet1500 test split from the rehearsal's predictions) is
# not submitted here: read the rehearsal first, then
#   sbatch --export=ALL,PART=final --job-name=final_score --time=00:20:00 scripts/run_final_scoring.sbatch
# Job ids go to runs/final_scoring.jobs.txt.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/fewshot_bs1500_final checkpoints/fewshot_bs1500
cpu=scripts/run_final_scoring.sbatch
run=scripts/run_fewshot_oe62h.sbatch
C=runs/fewshot_bs1500_final/configs
out="--output=runs/fewshot_bs1500_final/%x.%A_%a.%N.out --error=runs/fewshot_bs1500_final/%x.%A_%a.%N.err"
FRZ=$(sbatch --parsable --export=ALL,PART=freeze --job-name=final_freeze --time=00:30:00 $cpu)
REH=$(sbatch --parsable --dependency=afterok:$FRZ --export=ALL,PART=rehearsal --job-name=final_rehearsal $cpu)
PREP=$(sbatch --parsable --dependency=afterok:$FRZ --export=ALL,PART=bs_prep --job-name=final_bs_prep --time=01:00:00 $cpu)
dep="--dependency=afterok:$PREP"
GW=$(sbatch --parsable $dep --array=0-8 --time=01:30:00 --export=ALL,LIST=$C/gw.txt --job-name=bsf_gw $out $run)
RAW=$(sbatch --parsable $dep --array=0-8 --time=01:30:00 --export=ALL,LIST=$C/raw.txt --job-name=bsf_raw $out $run)
REP=$(sbatch --parsable --dependency=afterok:$GW:$RAW --export=ALL,PART=bs_report --job-name=final_bs_report --time=00:30:00 $cpu)
echo "freeze=$FRZ rehearsal=$REH bs_prep=$PREP gw=$GW(9) raw=$RAW(9) bs_report=$REP commit=$(git rev-parse --short HEAD)" \
  | tee runs/final_scoring.jobs.txt
