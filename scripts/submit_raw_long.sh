#!/bin/bash
# TASK-404: longer raw UMA-S controls. CPU prep (tests, files, configs, two smoke runs) -> 18 GPU runs -> development
# gate -> the one pass over the OE62H test half and the BS1500 test split, only if the gate passes.
# Run on Delta: CONFIRM=1 CODE=<checkout holding the wave N code> bash $CODE/scripts/submit_raw_long.sh
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
[ "${CONFIRM:-}" = 1 ] || { echo "this chain ends in the one test pass: submit it with CONFIRM=1"; exit 1; }
cd $MAIN
mkdir -p runs/wave_n checkpoints/wave_n
cpu=$CODE/scripts/run_wave_n_cpu.sbatch
PREP=$(sbatch --parsable --export=ALL,CONFIRM=,PART=rawlong_prep,CODE=$CODE --job-name=wn_rawlong_prep --time=01:00:00 $cpu)
RUN=$(sbatch --parsable --dependency=afterok:$PREP --kill-on-invalid-dep=yes --array=0-17 --time=01:15:00 \
  --export=ALL,CONFIRM=,LIST=runs/wave_n/configs/rawlong.txt --job-name=wn_rawlong $CODE/scripts/run_wave_n.sbatch)
DEV=$(sbatch --parsable --dependency=afterany:$RUN --export=ALL,CONFIRM=,PART=rawlong_dev,CODE=$CODE \
  --job-name=wn_rawlong_dev --time=00:30:00 $cpu)
TEST=$(sbatch --parsable --dependency=afterok:$DEV --kill-on-invalid-dep=yes --export=ALL,CONFIRM=1,PART=rawlong_test,CODE=$CODE \
  --job-name=wn_rawlong_test --time=00:30:00 $cpu)
echo "prep=$PREP runs=$RUN(18) dev=$DEV test=$TEST code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" | tee runs/wave_n_raw_long.jobs.txt
