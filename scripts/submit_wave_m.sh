#!/bin/bash
# Wave M (TASK-388): submit the pilot chain. Run it from anywhere on Delta:
#   CODE=<checkout holding the wave M code> bash $CODE/scripts/submit_wave_m.sh
# prep (CPU: tests, configs, smoke runs, freeze check) -> six GPU runs -> report. Job ids go to
# runs/wave_m.jobs.txt in the main checkout.
#   array 0,1  M1 loss fix (two variants)          about 6 h each
#   array 2,3  M2 final phase (control, Huber)     about 2 h each
#   array 4,5  M3 readout (contraction, control)   about 6 h each
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
mkdir -p runs/wave_m checkpoints/wave_m
PREP=${PREP:-$(sbatch --parsable --export=ALL,PART=prep,CODE=$CODE --job-name=wave_m_prep $CODE/scripts/run_wave_m_cpu.sbatch)}
dep="--dependency=afterok:$PREP"
LONG=$(sbatch --parsable $dep --array=0,1,4,5 --time=08:30:00 --export=ALL,CODE=$CODE --job-name=wave_m $CODE/scripts/run_wave_m.sbatch)
SHORT=$(sbatch --parsable $dep --array=2,3 --time=03:30:00 --export=ALL,CODE=$CODE --job-name=wave_m_ft $CODE/scripts/run_wave_m.sbatch)
REP=$(sbatch --parsable --dependency=afterany:$LONG:$SHORT --time=00:30:00 --export=ALL,PART=report,CODE=$CODE \
  --job-name=wave_m_report $CODE/scripts/run_wave_m_cpu.sbatch)
echo "prep=$PREP long=$LONG(4) short=$SHORT(2) report=$REP code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" \
  | tee runs/wave_m.jobs.txt
