#!/bin/bash
# Wave N (TASK-392): submit the GPU chain. Run on Delta:
#   CODE=<checkout holding the wave N code> bash $CODE/scripts/submit_wave_n.sh
# prep (CPU: tests, label files, configs, freeze check, smoke runs)
#   -> source models (2, checkpoints kept) -> their CC2 fine-tunes (24)
#   -> OE62H fine-tunes from development-half shots (12) and raw controls (12)
# The reports are separate CPU jobs (scripts/run_wave_n_cpu.sbatch); the ones that read a locked half need
# CONFIRM=1 and are not submitted here. Job ids go to runs/wave_n.jobs.txt in the main checkout.
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
mkdir -p runs/wave_n checkpoints/wave_n
C=runs/wave_n/configs
run=$CODE/scripts/run_wave_n.sbatch
PREP=${PREP:-$(sbatch --parsable --export=ALL,PART=prep,CODE=$CODE --job-name=wave_n_prep $CODE/scripts/run_wave_n_cpu.sbatch)}
dep="--dependency=afterok:$PREP"
SRC=$(sbatch --parsable $dep --array=0-1 --time=01:45:00 --export=ALL,LIST=$C/source.txt,KEEP=1 --job-name=wn_source $run)
TGT=$(sbatch --parsable --dependency=afterok:$SRC --array=0-23%8 --time=01:00:00 --export=ALL,LIST=$C/target.txt --job-name=wn_target $run)
OEG=$(sbatch --parsable $dep --array=0-11%6 --time=01:30:00 --export=ALL,LIST=$C/oe62h_gw.txt --job-name=wn_oe62h $run)
OER=$(sbatch --parsable $dep --array=0-11%6 --time=01:15:00 --export=ALL,LIST=$C/oe62h_raw.txt --job-name=wn_oe62h_raw $run)
echo "prep=$PREP source=$SRC(2) target=$TGT(24) oe62h=$OEG(12) oe62h_raw=$OER(12) code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" \
  | tee runs/wave_n.jobs.txt
