#!/bin/bash
# Wave N, ViSNet controls (TASK-392 N5b): CPU prep (tests, manifests, configs, smoke chain) -> 6 long raw controls in
# two GPU jobs, and 2 matched 17k sources -> 24 fine-tunes in four GPU jobs -> report.
# Run on Delta: CODE=<checkout holding the wave N code> bash $CODE/scripts/submit_visnet_controls.sh
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
mkdir -p runs/wave_n/visnet checkpoints/wave_n
cpu=$CODE/scripts/run_wave_n_cpu.sbatch
gpu=$CODE/scripts/run_wave_n_visnet.sbatch
L=runs/wave_n/visnet/configs
PREP=$(sbatch --parsable --export=ALL,PART=visnet_controls_prep,CODE=$CODE --job-name=wn_vctl_prep --time=01:00:00 $cpu)
LONG=$(sbatch --parsable --dependency=afterok:$PREP --array=0-1 --export=ALL,PER=3,LIST=$L/long.txt --job-name=wn_vctl_long $gpu)
SRC=$(sbatch --parsable --dependency=afterok:$PREP --array=0-1 --export=ALL,PER=1,KEEP=1,LIST=$L/source.txt --job-name=wn_vctl_source $gpu)
RUN=$(sbatch --parsable --dependency=afterok:$SRC --array=0-3 --export=ALL,PER=6,LIST=$L/target17.txt --job-name=wn_vctl_target $gpu)
REP=$(sbatch --parsable --dependency=afterany:$LONG:$RUN --export=ALL,PART=visnet_controls_report,CODE=$CODE \
  --job-name=wn_vctl_report --time=00:30:00 $cpu)
echo "prep=$PREP long=$LONG(2x3) source=$SRC(2) target=$RUN(4x6) report=$REP code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" \
  | tee runs/wave_n_visnet_controls.jobs.txt
