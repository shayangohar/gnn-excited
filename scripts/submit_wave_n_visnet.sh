#!/bin/bash
# Wave N, second backbone (TASK-392 N5): CPU prep (manifests, configs, smoke runs) -> 36 ViSNet few-shot runs in
# six GPU jobs -> report. Run on Delta: CODE=<checkout holding the wave N code> bash $CODE/scripts/submit_wave_n_visnet.sh
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
mkdir -p runs/wave_n/visnet checkpoints/wave_n
cpu=$CODE/scripts/run_wave_n_cpu.sbatch
PREP=$(sbatch --parsable --export=ALL,PART=visnet_prep,CODE=$CODE --job-name=wn_visnet_prep --time=01:00:00 $cpu)
RUN=$(sbatch --parsable --dependency=afterok:$PREP --array=0-5 --export=ALL,PER=6 $CODE/scripts/run_wave_n_visnet.sbatch)
REP=$(sbatch --parsable --dependency=afterany:$RUN --export=ALL,PART=visnet_report,CODE=$CODE --job-name=wn_visnet_report --time=00:30:00 $cpu)
echo "visnet_prep=$PREP visnet=$RUN(6x6) visnet_report=$REP code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" \
  | tee runs/wave_n_visnet.jobs.txt
