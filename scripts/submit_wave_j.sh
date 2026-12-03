#!/bin/bash
# Wave J: submit the whole chain from the Delta checkout (TASK-363, TASK-364, TASK-365). The CPU prep job
# runs the tests, builds the files and smoke-tests the configs; every GPU job waits on it. Job ids go to
# runs/wave_j.jobs.txt.
#   PREP=<job id> reuses a prep job that is already submitted or finished.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/fewshot_qm8 runs/multifid_qm8 checkpoints/fewshot_qm8 checkpoints/multifid_qm8
CJ=runs/fewshot_qm8/configs_j
CM=runs/multifid_qm8/configs
PREP=${PREP:-$(sbatch --parsable scripts/run_wave_j_prep.sbatch)}
dep="--dependency=afterok:$PREP"
out1="--output=runs/fewshot_qm8/%x.%A_%a.%N.out --error=runs/fewshot_qm8/%x.%A_%a.%N.err"
out2="--output=runs/multifid_qm8/%x.%A_%a.%N.out --error=runs/multifid_qm8/%x.%A_%a.%N.err"
run=scripts/run_fewshot_oe62h.sbatch
# J1: long raw controls (6) and no-replay fine-tunes (12)
CTRLX=$(sbatch --parsable $dep --array=0-5 --time=01:45:00 --export=ALL,LIST=$CJ/ctrlx.txt --job-name=qm8_ctrlx $out1 $run)
NR=$(sbatch --parsable $dep --array=0-11%6 --time=00:45:00 --export=ALL,LIST=$CJ/nr.txt --job-name=qm8_nr $out1 $run)
# J2: source models (4, checkpoints kept), then the stage B fine-tunes (36) and the features
SRC=$(sbatch --parsable $dep --array=0-3 --time=02:00:00 --export=ALL,LIST=$CM/source.txt,KEEP=1 --job-name=mf_source $out2 $run)
TGT=$(sbatch --parsable --dependency=afterok:$SRC --array=0-35%8 --time=01:15:00 --export=ALL,LIST=$CM/target.txt \
  --job-name=mf_target $out2 $run)
FEAT=$(sbatch --parsable --dependency=afterok:$SRC --export=ALL,PART=features --job-name=wave_j_features scripts/run_wave_j_cpu.sbatch)
REP1=$(sbatch --parsable --dependency=afterany:$CTRLX:$NR --export=ALL,PART=report_controls --job-name=wave_j_report_controls \
  scripts/run_wave_j_cpu.sbatch)
REP2=$(sbatch --parsable --dependency=afterany:$TGT:$FEAT --export=ALL,PART=report_multifid --job-name=wave_j_report_multifid \
  scripts/run_wave_j_cpu.sbatch)
# J3: hygiene does not gate anything
HYG=$(sbatch --parsable --export=ALL,PART=hygiene --job-name=wave_j_hygiene scripts/run_wave_j_cpu.sbatch)
echo "prep=$PREP ctrlx=$CTRLX(6) nr=$NR(12) source=$SRC(4) target=$TGT(36) features=$FEAT report_controls=$REP1 report_multifid=$REP2 hygiene=$HYG commit=$(git rev-parse --short HEAD)" \
  | tee runs/wave_j.jobs.txt
