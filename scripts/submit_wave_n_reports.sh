#!/bin/bash
# Wave N (TASK-392): submit the CPU reports. Run on Delta after scripts/submit_wave_n.sh:
#   CODE=<checkout holding the wave N code> bash $CODE/scripts/submit_wave_n_reports.sh
# Each locked half is read by one job that waits on its development rehearsal (afterok) and carries CONFIRM=1,
# as approved in TASK-392. The GPU-dependent reports wait on the arrays named in runs/wave_n.jobs.txt.
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
cpu=$CODE/scripts/run_wave_n_cpu.sbatch
job() { sbatch --parsable --export=ALL,PART=$1,CODE=$CODE${3:+,$3} --job-name=wn_$1 ${2:+--dependency=$2} --time=${4:-00:45:00} $cpu; }
id() { grep -o "$1=[0-9]*" runs/wave_n.jobs.txt | cut -d= -f2; }
TESTS=$(job tests)
QD=$(job qm8_dev afterok:$TESTS)
QT=$(job qm8_test afterok:$QD CONFIRM=1)
ED=$(job external afterok:$TESTS)
ET=$(job external_test afterok:$ED CONFIRM=1)
ME=$(job method afterok:$TESTS)
SE=$(job selection afterok:$TESTS "" 02:00:00)
SU=$(job supervision afterany:$(id target))
OD=$(job oe62h_dev afterok:$(id oe62h):$(id oe62h_raw))
OT=$(job oe62h_test afterok:$OD CONFIRM=1)
echo "tests=$TESTS qm8_dev=$QD qm8_test=$QT external=$ED external_test=$ET method=$ME selection=$SE supervision=$SU oe62h_dev=$OD oe62h_test=$OT code=$CODE commit=$(git -C $CODE rev-parse --short HEAD)" \
  | tee runs/wave_n_reports.jobs.txt
