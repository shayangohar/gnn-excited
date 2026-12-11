#!/bin/bash
#SBATCH --job-name=wave_l_diag
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave L diagnostics (TASK-373), CPU only, on existing prediction files:
#   the crowded-states check on the QM9GWBSE test set (scripts/crowded_states_report.py) and
#   the BenchmarkSet1500 dev breakdown (scripts/bs1500_breakdown.py). No locked split is read.
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
module purge
source envs/gnn-excited-delta/bin/activate
python -m pytest tests/test_wave_l.py -q -p no:cacheprovider
python scripts/crowded_states_report.py
python scripts/bs1500_breakdown.py
echo WAVE_L_DIAG_DONE
