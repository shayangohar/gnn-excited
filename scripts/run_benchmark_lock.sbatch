#!/bin/bash
#SBATCH --job-name=benchmark_lock
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# TASK-367: build the QUEST 2025 and BenchmarkSet1500 lock files from data/raw/benchmarks and verify them.
# No model prediction is read. The lock files are written to runs/benchmarks/build/ and committed from there
# to configs/benchmarks/.
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
module purge
source envs/gnn-excited-delta/bin/activate
python -m pytest tests/test_benchmark_lock.py -q -p no:cacheprovider
OUT=runs/benchmarks/build
python scripts/benchmark_lock.py build --out-dir $OUT
for name in quest2025 bs1500; do python scripts/benchmark_lock.py verify --lock $OUT/$name.lock.json; done
echo BENCHMARK_LOCK_DONE
