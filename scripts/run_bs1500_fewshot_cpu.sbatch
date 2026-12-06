#!/bin/bash
#SBATCH --job-name=bs1500_cpu
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave K (TASK-370), CPU steps of the BenchmarkSet1500 few-shot experiment, one per PART:
#   prep    tests; files and configs (scripts/build_bs1500_fewshot.py); the zero-shot prediction of the pool;
#           frozen features of the pool from he_heads_s17 and from raw UMA-S; smoke runs of one config per arm.
#           The GPU arrays wait on it with afterok.
#   report  the dev-split report and its verdict (scripts/fewshot_bs1500_report.py). The test split is not read.
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
use_venv() { module purge; source envs/gnn-excited-delta/bin/activate; }
use_uma() {
  module load miniforge3-python
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate /projects/bhzu/gnn-excited/envs/uma-fairchem
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${ORIG_LD_LIBRARY_PATH:+:$ORIG_LD_LIBRARY_PATH}
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
}
smoke() {  # smoke NAME CONFIG
  local name=$1 config=$2
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $config --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  test -s $S/$name/pool_0.csv
  rm -f $S/$name/smoke.pt
  echo "SMOKE_OK $name"
}
R=runs/fewshot_bs1500
C=$R/configs
S=runs/wave_k_smoke
P=data/processed/bs1500_fewshot/pool.npz
F=data/processed/uma_features
case "${PART:?set PART}" in
  prep)
    mkdir -p $R $S
    use_venv
    python -m pytest tests/test_bs1500_fewshot.py tests/test_benchmark_lock.py -q -p no:cacheprovider
    python scripts/build_bs1500_fewshot.py
    deactivate
    use_uma
    python scripts/train_uma_qm9gwbse.py --config $C/k0.yaml
    test -s $R/pool_k0.csv
    python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 16 --packed $P \
      --checkpoint checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt --config configs/uma_qm9gwbse_richind_he_heads_s17.yaml \
      --out $F/bs1500pool_he_heads_s17
    python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 16 --packed $P --pretrained \
      --readout-layers 1 --checkpoint checkpoints/uma/checkpoints/uma-s-1p2p1.pt --out $F/bs1500pool_uma_s
    smoke gw $C/gw_d0_k25.yaml
    smoke raw $C/raw_d0_k400.yaml ;;
  report)
    use_venv
    python scripts/fewshot_bs1500_report.py ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_K_${PART}_DONE
