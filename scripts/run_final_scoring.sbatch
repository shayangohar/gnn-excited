#!/bin/bash
#SBATCH --job-name=final_scoring
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# TASK-376: freeze the recipe and score the locked benchmarks once. CPU steps, one per PART:
#   freeze     tests, then runs/benchmarks/freeze.json (scripts/freeze_recipe.py). Every later part verifies it.
#   rehearsal  he5 zero-shot (scripts/predict.py, every seed) on the BenchmarkSet1500 dev split, scored (open);
#              then the predictions for QUEST 2025 and the BenchmarkSet1500 test split with a coverage check.
#              No locked reference value is read.
#   final      scores QUEST 2025 and the BenchmarkSet1500 test split from those predictions, --confirm-final.
#              Submitted by hand after the rehearsal has been read.
#   bs_prep    the final few-shot runs (scripts/build_bs1500_fewshot.py --final): test pool, configs, the
#              zero-shot prediction and the frozen features of the test molecules, smoke runs. No test label.
#   bs_report  the dev numbers of the re-run against wave K (a gate), then the test report, --confirm-final.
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
smoke() {  # smoke NAME CONFIG LAST_POOL_INDEX
  local name=$1 config=$2 last=$3
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $config --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  test -s $S/$name/pool_$last.csv
  rm -f $S/$name/smoke.pt
  echo "SMOKE_OK $name"
}
predict() {  # predict NAME LOCK [SPLIT]: he5 on the lock's geometries, then the coverage check
  local name=$1 lock=$2 split=${3:+--split $3}
  python scripts/predict.py --xyz $(python scripts/benchmark_lock.py xyz --lock $lock $split) --device cpu \
    --out $P/$name.json --csv $P/$name.csv --work-dir $B/work/$name
  python scripts/benchmark_lock.py coverage --lock $lock $split --predictions $P/$name.json
}
B=runs/benchmarks
P=$B/predictions
LQ=configs/benchmarks/quest2025.lock.json
LB=configs/benchmarks/bs1500.lock.json
R=runs/fewshot_bs1500_final
C=$R/configs
S=runs/final_smoke
T=data/processed/bs1500_fewshot/test_pool.npz
F=data/processed/uma_features
mkdir -p $P $R $S
case "${PART:?set PART}" in
  freeze)
    use_venv
    python -m pytest tests/test_final_scoring.py tests/test_benchmark_lock.py tests/test_bs1500_fewshot.py tests/test_predict.py \
      -q -p no:cacheprovider
    if [ -f $B/freeze.json ]; then python scripts/freeze_recipe.py verify; else python scripts/freeze_recipe.py write; fi ;;
  rehearsal)
    use_venv
    python scripts/freeze_recipe.py verify
    export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
    export TMPDIR=/tmp/$USER/final_scoring_$SLURM_JOB_ID && mkdir -p $TMPDIR
    predict bs1500_dev $LB dev
    python scripts/benchmark_lock.py score --lock $LB --split dev --predictions $P/bs1500_dev.json --report $B/bs1500_dev.json
    predict quest2025 $LQ
    predict bs1500_test $LB test
    rm -rf $TMPDIR ;;
  final)
    use_venv
    python scripts/freeze_recipe.py verify
    python scripts/benchmark_lock.py score --lock $LQ --predictions $P/quest2025.json --confirm-final
    python scripts/benchmark_lock.py score --lock $LB --split test --predictions $P/bs1500_test.json --confirm-final ;;
  bs_prep)
    use_venv
    python scripts/freeze_recipe.py verify
    python scripts/build_bs1500_fewshot.py --final --confirm-final
    deactivate
    use_uma
    python scripts/train_uma_qm9gwbse.py --config $C/k0_test.yaml
    test -s $R/testpool_k0.csv
    python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 16 --packed $T \
      --checkpoint checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt --config configs/uma_qm9gwbse_richind_he_heads_s17.yaml \
      --out $F/bs1500test_he_heads_s17
    python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 16 --packed $T --pretrained \
      --readout-layers 1 --checkpoint checkpoints/uma/checkpoints/uma-s-1p2p1.pt --out $F/bs1500test_uma_s
    smoke gw $C/gw_d0_k25.yaml 2
    smoke raw $C/raw_d0_k400.yaml 1 ;;
  bs_report)
    use_venv
    python scripts/freeze_recipe.py verify
    python scripts/fewshot_bs1500_report.py --run-dir $R --report $R/report_dev_rerun.json
    python - <<'PY'
import json
import sys

old = json.load(open("runs/fewshot_bs1500_report.json"))
new = json.load(open("runs/fewshot_bs1500_final/report_dev_rerun.json"))
bad = []
for k in old["k"]:
    for arm in ("finetune", "uma_finetune"):
        a, b = old["k"][k][arm]["E_agg_eV"], new["k"].get(k, {}).get(arm, {}).get("E_agg_eV")
        print(f"dev k={k} {arm}: wave K {a:.4f}, re-run {b if b is None else round(b, 4)}")
        if b is None or abs(a - b) > 0.05:
            bad.append((k, arm))
if bad or new["missing"]:
    sys.exit(f"the re-run does not reproduce wave K on dev ({bad}; missing {len(new['missing'])}): the test split is not scored")
PY
    python scripts/fewshot_bs1500_report.py --half test --confirm-final ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo FINAL_SCORING_${PART}_DONE
