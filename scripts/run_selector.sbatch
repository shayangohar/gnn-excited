#!/bin/bash
#SBATCH --job-name=selector
#SBATCH --output=runs/conformer_selector/%x.%j.%N.out
#SBATCH --error=runs/conformer_selector/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# TASK-380 conformer selector, CPU only. One step per PART:
#   build   tests; the selector's molecules (scripts/build_selector_data.py sample); their SMILES-built GFN2-xTB
#           conformers (scripts/build_conformer_pool.py: 10 per sel_train molecule, 30 per sel_dev molecule); each
#           conformer's distance to the label conformer. Submit with --cpus-per-task=96 --mem=128G.
#   work    array task WORK=0..8: frozen pooled features of a pool (raw UMA-S or the same-conformer model), or
#           a model's predictions on the sel_dev pool
#   report  scripts/conformer_selector.py: trains the selector, fixes the choices on sel_dev, reads the test set
#           once and applies the gate written in TASK-380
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
  export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 MPLBACKEND=Agg
}
D=data/processed/conformer_selector
R=runs/conformer_selector
F=$D/per_atom
mkdir -p $D/features $F $R
pool_of() {  # the conformer pool of a set
  case $1 in test) echo data/processed/conformers/pool_xtb_conf.npz ;; *) echo $D/$1_pool.npz ;; esac
}
case "${PART:?set PART}" in
  build)
    use_venv
    python -m pytest tests/test_conformer_selector.py tests/test_conformer_precision.py -q -p no:cacheprovider
    export TMPDIR=/tmp/$USER/selector_$SLURM_JOB_ID && mkdir -p $TMPDIR
    W=${SLURM_CPUS_PER_TASK:-32}
    # A pool that is already built is kept (a re-run after a failed distance step does not rebuild it).
    [ -s $D/sel_train.csv ] && [ -s $D/sel_dev.csv ] || python scripts/build_selector_data.py sample --out-dir $D
    [ -s $D/sel_train_pool.npz ] || python scripts/build_conformer_pool.py --xtb $HOME/software/xtb/bin/xtb --workers $W \
      --n-conf 10 --geometries $D/sel_train.csv --out $D/sel_train_pool.npz --csv $D/sel_train_conformers.csv
    [ -s $D/sel_dev_pool.npz ] || python scripts/build_conformer_pool.py --xtb $HOME/software/xtb/bin/xtb --workers $W \
      --n-conf 30 --geometries $D/sel_dev.csv --out $D/sel_dev_pool.npz --csv $D/sel_dev_conformers.csv
    rm -rf $TMPDIR
    for s in sel_train sel_dev; do
      python scripts/build_selector_data.py rmsd --pool $D/${s}_pool.npz --out $D/${s}_rmsd.csv --workers $W
    done ;;
  work)
    W=${WORK:-$SLURM_ARRAY_TASK_ID}
    use_uma
    case $W in
      0|1|2|3|4|5)
        sets=(sel_train sel_train sel_dev sel_dev test test)
        s=${sets[$W]}
        if [ $((W % 2)) = 0 ]; then
          feat=uma
          python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 --packed $(pool_of $s) --pretrained \
            --readout-layers 1 --checkpoint checkpoints/uma/checkpoints/uma-s-1p2p1.pt --out $F/${s}_$feat
        else
          feat=xtbsc
          python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 --packed $(pool_of $s) \
            --checkpoint checkpoints/uma_qm9gwbse_richind_xtbsc_s17.pt --config configs/uma_qm9gwbse_richind_xtbsc_s17.yaml \
            --out $F/${s}_$feat
        fi
        python scripts/pool_uma_features.py --prefix $F/${s}_$feat --out $D/features/${s}_$feat.npz --delete ;;
      6|7|8)
        names=(x x x x x x richind_xtbsc_s17 richind_mixed_s17 richind_xtb_s17)
        NAME=${names[$W]} POOL=$D/sel_dev_pool.npz RUN=$R python - <<'PY'
import os
import yaml

name, pool, run = os.environ["NAME"], os.environ["POOL"], os.environ["RUN"]
c = yaml.safe_load(open(f"configs/uma_qm9gwbse_{name}.yaml"))
c["training"].update(device="cpu", num_workers=4, batch_size=32)
c["wandb"]["enabled"] = False
for key in ("post_inference", "shots"):
    c.pop(key, None)
c["inference"] = {"pool_path": pool, "checkpoint_paths": [c["training"]["checkpoint_path"]], "out_csvs": [f"{run}/dev.uma_{name}.csv"]}
yaml.safe_dump(c, open(f"{run}/infer_dev_{name}.yaml", "w"), sort_keys=False)
PY
        python scripts/train_uma_qm9gwbse.py --config $R/infer_dev_${names[$W]}.yaml
        test -s $R/dev.uma_${names[$W]}.csv ;;
      *) echo "unknown WORK $W"; exit 1 ;;
    esac ;;
  report)
    use_venv
    C=runs/conformers
    python scripts/conformer_selector.py \
      --dev-pred xtbsc_trained=$R/dev.uma_richind_xtbsc_s17.csv --dev-pred mixed=$R/dev.uma_richind_mixed_s17.csv \
      --dev-pred xtb_trained=$R/dev.uma_richind_xtb_s17.csv \
      --test-pred xtbsc_trained=$C/conf.uma_richind_xtbsc_s17.csv --test-pred mixed=$C/conf.uma_richind_mixed_s17.csv \
      --test-pred xtb_trained=$C/conf.uma_xtb_s17.csv ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo SELECTOR_${PART}_DONE
