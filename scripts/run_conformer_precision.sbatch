#!/bin/bash
#SBATCH --job-name=conformer_precision
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# TASK-377 conformer step 1 (CPU only): the same-conformer model and the mixed model predict every conformer of
# data/processed/conformers/pool_xtb_conf.npz (the xTB-trained and B3LYP-trained predictions exist from the
# wave G study, scripts/run_conformer_study.sbatch); then scripts/conformer_precision_report.py bins the errors
# by each conformer's distance to the label conformer and applies the rule written in TASK-377.
set -euo pipefail
cd /projects/bhzu/gnn-excited
mkdir -p runs/conformers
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
use_venv
python -m pytest tests/test_conformer_precision.py -q -p no:cacheprovider
deactivate
use_uma
python - <<'PY'
import yaml
for name in ("richind_xtbsc_s17", "richind_mixed_s17"):
    c = yaml.safe_load(open(f"configs/uma_qm9gwbse_{name}.yaml"))
    c["training"].update(device="cpu", num_workers=4, batch_size=32)
    c["wandb"]["enabled"] = False
    for key in ("post_inference", "shots"):
        c.pop(key, None)
    c["inference"] = {"pool_path": "data/processed/conformers/pool_xtb_conf.npz",
                      "checkpoint_paths": [c["training"]["checkpoint_path"]],
                      "out_csvs": [f"runs/conformers/conf.uma_{name}.csv"]}
    yaml.safe_dump(c, open(f"runs/conformers/infer_{name}.yaml", "w"), sort_keys=False)
PY
for name in richind_xtbsc_s17 richind_mixed_s17; do
  [ -s runs/conformers/conf.uma_$name.csv ] || python scripts/train_uma_qm9gwbse.py --config runs/conformers/infer_$name.yaml
done
conda deactivate
use_venv
python scripts/conformer_precision_report.py --workers 32 \
  --pred xtbsc_trained=runs/conformers/conf.uma_richind_xtbsc_s17.csv --pred xtb_trained=runs/conformers/conf.uma_xtb_s17.csv \
  --pred b3lyp_trained=runs/conformers/conf.uma_richind_s17.csv --pred mixed=runs/conformers/conf.uma_richind_mixed_s17.csv \
  --label-pred xtbsc_trained=runs/cheap_geometry/xtbsc.uma_richind_xtbsc_s17.csv
echo CONFORMER_PRECISION_DONE
