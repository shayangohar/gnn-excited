#!/bin/bash
#SBATCH --job-name=predict_smoke
#SBATCH --output=runs/%x.%j.%N.out
#SBATCH --error=runs/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# TASK-365 (CPU smoke of scripts/predict.py, the production inference entry point):
#   1. tests/test_predict.py
#   2. inputs: the first two molecules of the E3 cheap-geometry set (QM9GWBSE test split), as B3LYP XYZ files
#      and as SMILES, with their GW-BSE S1 labels
#   3. the XYZ route (he5) and the SMILES route (xTB conformers), reduced: --device cpu --max-seeds 1 --conformers 2
#   4. both JSON files exist, every molecule has a finite S1 near its label, he5 has T1 and the SMILES route says
#      why it has none
# predict.py runs in the venv and starts its UMA members in envs/uma-fairchem itself (the use_uma lines of
# scripts/run_wave_i_prep.sbatch), so this job only activates the venv.
set -euo pipefail
cd /projects/bhzu/gnn-excited
source /etc/profile.d/modules.sh
use_venv() { module purge; source envs/gnn-excited-delta/bin/activate; }
S=runs/predict_smoke
rm -rf $S
mkdir -p $S
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export TMPDIR=/tmp/$USER/predict_smoke_$SLURM_JOB_ID && mkdir -p $TMPDIR

use_venv
python -m pytest tests/test_predict.py -q -p no:cacheprovider

python - <<'PY'
import csv
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from predict import SYMBOLS

out = "runs/predict_smoke"
with open("data/processed/cheap_geometry/geometries.csv", newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))[:2]
q = np.load("data/processed/qm9gwbse/qm9gwbse_packed.npz", allow_pickle=False)
index = {str(k): i for i, k in enumerate(q["molecule_key"])}
s1 = [str(c) for c in q["target_columns"]].index("S1_eV")
off = q["atom_offsets"]
labels = {}
with open(f"{out}/smiles.smi", "w", encoding="utf-8") as smi:
    for row in rows:
        i, name = index[row["molecule_key"]], f"qm9_{row['molecule_key']}"
        assert str(q["split"][i]) == "test", name
        atoms = [f"{SYMBOLS[int(z) - 1]} {x:.6f} {y:.6f} {w:.6f}"
                 for z, (x, y, w) in zip(q["numbers"][off[i]:off[i + 1]], q["positions"][off[i]:off[i + 1]])]
        with open(f"{out}/{name}.xyz", "w", encoding="utf-8") as xyz:
            xyz.write(f"{len(atoms)}\nQM9GWBSE {row['molecule_key']}, B3LYP geometry\n" + "\n".join(atoms) + "\n")
        smi.write(f"{row['smiles']} {name}\n")
        labels[name] = float(q["targets"][i, s1])
with open(f"{out}/labels.json", "w", encoding="utf-8") as stream:
    json.dump(labels, stream)
print("inputs and GW-BSE S1 labels (eV):", labels)
PY

python scripts/predict.py --xyz $S/qm9_*.xyz --device cpu --max-seeds 1 --conformers 2 \
  --out $S/xyz.json --csv $S/xyz.csv --work-dir $S/work_xyz
python scripts/predict.py --smiles-file $S/smiles.smi --device cpu --max-seeds 1 --conformers 2 \
  --xtb $HOME/software/xtb/bin/xtb --out $S/smiles.json --csv $S/smiles.csv --work-dir $S/work_smiles

python - <<'PY'
import json
import math

out = "runs/predict_smoke"
with open(f"{out}/labels.json", encoding="utf-8") as stream:
    labels = json.load(stream)
# S1 must be near the label: a wrong checkpoint, column or unit is finite too. Test MAE is 0.03 eV (XYZ) and
# 0.08 eV (SMILES), so the tolerances are loose.
for name, recipe, tolerance, triplets in (("xyz", "he5", 0.5, "ok"), ("smiles", "xtb_conformers", 1.0, "not_available")):
    with open(f"{out}/{name}.json", encoding="utf-8") as stream:
        document = json.load(stream)
    assert len(document["molecules"]) == len(labels) == 2, document["summary"]
    for m in document["molecules"]:
        assert m["status"] == "ok" and m["recipe"] == recipe, (m["id"], m["status"], m["reason"])
        s1, f1 = m["singlets"]["energy_eV"][0], m["singlets"]["oscillator_strength"][0]
        assert math.isfinite(s1) and math.isfinite(f1) and f1 >= 0, (m["id"], s1, f1)
        assert abs(s1 - labels[m["id"]]) < tolerance, (m["id"], s1, labels[m["id"]])
        assert m["triplets"]["status"] == triplets, (m["id"], m["triplets"])
        t1 = m["triplets"]["energy_eV"][0] if triplets == "ok" else None
        assert t1 is None or math.isfinite(t1), (m["id"], t1)
        print(f"{name:6s} {m['id']:12s} {recipe:14s} S1 {s1:.3f} eV (label {labels[m['id']]:.3f}) f {f1:.4f} T1 {t1} "
              f"conformers {m['geometry']['conformers']} members {m['singlets']['members']}")
PY
rm -rf $TMPDIR
echo PREDICT_SMOKE_OK
