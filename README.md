# gnn-excited

`gnn-excited` is a research codebase for predicting excited-state properties of small organic molecules with 3D graph neural networks. The current clean QCDGE baseline predicts paired `S1`-`S5` energy/oscillator targets; the QM9GWBSE qsGW-BSE data provides a transfer-learning target using a one-pass ViSNet encoder.

The long-term goal is to explore whether learned molecular models can provide fast approximations to quantum-chemistry excited-state calculations for early-stage screening and analysis.

## Scope

The primary supervised baseline is the cleaned, deduplicated QCDGE `S1`-`S5` manifest. QM9GWBSE stores five qsGW-BSE singlet/triplet excitation arrays, oscillator strengths, and transition dipoles in a compact HDF5 for leakage-safe transfer experiments. Targets include `S1_eV`-`S5_eV` and paired `log1p_S1_f`-`log1p_S5_f`.

Training uses ground-state molecular geometries:

- atomic numbers from `ground_state/labels`
- 3D coordinates from `ground_state/coords`

Excited-state fields are used only as supervised learning targets, not as model inputs. Raw and processed datasets remain local and gitignored.

## Model Interface

The inference entry point is `scripts/predict.py`. It takes XYZ files or SMILES strings, sends each molecule to the recipe that was validated for its geometry, and names that recipe in the output.

| Input | Recipe | What runs | Measured accuracy |
| --- | --- | --- | --- |
| `--xyz` at DFT quality (`--geometry dft`, the default) | `he5` | The production ensemble in `configs/production.yaml` on the supplied geometry. Singlets: a guarded weighted blend of four model families x three seeds (three UMA-S fine-tunes and a distilled ViSNet). Triplets: an equal blend of the two singlet+triplet families. | QM9GWBSE test split at B3LYP geometries: about 0.045 eV S-agg (mean absolute error over S1-S5) and 0.046 eV T-agg. |
| `--smiles`, `--smiles-file` | `xtb_conformers` | 10 RDKit ETKDGv3 + MMFF94 conformers, each optimised with GFN2-xTB, predicted by the three UMA-S models trained on such geometries and averaged over the conformers. | 1,973 QM9GWBSE test molecules built from SMILES: about 0.085 eV S-agg. |
| `--xyz --geometry xtb` | `xtb_supplied` | The same three models on a supplied GFN2-xTB geometry, one conformer. | About 0.084 eV S-agg on SMILES-built xTB geometries. |

Caveats:

- Accuracy depends on the geometry. `he5` was trained and tested on B3LYP geometries. Models trained that way lose most of their accuracy on SMILES-built xTB geometries (the production blend before `he5` went from 0.046 to 0.115 eV S-agg; `he5` itself was not re-measured there), so SMILES are never sent to `he5`. Declare an XYZ as `--geometry xtb` if it is a GFN2-xTB geometry.
- The SMILES figure comes from two separate measurements: one model with 10 conformers (0.0846 eV) and three seeds with one conformer (0.0843 eV). The combination that `predict.py` runs was not measured on its own.
- The xTB recipes have no triplet model. Triplets come back as `null` with the reason, not from a model trained on other geometries.
- All figures are for QM9-size molecules (at most 9 heavy atoms; H, C, N, O, F) against qsGW-BSE labels. `he5` also accepts B, Si, P, S, Cl and Br, which it saw only through TD-DFT auxiliary data. On the external sets its S1 error is about 0.12 eV for larger molecules (OE62L) and 0.18 eV with heavy elements (OE62H). Molecules outside the QM9 range get a warning in the output.
- Inputs are taken as neutral closed-shell molecules.
- Energies and oscillator strengths are blended per state index (over seeds, families and conformers) and only then sorted together by energy, so each strength stays with its energy. Strengths are reported as plain f, clipped at 0 (the models predict log1p f).
- No molecule is dropped silently. One that cannot be predicted has `"status": "abstained"` and a `reason`: an unreadable XYZ, an unsupported element, an interatomic distance below 0.9 A, an RDKit embedding failure, an xTB failure, or every model family outside the 0-30 eV guard.

## Repository Structure

```text
gnn-excited/
├── data/               # local datasets and processed manifests; gitignored
├── notebooks/          # exploratory notebooks
├── src/gnn_excited/    # parser, dataset, model, training, and inference code
├── scripts/            # command-line entrypoints
├── configs/            # training configuration files
├── tests/              # parser, dataset, and inference tests
├── environment.yml
├── pyproject.toml
└── README.md
```

Dataset files and generated caches are intentionally excluded from version control.

## Installation

Create the project environment:

```powershell
conda env create -f environment.yml
conda activate gnn-excited
pip install -e .
```

The environment file provides a CPU-compatible development setup. For GPU training, install CUDA-compatible PyTorch and PyTorch Geometric packages appropriate for the target system.

## Data Preparation

Place the QCDGE HDF5 file under `data/`:

```text
data/A_9.hdf5
```

Then build a processed manifest:

```powershell
python scripts/build_manifest.py --hdf5 data/A_9.hdf5 --out data/processed/a9_manifest_1000.csv --max-count 1000
```

The manifest records molecule key, atom count, target values, parse status, and any parse errors. It is used to validate data extraction before training.

The default manifest contains the current baseline targets, `S1_eV` and `S1_f`. Fixed-count multi-state manifests can also be generated for later experiments:

```powershell
python scripts/build_manifest.py --hdf5 data/A_9.hdf5 --out data/processed/a9_manifest_s5.csv --max-count 10000 --singlets 5 --triplets 0
```

Inspect target distributions:

```powershell
python scripts/inspect_targets.py data/processed/a9_manifest_1000.csv
```

Build the compact QM9GWBSE HDF5, manifest, splits, checksums, and explicit QCDGE identity audit (the identity CSVs must be supplied; keys are never inferred as identities):

```powershell
python scripts/build_qm9gwbse.py `
  --raw-dir data/raw/qm9gwbse `
  --out-dir data/processed/qm9gwbse `
  --identity-csv data/raw/qm9gwbse/qm9_identities.csv `
  --qcdge-identity-csv data/raw/qm9gwbse/qcdge_final_all.csv
```

### Full-dataset integrity audit

Before training on `final_all`, reconcile the published molecule index with the HDF5 keys and target
manifest:

```powershell
python scripts/audit_qcdge.py `
  --csv data/final_all.csv `
  --hdf5 data/final_all.hdf5 `
  --manifest data/processed/final_all_manifest_s5.csv `
  --dedup-manifest data/processed/final_all_manifest_s5_dedup.csv `
  --out-dir data/processed/qcdge_audit `
  --checksum-file data/SHA512SUM `
  --compressed-hdf5 data/final_all.hdf5.gz
```

The audit canonicalizes RDKit SMILES and validates InChI identities, matches the published CSV index to
HDF5 and manifest records, verifies SHA-512 hashes, and writes deterministic random, Murcko-scaffold, and
generic-core split assignments. Scaffold/core groups are kept wholly within one split; acyclic molecules
use a generic full-molecule topology key instead of being collapsed into one empty-scaffold group.

Validate that the persisted assignments cover every usable row in the deduplicated manifest before
starting a training run:

```powershell
python scripts/validate_split.py `
  --manifest data/processed/final_all_manifest_s5_dedup.csv `
  --splits data/processed/qcdge_audit/splits.csv `
  --columns random_split scaffold_split core_split
```

Training configs can select one of these persisted assignments with `dataset.split_path` and
`dataset.split_column`. This avoids regenerating a row-level random split and keeps duplicate molecular
identities confined to a single partition.

## Training

Run a small CPU training job:

```powershell
python scripts/train_dimenet.py --config configs/small_cpu.yaml
```

Run a tiny overfit check:

```powershell
python scripts/train_dimenet.py --config configs/overfit_16_cpu.yaml
```

The overfit check is intended to verify the data parser, PyTorch Geometric batching, DimeNet++ forward/backward pass, optimizer, loss calculation, and checkpoint writing.

Run the deterministic QM9GWBSE smoke check, then the clean QCDGE ViSNet pretrain and readout-only transfer configs:

```powershell
python scripts/train_dimenet.py --config configs/qm9gwbse_smoke_cpu.yaml
python scripts/train_dimenet.py --config configs/final_all_s5_visnet_pretrain.yaml
python scripts/train_dimenet.py --config configs/qm9gwbse_visnet_readout_transfer.yaml
```

Compare completed training runs:

```powershell
python scripts/compare_runs.py runs/dimenetpp_a9_10k_gpu.summary.json runs/dimenetpp_a9_10k_gpu_long.summary.json
```

## Prediction

Run `scripts/predict.py` in the project environment (`envs/gnn-excited-delta` on Delta: numpy, RDKit, PyTorch Geometric). It starts the UMA members in the UMA environment (`envs/uma-fairchem`) itself. SMILES inputs need the `xtb` binary (`--xtb`, `$XTB`, `PATH` or `~/software/xtb/bin/xtb`). The member checkpoints must be under `checkpoints/`, and the packed training files named in the member configs must exist, because the trainer rebuilds each model from its config. Outside Delta, pass `--uma-python` with the interpreter of an environment that has fairchem.

```bash
# DFT-quality geometries -> he5: S1-S5 with oscillator strengths, T1-T5
python scripts/predict.py --xyz mol_a.xyz mol_b.xyz --out pred.json --csv pred.csv

# SMILES -> 10 xTB conformers -> the xTB-trained models (singlets only)
python scripts/predict.py --smiles "CCO" "c1ccccc1" --out pred.json
python scripts/predict.py --smiles-file molecules.smi --out pred.json   # one SMILES per line, optional name

# in a GPU job
python scripts/predict.py --xyz mol_a.xyz --device cuda --out pred.json

# quick check on a CPU node: a reduced ensemble, flagged as such in the output
python scripts/predict.py --smiles "CCO" --device cpu --max-seeds 1 --conformers 2
```

The JSON holds one entry per input molecule. Its shape, abridged, with the numbers left out:

```text
{
  "schema": "gnn-excited-predict-v1",
  "recipes": {
    "xtb_conformers": {"geometry_method": "...", "validated_accuracy": "...", "singlet_members": [{"family": "...", "checkpoints": ["..."]}], "notes": []}
  },
  "molecules": [
    {
      "id": "CCO",
      "input": {"type": "smiles", "value": "CCO"},
      "status": "ok",
      "reason": null,
      "recipe": "xtb_conformers",
      "geometry": {"method": "RDKit ETKDGv3 + MMFF94 conformers (seeds 0..N-1), each optimised with GFN2-xTB", "atoms": 9, "heavy_atoms": 3, "conformers_requested": 10, "conformers_built": 10, "embed_failures": 0, "xtb_failures": 0, "conformers": 10},
      "singlets": {"status": "ok", "states": ["S1", "S2", "S3", "S4", "S5"], "energy_eV": [...], "oscillator_strength": [...], "ensemble_std_eV": [...], "conformer_std_eV": [...], "members": 3, "conformers_used": 10, "families_dropped": []},
      "triplets": {"status": "not_available", "reason": "no triplet model was trained on GFN2-xTB geometries; ...", "energy_eV": null},
      "warnings": []
    }
  ],
  "summary": {"molecules": 1, "predicted": 1, "abstained": 0}
}
```

`status` refers to the singlets. `triplets` has its own status: `ok`, `abstained` or `not_available`. `conformer_std_eV` is the spread of each energy over the conformers and `ensemble_std_eV` its spread over the member models. `recipes` lists the member checkpoints, the geometry method and the measured accuracy of every recipe used. `--csv` writes the same values as one row per molecule. `scripts/run_predict_smoke.sbatch` runs both routes on a CPU node.

The old `predict-smiles` command (DimeNet++, S1 only, one RDKit conformer) is retired. It is kept for old checkpoints as `scripts/legacy_predict_smiles.py` (console script `legacy-dimenet-predict-smiles`) and prints a legacy notice when run.

## Development Status

The current implementation includes:

- clean QCDGE `S1`-`S5` manifests and deterministic leakage-safe splits
- streaming QM9GWBSE ZIP-to-HDF5 data engineering with checksum and identity audits
- PyTorch Geometric datasets and shared direct/gap/order losses
- one-pass ViSNet paired energy/oscillator readouts with readout-only or full transfer loading
- production inference for XYZ and SMILES inputs (`scripts/predict.py`); DimeNet++ training and its S1-only SMILES path remain as a legacy baseline
- parser, dataset, model, loss, and training smoke tests

The project remains in early validation. Full QCDGE pretraining and QM9GWBSE transfer runs are not yet benchmarked; current results are software and workflow validation.

## Research Directions

Planned extensions include:

- benchmarking clean QCDGE `S1`-`S5` pretraining and QM9GWBSE qsGW-BSE transfer
- quantifying quantum-chemistry versus RDKit-generated geometry effects
- extending explicit identity alignment where source metadata permits it
- comparing direct prediction against delta machine learning approaches
- evaluating uncertainty, calibration, and chemical-domain generalization

## License

License information has not yet been specified.
