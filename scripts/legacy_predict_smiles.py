#!/usr/bin/env python3
"""LEGACY: the early DimeNet++ S1 baseline from a SMILES string (gnn_excited.cli.legacy_predict_smiles).

Not the production model. For S1-S5/T1-T5 predictions from XYZ or SMILES use scripts/predict.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_excited.cli.legacy_predict_smiles import main  # noqa: E402

if __name__ == "__main__":
    main()
