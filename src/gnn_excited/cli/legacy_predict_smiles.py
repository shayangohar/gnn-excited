"""LEGACY: the early DimeNet++ S1 baseline from a SMILES string. Not the production model.

It predicts S1 only, from one RDKit conformer, with a DimeNet++ model trained on QCDGE. It is kept so old
checkpoints stay runnable. For predictions with the production models (S1-S5, T1-T5, XYZ or SMILES input) use
scripts/predict.py.
"""
from __future__ import annotations

import argparse
import json
import sys

from gnn_excited.inference.smiles import predict_smiles

LEGACY_NOTICE = ("LEGACY: this runs the early DimeNet++ S1 baseline (QCDGE labels, one RDKit conformer), "
                 "not the production model. Use scripts/predict.py for S1-S5/T1-T5 predictions.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("smiles")
    parser.add_argument("--checkpoint", default="checkpoints/dimenetpp_a9_small.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(LEGACY_NOTICE, file=sys.stderr)
    try:
        result = predict_smiles(args.smiles, args.checkpoint, device=args.device)
    except (ModuleNotFoundError, ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f"Prediction failed: {exc}") from None
    print(json.dumps(result, indent=2))
