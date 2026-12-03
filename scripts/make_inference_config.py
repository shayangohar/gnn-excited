#!/usr/bin/env python3
"""Turn a UMA training config into a pool-inference config, or into a CPU smoke test (TASK-344).

  --pool P --checkpoint C --out O [repeat --checkpoint/--out]
        The training YAML with an `inference` block: scripts/train_uma_qm9gwbse.py then loads each
        checkpoint, predicts the pool and exits. Used for production members whose pool predictions were
        only ever written by post_inference (he_heads, st_he_heads, he_delta).
  --smoke DIR
        A CPU variant of the config (training or inference) that finishes in minutes: device cpu, one epoch,
        `--molecules` molecules per split, batch 8, no W&B, outputs under DIR. The aux file and every pool
        are replaced by truncated copies in DIR. It checks that the config, its files and the trainer fit
        together before a GPU job queues for a day.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import yaml


def subset_packed(arrays: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """The named molecules of a packed or pool file (atoms, offsets and every per-molecule array)."""
    rows = np.asarray(rows, dtype=np.int64)
    off = arrays["atom_offsets"]
    n_mol = off.size - 1
    counts = off[rows + 1] - off[rows]
    out = {}
    for name, value in arrays.items():
        if name in ("numbers", "positions"):
            out[name] = np.concatenate([value[off[r]:off[r + 1]] for r in rows])
        elif name == "atom_offsets":
            out[name] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        elif name != "target_columns" and value.ndim > 0 and value.shape[0] == n_mol:
            out[name] = value[rows]
        else:
            out[name] = value
    return out


def truncate_file(path: str, out: Path, molecules: int) -> str:
    """First `molecules` molecules of each split (or of the file, if it has no split) written to `out`."""
    arrays = dict(np.load(path, allow_pickle=False))
    if "split" in arrays:
        split = arrays["split"].astype(str)
        rows = np.concatenate([np.flatnonzero(split == name)[:molecules] for name in sorted(set(split.tolist()))])
    else:
        rows = np.arange(min(molecules, arrays["atom_offsets"].size - 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **subset_packed(arrays, np.sort(rows)))
    return str(out)


def inference_config(config: dict, pool: str, checkpoints: list[str], outs: list[str], batch_size: int = 64) -> dict:
    if len(checkpoints) != len(outs) or not checkpoints:
        raise ValueError("--checkpoint and --out must pair up")
    cfg = copy.deepcopy(config)
    for key in ("post_inference", "shots", "evaluation"):
        cfg.pop(key, None)
    cfg["training"].pop("init_checkpoint", None)
    cfg.setdefault("wandb", {})["enabled"] = False
    cfg["inference"] = {"pool_path": pool, "checkpoint_paths": list(checkpoints), "out_csvs": list(outs),
                        "batch_size": int(batch_size)}
    return cfg


def smoke_config(config: dict, out_dir: str, molecules: int = 16, pool_molecules: int = 16) -> dict:
    cfg = copy.deepcopy(config)
    out = Path(out_dir)
    cfg.setdefault("wandb", {})["enabled"] = False
    t = cfg["training"]
    t.update(device="cpu", epochs=min(1, int(t.get("epochs", 1))), batch_size=8, num_workers=2, max_hours=1,
             checkpoint_path=str(out / "smoke.pt"), metrics_csv_path=str(out / "smoke.metrics.csv"),
             summary_json_path=str(out / "smoke.summary.json"))
    cfg["dataset"]["max_molecules"] = {name: molecules for name in ("train", "val", "test")}
    if cfg.get("aux"):
        cfg["aux"]["packed_path"] = truncate_file(cfg["aux"]["packed_path"], out / "aux.npz", molecules)
        cfg["aux"]["batch_size"] = 8
    for item in cfg.get("fidelity_heads") or []:
        if item.get("packed_path"):
            item["batch_size"] = 8
    post = cfg.get("post_inference")
    if post:
        items = [post] if isinstance(post, dict) else post
        for i, item in enumerate(items):
            item["pool_path"] = truncate_file(item["pool_path"], out / f"pool_{i}.npz", pool_molecules)
            item["out_csv"] = str(out / f"pool_{i}.csv")
            item["batch_size"] = 8
    if cfg.get("inference"):
        inf = cfg["inference"]
        inf["pool_path"] = truncate_file(inf["pool_path"], out / "pool_inference.npz", pool_molecules)
        inf["checkpoint_paths"] = inf["checkpoint_paths"][:1]
        inf["out_csvs"] = [str(out / "inference.csv")]
        inf["batch_size"] = 8
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-config", required=True)
    parser.add_argument("--pool")
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--out", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--smoke", help="directory for the CPU smoke variant's files")
    parser.add_argument("--molecules", type=int, default=16)
    parser.add_argument("--pool-molecules", type=int, default=16)
    parser.add_argument("--pool-tail", action="store_true",
                        help="with --smoke: take the pool molecules from the end of the pool (e.g. the dimers)")
    parser.add_argument("--init-checkpoint",
                        help="replace training.init_checkpoint (e.g. a smoke checkpoint standing in for a run that has not trained yet)")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.init_checkpoint:
        cfg["training"]["init_checkpoint"] = args.init_checkpoint
    if args.pool:
        cfg = inference_config(cfg, args.pool, args.checkpoint, args.out, args.batch_size)
    if args.smoke:
        if args.pool_tail and cfg.get("inference"):
            arrays = dict(np.load(cfg["inference"]["pool_path"], allow_pickle=False))
            n = arrays["atom_offsets"].size - 1
            tail = Path(args.smoke) / "pool_tail.npz"
            tail.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tail, **subset_packed(arrays, np.arange(max(0, n - args.pool_molecules), n)))
            cfg["inference"]["pool_path"] = str(tail)
        cfg = smoke_config(cfg, args.smoke, args.molecules, args.pool_molecules)
    Path(args.out_config).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_config).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"wrote {args.out_config}")


if __name__ == "__main__":
    main()
