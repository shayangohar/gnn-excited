#!/usr/bin/env python3
"""Few-shot adaptation to BenchmarkSet1500's simulator on new chemistry (TASK-370): files and configs.

Uses only the open part of the locked benchmark (configs/benchmarks/bs1500.lock.json, KNOW-369): the shot
pool and the dev split. No test-split molecule enters a pool, a training file or a config.

  <out-dir>/pool.npz            geometry pool: every shot-pool and dev molecule (the benchmark's own geometries)
  <out-dir>/labels.csv          molecule_key, split, SC-NEVPT2 S1 and S2 (eV)
  <out-dir>/d{d}_k{k}.npz       the lock's few-shot draws as shots files (targets S1, S2 as S1_eV, S2_eV)
  <out-dir>/ctrl_d{d}_k{k}.npz  the same shots tiled for the raw control; val = shot-pool molecules no draw uses
  <config-dir>/gw_d{d}_k{k}.yaml   the H1 recipe: he_heads_s17 start, GW and aux replay, target head copied from
                                   the GW head (configs/uma_fewshot_qm8cc2.yaml)
  <config-dir>/raw_d{d}_k{k}.yaml  raw UMA-S on the same shots, hi learning rates, last epoch; 2 epochs, or 6 at
                                   k = 400 (the wave J long control needed about 5 there, KNOW-368)
  <config-dir>/k0.yaml             CPU inference of he_heads_s17 on the pool: the zero-shot prediction
  <config-dir>/gw.txt, raw.txt     the run lists

--final --confirm-final (TASK-376, after the freeze) writes the same 18 runs again under runs/fewshot_bs1500_final
with the test molecules as a second inference pool (<out-dir>/test_pool.npz, geometries only) and k0_test.yaml.
It reads and writes no test label: the report reads them once (scripts/fewshot_bs1500_report.py --half test).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from benchmark_lock import BS1500_REFERENCE, verify
from build_qm8_controls import control_config, tiled, training_file
from build_qm8_shots import pack_molecules, run_config
from make_inference_config import inference_config
from predict import parse_xyz

OPEN_SPLITS = ("shot_pool", "dev")
LONG_K, LONG_EPOCHS = 400, 6


def open_molecules(lock: dict) -> list[dict]:
    """The lock's shot-pool and dev molecules, in lock order. The test split is never returned."""
    return [m for m in lock["molecules"] if m["split"] in OPEN_SPLITS]


def pack_pool(entries: list[dict], base: Path) -> dict[str, np.ndarray]:
    """Packed geometries of the named lock molecules, read from the benchmark's xyz files."""
    numbers, positions, counts = [], [], []
    for entry in entries:
        z, pos = parse_xyz((base / entry["xyz"]).read_text(encoding="utf-8", errors="replace"))
        numbers.append(z.astype(np.uint8))
        positions.append(pos.astype(np.float32))
        counts.append(z.size)
    return {"numbers": np.concatenate(numbers), "positions": np.concatenate(positions),
            "atom_offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "molecule_key": np.array([e["id"] for e in entries])}


def reference_labels(table_path: Path, ids: set[str]) -> dict[str, tuple[float, float]]:
    """molecule id -> (S1, S2) SC-NEVPT2 in eV, ascending, for the named molecules only."""
    with open(table_path, newline="", encoding="utf-8") as stream:
        rows = {row["ID"].strip(): row for row in csv.DictReader(stream)}
    return {i: tuple(sorted(float(rows[i][BS1500_REFERENCE[s]]) for s in ("S1", "S2"))) for i in ids}


def unused_shot_pool(entries: list[dict], draws: list[dict]) -> list[str]:
    """Shot-pool molecules that no few-shot draw uses, in lock order: the raw control's val split."""
    used = {key for draw in draws for keys in draw.values() for key in keys}
    return [e["id"] for e in entries if e["split"] == "shot_pool" and e["id"] not in used]


def final_molecules(lock: dict) -> list[dict]:
    """The lock's test molecules, in lock order. Only the final build (--final --confirm-final) asks for them."""
    return [m for m in lock["molecules"] if m["split"] == "test"]


def _name(cfg: dict, name: str, run_dir: str, pool_path: str, shots_head: bool, test_pool: str | None = None) -> dict:
    """Paths, W&B labels and the inference pools of a run. `test_pool` marks the final run (TASK-376): the trained
    model also predicts the test molecules (testpool_{name}.csv). No label of that pool exists in any file."""
    final = test_pool is not None
    cfg["training"].update(checkpoint_path=f"checkpoints/fewshot_bs1500/{name}.pt", metrics_csv_path=f"{run_dir}/{name}.metrics.csv",
                           summary_json_path=f"{run_dir}/{name}.summary.json")
    cfg["wandb"].update(name=f"fewshot_bs1500_{'final_' if final else ''}{name}",
                        group="uma-final-bs1500" if final else "uma-wave-k-bs1500",
                        tags=["QM9GWBSE", "BenchmarkSet1500", "few-shot", "multi-fidelity", "TASK-376" if final else "TASK-370"])
    head = {"fidelity": "shots"} if shots_head else {}
    cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/pool_{name}.csv", **head}]
    if shots_head:
        cfg["post_inference"].append({"pool_path": pool_path, "out_csv": f"{run_dir}/poolgw_{name}.csv"})
    if final:
        cfg["post_inference"].append({"pool_path": test_pool, "out_csv": f"{run_dir}/testpool_{name}.csv", **head})
    return cfg


def gw_config(template: dict, name: str, shots_path: str, run_dir: str, pool_path: str, test_pool: str | None = None) -> dict:
    return _name(run_config(template, name, shots_path, run_dir, pool_path), name, run_dir, pool_path, shots_head=True,
                 test_pool=test_pool)


def raw_config(template: dict, name: str, packed_path: str, k: int, run_dir: str, pool_path: str,
               test_pool: str | None = None) -> dict:
    long = k >= LONG_K
    cfg = control_config(template, name, packed_path, "hi", run_dir, pool_path, epochs=LONG_EPOCHS if long else 2,
                         warmup_epochs=0.5 if long else 0.2, checkpoint_metric="last_epoch", max_hours=1.5)
    return _name(cfg, name, run_dir, pool_path, shots_head=False, test_pool=test_pool)


def k0_config(member_config: dict, checkpoint: str, pool_path: str, out_csv: str) -> dict:
    """CPU inference of the GW-trained start model on the pool: its GW head is the zero-shot prediction."""
    cfg = inference_config(member_config, pool_path, [checkpoint], [out_csv], batch_size=16)
    cfg["training"].update(device="cpu", num_workers=4)
    return cfg


def build_final(lock: dict, base: Path, args) -> None:
    """The final runs (TASK-376): the wave K shots and controls unchanged, plus the test pool as an inference pool.

    Writes <out-dir>/test_pool.npz (geometries of the test molecules), the 18 run configs, k0_test.yaml and
    final_manifest.json with the sha256 of every input file. The shots, control and pool files of the open
    build must already exist; they are not rebuilt.
    """
    import hashlib

    out, config_dir = Path(args.out_dir), Path(args.config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    pool_path, test_pool = out / "pool.npz", out / "test_pool.npz"
    entries = final_molecules(lock)
    packed = pack_pool(entries, base)
    np.savez(test_pool, **packed)
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
    inputs = [pool_path, test_pool]
    gw, raw = [], []

    def write(cfg: dict, name: str) -> Path:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return path

    for d, draw in enumerate(lock["few_shot_draws"]):
        for k in (int(k) for k in draw):
            shots, ctrl = out / f"d{d}_k{k}.npz", out / f"ctrl_d{d}_k{k}.npz"
            inputs += [shots, ctrl]
            gw.append(write(gw_config(template, f"gw_d{d}_k{k}", str(shots), args.run_dir, str(pool_path), str(test_pool)), f"gw_d{d}_k{k}"))
            raw.append(write(raw_config(template, f"raw_d{d}_k{k}", str(ctrl), k, args.run_dir, str(pool_path), str(test_pool)), f"raw_d{d}_k{k}"))
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise SystemExit("files of the open build are missing (run the build without --final first):\n  " + "\n  ".join(missing))
    (config_dir / "gw.txt").write_text("\n".join(map(str, gw)) + "\n", encoding="utf-8")
    (config_dir / "raw.txt").write_text("\n".join(map(str, raw)) + "\n", encoding="utf-8")
    start = yaml.safe_load(Path(args.start_config).read_text(encoding="utf-8"))
    write(k0_config(start, args.start_checkpoint, str(test_pool), f"{args.run_dir}/testpool_k0.csv"), "k0_test")

    atoms = np.diff(packed["atom_offsets"])
    manifest = {"task": "TASK-376", "lock_sha256": lock["sha256"], "test_molecules": len(entries),
                "atoms_per_molecule": {"median": float(np.median(atoms)), "max": int(atoms.max())},
                "runs": {"gw": len(gw), "raw": len(raw)}, "run_dir": args.run_dir, "start_checkpoint": args.start_checkpoint,
                "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (out / "final_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "input_sha256"}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", default="configs/benchmarks/bs1500.lock.json")
    parser.add_argument("--raw", default="data/raw/benchmarks")
    parser.add_argument("--template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--start-config", default="configs/uma_qm9gwbse_richind_he_heads_s17.yaml")
    parser.add_argument("--start-checkpoint", default="checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt")
    parser.add_argument("--rows-per-epoch", type=int, default=13384,
                        help="rows of the tiled control file per epoch: one batch-8 step per H1 GW step (wave I)")
    parser.add_argument("--out-dir", default="data/processed/bs1500_fewshot")
    parser.add_argument("--config-dir", default=None, help="default runs/fewshot_bs1500/configs, or runs/fewshot_bs1500_final/configs")
    parser.add_argument("--run-dir", default=None, help="default runs/fewshot_bs1500, or runs/fewshot_bs1500_final")
    parser.add_argument("--final", action="store_true",
                        help="TASK-376: reuse the wave K shots and write the same runs with the test molecules as a second "
                             "inference pool (geometries only; no test label is read or written)")
    parser.add_argument("--confirm-final", action="store_true", help="required with --final")
    args = parser.parse_args()
    if args.final and not args.confirm_final:
        raise SystemExit("--final builds the runs that predict the locked test split; pass --confirm-final")
    args.run_dir = args.run_dir or ("runs/fewshot_bs1500_final" if args.final else "runs/fewshot_bs1500")
    args.config_dir = args.config_dir or f"{args.run_dir}/configs"

    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    problems = verify(lock, Path(args.raw))
    if problems:
        raise SystemExit("the lock or its raw files changed:\n  " + "\n  ".join(problems[:10]))
    base = Path(args.raw) / lock["source"]["raw_dir"]
    if args.final:
        build_final(lock, base, args)
        return
    entries = open_molecules(lock)
    ids = [e["id"] for e in entries]
    split = {e["id"]: e["split"] for e in entries}
    draws = lock["few_shot_draws"]
    if any(split.get(key) != "shot_pool" for draw in draws for keys in draw.values() for key in keys):
        raise SystemExit("a few-shot draw names a molecule outside the shot pool")
    labels = reference_labels(base / lock["source"]["table"], set(ids))
    packed = pack_pool(entries, base)
    index = {key: i for i, key in enumerate(ids)}
    holdout = unused_shot_pool(entries, draws)

    out, config_dir = Path(args.out_dir), Path(args.config_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    pool_path = str(out / "pool.npz")
    np.savez(pool_path, **packed)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", "split", "S1_ref_eV", "S2_ref_eV"])
        writer.writerows([key, split[key], *(f"{v:.6f}" for v in labels[key])] for key in ids)

    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))

    def write(cfg: dict, name: str) -> Path:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return path

    gw, raw = [], []
    for d, draw in enumerate(draws):
        for k, chosen in ((int(k), keys) for k, keys in draw.items()):
            shots, ctrl = out / f"d{d}_k{k}.npz", out / f"ctrl_d{d}_k{k}.npz"
            np.savez(shots, **pack_molecules(chosen, packed, index, labels))
            np.savez(ctrl, **training_file(tiled(chosen, args.rows_per_epoch), holdout, packed, index, labels))
            gw.append(write(gw_config(template, f"gw_d{d}_k{k}", str(shots), args.run_dir, pool_path), f"gw_d{d}_k{k}"))
            raw.append(write(raw_config(template, f"raw_d{d}_k{k}", str(ctrl), k, args.run_dir, pool_path), f"raw_d{d}_k{k}"))
    (config_dir / "gw.txt").write_text("\n".join(map(str, gw)) + "\n", encoding="utf-8")
    (config_dir / "raw.txt").write_text("\n".join(map(str, raw)) + "\n", encoding="utf-8")
    start = yaml.safe_load(Path(args.start_config).read_text(encoding="utf-8"))
    write(k0_config(start, args.start_checkpoint, pool_path, f"{args.run_dir}/pool_k0.csv"), "k0")

    atoms = np.diff(packed["atom_offsets"])
    manifest = {"lock_sha256": lock["sha256"], "pool_molecules": len(ids), "splits": {s: sum(v == s for v in split.values()) for s in OPEN_SPLITS},
                "ks": sorted(int(k) for k in draws[0]), "draws": len(draws), "control_val_molecules": len(holdout),
                "atoms_per_molecule": {"median": float(np.median(atoms)), "max": int(atoms.max())},
                "runs": {"gw": len(gw), "raw": len(raw)}, "start_checkpoint": args.start_checkpoint}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
