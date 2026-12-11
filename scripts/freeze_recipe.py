#!/usr/bin/env python3
"""Freeze the recipe before the locked benchmarks are scored (TASK-376).

  write   records the commit and the sha256 of every file the final scoring depends on in
          runs/benchmarks/freeze.json: the production spec, the lock files, the few-shot template, the inference
          and scoring code, and every checkpoint of the he5 ensemble and of the few-shot start. Refuses to
          overwrite an existing freeze and refuses a checkout with uncommitted changes to a frozen file.
  verify  recomputes every hash. Any difference is an error. Later commits may add files; they may not change
          a frozen one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = (
    "configs/production.yaml", "configs/benchmarks/quest2025.lock.json", "configs/benchmarks/bs1500.lock.json",
    "configs/uma_fewshot_qm8cc2.yaml", "scripts/predict.py", "scripts/train_uma_qm9gwbse.py",
    "scripts/make_inference_config.py", "scripts/benchmark_lock.py", "scripts/build_bs1500_fewshot.py",
    "scripts/fewshot_bs1500_report.py", "scripts/fewshot_qm8_report.py", "scripts/fewshot_baselines.py",
    "scripts/build_qm8_shots.py", "scripts/build_qm8_controls.py", "scripts/head_to_head_report.py",
    "scripts/extract_uma_features.py", "scripts/run_fewshot_oe62h.sbatch",
)
FEWSHOT_START = ("checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt", "checkpoints/uma/checkpoints/uma-s-1p2p1.pt")


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def frozen_files(root: Path = ROOT) -> list[str]:
    """The frozen code and config files, the member configs and every checkpoint of he5 and of the few-shot start."""
    import sys

    sys.path.insert(0, str(root / "scripts"))
    from predict import member_plan

    plan = member_plan("he5", root / "configs/production.yaml")
    members = [f for part in plan.values() for f in part]
    configs = {f["config"] for f in members if f["config"]}
    checkpoints = {c for f in members for c in f["checkpoints"]}
    package = {f for f in git("ls-files", "src/gnn_excited", root=root).splitlines() if f.endswith(".py")}
    return sorted({*CODE, *configs, *checkpoints, *FEWSHOT_START, *package})


def hashes(files: list[str], root: Path = ROOT) -> dict[str, str]:
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        raise SystemExit("frozen files are missing:\n  " + "\n  ".join(missing))
    return {f: sha256_file(root / f) for f in files}


def differences(manifest: dict, root: Path = ROOT) -> list[str]:
    """Frozen files whose content differs from the manifest (or that are gone)."""
    problems = []
    for name, expected in manifest["sha256"].items():
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif sha256_file(path) != expected:
            problems.append(f"{name}: content changed since the freeze")
    return problems


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["write", "verify"])
    parser.add_argument("--manifest", default="runs/benchmarks/freeze.json")
    args = parser.parse_args()
    path = Path(args.manifest)

    if args.command == "write":
        if path.exists():
            raise SystemExit(f"{path} exists: the recipe is already frozen (run `verify`)")
        files = frozen_files()
        tracked = [f for f in files if not f.startswith("checkpoints/")]
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", *tracked)
        if dirty:
            raise SystemExit("uncommitted changes to frozen files:\n" + dirty)
        manifest = {"task": "TASK-376", "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "commit": git("rev-parse", "HEAD"), "sha256": hashes(files)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"froze {len(files)} files at commit {manifest['commit'][:7]} -> {path}")
        return

    if not path.exists():
        raise SystemExit(f"{path} does not exist: freeze the recipe first (`write`)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = differences(manifest)
    if problems:
        raise SystemExit("the recipe changed after the freeze:\n  " + "\n  ".join(problems))
    print(f"freeze {manifest['commit'][:7]} ({manifest['frozen_utc']}): {len(manifest['sha256'])} files unchanged")


if __name__ == "__main__":
    main()
