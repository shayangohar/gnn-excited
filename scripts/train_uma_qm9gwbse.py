#!/usr/bin/env python3
"""Fine-tune the UMA-S foundation backbone on QM9GWBSE excited states (TASK-211).

Runs in envs/uma-fairchem (fairchem-core 2.22; no torch_geometric/h5py), on the
packed .npz from scripts/export_qm9gwbse_packed.py. The eSCNMDMoeBackbone
(uma-s-1p2p1, 291M params, ~6.4M active per molecule) is loaded with
otf_graph so it builds its own radius graph; its l=0 node embeddings feed
fresh energy/oscillator heads, mean-pooled per molecule like ViSNetOnePass.
Loss and metrics are gnn_excited.losses.qm9gwbse_loss and
gnn_excited.metrics.batch_mae, so test energy_eV_mae compares directly with
the ViSNet incumbent (0.059560). Env, charge/spin, loading and MoLE-speed
lessons: Stele KNOW-219..222.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnn_excited.losses import adjacent_pairs, qm9gwbse_loss, target_layout  # noqa: E402
from gnn_excited.metrics import batch_mae  # noqa: E402

BACKBONE_OVERRIDES = {
    "backbone": {
        "otf_graph": True,
        "always_use_pbc": False,
        "radius_pbc_version": 2,
        "activation_checkpointing": False,
        "regress_forces": False,
        "regress_stress": False,
        "execution_mode": "general",
    }
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def molecule_data(numbers: np.ndarray, positions: np.ndarray, charge: int = 0, spin: int = 1):
    """One molecule for the omol task. spin is the multiplicity (1 for closed shell)."""
    from fairchem.core.datasets.atomic_data import AtomicData

    n = int(numbers.size)
    return AtomicData(
        pos=torch.from_numpy(np.asarray(positions, dtype=np.float32)),
        atomic_numbers=torch.from_numpy(numbers.astype(np.int64)),
        cell=torch.zeros(1, 3, 3),
        pbc=torch.zeros(1, 3, dtype=torch.bool),
        natoms=torch.tensor([n]),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        cell_offsets=torch.empty(0, 3),
        nedges=torch.tensor([0]),
        charge=torch.tensor([int(charge)]),
        spin=torch.tensor([int(spin)]),
        fixed=torch.zeros(n, dtype=torch.long),
        tags=torch.zeros(n, dtype=torch.long),
        dataset="omol",
    )


def _charge_spin(arrays: dict[str, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Optional per-molecule `charge` and `spin` (multiplicity) arrays; neutral singlets otherwise."""
    return (np.asarray(arrays.get("charge", np.zeros(n)), dtype=np.int64),
            np.asarray(arrays.get("spin", np.ones(n)), dtype=np.int64))


class PackedMolecules(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray, target_index: np.ndarray):
        self.numbers = arrays["numbers"]
        self.positions = arrays["positions"]
        self.offsets = arrays["atom_offsets"]
        self.targets = arrays["targets"][:, target_index].astype(np.float32)
        self.charge, self.spin = _charge_spin(arrays, self.targets.shape[0])
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int):
        m = int(self.indices[i])
        start, end = int(self.offsets[m]), int(self.offsets[m + 1])
        data = molecule_data(self.numbers[start:end], self.positions[start:end], self.charge[m], self.spin[m])
        return data, torch.from_numpy(self.targets[m]), m


class PoolMolecules(Dataset):
    """Unlabeled packed pool (numbers, positions, atom_offsets; optional charge, spin) for inference."""

    def __init__(self, pool: dict[str, np.ndarray]):
        self.numbers, self.positions, self.offsets = pool["numbers"], pool["positions"], pool["atom_offsets"]
        self.charge, self.spin = _charge_spin(pool, int(self.offsets.size - 1))

    def __len__(self) -> int:
        return int(self.offsets.size - 1)

    def __getitem__(self, i: int):
        start, end = int(self.offsets[i]), int(self.offsets[i + 1])
        data = molecule_data(self.numbers[start:end], self.positions[start:end], self.charge[i], self.spin[i])
        return data, torch.zeros(1), i


@torch.no_grad()
def predict_pool(model, pool_path: str, out_csv: str, target_columns, device, batch_size: int, num_workers: int,
                 fidelity: str = "gw") -> int:
    """Write molecule_key + prediction_<column> for every pool molecule, in pool order.

    fidelity="shots" reads the energies from the shots head (UMAExcitedState.add_shots_head).
    """
    pool = dict(np.load(pool_path, allow_pickle=False))
    keys = [str(k) for k in pool["molecule_key"]]
    loader = DataLoader(PoolMolecules(pool), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=collate, persistent_workers=False)
    model.eval()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", *[f"prediction_{c}" for c in target_columns]])
        for batch, _, rows in loader:
            pred = model(batch.to(device), fidelity=fidelity).float().cpu().numpy()
            for row, values in zip(rows.tolist(), pred):
                writer.writerow([keys[row], *(f"{v:.6f}" for v in values)])
                written += 1
    return written


def collate(items):
    from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

    datas, targets, rows = zip(*items)
    return atomicdata_list_to_batch(list(datas)), torch.stack(targets), torch.as_tensor(rows)


def _head(embed_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    head = nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )
    # Zero final layer: the model starts at the train-set target mean.
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def spherical_invariants(x: torch.Tensor) -> torch.Tensor:
    """[N, (lmax+1)^2, C] spherical features -> [N, (lmax+1)*C]: the l=0 channel plus per-l channel norms."""
    lmax = int(round(x.shape[1] ** 0.5)) - 1
    if (lmax + 1) ** 2 != x.shape[1]:
        raise ValueError(f"expected (lmax+1)^2 spherical components, got {x.shape[1]}")
    parts = [x[:, 0, :]] + [x[:, l * l:(l + 1) ** 2, :].norm(dim=1) for l in range(1, lmax + 1)]
    return torch.cat(parts, dim=-1)


RICH_READOUTS = ("rich", "rich_contract", "rich_wide")


class ChannelContraction(nn.Module):
    """Extra per-atom invariants for the rich readout (TASK-388 arm M3, KNOW-384).

    spherical_invariants keeps one norm per channel and angular order l >= 1, so the head cannot tell
    whether two channels point the same way. For every feature map (the final embedding and each captured
    block output) and every l >= 1, `pairs` pairs of learned channel mixtures u, v (weights shared over the
    2l+1 components) are contracted over the components: u.v / sqrt((|u|^2 + |v|^2) / 2 + eps). The value
    does not change when the molecule is rotated or reflected, has the scale of a norm, and equals |u|
    when u = v.

    mode="wide" is the control: the same weights and formula applied to the per-channel norms of that l
    (a single "component"), which holds nothing the head does not already receive.
    """

    def __init__(self, channels: int, lmax: int, maps: int, pairs: int = 16, mode: str = "contract"):
        super().__init__()
        if mode not in ("contract", "wide"):
            raise ValueError(f"unknown contraction mode {mode!r}")
        self.lmax, self.maps, self.pairs, self.mode = int(lmax), int(maps), int(pairs), mode
        bound = 1.0 / math.sqrt(channels)
        self.left = nn.Parameter(torch.empty(self.maps, self.lmax, self.pairs, channels).uniform_(-bound, bound))
        self.right = nn.Parameter(torch.empty(self.maps, self.lmax, self.pairs, channels).uniform_(-bound, bound))

    @property
    def out_dim(self) -> int:
        return self.maps * self.lmax * self.pairs

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """xs: `maps` tensors [N, (lmax+1)^2, C] -> [N, maps * lmax * pairs]."""
        if len(xs) != self.maps:
            raise ValueError(f"expected {self.maps} feature maps, got {len(xs)}")
        parts = []
        for k, x in enumerate(xs):
            for l in range(1, self.lmax + 1):
                block = x[:, l * l:(l + 1) ** 2, :]
                if self.mode == "wide":
                    block = block.norm(dim=1, keepdim=True)
                u, v = block @ self.left[k, l - 1].T, block @ self.right[k, l - 1].T
                scale = (0.5 * (u.pow(2).sum(dim=1) + v.pow(2).sum(dim=1)) + 1e-8).sqrt()
                parts.append((u * v).sum(dim=1) / scale)
        return torch.cat(parts, dim=-1)


def _capture_block_output(module, inputs, output):
    # Stored on the block itself (not a closure) so deep copies (EMA) capture their own outputs.
    module._gnn_captured = output[0] if isinstance(output, tuple) else output


class _PooledHead(nn.Module):
    """Per-atom trunk, then mean+std (first two cumulants) pooling per molecule, then a zero-init output layer."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, per_atom, node_batch, num_molecules):
        h = self.trunk(per_atom)
        counts = torch.bincount(node_batch, minlength=num_molecules).clamp_min(1).unsqueeze(1).to(h.dtype)
        mean = h.new_zeros(num_molecules, h.size(1)).index_add_(0, node_batch, h) / counts
        second = h.new_zeros(num_molecules, h.size(1)).index_add_(0, node_batch, h * h) / counts
        std = (second - mean * mean).clamp_min(0.0).add(1e-6).sqrt()
        return self.out(torch.cat([mean, std], dim=-1))


class UMAExcitedState(nn.Module):
    """UMA backbone embeddings -> heads -> per-molecule outputs, in target units.

    readout="l0_mean" (TASK-211): l=0 node features, per-atom heads, per-molecule mean.
    readout="rich" (TASK-250, DOC-248 L3): l=0 plus per-l norms of the final embedding and of the
    last `readout_layers` block outputs, mean+std pooled.
    readout="rich_contract" (TASK-388) appends `contract_pairs` cross-channel contractions per angular
    order and feature map (ChannelContraction); readout="rich_wide" is its control with the same weights.
    Both count as rich wherever a rich readout is required.

    aux_columns (TASK-287, rich readout only) adds a second-fidelity energy head, called with
    forward(batch, fidelity="aux"). aux_mode="heads": the fidelities share only the backbone.
    aux_mode="delta": the GW energies are the aux prediction plus a learned correction, so GW
    predictions for chemistry seen only in the aux data inherit the aux head's trend.

    add_shots_head() (TASK-344, rich readout only) adds a third energy head for a few labels of another
    target fidelity on chemistry the GW head already covers (e.g. QM8 CC2). It starts as a copy of the
    GW energy head and is read with forward(batch, fidelity="shots"); GW outputs do not change.

    add_fidelity_head(name) (TASK-364, rich readout only) adds a named energy head for another simulator
    (e.g. QM8 TD-DFT), also a copy of the GW energy head, read with forward(batch, fidelity=name).
    """

    def __init__(self, backbone, target_columns, target_mean, target_std, embed_dim: int = 128, head_hidden: int = 256,
                 readout: str = "l0_mean", readout_layers: int = 0, lmax: int = 2,
                 aux_columns=None, aux_mean=None, aux_std=None, aux_mode: str = "heads", contract_pairs: int = 16):
        super().__init__()
        self.backbone = backbone
        self.readout = readout
        self.rich = readout in RICH_READOUTS
        self.contraction = None
        self.readout_layers = int(readout_layers)
        self.target_columns = tuple(target_columns)
        self.energy_indices, self.oscillator_indices = target_layout(self.target_columns)
        if readout == "l0_mean":
            if self.readout_layers:
                raise ValueError("readout_layers requires readout='rich'")
            self.energy_head = _head(embed_dim, head_hidden, len(self.energy_indices))
            self.oscillator_head = _head(embed_dim, head_hidden, len(self.oscillator_indices)) if self.oscillator_indices else None
        elif self.rich:
            in_dim = embed_dim * (lmax + 1) * (1 + self.readout_layers)
            if readout != "rich":
                # Built before the heads, so both modes leave the random stream of the head init alike.
                self.contraction = ChannelContraction(embed_dim, lmax, 1 + self.readout_layers, int(contract_pairs),
                                                      mode="contract" if readout == "rich_contract" else "wide")
                in_dim += self.contraction.out_dim
            self.energy_head = _PooledHead(in_dim, head_hidden, len(self.energy_indices))
            self.oscillator_head = _PooledHead(in_dim, head_hidden, len(self.oscillator_indices)) if self.oscillator_indices else None
            if self.readout_layers:
                blocks = getattr(backbone, "blocks", None)
                if blocks is None or len(blocks) < self.readout_layers + 1:
                    raise ValueError("readout_layers needs backbone.blocks with enough blocks")
                for k in range(1, self.readout_layers + 1):
                    blocks[-1 - k].register_forward_hook(_capture_block_output)
        else:
            raise ValueError(f"unknown readout {readout!r}")
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer("target_std", torch.as_tensor(target_std, dtype=torch.float32))
        self.aux_mode = aux_mode if aux_columns else None
        self.aux_head = None
        self.shots_head = None
        self.fidelity_heads = nn.ModuleDict()  # empty: no state-dict keys, so older checkpoints still load
        if self.aux_mode is not None:
            if not self.rich or aux_mode not in ("heads", "delta"):
                raise ValueError("aux targets need readout='rich' and aux_mode 'heads' or 'delta'")
            if aux_mode == "delta" and [self.target_columns[i] for i in self.energy_indices] != list(aux_columns):
                raise ValueError("aux_mode='delta' needs aux columns equal to the GW energy columns, in state order")
            self.aux_head = _PooledHead(in_dim, head_hidden, len(aux_columns))
            self.register_buffer("aux_mean", torch.as_tensor(aux_mean, dtype=torch.float32))
            self.register_buffer("aux_std", torch.as_tensor(aux_std, dtype=torch.float32))

    def heads(self) -> list[nn.Module]:
        heads = (self.energy_head, self.oscillator_head, self.aux_head, self.shots_head, *self.fidelity_heads.values(),
                 self.contraction)
        return [h for h in heads if h is not None]

    def add_shots_head(self) -> None:
        """Add the shots head as a copy of the current GW energy head. Call it after loading the weights
        to start from, and before building the optimizer and the EMA copy."""
        if not self.rich:
            raise ValueError("a shots head needs readout='rich'")
        self.shots_head = copy.deepcopy(self.energy_head)

    def add_fidelity_head(self, name: str) -> None:
        """Add a named energy head as a copy of the current GW energy head. A head the starting checkpoint
        already holds is added before loading it (the copy is then overwritten); a new one after."""
        if not self.rich:
            raise ValueError("a fidelity head needs readout='rich'")
        if name in ("gw", "aux", "shots") or name in self.fidelity_heads:
            raise ValueError(f"fidelity head name {name!r} is reserved or repeated")
        self.fidelity_heads[name] = copy.deepcopy(self.energy_head)

    def rich_features(self, embedding) -> torch.Tensor:
        """Per-atom rich-readout input: invariants of the final embedding and the captured block outputs."""
        xs = [embedding["node_embedding"].float()]
        xs += [self.backbone.blocks[-1 - k]._gnn_captured.float() for k in range(1, self.readout_layers + 1)]
        parts = [spherical_invariants(x) for x in xs]
        if self.contraction is not None:
            parts.append(self.contraction(xs))
        return torch.cat(parts, dim=-1)

    def forward(self, batch, fidelity: str = "gw"):
        num_molecules = int(batch.natoms.numel())
        embedding = self.backbone(batch)
        node_batch = embedding["batch"]
        if self.rich:
            per_atom = self.rich_features(embedding)
            if fidelity == "aux":
                return self.aux_head(per_atom, node_batch, num_molecules) * self.aux_std + self.aux_mean
            if fidelity == "shots" and self.shots_head is None:
                raise ValueError("fidelity='shots' needs add_shots_head()")
            if fidelity == "shots":
                energy_head = self.shots_head
            elif fidelity in self.fidelity_heads:
                energy_head = self.fidelity_heads[fidelity]
            elif fidelity == "gw":
                energy_head = self.energy_head
            else:
                raise ValueError(f"unknown fidelity {fidelity!r}; heads: gw, aux, shots, {sorted(self.fidelity_heads)}")
            energy = energy_head(per_atom, node_batch, num_molecules)
            out = per_atom.new_empty(num_molecules, len(self.target_columns))
            out[:, list(self.energy_indices)] = energy
            if self.oscillator_head is not None:
                out[:, list(self.oscillator_indices)] = self.oscillator_head(per_atom, node_batch, num_molecules)
            out = out * self.target_std + self.target_mean
            if self.aux_mode == "delta":
                e = list(self.energy_indices)
                aux = self.aux_head(per_atom, node_batch, num_molecules) * self.aux_std + self.aux_mean
                out[:, e] = aux + energy * self.target_std[e] + (self.target_mean[e] - self.aux_mean)
            return out
        if fidelity != "gw":
            raise ValueError(f"fidelity {fidelity!r} needs readout='rich'")
        scalars = embedding["node_embedding"][:, 0, :].float()
        counts = torch.bincount(node_batch, minlength=num_molecules).clamp_min(1).unsqueeze(1).to(scalars.dtype)

        def pool(per_atom):
            summed = per_atom.new_zeros(num_molecules, per_atom.size(1)).index_add_(0, node_batch, per_atom)
            return summed / counts

        out = scalars.new_empty(num_molecules, len(self.target_columns))
        out[:, list(self.energy_indices)] = pool(self.energy_head(scalars))
        if self.oscillator_head is not None:
            out[:, list(self.oscillator_indices)] = pool(self.oscillator_head(scalars))
        return out * self.target_std + self.target_mean


def backbone_param_groups(backbone: nn.Module, base_lr: float, weight_decay: float, layer_decay: float | None) -> list[dict]:
    """One AdamW group, or layer-wise LR decay: top block gets base_lr, each block below x layer_decay.

    Parameters outside backbone.blocks.<i> count as embeddings (depth 0) unless their name starts
    with norm/output, which count as above the last block.
    """
    named = [(n, p) for n, p in backbone.named_parameters() if p.requires_grad]
    if not layer_decay:
        return [{"params": [p for _, p in named], "lr": base_lr, "weight_decay": weight_decay, "name": "backbone"}]
    pattern = re.compile(r"(?:^|\.)blocks\.(\d+)\.")
    block_ids = [int(m.group(1)) for n, _ in named if (m := pattern.search(n))]
    if not block_ids:
        raise ValueError("layer_lr_decay needs backbone parameters under blocks.<i>")
    top = max(block_ids) + 2
    by_depth: dict[int, list] = {}
    for name, param in named:
        match = pattern.search(name)
        if match:
            depth = int(match.group(1)) + 1
        else:
            depth = top if name.split(".")[0].startswith(("norm", "output")) else 0
        by_depth.setdefault(depth, []).append(param)
    return [{"params": params, "lr": base_lr * layer_decay ** (top - depth), "weight_decay": weight_decay,
             "name": f"backbone_depth{depth}"} for depth, params in sorted(by_depth.items())]


def average_state_dicts(states: list[dict], weights: list[float] | None = None) -> dict:
    """Weighted average of floating tensors (a model soup); other entries are taken from the first state."""
    weights = [1.0 / len(states)] * len(states) if weights is None else [w / sum(weights) for w in weights]
    out = {}
    for key, ref in states[0].items():
        if torch.is_tensor(ref) and ref.is_floating_point():
            out[key] = sum(w * s[key].float() for w, s in zip(weights, states)).to(ref.dtype)
        else:
            out[key] = ref
    return out


def patch_mole_split_forward() -> None:
    """O(B) backward for MOLE (stock per-system slicing is O(B^2); KNOW-222)."""
    from fairchem.core.models.uma.nn import mole as mole_mod

    stock = mole_mod.MOLE.forward
    if getattr(stock, "_gnn_excited_split", False):
        return

    def split_forward(self, x):
        g = self.global_mole_tensors
        sizes = g.mole_sizes.tolist()
        if g.ac_start_idx != 0 or x.shape[0] != sum(sizes):
            return stock(self, x)
        with torch.autocast(device_type=self.weights.device.type, enabled=False):
            weights = torch.einsum("eoi, be->boi", self.weights, g.expert_mixing_coefficients)
        parts = [F.linear(xi, wi, self.bias) for xi, wi in zip(torch.split(x, sizes, 0), weights.unbind(0))]
        return torch.cat(parts, 0)

    split_forward._gnn_excited_split = True
    mole_mod.MOLE.forward = split_forward


def load_backbone(checkpoint: str):
    from fairchem.core.units.mlip_unit.utils import load_inference_model

    model, _ = load_inference_model(checkpoint, overrides=BACKBONE_OVERRIDES, use_ema=True)
    backbone = model.module.backbone
    backbone.requires_grad_(True)
    return backbone


def lr_lambda_factory(total_steps: int, warmup_steps: int, start_factor: float, min_factor: float):
    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return start_factor + (1.0 - start_factor) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def loss_kwargs(loss_cfg: dict[str, Any]) -> dict[str, float]:
    return {
        "energy_weight": float(loss_cfg.get("energy_weight", 1.0)),
        "oscillator_weight": float(loss_cfg.get("oscillator_weight", 1.0)),
        "gap_weight": float(loss_cfg.get("gap_weight", 0.0)),
        "ordering_weight": float(loss_cfg.get("ordering_weight", 0.0)),
        "ordering_margin": float(loss_cfg.get("ordering_margin", 0.0)),
        # TASK-388: "spin" keeps the ordering (and gap) pairs within each spin; the default is the old layout.
        "ordering_scope": str(loss_cfg.get("ordering_scope", "interleaved")),
        "gap_scope": str(loss_cfg.get("gap_scope", "interleaved")),
    }


def huber_values(spec, names: list[str], calibrated: list[float] | None, what: str) -> list[float]:
    """One delta per name from a config value: "auto" (the calibrated medians), a number, a {name: value}
    mapping or a list in the order of `names`."""
    if spec is None:
        raise ValueError(f"{what} is required with loss.energy_loss: huber")
    if spec == "auto":
        if calibrated is None:
            raise ValueError(f"{what}: 'auto' needs loss.huber_calibration_molecules")
        values = list(calibrated)
    elif isinstance(spec, dict):
        values = [float(spec[name]) for name in names]
    elif isinstance(spec, (list, tuple)):
        values = [float(v) for v in spec]
    else:
        values = [float(spec)] * len(names)
    if len(values) != len(names) or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"{what}: need {len(names)} positive values, got {values}")
    return values


@torch.no_grad()
def calibrate_residuals(model, dataset, target_columns, gap_pairs, device, molecules: int, seed: int, batch_size: int,
                        autocast_dtype=None) -> dict[str, Any]:
    """Median absolute residual of every energy column and gap pair on a seeded subset of `dataset` (the
    training molecules), for the Huber deltas; also the share of squared energy error held by the 1% of
    molecules with the largest error. Its loader has no workers and its own generator, so the run's random
    streams are the same with and without the calibration."""
    rows = np.random.default_rng(seed).choice(len(dataset), size=min(int(molecules), len(dataset)), replace=False)
    loader = DataLoader(torch.utils.data.Subset(dataset, sorted(rows.tolist())), batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate, generator=torch.Generator().manual_seed(seed))
    model.eval()
    residuals = []
    for batch, target, _ in loader:
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            pred = model(batch.to(device))
        residuals.append(pred.float().cpu() - target)
    residual = torch.cat(residuals)
    energy, _ = target_layout(target_columns)
    squared = residual[:, list(energy)].pow(2).sum(dim=1)
    top = max(1, len(squared) // 100)
    lower, upper = [i for i, _ in gap_pairs], [j for _, j in gap_pairs]
    return {
        "molecules": int(len(residual)),
        "energy_columns": [str(target_columns[i]) for i in energy],
        "energy_median_abs_residual_eV": residual[:, list(energy)].abs().median(dim=0).values.tolist(),
        "gap_pairs": [f"{target_columns[i]}>{target_columns[j]}" for i, j in gap_pairs],
        "gap_median_abs_residual_eV": (residual[:, upper] - residual[:, lower]).abs().median(dim=0).values.tolist() if gap_pairs else [],
        "top_1pct_share_of_squared_energy_error": float(squared.topk(top).values.sum() / squared.sum().clamp_min(1e-30)),
    }


@torch.no_grad()
def evaluate(model, loader, target_columns, loss_cfg, device, autocast_dtype=None, keys=None, predictions_path=None,
             loss_extra=None):
    model.eval()
    predictions, targets, rows = [], [], []
    total_loss, total_n = 0.0, 0
    for batch, target, row in loader:
        batch, target = batch.to(device), target.to(device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            pred = model(batch)
        pred = pred.float()
        loss = qm9gwbse_loss(pred, target, target_columns, **loss_kwargs(loss_cfg), **(loss_extra or {}))
        total_loss += float(loss) * target.size(0)
        total_n += target.size(0)
        predictions.append(pred.cpu())
        targets.append(target.cpu())
        rows.append(row)
    if not predictions:  # an empty split, e.g. a training file with no test molecules (TASK-350)
        return {"loss": float("nan"), "molecules": 0}
    pred_all, target_all = torch.cat(predictions), torch.cat(targets)
    metrics = batch_mae(pred_all, target_all, tuple(target_columns))
    metrics["loss"] = total_loss / max(total_n, 1)
    if metrics.get("ordering_comparison_count"):
        metrics["ordering_violation_rate"] = metrics["ordering_violation_count"] / metrics["ordering_comparison_count"]
    if predictions_path is not None and keys is not None:
        row_all = torch.cat(rows).numpy()
        with open(predictions_path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_key", *[f"{p}_{c}" for c in target_columns for p in ("target", "prediction")]])
            for k, m in enumerate(row_all):
                values = [v for j in range(len(target_columns)) for v in (float(target_all[k, j]), float(pred_all[k, j]))]
                writer.writerow([keys[m], *values])
    return metrics


@torch.no_grad()
def evaluate_aux(model, loader, device, autocast_dtype=None) -> float:
    """Mean absolute error (eV) of the aux-fidelity head over all aux columns."""
    model.eval()
    total, count = 0.0, 0
    for batch, target, _ in loader:
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            pred = model(batch.to(device), fidelity="aux")
        total += float((pred.float() - target.to(device)).abs().sum())
        count += target.numel()
    return total / max(count, 1)


def cycle(loader):
    """Endless iterator over a DataLoader (a fresh shuffle each pass)."""
    while True:
        yield from loader


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for record in history:
        fields.extend(key for key in record if key not in fields)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def run(config: dict[str, Any], config_path: str) -> dict[str, Any]:
    model_cfg, data_cfg, train_cfg = config["model"], config["dataset"], config["training"]
    loss_cfg = config.get("loss") or {}
    target_columns = tuple(config["targets"]["columns"])
    seed = int(train_cfg.get("seed", 17))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision(str(train_cfg.get("matmul_precision", "high")))
    device = torch.device(train_cfg.get("device", "cuda"))

    arrays = dict(np.load(data_cfg["packed_path"], allow_pickle=False))
    available = [str(c) for c in arrays["target_columns"]]
    target_index = np.asarray([available.index(c) for c in target_columns])
    split = arrays["split"].astype(str)
    split_idx = {name: np.flatnonzero(split == name) for name in ("train", "val", "test")}
    for name, limit in (data_cfg.get("max_molecules") or {}).items():
        split_idx[name] = split_idx[name][: int(limit)]
    train_targets = arrays["targets"][split_idx["train"]][:, target_index]
    target_mean = train_targets.mean(axis=0)
    target_std = np.maximum(train_targets.std(axis=0), 1e-6)

    loader_kwargs = {
        "batch_size": int(train_cfg["batch_size"]),
        "num_workers": int(train_cfg.get("num_workers", 8)),
        "collate_fn": collate,
        "pin_memory": False,
        "persistent_workers": int(train_cfg.get("num_workers", 8)) > 0,
    }
    datasets = {name: PackedMolecules(arrays, idx, target_index) for name, idx in split_idx.items()}
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets["train"], shuffle=True, drop_last=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(datasets["val"], shuffle=False, **loader_kwargs)
    test_loader = DataLoader(datasets["test"], shuffle=False, **loader_kwargs)

    # aux (TASK-287): {packed_path, columns, mode, weight, batch_size}. A second-fidelity packed set
    # (train/val split column); each GW step is followed by one aux step on the same optimizer.
    aux_cfg = config.get("aux") or {}
    aux_columns, aux_mean, aux_std, aux_loaders = None, None, None, {}
    if aux_cfg:
        aux_arrays = dict(np.load(aux_cfg["packed_path"], allow_pickle=False))
        aux_available = [str(c) for c in aux_arrays["target_columns"]]
        aux_columns = tuple(aux_cfg.get("columns") or aux_available)
        aux_index = np.asarray([aux_available.index(c) for c in aux_columns])
        aux_split = aux_arrays["split"].astype(str)
        aux_idx = {name: np.flatnonzero(aux_split == name) for name in ("train", "val")}
        aux_train_targets = aux_arrays["targets"][aux_idx["train"]][:, aux_index]
        aux_mean, aux_std = aux_train_targets.mean(axis=0), np.maximum(aux_train_targets.std(axis=0), 1e-6)
        aux_kwargs = {**loader_kwargs, "batch_size": int(aux_cfg.get("batch_size", train_cfg["batch_size"]))}
        aux_loaders = {
            "train": DataLoader(PackedMolecules(aux_arrays, aux_idx["train"], aux_index), shuffle=True, drop_last=True,
                                generator=torch.Generator().manual_seed(seed + 1), **aux_kwargs),
            "val": DataLoader(PackedMolecules(aux_arrays, aux_idx["val"], aux_index), shuffle=False, **aux_kwargs),
        }

    # shots (TASK-310): a few extra GW-labelled molecules (energy columns only, e.g. OE62H) for the GW
    # head: {packed_path, columns, weight, batch_size}. Every row of the file is used; each GW step is
    # followed by one shots step, so a small set is revisited many times per epoch.
    # shots.head (TASK-344): "shared" (default) trains the GW energy head on the shots, which suits GW-level
    # labels on new chemistry. "copy" trains a separate head that starts as a copy of the GW energy head,
    # for labels of another fidelity on chemistry the GW data already covers (the GW head cannot hold two
    # fidelities for the same kind of molecule). Read that head with post_inference `fidelity: shots`.
    shots_cfg = config.get("shots") or {}
    shots_fidelity = {"shared": "gw", "copy": "shots"}[str(shots_cfg.get("head", "shared"))]
    shots_loader, shots_columns, shots_positions = None, None, None
    if shots_cfg:
        shots_arrays = dict(np.load(shots_cfg["packed_path"], allow_pickle=False))
        shots_available = [str(c) for c in shots_arrays["target_columns"]]
        shots_columns = tuple(shots_cfg.get("columns") or shots_available)
        if any(c not in target_columns or not c.endswith("_eV") for c in shots_columns):
            raise ValueError("shots columns must be energy columns among the GW target columns")
        shots_positions = [target_columns.index(c) for c in shots_columns]
        shots_rows = np.arange(shots_arrays["targets"].shape[0])
        shots_loader = DataLoader(
            PackedMolecules(shots_arrays, shots_rows, np.asarray([shots_available.index(c) for c in shots_columns])),
            shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed + 2),
            **{**loader_kwargs, "batch_size": min(int(shots_cfg.get("batch_size", 8)), shots_rows.size),
               "num_workers": 2, "persistent_workers": True})

    # fidelity_heads (TASK-364): extra named energy heads for other simulators on chemistry the GW data
    # covers (e.g. QM8 TD-DFT): [{name, packed_path, columns, weight, batch_size, in_checkpoint}]. Each is a
    # copy of the GW energy head. With packed_path the head trains on every row of that file, one batch per
    # GW step (like shots); without it the head is only carried. in_checkpoint: true says init_checkpoint
    # already holds the head. Read a head with post_inference `fidelity: <name>`.
    fid_cfgs = list(config.get("fidelity_heads") or [])
    fid_loaders: dict[str, tuple] = {}
    for i, item in enumerate(fid_cfgs):
        if not item.get("packed_path"):
            continue
        fid_arrays = dict(np.load(item["packed_path"], allow_pickle=False))
        fid_available = [str(c) for c in fid_arrays["target_columns"]]
        fid_columns = tuple(item.get("columns") or fid_available)
        if any(c not in target_columns or not c.endswith("_eV") for c in fid_columns):
            raise ValueError("fidelity head columns must be energy columns among the GW target columns")
        fid_rows = np.arange(fid_arrays["targets"].shape[0])
        fid_loader = DataLoader(
            PackedMolecules(fid_arrays, fid_rows, np.asarray([fid_available.index(c) for c in fid_columns])),
            shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed + 3 + i),
            **{**loader_kwargs, "batch_size": min(int(item.get("batch_size", 32)), fid_rows.size),
               "num_workers": 2, "persistent_workers": True})
        fid_loaders[str(item["name"])] = (fid_loader, fid_columns, [target_columns.index(c) for c in fid_columns],
                                          float(item.get("weight", 1.0)))

    if bool(train_cfg.get("mole_split_patch", True)):
        patch_mole_split_forward()
    backbone = load_backbone(model_cfg["checkpoint_path"])
    embed_dim = int(getattr(backbone, "sphere_channels", model_cfg.get("embed_dim", 128)))
    # A fixed head_init_seed makes runs that differ only in data order share initial weights (soup-able).
    head_init_seed = train_cfg.get("head_init_seed")
    if head_init_seed is not None:
        torch.manual_seed(int(head_init_seed))
    model = UMAExcitedState(
        backbone, target_columns, target_mean, target_std,
        embed_dim=embed_dim, head_hidden=int(model_cfg.get("head_hidden", 256)),
        readout=str(model_cfg.get("readout", "l0_mean")), readout_layers=int(model_cfg.get("readout_layers", 0)),
        lmax=int(model_cfg.get("lmax", 2)),
        aux_columns=aux_columns, aux_mean=aux_mean, aux_std=aux_std, aux_mode=str(aux_cfg.get("mode", "heads")),
        contract_pairs=int(model_cfg.get("contract_pairs", 16)),
    ).to(device)
    if head_init_seed is not None:
        torch.manual_seed(seed)
    # training.init_checkpoint (TASK-310): start from a trained model's full state (heads and buffers
    # included), e.g. to fine-tune. The model must be built with the same targets, readout and aux.
    init_checkpoint = train_cfg.get("init_checkpoint")
    for item in fid_cfgs:
        if item.get("in_checkpoint"):
            model.add_fidelity_head(str(item["name"]))
    if init_checkpoint:
        model.load_state_dict(torch.load(init_checkpoint, map_location=device, weights_only=False)["model_state_dict"])
        print(f"initialised from {init_checkpoint}", flush=True)
    if shots_fidelity == "shots":
        model.add_shots_head()
    for item in fid_cfgs:
        if not item.get("in_checkpoint"):
            model.add_fidelity_head(str(item["name"]))

    # inference: {pool_path, checkpoint_paths, out_csvs}: teacher predictions on an unlabeled pool, then exit.
    inference_cfg = config.get("inference") or {}
    if inference_cfg:
        paths, outs = list(inference_cfg["checkpoint_paths"]), list(inference_cfg["out_csvs"])
        if len(paths) != len(outs):
            raise ValueError("inference.checkpoint_paths and inference.out_csvs must pair up")
        results = {}
        for path, out in zip(paths, outs):
            started = time.perf_counter()
            state = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
            model.load_state_dict(state)
            n = predict_pool(model, inference_cfg["pool_path"], out, target_columns, device,
                             int(inference_cfg.get("batch_size", train_cfg["batch_size"])), int(train_cfg.get("num_workers", 8)))
            results[path] = {"out_csv": out, "molecules": n, "seconds": time.perf_counter() - started}
            print(f"INFERENCE {path} -> {out}: {n} molecules in {results[path]['seconds']:.0f}s", flush=True)
        return {"status": "inference_completed", "results": results}

    head_params = [p for head in model.heads() for p in head.parameters()]
    backbone_groups = backbone_param_groups(
        model.backbone, float(train_cfg["backbone_lr"]), float(train_cfg.get("backbone_weight_decay", 0.0)),
        train_cfg.get("layer_lr_decay"),
    )
    print("backbone LR groups: " + json.dumps([(g["name"], len(g["params"]), g["lr"]) for g in backbone_groups]), flush=True)
    # Fused AdamW is 9% faster per step on an A40 than the foreach default, at no memory cost (KNOW-342).
    fused_adamw = bool(train_cfg.get("fused_adamw", True)) and device.type == "cuda"
    optimizer = torch.optim.AdamW(
        backbone_groups
        + [{"params": head_params, "lr": float(train_cfg["head_lr"]),
            "weight_decay": float(train_cfg.get("head_weight_decay", 1e-3)), "name": "heads"}],
        fused=fused_adamw,
    )
    checkpoint_metric = str(train_cfg.get("checkpoint_metric", "val_loss"))
    ema_decay = train_cfg.get("ema_decay")
    ema = None
    if ema_decay:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(float(ema_decay)), use_buffers=True)
    # evaluation.checkpoint_path: score an existing checkpoint on val and test, no training.
    # evaluation.soup_checkpoint_paths (+ optional soup_weights): score the weight average of several.
    eval_cfg = config.get("evaluation") or {}
    eval_checkpoint = eval_cfg.get("checkpoint_path")
    soup_paths = list(eval_cfg.get("soup_checkpoint_paths") or [])
    epochs = 0 if (eval_checkpoint or soup_paths) else int(train_cfg["epochs"])
    steps_per_epoch = len(train_loader)
    sched_cfg = train_cfg.get("scheduler") or {}
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda_factory(
            epochs * steps_per_epoch,
            int(float(sched_cfg.get("warmup_epochs", 1)) * steps_per_epoch),
            float(sched_cfg.get("start_factor", 0.01)),
            float(sched_cfg.get("min_factor", 0.01)),
        ),
    )
    autocast_dtype = torch.bfloat16 if bool(train_cfg.get("bf16", False)) else None
    # loss.energy_loss: huber (TASK-388 arm M2): squared error with linear tails on the GW energies (and on
    # the gaps when loss.huber_gap_delta is set). The deltas are numbers, per-name mappings, or "auto":
    # the median absolute residual of the starting model on loss.huber_calibration_molecules seeded training
    # molecules, which only means something with training.init_checkpoint. The calibration alone (no
    # huber) just records those medians. The aux, shots and fidelity-head losses stay squared error.
    loss_extra: dict[str, Any] = {}
    calibration = None
    gap_pairs = adjacent_pairs(target_columns, loss_kwargs(loss_cfg)["gap_scope"])
    if loss_cfg.get("huber_calibration_molecules") and epochs:
        calibration = calibrate_residuals(model, datasets["train"], target_columns, gap_pairs, device,
                                          int(loss_cfg["huber_calibration_molecules"]), seed + 100,
                                          int(train_cfg["batch_size"]), autocast_dtype)
        print("HUBER_CALIBRATION " + json.dumps(calibration), flush=True)
    energy_loss = str(loss_cfg.get("energy_loss", "mse"))
    if energy_loss == "huber":
        if loss_cfg.get("huber_delta") == "auto" and not init_checkpoint:
            raise ValueError("loss.huber_delta: auto needs training.init_checkpoint (an untrained head has no meaningful residual)")
        energy_names = [str(target_columns[i]) for i in target_layout(target_columns)[0]]
        loss_extra = {"energy_loss": "huber", "huber_delta": huber_values(
            loss_cfg.get("huber_delta"), energy_names, calibration and calibration["energy_median_abs_residual_eV"], "loss.huber_delta")}
        if loss_cfg.get("huber_gap_delta") is not None:
            loss_extra["huber_gap_delta"] = huber_values(
                loss_cfg["huber_gap_delta"], [f"{target_columns[i]}>{target_columns[j]}" for i, j in gap_pairs],
                calibration and calibration["gap_median_abs_residual_eV"], "loss.huber_gap_delta")
    elif energy_loss != "mse":
        raise ValueError(f"unknown loss.energy_loss {energy_loss!r}")
    max_grad_norm = float(train_cfg.get("max_grad_norm", 0.0))
    skip_nonfinite = bool(train_cfg.get("skip_nonfinite_batches", True))
    max_hours = float(train_cfg.get("max_hours", 1e9))

    checkpoint_path = Path(train_cfg["checkpoint_path"])
    metrics_path = Path(train_cfg["metrics_csv_path"])
    summary_path = Path(train_cfg["summary_json_path"])
    for path in (checkpoint_path, metrics_path, summary_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    wandb_run = None
    wandb_cfg = config.get("wandb") or {}
    if wandb_cfg.get("enabled"):
        try:
            import wandb

            wandb_run = wandb.init(
                entity=wandb_cfg.get("entity"), project=wandb_cfg.get("project"), name=wandb_cfg.get("name"),
                group=wandb_cfg.get("group"), tags=wandb_cfg.get("tags"), config=config,
            )
        except Exception as exc:  # keep training if W&B is unreachable
            print(f"W&B disabled: {type(exc).__name__}: {exc}", flush=True)

    summary: dict[str, Any] = {
        "status": "running",
        "started_at": _utc_now(),
        "config_path": config_path,
        "config": config,
        "split_sizes": {name: int(idx.size) for name, idx in split_idx.items()},
        "target_columns": list(target_columns),
        "target_mean": target_mean.tolist(),
        "target_std": target_std.tolist(),
        "parameters": {
            "backbone": sum(p.numel() for p in model.backbone.parameters()),
            "heads": sum(p.numel() for p in head_params),
        },
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "wandb_run_id": getattr(wandb_run, "id", None),
        "evaluation_checkpoint_path": eval_checkpoint,
        "soup_checkpoint_paths": soup_paths or None,
        "checkpoint_metric": checkpoint_metric,
        "ema_decay": ema_decay,
        "head_init_seed": head_init_seed,
        "backbone_lr_groups": [(g["name"], g["lr"]) for g in backbone_groups],
        "fused_adamw": fused_adamw,
        "huber_calibration": calibration,
        "loss_extra": loss_extra or None,
    }
    print(json.dumps({k: summary[k] for k in ("split_sizes", "parameters", "gpu")}), flush=True)

    if aux_cfg:
        summary["aux"] = {"packed_path": aux_cfg["packed_path"], "mode": model.aux_mode, "columns": list(aux_columns),
                          "weight": float(aux_cfg.get("weight", 1.0)),
                          "split_sizes": {name: len(loader.dataset) for name, loader in aux_loaders.items()}}
    aux_weight = float(aux_cfg.get("weight", 1.0))
    aux_iter = cycle(aux_loaders["train"]) if aux_cfg and epochs else None
    if shots_cfg:
        summary["shots"] = {"packed_path": shots_cfg["packed_path"], "columns": list(shots_columns),
                            "weight": float(shots_cfg.get("weight", 1.0)), "molecules": len(shots_loader.dataset),
                            "head": "copy" if shots_fidelity == "shots" else "shared"}
    shots_weight = float(shots_cfg.get("weight", 1.0))
    shots_iter = cycle(shots_loader) if shots_loader is not None and epochs else None
    # training.shots_only (TASK-363): the GW batches only pace the schedule; the GW and aux losses give no
    # gradient, so the shots are the only updates ("no replay").
    shots_only = bool(train_cfg.get("shots_only", False))
    if shots_only and shots_loader is None:
        raise ValueError("training.shots_only needs a shots block")
    summary["shots_only"] = shots_only
    if fid_cfgs:
        summary["fidelity_heads"] = [
            {"name": str(item["name"]), "packed_path": item.get("packed_path"), "in_checkpoint": bool(item.get("in_checkpoint")),
             "molecules": len(fid_loaders[str(item["name"])][0].dataset) if str(item["name"]) in fid_loaders else 0}
            for item in fid_cfgs]
    fid_iters = {name: cycle(loader) for name, (loader, _, _, _) in fid_loaders.items()} if epochs else {}

    history: list[dict[str, Any]] = []
    best_val, best_epoch, skipped = math.inf, None, 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running, seen, aux_running, aux_seen, shots_running, shots_seen = 0.0, 0, 0.0, 0, 0.0, 0
        fid_running, fid_seen = {name: 0.0 for name in fid_iters}, {name: 0 for name in fid_iters}
        for step, (batch, target, _) in enumerate(train_loader, start=1):
            if shots_only:
                optimizer.zero_grad(set_to_none=True)
            else:
                batch, target = batch.to(device), target.to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    pred = model(batch)
                loss = qm9gwbse_loss(pred.float(), target, target_columns, **loss_kwargs(loss_cfg), **loss_extra)
                if not torch.isfinite(loss):
                    if not skip_nonfinite:
                        raise FloatingPointError(f"non-finite training loss at epoch {epoch} step {step}")
                    skipped += 1
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                running += float(loss) * target.size(0)
                seen += target.size(0)
            if aux_iter is not None and not shots_only:
                # Separate backward pass, so peak memory stays at one batch.
                aux_batch, aux_target, _ = next(aux_iter)
                aux_batch, aux_target = aux_batch.to(device), aux_target.to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    aux_pred = model(aux_batch, fidelity="aux")
                aux_loss = qm9gwbse_loss(aux_pred.float(), aux_target, aux_columns, **loss_kwargs(loss_cfg))
                if torch.isfinite(aux_loss):
                    (aux_weight * aux_loss).backward()
                    aux_running += float(aux_loss) * aux_target.size(0)
                    aux_seen += aux_target.size(0)
            for name, fid_iter in fid_iters.items():
                _, fid_columns, fid_positions, fid_weight = fid_loaders[name]
                fid_batch, fid_target, _ = next(fid_iter)
                fid_batch, fid_target = fid_batch.to(device), fid_target.to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    fid_pred = model(fid_batch, fidelity=name)[:, fid_positions]
                fid_loss = qm9gwbse_loss(fid_pred.float(), fid_target, fid_columns, **loss_kwargs(loss_cfg))
                if torch.isfinite(fid_loss):
                    (fid_weight * fid_loss).backward()
                    fid_running[name] += float(fid_loss) * fid_target.size(0)
                    fid_seen[name] += fid_target.size(0)
            if shots_iter is not None:
                shot_batch, shot_target, _ = next(shots_iter)
                shot_batch, shot_target = shot_batch.to(device), shot_target.to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    shot_pred = model(shot_batch, fidelity=shots_fidelity)[:, shots_positions]
                shot_loss = qm9gwbse_loss(shot_pred.float(), shot_target, shots_columns, **loss_kwargs(loss_cfg))
                if torch.isfinite(shot_loss):
                    (shots_weight * shot_loss).backward()
                    shots_running += float(shot_loss) * shot_target.size(0)
                    shots_seen += shot_target.size(0)
            if max_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update_parameters(model)
            if step % int(train_cfg.get("log_every_steps", 200)) == 0:
                rate = seen / (time.perf_counter() - epoch_start)
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {running / max(seen, 1):.5f} {rate:.0f} mol/s", flush=True)
        train_seconds = time.perf_counter() - epoch_start
        eval_model = ema.module if ema is not None else model
        val_metrics = evaluate(eval_model, val_loader, target_columns, loss_cfg, device, autocast_dtype, loss_extra=loss_extra)
        record = {
            "epoch": epoch,
            "train_loss": running / max(seen, 1),
            "val_loss": val_metrics["loss"],
            "val_energy_eV_mae": val_metrics.get("energy_eV_mae"),
            **{f"val_{k}": val_metrics[k] for k in ("singlet_energy_eV_mae", "triplet_energy_eV_mae") if k in val_metrics},
            "val_log1p_oscillator_strength_mae": val_metrics.get("log1p_oscillator_strength_mae"),
            "lr_backbone": max(g["lr"] for g in optimizer.param_groups[:-1]),
            "lr_head": optimizer.param_groups[-1]["lr"],
            "train_seconds": train_seconds,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "skipped_nonfinite_batches": skipped,
        }
        if aux_cfg:
            record["aux_train_loss"] = aux_running / max(aux_seen, 1)
            record["aux_val_energy_eV_mae"] = evaluate_aux(eval_model, aux_loaders["val"], device, autocast_dtype)
            record["epoch_seconds"] = time.perf_counter() - epoch_start
        if shots_iter is not None:
            record["shots_train_loss"] = shots_running / max(shots_seen, 1)
        for name in fid_iters:
            record[f"{name}_train_loss"] = fid_running[name] / max(fid_seen[name], 1)
        history.append(record)
        # checkpoint_metric "last_epoch" keeps the final epoch (a fixed fine-tuning schedule).
        selection_value = -float(epoch) if checkpoint_metric == "last_epoch" else record.get(checkpoint_metric)
        if selection_value is None or not math.isfinite(float(selection_value)):
            raise ValueError(f"checkpoint_metric {checkpoint_metric!r} missing or non-finite; record keys: {sorted(record)}")
        if selection_value < best_val:
            best_val, best_epoch = float(selection_value), epoch
            torch.save(
                {
                    "model_state_dict": eval_model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "config": config,
                    "target_columns": list(target_columns),
                },
                checkpoint_path,
            )
        print(json.dumps(record), flush=True)
        if wandb_run is not None:
            wandb_run.log({**record, **{f"val_{k}": v for k, v in val_metrics.items()}}, step=epoch)
        write_history(metrics_path, history)
        summary.update(updated_at=_utc_now(), latest_epoch=epoch, best_epoch=best_epoch, best_checkpoint_metric_value=best_val,
                       latest_val_metrics=val_metrics)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        elapsed_hours = (time.perf_counter() - started) / 3600
        if epoch < epochs and elapsed_hours + 1.2 * record["epoch_seconds"] / 3600 > max_hours:
            summary["stop_reason"] = f"max_hours {max_hours} reached after epoch {epoch}"
            print(summary["stop_reason"], flush=True)
            break

    if soup_paths:
        states = [torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"] for p in soup_paths]
        model.load_state_dict(average_state_dicts(states, eval_cfg.get("soup_weights")))
        best_epoch = None
    else:
        best = torch.load(eval_checkpoint or checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model_state_dict"])
        if eval_checkpoint:
            best_epoch = best.get("epoch")
    keys = [str(k) for k in arrays["molecule_key"]]
    predictions_path = summary_path.with_name(summary_path.name.replace(".summary.json", ".test_predictions.csv"))
    val_predictions_path = summary_path.with_name(summary_path.name.replace(".summary.json", ".val_predictions.csv"))
    val_metrics = evaluate(model, val_loader, target_columns, loss_cfg, device, autocast_dtype, keys, val_predictions_path,
                           loss_extra=loss_extra)
    # evaluation.skip_test (TASK-388): leave the test split unread; a later evaluation.checkpoint_path run
    # scores it once the arm has passed its gate on val.
    skip_test = bool(eval_cfg.get("skip_test", False))
    test_metrics = None if skip_test else evaluate(model, test_loader, target_columns, loss_cfg, device, autocast_dtype, keys,
                                                   predictions_path, loss_extra=loss_extra)
    summary.update(status="completed", completed_at=_utc_now(), best_epoch=best_epoch, val_metrics=val_metrics,
                   test_metrics=test_metrics, predictions_csv_path=None if skip_test else str(predictions_path),
                   val_predictions_csv_path=str(val_predictions_path))
    if aux_cfg:
        summary["aux"]["val_energy_eV_mae"] = evaluate_aux(model, aux_loaders["val"], device, autocast_dtype)
    # post_inference: {pool_path, out_csv} or a list of them: the selected model also predicts unlabeled
    # pools (TASK-287; lists since TASK-310). summary["post_inference"] mirrors the config's shape.
    # An item's optional `fidelity: shots` reads the energies from the shots head (TASK-344).
    post_cfg = config.get("post_inference") or []
    done = []
    for item in [post_cfg] if isinstance(post_cfg, dict) else post_cfg:
        fidelity = str(item.get("fidelity", "gw"))
        n = predict_pool(model, item["pool_path"], item["out_csv"], target_columns, device,
                         int(item.get("batch_size", train_cfg["batch_size"])), int(train_cfg.get("num_workers", 8)),
                         fidelity=fidelity)
        done.append({"pool_path": item["pool_path"], "out_csv": item["out_csv"], "molecules": n, "fidelity": fidelity})
    if done:
        summary["post_inference"] = done[0] if isinstance(post_cfg, dict) else done
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(("TEST " + json.dumps(test_metrics)) if test_metrics is not None else "TEST skipped (evaluation.skip_test)", flush=True)
    if wandb_run is not None:
        wandb_run.summary.update({f"test_{k}": v for k, v in (test_metrics or {}).items()} | {"best_epoch": best_epoch})
        wandb_run.finish()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    run(config, args.config)


if __name__ == "__main__":
    main()
