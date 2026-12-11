"""Shared losses for paired excited-state energy/oscillator targets."""

from __future__ import annotations

import re
from typing import Sequence

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - optional ML dependency.
    torch = None
    F = None


def target_layout(target_columns: Sequence[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return energy and oscillator indices in ascending state order."""
    energy: list[tuple[int, int]] = []
    oscillator: list[tuple[int, int]] = []
    for index, column in enumerate(target_columns):
        text = str(column)
        match = re.search(r"(?:S|T)(\d+)", text, re.IGNORECASE)
        state = int(match.group(1)) if match else index
        if text.endswith("_eV"):
            energy.append((state, index))
        elif text.endswith("_f") or "osc" in text.lower() or "dip" in text.lower():
            oscillator.append((state, index))
        else:
            raise ValueError(f"Unsupported target column {column!r}; expected *_eV or oscillator/*_f")
    if not energy:
        raise ValueError("Targets must contain at least one energy column")
    return tuple(index for _, index in sorted(energy)), tuple(index for _, index in sorted(oscillator))


def same_spin_adjacent_pairs(target_columns):
    """Return index pairs of adjacent energy columns sharing a spin prefix.

    Cross-manifold adjacency (e.g. S5_eV followed by T1_eV) carries no ordering
    constraint because triplet states sit below high singlet states physically;
    ordering violations must only be counted within each spin block.
    """
    spins = []
    for column in target_columns:
        text = str(column)
        match = re.search(r"([ST])\d+", text)
        spins.append(match.group(1) if match and text.endswith("_eV") else None)
    return [
        (index, index + 1)
        for index in range(len(spins) - 1)
        if spins[index] is not None and spins[index] == spins[index + 1]
    ]


PAIR_SCOPES = ("interleaved", "spin")


def adjacent_pairs(target_columns: Sequence[str], scope: str = "interleaved") -> list[tuple[int, int]]:
    """(lower, upper) column-index pairs of adjacent energies, for the gap and ordering terms.

    "interleaved" walks every energy column in state order. A joint singlet+triplet layout then reads
    S1, T1, S2, T2, ..., so every pair crosses spins. For the ordering penalty that is a bug: S_n > T_n is
    correct, yet it is penalised (KNOW-382). The scope is the default only so that old configs reproduce
    their loss value. "spin" pairs neighbours within each spin. On a single-spin layout both scopes give
    the same pairs.
    """
    energy, _ = target_layout(target_columns)
    if scope == "interleaved":
        return list(zip(energy[:-1], energy[1:]))
    if scope != "spin":
        raise ValueError(f"unknown pair scope {scope!r}; expected one of {PAIR_SCOPES}")
    by_spin: dict[str, list[int]] = {}
    for index in energy:
        match = re.search(r"([ST])\d+", str(target_columns[index]), re.IGNORECASE)
        by_spin.setdefault(match.group(1).upper() if match else "", []).append(index)
    return [pair for group in by_spin.values() for pair in zip(group[:-1], group[1:])]


def scaled_huber(residual, delta):
    """residual**2 up to |residual| = delta, then 2*delta*|residual| - delta**2: squared error with linear
    tails, equal in value and slope at the join. delta is a number or one value per column."""
    absolute = residual.abs()
    delta = torch.as_tensor(delta, dtype=residual.dtype, device=residual.device)
    return torch.where(absolute <= delta, residual * residual, 2.0 * delta * absolute - delta * delta)


def gap_ordering_loss(
    prediction,
    target,
    energy_indices: Sequence[int],
    *,
    gap_weight: float = 1.0,
    ordering_weight: float = 1.0,
    ordering_margin: float = 0.0,
    gap_pairs: Sequence[tuple[int, int]] | None = None,
    ordering_pairs: Sequence[tuple[int, int]] | None = None,
    gap_delta=None,
):
    """Return adjacent-energy gap error and soft ascending-order penalty.

    Without `gap_pairs` / `ordering_pairs` the pairs are the neighbours of `energy_indices` (the
    historical behaviour). `gap_delta` switches the gap error from squared error to `scaled_huber`.
    """
    zero = prediction.new_zeros(())
    if len(energy_indices) < 2:
        return {"energy_gap_mse": zero, "energy_order_penalty": zero}
    neighbours = list(zip(energy_indices[:-1], energy_indices[1:]))
    gap_pairs = neighbours if gap_pairs is None else list(gap_pairs)
    ordering_pairs = neighbours if ordering_pairs is None else list(ordering_pairs)
    gap, ordering = zero, zero
    if gap_pairs:
        lower, upper = [i for i, _ in gap_pairs], [j for _, j in gap_pairs]
        pred_gap = prediction[:, upper] - prediction[:, lower]
        target_gap = target[:, upper] - target[:, lower]
        gap = F.mse_loss(pred_gap, target_gap) if gap_delta is None else scaled_huber(pred_gap - target_gap, gap_delta).mean()
    if ordering_pairs:
        lower, upper = [i for i, _ in ordering_pairs], [j for _, j in ordering_pairs]
        # Penalize E_i >= E_{i+1}; margin allows a physically meaningful minimum gap.
        ordering = F.relu(prediction[:, lower] - prediction[:, upper] + float(ordering_margin)).pow(2).mean()
    return {
        "energy_gap_mse": gap * float(gap_weight),
        "energy_order_penalty": ordering * float(ordering_weight),
    }


def phase_invariant_vector_squared_error(prediction, target):
    """Squared vector error invariant to the arbitrary electronic-state phase."""
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError("dipole prediction and target must have shape (batch, states, 3)")
    return torch.minimum(
        (prediction - target).pow(2).sum(dim=-1),
        (prediction + target).pow(2).sum(dim=-1),
    )


def qm9gwbse_loss(
    prediction,
    target,
    target_columns: Sequence[str],
    *,
    energy_weight: float = 1.0,
    oscillator_weight: float = 1.0,
    gap_weight: float = 0.0,
    ordering_weight: float = 0.0,
    ordering_margin: float = 0.0,
    predicted_dipoles=None,
    target_dipoles=None,
    dipole_weight: float = 0.0,
    return_components: bool = False,
    ordering_scope: str = "interleaved",
    gap_scope: str = "interleaved",
    energy_loss: str = "mse",
    huber_delta=None,
    huber_gap_delta=None,
):
    """Paired-property loss with optional phase-invariant transition dipoles.

    `ordering_scope` / `gap_scope` choose the adjacent pairs (`adjacent_pairs`); joint singlet+triplet
    training should use "spin" for the ordering term. `energy_loss="huber"` replaces the squared energy
    error by `scaled_huber` with `huber_delta` (a number, or one value per energy column in state order)
    and, when `huber_gap_delta` is given (a number, or one value per gap pair), the squared gap error too.
    The defaults reproduce the historical loss.
    """
    if torch is None:  # pragma: no cover
        raise ModuleNotFoundError("qm9gwbse_loss requires torch")
    if prediction.ndim != 2 or target.shape != prediction.shape:
        raise ValueError("prediction and target must have the same shape (batch, targets)")
    energy_indices, oscillator_indices = target_layout(target_columns)
    if energy_loss == "mse":
        direct_energy = F.mse_loss(prediction[:, list(energy_indices)], target[:, list(energy_indices)])
    elif energy_loss == "huber":
        if huber_delta is None:
            raise ValueError("energy_loss='huber' requires huber_delta")
        direct_energy = scaled_huber(prediction[:, list(energy_indices)] - target[:, list(energy_indices)], huber_delta).mean()
    else:
        raise ValueError(f"unknown energy_loss {energy_loss!r}; expected 'mse' or 'huber'")
    if oscillator_indices:
        direct_oscillator = F.mse_loss(
            prediction[:, list(oscillator_indices)], target[:, list(oscillator_indices)]
        )
    else:
        direct_oscillator = prediction.new_zeros(())
    gap_terms = gap_ordering_loss(
        prediction,
        target,
        energy_indices,
        gap_weight=gap_weight,
        ordering_weight=ordering_weight,
        ordering_margin=ordering_margin,
        gap_pairs=adjacent_pairs(target_columns, gap_scope),
        ordering_pairs=adjacent_pairs(target_columns, ordering_scope),
        gap_delta=huber_gap_delta if energy_loss == "huber" else None,
    )
    if float(dipole_weight):
        if predicted_dipoles is None or target_dipoles is None:
            raise ValueError("non-zero dipole_weight requires predicted_dipoles and target_dipoles")
        dipole = phase_invariant_vector_squared_error(predicted_dipoles, target_dipoles).mean()
    else:
        dipole = prediction.new_zeros(())
    components = {
        "energy_mse": direct_energy,
        "oscillator_mse": direct_oscillator,
        "transition_dipole_phase_invariant_mse": dipole,
        **gap_terms,
    }
    total = (
        float(energy_weight) * direct_energy
        + float(oscillator_weight) * direct_oscillator
        + gap_terms["energy_gap_mse"]
        + gap_terms["energy_order_penalty"]
        + float(dipole_weight) * dipole
    )
    components["total"] = total
    return components if return_components else total
