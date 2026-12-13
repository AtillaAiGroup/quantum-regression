"""Quantum feature maps: angle, ZZ (Havlicek et al. 2019), IQP-style.

Each map takes a feature vector x (len = n_qubits) and returns the
encoded Statevector. The same circuits can be replayed on a
DensityMatrix for noise studies (see ``apply_zz_noisy``).
"""
from __future__ import annotations

import math

from .simulator import DensityMatrix, Statevector


def angle_encoding(x: list[float]) -> Statevector:
    """Ry(x_i) on each qubit. Simple, no entanglement."""
    sv = Statevector(len(x))
    for q, v in enumerate(x):
        sv.ry(q, v)
    return sv


def zz_feature_map(x: list[float], reps: int = 2) -> Statevector:
    """ZZ feature map: H, Rz(2 x_i), then ZZ interactions
    exp(-i (pi - x_i)(pi - x_j) Z_i Z_j / 2)-style phases via
    CNOT-Rz-CNOT, repeated ``reps`` times."""
    n = len(x)
    sv = Statevector(n)
    for _ in range(reps):
        for q in range(n):
            sv.h(q)
            sv.rz(q, 2.0 * x[q])
        for i in range(n):
            for j in range(i + 1, n):
                phi = (math.pi - x[i]) * (math.pi - x[j])
                sv.cnot(i, j)
                sv.rz(j, 2.0 * phi / math.pi)  # scaled to keep phases sane
                sv.cnot(i, j)
    return sv


def iqp_feature_map(x: list[float], reps: int = 2) -> Statevector:
    """IQP-style diagonal circuit: H layer, Rz(x_i), CZ entanglers with
    pairwise phases Rz(x_i x_j) conjugated by CNOTs, H layer."""
    n = len(x)
    sv = Statevector(n)
    for _ in range(reps):
        for q in range(n):
            sv.h(q)
        for q in range(n):
            sv.rz(q, x[q])
        for i in range(n):
            for j in range(i + 1, n):
                sv.cnot(i, j)
                sv.rz(j, x[i] * x[j] / math.pi)
                sv.cnot(i, j)
        for q in range(n):
            sv.h(q)
    return sv


FEATURE_MAPS = {"angle": angle_encoding, "zz": zz_feature_map,
                "iqp": iqp_feature_map}


def apply_zz_noisy(x: list[float], noise_p: float, reps: int = 2) -> DensityMatrix:
    """ZZ feature map on a density matrix, depolarizing after each gate."""
    n = len(x)
    dm = DensityMatrix(n)
    for _ in range(reps):
        for q in range(n):
            dm.h(q)
            dm.depolarize(q, noise_p)
            dm.rz(q, 2.0 * x[q])
            dm.depolarize(q, noise_p)
        for i in range(n):
            for j in range(i + 1, n):
                phi = (math.pi - x[i]) * (math.pi - x[j])
                dm.cnot(i, j)
                dm.rz(j, 2.0 * phi / math.pi)
                dm.depolarize(j, noise_p)
                dm.cnot(i, j)
    return dm
