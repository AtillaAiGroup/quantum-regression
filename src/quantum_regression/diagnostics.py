"""Barren-plateau diagnostics.

For random parameter initialisations, measure the variance of the
exact parameter-shift gradient d<Z_0>/d(theta_0) as qubit count and
depth grow. Exponentially vanishing variance = barren plateau
(McClean et al. 2018). We *measure* it instead of asserting it.
"""
from __future__ import annotations

import math
import random

from .simulator import Statevector


def _ansatz_expectation(n, layers, theta, x=None):
    sv = Statevector(n)
    if x is None:
        x = [0.3] * n
    t = 0
    for _ in range(layers):
        for q in range(n):
            sv.ry(q, x[q])
        for q in range(n):
            sv.ry(q, theta[t]); t += 1
        for q in range(n):
            sv.cnot(q, (q + 1) % n)
    return sum(sv.expectation_z(q) for q in range(n)) / n


def gradient_variance(n_qubits: int, layers: int, samples: int = 60,
                      seed: int = 17) -> dict:
    rng = random.Random(seed + n_qubits * 100 + layers)
    n_params = layers * n_qubits
    grads = []
    for _ in range(samples):
        theta = [rng.uniform(-math.pi, math.pi) for _ in range(n_params)]
        x = [rng.uniform(-math.pi, math.pi) for _ in range(n_qubits)]
        plus = list(theta); plus[0] += math.pi / 2
        minus = list(theta); minus[0] -= math.pi / 2
        grads.append((_ansatz_expectation(n_qubits, layers, plus, x)
                      - _ansatz_expectation(n_qubits, layers, minus, x)) / 2.0)
    mean = sum(grads) / len(grads)
    var = sum((g - mean) ** 2 for g in grads) / len(grads)
    return {"n_qubits": n_qubits, "layers": layers, "samples": samples,
            "grad_mean": mean, "grad_variance": var,
            "grad_std": math.sqrt(var)}


def barren_plateau_scan(qubits=(2, 3, 4, 5, 6), layers_list=(1, 3),
                        samples: int = 60) -> list[dict]:
    return [gradient_variance(n, layers, samples=samples)
            for layers in layers_list for n in qubits]
