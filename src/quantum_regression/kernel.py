"""Quantum kernel ridge regression + classical baselines.

Quantum kernel: K(x, x') = |<phi(x)|phi(x')>|^2 with a ZZ/IQP/angle
feature map (Havlicek et al., Nature 2019). Ridge regression in the
dual: alpha = (K + lambda I)^-1 y, solved by Gaussian elimination.
Classical baselines: linear ridge and RBF kernel ridge -- the honest
yardsticks every quantum result in this repo is compared against.
"""
from __future__ import annotations

import math

from .feature_maps import FEATURE_MAPS


def solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-14:
            raise ValueError("singular matrix")
        M[col], M[pivot] = M[pivot], M[col]
        piv = M[col][col]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col] / piv
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


class KernelRidge:
    """Generic kernel ridge; subclasses provide the kernel."""

    def __init__(self, lam: float = 0.01):
        self.lam = lam

    def _kernel_matrix(self, X, Z):
        raise NotImplementedError

    def fit(self, X, y):
        self.X_train_ = [list(row) for row in X]
        self.y_mean_ = sum(y) / len(y)
        y_c = [v - self.y_mean_ for v in y]
        K = self._kernel_matrix(X, X)
        for i in range(len(K)):
            K[i][i] += self.lam
        self.alpha_ = solve_linear(K, y_c)
        return self

    def predict(self, X):
        K = self._kernel_matrix(X, self.X_train_)
        return [self.y_mean_ + sum(k * a for k, a in zip(row, self.alpha_))
                for row in K]


class QuantumKernelRidge(KernelRidge):
    def __init__(self, feature_map: str = "zz", lam: float = 0.05, reps: int = 1,
                 input_scale: float = 0.5):
        super().__init__(lam)
        if feature_map not in FEATURE_MAPS:
            raise ValueError(f"unknown feature map {feature_map!r}")
        self.feature_map = feature_map
        self.reps = reps
        self.input_scale = input_scale
        self._state_cache: dict = {}

    def _state(self, x):
        x = [v * self.input_scale for v in x]
        key = tuple(round(v, 10) for v in x)
        if key not in self._state_cache:
            fn = FEATURE_MAPS[self.feature_map]
            try:
                self._state_cache[key] = fn(list(x), reps=self.reps)
            except TypeError:
                self._state_cache[key] = fn(list(x))
        return self._state_cache[key]

    def _kernel_matrix(self, X, Z):
        states_x = [self._state(row) for row in X]
        states_z = [self._state(row) for row in Z]
        return [[sx.fidelity(sz) for sz in states_z] for sx in states_x]


class RBFKernelRidge(KernelRidge):
    def __init__(self, gamma: float = 0.25, lam: float = 0.01):
        super().__init__(lam)
        self.gamma = gamma

    def _kernel_matrix(self, X, Z):
        out = []
        for x in X:
            row = []
            for z in Z:
                d2 = sum((a - b) ** 2 for a, b in zip(x, z))
                row.append(math.exp(-self.gamma * d2))
            out.append(row)
        return out


class RidgeRegression:
    """Linear ridge (primal, with intercept via centering)."""

    def __init__(self, lam: float = 1.0):
        self.lam = lam

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.x_mean_ = [sum(row[j] for row in X) / n for j in range(d)]
        self.y_mean_ = sum(y) / n
        A = [[0.0] * d for _ in range(d)]
        b = [0.0] * d
        for row, v in zip(X, y):
            c = [row[j] - self.x_mean_[j] for j in range(d)]
            for i in range(d):
                b[i] += c[i] * (v - self.y_mean_)
                for j in range(d):
                    A[i][j] += c[i] * c[j]
        for i in range(d):
            A[i][i] += self.lam
        self.coef_ = solve_linear(A, b)
        return self

    def predict(self, X):
        return [self.y_mean_ + sum(self.coef_[j] * (row[j] - self.x_mean_[j])
                                   for j in range(len(row))) for row in X]
