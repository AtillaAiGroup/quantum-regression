"""Variational Quantum Regressor (VQR).

Circuit: angle-encode x (Ry per qubit, re-uploaded each layer --
data re-uploading, Perez-Salinas et al. 2020), then per layer a
trainable Ry(theta) on every qubit + CNOT ring entanglement.
Readout: y_hat = a * mean_q<Z_q> + b with trainable classical a, b.
Gradients: exact parameter-shift rule. Optimizer: Adam.
"""
from __future__ import annotations

import math
import random

from .simulator import DensityMatrix, Statevector


class VariationalQuantumRegressor:
    def __init__(self, n_qubits: int, layers: int = 4, epochs: int = 120,
                 lr: float = 0.10, seed: int = 5, noise_p: float = 0.0,
                 restarts: int = 3):
        self.n = n_qubits
        self.layers = layers
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.noise_p = noise_p  # depolarizing strength (density-matrix path)
        self.restarts = restarts

    # ------------------------------------------------------------- circuit
    def _expectation(self, x, theta) -> float:
        if self.noise_p > 0:
            return self._expectation_noisy(x, theta)
        sv = Statevector(self.n)
        t = 0
        for _layer in range(self.layers):
            for q in range(self.n):
                sv.ry(q, 0.8 * x[q])      # data re-uploading
            for q in range(self.n):
                sv.ry(q, theta[t]); t += 1
            for q in range(self.n):
                sv.cnot(q, (q + 1) % self.n)
        return sum(sv.expectation_z(q) for q in range(self.n)) / self.n

    def _expectation_noisy(self, x, theta) -> float:
        dm = DensityMatrix(self.n)
        t = 0
        for _layer in range(self.layers):
            for q in range(self.n):
                dm.ry(q, 0.8 * x[q])
                dm.depolarize(q, self.noise_p)
            for q in range(self.n):
                dm.ry(q, theta[t]); t += 1
                dm.depolarize(q, self.noise_p)
            for q in range(self.n):
                dm.cnot(q, (q + 1) % self.n)
        return sum(dm.expectation_z(q) for q in range(self.n)) / self.n

    def _predict_with(self, X, theta, a, b):
        return [a * self._expectation(row, theta) + b for row in X]

    # -------------------------------------------------------------- training
    def fit(self, X, y):
        """Train with `restarts` seeds; keep the lowest training loss.

        VQR optimisation is seed-sensitive (measured in the README), so
        multi-restart selection on *training* loss is standard practice
        and uses no test information.
        """
        best = None
        losses = []
        for r in range(max(1, self.restarts)):
            clone = VariationalQuantumRegressor(
                self.n, self.layers, self.epochs, self.lr,
                seed=self.seed + 16 * r, noise_p=self.noise_p, restarts=1)
            clone._fit_once(X, y)
            final = clone.loss_history_[-1]
            losses.append(final)
            if best is None or final < best[0]:
                best = (final, clone)
        chosen = best[1]
        self.theta_, self.a_, self.b_ = chosen.theta_, chosen.a_, chosen.b_
        self.loss_history_ = chosen.loss_history_
        self.restart_losses_ = losses
        return self

    def _fit_once(self, X, y):
        rng = random.Random(self.seed)
        n_params = self.layers * self.n
        theta = [rng.uniform(-0.5, 0.5) for _ in range(n_params)]
        y_mean = sum(y) / len(y)
        y_std = math.sqrt(sum((v - y_mean) ** 2 for v in y) / len(y)) or 1.0
        a, b = y_std, y_mean
        params = theta + [a, b]
        # Adam state
        m = [0.0] * len(params)
        v = [0.0] * len(params)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.loss_history_ = []
        n = len(y)
        for epoch in range(1, self.epochs + 1):
            theta, a, b = params[:-2], params[-2], params[-1]
            base_exp = [self._expectation(row, theta) for row in X]
            preds = [a * e + b for e in base_exp]
            loss = sum((p - t) ** 2 for p, t in zip(preds, y)) / n
            self.loss_history_.append(loss)
            grads = [0.0] * len(params)
            # dL/da, dL/db (classical readout)
            grads[-2] = sum(2 * (p - t) * e for p, t, e in zip(preds, y, base_exp)) / n
            grads[-1] = sum(2 * (p - t) for p, t in zip(preds, y)) / n
            # parameter-shift for each quantum parameter
            shift = math.pi / 2
            for k in range(n_params):
                plus = list(theta); plus[k] += shift
                minus = list(theta); minus[k] -= shift
                g = 0.0
                for row, t, p in zip(X, y, preds):
                    d_exp = (self._expectation(row, plus)
                             - self._expectation(row, minus)) / 2.0
                    g += 2 * (p - t) * a * d_exp
                grads[k] = g / n
            for i in range(len(params)):
                m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                v[i] = beta2 * v[i] + (1 - beta2) * grads[i] ** 2
                m_hat = m[i] / (1 - beta1 ** epoch)
                v_hat = v[i] / (1 - beta2 ** epoch)
                params[i] -= self.lr * m_hat / (math.sqrt(v_hat) + eps)
        self.theta_, self.a_, self.b_ = params[:-2], params[-2], params[-1]
        return self

    def predict(self, X):
        return self._predict_with(X, self.theta_, self.a_, self.b_)

    def predict_noisy(self, X, noise_p: float):
        """Predict with depolarizing noise p (trained params, noisy circuit)."""
        clone = VariationalQuantumRegressor(self.n, self.layers,
                                            noise_p=noise_p)
        return clone._predict_with(X, self.theta_, self.a_, self.b_)

    def n_parameters(self) -> int:
        return self.layers * self.n + 2
