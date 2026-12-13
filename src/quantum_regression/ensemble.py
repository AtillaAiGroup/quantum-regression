"""Hybrid quantum-classical ensemble.

Blends VQR + quantum kernel ridge + RBF kernel ridge. Blend weights
are chosen on a validation split by exhaustive simplex grid search
(step 0.1) minimising RMSE -- simple, transparent, no leakage from test.
"""
from __future__ import annotations

import itertools

from .kernel import QuantumKernelRidge, RBFKernelRidge
from .metrics import rmse
from .vqr import VariationalQuantumRegressor


class HybridEnsemble:
    def __init__(self, layers: int = 4, epochs: int = 80, seed: int = 5):
        self.layers, self.epochs, self.seed = layers, epochs, seed

    def _members(self, n_features):
        return {
            "vqr": VariationalQuantumRegressor(n_features, layers=self.layers,
                                               epochs=self.epochs, seed=self.seed),
            "quantum_kernel": QuantumKernelRidge("iqp"),
            "rbf_kernel": RBFKernelRidge(),
        }

    def fit(self, X, y, X_val, y_val):
        self.models_ = self._members(len(X[0]))
        for model in self.models_.values():
            model.fit(X, y)
        val_preds = {name: m.predict(X_val) for name, m in self.models_.items()}
        names = list(self.models_)
        best = None
        steps = [i / 10 for i in range(11)]
        for w in itertools.product(steps, repeat=len(names)):
            if abs(sum(w) - 1.0) > 1e-9:
                continue
            blended = [sum(w[k] * val_preds[names[k]][i] for k in range(len(names)))
                       for i in range(len(y_val))]
            score = rmse(y_val, blended)
            if best is None or score < best[0]:
                best = (score, w)
        self.weights_ = {names[k]: best[1][k] for k in range(len(names))}
        self.val_rmse_ = best[0]
        return self

    def member_predict(self, X):
        return {name: m.predict(X) for name, m in self.models_.items()}

    def predict(self, X):
        preds = self.member_predict(X)
        return [sum(self.weights_[name] * preds[name][i] for name in preds)
                for i in range(len(X))]
