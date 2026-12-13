"""Synthetic regression benchmarks (seeded, labelled, reproducible).

Targets are known analytic functions + Gaussian noise, so R^2 has an
honest ceiling below 1. Features are scaled to roughly [-pi, pi] for
angle encoding. These are *simulated* benchmarks, not real-world data.
"""
from __future__ import annotations

import math
import random


class Dataset:
    def __init__(self, X, y, name, feature_names):
        self.X, self.y, self.name = X, y, name
        self.feature_names = feature_names


def _make(n, seed, fn, d, name, noise):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        row = [rng.uniform(-math.pi, math.pi) for _ in range(d)]
        X.append(row)
        y.append(fn(row) + rng.gauss(0, noise))
    return Dataset(X, y, name, [f"x{i+1}" for i in range(d)])


def make_sine(n=240, seed=42):
    """y = sin(x1) + 0.5 cos(2 x2)  (smooth, periodic)."""
    return _make(n, seed, lambda r: math.sin(r[0]) + 0.5 * math.cos(2 * r[1]),
                 2, "sine", 0.08)


def make_interaction(n=240, seed=42):
    """y = sin(x1*x2) + 0.3 x3^2/pi  (interaction a linear model misses)."""
    return _make(n, seed,
                 lambda r: math.sin(r[0] * r[1] / 2) + 0.3 * r[2] ** 2 / math.pi,
                 3, "interaction", 0.08)


def make_radial(n=240, seed=42):
    """y = exp(-(x1^2+x2^2)/4) * 2 - 0.5  (localised bump, RBF-friendly)."""
    return _make(n, seed,
                 lambda r: 2 * math.exp(-(r[0] ** 2 + r[1] ** 2) / 4) - 0.5,
                 2, "radial", 0.06)


def make_friedman(n=240, seed=42):
    """Friedman-style: y = sin(pi x1' x2') + (x3')^2 ... on scaled inputs."""
    def fn(r):
        a = [(v + math.pi) / (2 * math.pi) for v in r]  # to [0,1]
        return (math.sin(math.pi * a[0] * a[1]) + (a[2] - 0.5) ** 2 * 2
                + 0.5 * a[0])
    return _make(n, seed, fn, 3, "friedman", 0.06)


DATASETS = {"sine": make_sine, "interaction": make_interaction,
            "radial": make_radial, "friedman": make_friedman}


def train_test_split(ds: Dataset, test_frac=0.3, seed=7):
    rng = random.Random(seed)
    idx = list(range(len(ds.y)))
    rng.shuffle(idx)
    n_test = int(round(len(idx) * test_frac))
    test_idx, train_idx = sorted(idx[:n_test]), sorted(idx[n_test:])

    def sub(idxs):
        return Dataset([ds.X[i] for i in idxs], [ds.y[i] for i in idxs],
                       ds.name, ds.feature_names)
    return sub(train_idx), sub(test_idx)
