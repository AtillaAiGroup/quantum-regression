"""Regression metrics from scratch."""
from __future__ import annotations

import math


def rmse(y, p):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def mae(y, p):
    return sum(abs(a - b) for a, b in zip(y, p)) / len(y)


def r2(y, p):
    mean = sum(y) / len(y)
    ss_tot = sum((v - mean) ** 2 for v in y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, p))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def evaluate(y, p):
    return {"rmse": rmse(y, p), "mae": mae(y, p), "r2": r2(y, p)}
