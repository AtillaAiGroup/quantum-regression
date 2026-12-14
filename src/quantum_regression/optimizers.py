"""Derivative-free optimisation: SPSA (Spall, 1992).

Simultaneous Perturbation Stochastic Approximation estimates a gradient
from **two** objective evaluations per iteration regardless of the
parameter dimension, by perturbing every coordinate at once along a
random Bernoulli(+/-1) direction.  That makes it the standard
gradient-free baseline for variational quantum circuits, where each
objective evaluation is a (possibly shot-noisy) circuit execution and
parameter-shift gradients cost ``2 * n_params`` evaluations.

The implementation follows Spall's gain sequences
``a_k = a / (A + k + 1)^alpha`` and ``c_k = c / (k + 1)^gamma`` with
the asymptotically optimal exponents ``alpha = 0.602``,
``gamma = 0.101`` as defaults.  It is fully seeded: the same seed and
objective reproduce the same trajectory bit for bit.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


@dataclass
class SPSAResult:
    """Outcome of :func:`spsa_minimize`."""

    x: list[float]                 # best (final) parameter vector
    fun: float                     # objective at ``x`` (exact re-evaluation)
    history: list[float] = field(default_factory=list)  # objective per iter
    n_iterations: int = 0
    n_evaluations: int = 0         # includes the final re-evaluation


def spsa_minimize(func: Callable[[Sequence[float]], float],
                  x0: Sequence[float], *,
                  iterations: int = 200,
                  a: float = 0.1,
                  c: float = 0.1,
                  alpha: float = 0.602,
                  gamma: float = 0.101,
                  stability: float = 0.0,
                  seed: int = 11,
                  bounds: tuple[float, float] | None = None) -> SPSAResult:
    """Minimise ``func`` from ``x0`` by SPSA.

    Parameters
    ----------
    func:
        Objective; called with a list of floats, returns a float.  It
        may itself be stochastic (e.g. finite-shot circuit estimates) --
        SPSA is designed for exactly that setting.
    x0:
        Starting point.
    iterations:
        Number of SPSA steps (2 objective evaluations each, plus one
        exact evaluation of the final point).
    a, c:
        Gain scales: step size and perturbation size.  ``c`` should be
        roughly the standard deviation of the objective noise; ``a``
        is chosen so early steps move parameters by a meaningful amount.
    alpha, gamma:
        Gain decay exponents (Spall's recommended 0.602 / 0.101).
    stability:
        The constant ``A`` in ``a_k = a / (A + k + 1)^alpha``; a common
        choice is 10% of ``iterations``.  Default 0.
    seed:
        Seed for the Bernoulli perturbation directions.
    bounds:
        Optional ``(low, high)`` box applied by clipping after each step.

    Returns
    -------
    :class:`SPSAResult` with the final point, its re-evaluated
    objective, and the per-iteration objective history (the mean of the
    two perturbed evaluations -- an honest trace, not a smoothed one).
    """
    x = [float(v) for v in x0]
    if not x:
        raise ValueError("x0 must be non-empty")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if a <= 0 or c <= 0:
        raise ValueError("gain scales a and c must be positive")
    if bounds is not None and bounds[0] >= bounds[1]:
        raise ValueError("bounds must satisfy low < high")
    rng = random.Random(seed)
    history: list[float] = []
    n_eval = 0
    for k in range(iterations):
        a_k = a / (stability + k + 1) ** alpha
        c_k = c / (k + 1) ** gamma
        delta = [1.0 if rng.random() < 0.5 else -1.0 for _ in x]
        x_plus = [xi + c_k * di for xi, di in zip(x, delta)]
        x_minus = [xi - c_k * di for xi, di in zip(x, delta)]
        f_plus = float(func(x_plus))
        f_minus = float(func(x_minus))
        n_eval += 2
        if not (math.isfinite(f_plus) and math.isfinite(f_minus)):
            raise ValueError("objective returned a non-finite value")
        history.append(0.5 * (f_plus + f_minus))
        # Gradient estimate: ((f+ - f-) / (2 c_k)) * (1 / delta_i);
        # for Bernoulli delta, 1 / delta_i == delta_i.
        scale = (f_plus - f_minus) / (2.0 * c_k)
        x = [xi - a_k * scale * di for xi, di in zip(x, delta)]
        if bounds is not None:
            lo, hi = bounds
            x = [min(hi, max(lo, xi)) for xi in x]
    fun = float(func(x))
    n_eval += 1
    return SPSAResult(x=x, fun=fun, history=history,
                      n_iterations=iterations, n_evaluations=n_eval)
