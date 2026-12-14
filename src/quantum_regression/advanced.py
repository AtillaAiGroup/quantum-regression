"""Advanced diagnostics built on the core simulators.

Four questions a reviewer of a quantum-regression claim should ask,
each answered by an exact or explicitly seeded computation:

1. **How entangled is the model state?** --
   :func:`entanglement_profile` (von Neumann entropy of the trained
   VQR / feature-map states across a bipartition).
2. **How expressive is the ansatz?** -- :func:`vqr_expressibility`
   (KL divergence of the fidelity distribution from Haar, Sim et al.
   2019; see :mod:`quantum_regression.information`).
3. **Does the kernel geometry match the target?** --
   :func:`kernel_alignment_report` (centred kernel target alignment
   for every feature map and the RBF baseline, same data).
4. **What do finite shots and device noise do?** --
   :func:`shot_noise_report` (empirical vs theoretical shot-noise
   scaling) and :func:`noise_channel_sweep` (depolarizing vs amplitude
   damping vs phase damping vs bit/phase flip, applied exactly via
   Kraus operators to a reference entangled state).

Nothing here fabricates a number: every returned value is computed
from the circuits in this package, and Monte Carlo steps take an
explicit ``seed`` and sample count.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .feature_maps import FEATURE_MAPS
from .information import entanglement_entropy, expressibility
from .kernel import QuantumKernelRidge, RBFKernelRidge
from .simulator import DensityMatrix, Statevector

if TYPE_CHECKING:  # avoid a runtime import cycle for type checkers only
    from .vqr import VariationalQuantumRegressor


# --------------------------------------------------------------------------
# Entanglement
# --------------------------------------------------------------------------

def entanglement_profile(states: Sequence[Statevector],
                         subsystem: Sequence[int] = (0,)) -> dict[str, float]:
    """Mean / min / max entanglement entropy over a set of pure states.

    Typical use: the trained VQR's output states over test inputs, or a
    feature map's encoded states over a dataset -- a direct measure of
    how much entanglement the model actually uses on the data, as
    opposed to what the circuit could produce in principle.
    """
    if not states:
        raise ValueError("states must be non-empty")
    values = [entanglement_entropy(state, subsystem) for state in states]
    return {"mean": sum(values) / len(values),
            "min": min(values), "max": max(values),
            "n_states": float(len(values))}


def feature_map_entanglement(feature_map: str, X: Sequence[Sequence[float]],
                             *, input_scale: float = 0.5,
                             subsystem: Sequence[int] = (0,)) -> dict[str, float]:
    """Entanglement profile of a feature map's encoded states on ``X``."""
    if feature_map not in FEATURE_MAPS:
        raise ValueError(f"unknown feature map {feature_map!r}")
    fn = FEATURE_MAPS[feature_map]
    states = []
    for row in X:
        scaled = [v * input_scale for v in row]
        try:
            states.append(fn(scaled, reps=1))
        except TypeError:
            states.append(fn(scaled))
    return entanglement_profile(states, subsystem)


# --------------------------------------------------------------------------
# Expressibility
# --------------------------------------------------------------------------

def vqr_expressibility(n_qubits: int = 2, layers: int = 4, *,
                       samples: int = 400, seed: int = 23) -> dict[str, float]:
    """Expressibility of the VQR ansatz architecture.

    The data-encoding rotations are fixed at a representative input
    (``x = 0.3`` per qubit, as in the barren-plateau scan) and the
    trainable angles are sampled uniformly from ``[-pi, pi]``; see
    :func:`quantum_regression.information.expressibility` for the
    returned quantities.  Compare ``kl_divergence`` across depths /
    qubit counts, and ``frame_potential`` against
    ``haar_frame_potential``.
    """
    from .vqr import VariationalQuantumRegressor

    model = VariationalQuantumRegressor(n_qubits, layers=layers)
    x = [0.3] * n_qubits
    return expressibility(lambda theta: model.state(x, list(theta)),
                          n_params=layers * n_qubits,
                          n_qubits=n_qubits, samples=samples, seed=seed)


# --------------------------------------------------------------------------
# Kernel target alignment
# --------------------------------------------------------------------------

def kernel_alignment_report(X: Sequence[Sequence[float]],
                            y: Sequence[float]) -> dict[str, float]:
    """Centred kernel target alignment of every kernel on ``(X, y)``.

    Keys: ``angle``, ``zz``, ``iqp`` (quantum feature maps, package
    defaults) and ``rbf`` (classical baseline).  Higher is a better
    geometric match to the target; alignment is a training-data
    diagnostic, not a generalisation guarantee.
    """
    report = {}
    for name in ("angle", "zz", "iqp"):
        report[name] = QuantumKernelRidge(name).target_alignment(X, y)
    report["rbf"] = RBFKernelRidge().target_alignment(X, y)
    return report


# --------------------------------------------------------------------------
# Shot noise
# --------------------------------------------------------------------------

def shot_noise_std(expectation: float, shots: int) -> float:
    """Theoretical std of a finite-shot ``<Z>`` estimate.

    Each shot returns +/-1 with mean ``expectation``, so the sample
    mean over ``shots`` shots has standard deviation
    ``sqrt((1 - expectation^2) / shots)`` -- the ``1/sqrt(shots)``
    scaling that makes high-precision readout expensive on hardware.
    """
    if shots < 1:
        raise ValueError("shots must be >= 1")
    if not -1.0 <= expectation <= 1.0:
        raise ValueError("expectation must be in [-1, 1]")
    return math.sqrt((1.0 - expectation ** 2) / shots)


def shot_noise_report(state: Statevector, qubit: int = 0, *,
                      shots_list: Sequence[int] = (16, 64, 256, 1024, 4096),
                      repetitions: int = 200,
                      seed: int = 7) -> list[dict[str, float]]:
    """Empirical vs theoretical shot-noise scaling for ``<Z_qubit>``.

    For each shot count, repeats the finite-shot estimate
    ``repetitions`` times (seeded) and reports the empirical standard
    deviation next to :func:`shot_noise_std`.  Agreement between the
    two columns is the check that the shot simulator is honest.
    """
    if repetitions < 2:
        raise ValueError("repetitions must be >= 2")
    exact = state.expectation_z(qubit)
    rng = random.Random(seed)
    rows = []
    for shots in shots_list:
        estimates = [state.expectation_z_shots(
            qubit, shots, seed=rng.randrange(2 ** 31))
            for _ in range(repetitions)]
        mean = sum(estimates) / repetitions
        var = sum((e - mean) ** 2 for e in estimates) / (repetitions - 1)
        rows.append({"shots": float(shots), "exact": exact,
                     "empirical_mean": mean,
                     "empirical_std": math.sqrt(var),
                     "theoretical_std": shot_noise_std(exact, shots)})
    return rows


# --------------------------------------------------------------------------
# Noise channels
# --------------------------------------------------------------------------

_CHANNELS = ("depolarizing", "amplitude_damping", "phase_damping",
             "bit_flip", "phase_flip")


def _apply_channel(dm: DensityMatrix, channel: str, strength: float) -> None:
    for q in range(dm.n):
        if channel == "depolarizing":
            dm.depolarize(q, strength)
        elif channel == "amplitude_damping":
            dm.amplitude_damping(q, strength)
        elif channel == "phase_damping":
            dm.phase_damping(q, strength)
        elif channel == "bit_flip":
            dm.bit_flip(q, strength)
        elif channel == "phase_flip":
            dm.phase_flip(q, strength)
        else:  # pragma: no cover - guarded by caller
            raise ValueError(f"unknown channel {channel!r}")


def noise_channel_sweep(strengths: Sequence[float] = (0.0, 0.01, 0.05, 0.1, 0.3),
                        *, n_qubits: int = 2) -> list[dict[str, float | str]]:
    """Exact effect of each noise channel on a GHZ/Bell reference state.

    Prepares the ``n_qubits`` GHZ state (Bell for ``n_qubits=2``),
    applies the channel to **every** qubit at each strength, and
    reports purity ``Tr(rho^2)`` and the surviving coherence
    ``|rho_{0...0, 1...1}|`` (0.5 for the noiseless state).  The
    channels are *not* interchangeable: amplitude damping also moves
    population towards ``|0...0>``, phase damping / phase flip kill
    coherence while leaving populations untouched, and depolarizing
    shrinks everything towards the maximally mixed state -- the sweep
    makes those signatures numerically explicit.
    """
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2 for a GHZ reference state")
    rows: list[dict[str, float | str]] = []
    for channel in _CHANNELS:
        for strength in strengths:
            if not 0.0 <= strength <= 1.0:
                raise ValueError("strengths must be in [0, 1]")
            sv = Statevector(n_qubits)
            sv.h(0)
            for q in range(1, n_qubits):
                sv.cnot(0, q)
            dm = DensityMatrix.from_statevector(sv)
            _apply_channel(dm, channel, strength)
            d = dm.dim
            rows.append({
                "channel": channel,
                "strength": float(strength),
                "purity": dm.purity(),
                "coherence": abs(dm.rho[0 * d + (d - 1)]),
                "population_0": dm.probabilities()[0],
                "trace": dm.trace(),
            })
    return rows
