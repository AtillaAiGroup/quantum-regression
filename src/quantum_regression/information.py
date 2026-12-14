"""Information-theoretic diagnostics: entanglement and expressibility.

Everything here is computed exactly from the statevector / density
matrix produced by :mod:`quantum_regression.simulator` -- no sampling
approximation is hidden inside an entropy or an expressibility number
(the only Monte Carlo step is the parameter sampling in
:func:`expressibility`, whose sample count and seed are explicit).

Conventions
-----------
* Qubit 0 is the most significant bit (as everywhere in this package).
* Entropies are in bits by default (``base=2``), so a Bell pair has
  entanglement entropy exactly 1 across the 1|1 bipartition.
* For a *mixed* state the von Neumann entropy of a reduced density
  matrix is **not** an entanglement measure; :func:`entanglement_entropy`
  is therefore documented (and intended) for pure states, while
  :func:`von_neumann_entropy` is the general quantity.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Union

from .simulator import DensityMatrix, Statevector

StateLike = Union[Statevector, DensityMatrix]
Matrix = list[list[complex]]


# --------------------------------------------------------------------------
# Reduced density matrices and spectra
# --------------------------------------------------------------------------

def _full_density_matrix(state: StateLike) -> Matrix:
    """Return rho as a nested list, from a statevector or density matrix."""
    if isinstance(state, Statevector):
        d = 1 << state.n
        return [[state.amp[i] * state.amp[j].conjugate()
                 for j in range(d)] for i in range(d)]
    if isinstance(state, DensityMatrix):
        d = state.dim
        return [[state.rho[i * d + j] for j in range(d)] for i in range(d)]
    raise TypeError("state must be a Statevector or DensityMatrix")


def reduced_density_matrix(state: StateLike,
                           subsystem: Sequence[int]) -> Matrix:
    """Partial trace of ``state`` over every qubit not in ``subsystem``.

    Parameters
    ----------
    state:
        Exact statevector or density matrix.
    subsystem:
        Qubits to keep, e.g. ``[0]`` or ``[0, 2]``.  Order is preserved
        in the returned basis (first listed = most significant).

    Returns
    -------
    Nested list of complex numbers, shape ``(2^k, 2^k)`` for
    ``k = len(subsystem)``, Hermitian with unit trace.
    """
    n = state.n
    keep = list(subsystem)
    if not keep:
        raise ValueError("subsystem must contain at least one qubit")
    if len(set(keep)) != len(keep):
        raise ValueError("subsystem contains a repeated qubit")
    if any(not 0 <= q < n for q in keep):
        raise ValueError(f"subsystem {keep} out of range for n={n}")
    rho = _full_density_matrix(state)
    d = 1 << n
    traced = [q for q in range(n) if q not in keep]

    def bits(index: int, qubits: Sequence[int]) -> tuple[int, ...]:
        return tuple((index >> (n - 1 - q)) & 1 for q in qubits)

    dim_keep = 1 << len(keep)
    out: Matrix = [[0j] * dim_keep for _ in range(dim_keep)]
    # Group full-basis indices by their traced-out bit pattern; the
    # partial trace sums rho[i, j] over matching traced patterns.
    groups: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for i in range(d):
        keep_bits = bits(i, keep)
        keep_index = 0
        for b in keep_bits:
            keep_index = (keep_index << 1) | b
        groups.setdefault(bits(i, traced), []).append((i, keep_index))
    for members in groups.values():
        for i, ki in members:
            row = rho[i]
            out_row = out[ki]
            for j, kj in members:
                out_row[kj] += row[j]
    return out


def hermitian_eigenvalues(matrix: Sequence[Sequence[complex]],
                          *, tol: float = 1e-12,
                          max_sweeps: int = 100) -> list[float]:
    """Eigenvalues of a Hermitian matrix by cyclic Jacobi rotations.

    Implemented from scratch (the package is dependency-free); intended
    for the small reduced density matrices arising here (dimension
    ``2^k`` for a ``k``-qubit subsystem).  Returns eigenvalues sorted in
    descending order.
    """
    d = len(matrix)
    if d == 0 or any(len(row) != d for row in matrix):
        raise ValueError("matrix must be non-empty and square")
    a: Matrix = [[complex(matrix[i][j]) for j in range(d)] for i in range(d)]
    for _ in range(max_sweeps):
        off = math.sqrt(sum(abs(a[p][q]) ** 2
                            for p in range(d) for q in range(d) if p != q))
        if off < tol:
            break
        for p in range(d - 1):
            for q in range(p + 1, d):
                apq = a[p][q]
                if abs(apq) < 1e-15:
                    continue
                app, aqq = a[p][p].real, a[q][q].real
                theta = (aqq - app) / (2.0 * abs(apq))
                t = (1.0 if theta >= 0 else -1.0) / (
                    abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                phase = apq / abs(apq)          # e^{i phi}, apq = |apq| e^{i phi}
                # Unitary J (identity except the p,q block)
                #   J_pp = c,  J_qq = c,
                #   J_pq = s * phase,  J_qp = -s * conj(phase)
                # chosen so that (J^dagger A J)_{pq} = 0.
                # Columns p, q of A <- A J
                for i in range(d):
                    aip, aiq = a[i][p], a[i][q]
                    a[i][p] = c * aip - s * phase.conjugate() * aiq
                    a[i][q] = s * phase * aip + c * aiq
                # Rows p, q of A <- J^dagger A
                for j in range(d):
                    apj, aqj = a[p][j], a[q][j]
                    a[p][j] = c * apj - s * phase * aqj
                    a[q][j] = s * phase.conjugate() * apj + c * aqj
    return sorted((a[i][i].real for i in range(d)), reverse=True)


def von_neumann_entropy(state: StateLike | Sequence[Sequence[complex]],
                        subsystem: Sequence[int] | None = None,
                        *, base: float = 2.0) -> float:
    """Von Neumann entropy ``S(rho) = -Tr(rho log rho)``.

    ``state`` may be a statevector / density matrix (then ``subsystem``
    selects the reduced state; ``None`` means the full state) or a raw
    Hermitian density matrix as nested sequences.  Eigenvalues at or
    below numerical zero contribute nothing (``0 log 0 := 0``).
    """
    if base <= 0 or base == 1:
        raise ValueError("base must be positive and != 1")
    if isinstance(state, (Statevector, DensityMatrix)):
        if subsystem is None:
            matrix = _full_density_matrix(state)
        else:
            matrix = reduced_density_matrix(state, subsystem)
    else:
        if subsystem is not None:
            raise ValueError("subsystem only applies to a state, not a matrix")
        matrix = [[complex(v) for v in row] for row in state]
    entropy = 0.0
    log_base = math.log(base)
    for lam in hermitian_eigenvalues(matrix):
        if lam > 1e-14:
            entropy -= lam * math.log(lam) / log_base
    # Clamp round-off at both ends (pure states give ~-1e-17; a Bell
    # pair can give 1 + 2e-16 bits).
    ceiling = math.log(len(matrix)) / log_base
    return min(ceiling, max(0.0, entropy))


def entanglement_entropy(state: Statevector,
                         subsystem: Sequence[int] = (0,),
                         *, base: float = 2.0) -> float:
    """Entanglement entropy of a *pure* state across a bipartition.

    ``S(rho_A)`` for ``A = subsystem``; for a pure state this equals
    ``S(rho_B)`` and is zero iff the state is a product across the cut.
    A Bell pair gives exactly 1 bit for ``subsystem=(0,)``; a GHZ state
    gives 1 bit for any single-qubit subsystem.  Passing a mixed
    density matrix is rejected on purpose: reduced entropy is then not
    an entanglement measure (use :func:`von_neumann_entropy`).
    """
    if not isinstance(state, Statevector):
        raise TypeError(
            "entanglement_entropy requires a pure Statevector; for a "
            "density matrix use von_neumann_entropy (reduced entropy of "
            "a mixed state is not an entanglement measure)")
    if len(subsystem) >= state.n:
        raise ValueError("subsystem must be a proper subset of the qubits")
    return von_neumann_entropy(state, subsystem, base=base)


def meyer_wallach_entanglement(state: Statevector) -> float:
    """Meyer--Wallach global entanglement measure ``Q`` in ``[0, 1]``.

    ``Q = 2 (1 - (1/n) sum_q Tr(rho_q^2))`` over single-qubit reduced
    states: 0 for product states, 1 for Bell / GHZ states.
    """
    if state.n < 2:
        raise ValueError("Meyer-Wallach Q needs at least 2 qubits")
    purities = []
    for q in range(state.n):
        rho_q = reduced_density_matrix(state, [q])
        purities.append(sum(abs(v) ** 2 for row in rho_q for v in row).real)
    return min(1.0, max(0.0, 2.0 * (1.0 - sum(purities) / state.n)))


# --------------------------------------------------------------------------
# Expressibility (Sim et al., 2019)
# --------------------------------------------------------------------------

def haar_fidelity_pdf(fidelity: float, n_qubits: int) -> float:
    """Density of ``F = |<psi|phi>|^2`` for Haar-random states.

    ``P_Haar(F) = (D - 1) (1 - F)^{D - 2}`` with ``D = 2^n``.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if not 0.0 <= fidelity <= 1.0:
        raise ValueError("fidelity must be in [0, 1]")
    d = 1 << n_qubits
    if d == 2:
        return 1.0
    return (d - 1) * (1.0 - fidelity) ** (d - 2)


def frame_potential(fidelities: Sequence[float]) -> float:
    """Second frame potential ``E[F^2]`` estimated from fidelity samples.

    For Haar-random states in dimension ``D`` the exact value is
    ``2 / (D (D + 1))``; an ansatz whose frame potential approaches it
    explores Hilbert space near-uniformly.
    """
    if not fidelities:
        raise ValueError("fidelities must be non-empty")
    return sum(f * f for f in fidelities) / len(fidelities)


def expressibility(ansatz: Callable[[Sequence[float]], Statevector],
                   n_params: int, n_qubits: int, *,
                   samples: int = 400, bins: int = 50,
                   seed: int = 23) -> dict[str, float]:
    """Expressibility of a parametrised ansatz (Sim et al., 2019).

    Draws ``samples`` parameter vectors uniformly from ``[-pi, pi]``,
    forms all consecutive-pair fidelities ``F = |<psi(theta)|
    psi(theta')>|^2``, and compares their histogram with the Haar
    fidelity density.  Returns a dict with:

    ``kl_divergence``
        ``D_KL(P_ansatz || P_Haar)`` from the binned histogram
        (add-``1e-12`` smoothing); 0 means Haar-like.  This is the
        quantity Sim et al. call expressibility (lower = more
        expressive).
    ``frame_potential`` / ``haar_frame_potential``
        ``E[F^2]`` and its Haar value ``2 / (D (D + 1))``.
    ``mean_fidelity``, ``samples``, ``bins``, ``n_qubits``.
    """
    if n_params < 1 or n_qubits < 1:
        raise ValueError("n_params and n_qubits must be >= 1")
    if samples < 10:
        raise ValueError("samples must be >= 10 for a meaningful histogram")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    rng = random.Random(seed)
    states = []
    for _ in range(samples):
        theta = [rng.uniform(-math.pi, math.pi) for _ in range(n_params)]
        state = ansatz(theta)
        if state.n != n_qubits:
            raise ValueError("ansatz returned a state with wrong qubit count")
        states.append(state)
    fidelities = [states[i].fidelity(states[i + 1])
                  for i in range(samples - 1)]
    # Binned KL against the Haar density integrated over each bin:
    # P_Haar(F in [a, b]) = (1 - a)^{D-1} - (1 - b)^{D-1}.
    d = 1 << n_qubits
    counts = [0] * bins
    for f in fidelities:
        counts[min(bins - 1, int(f * bins))] += 1
    total = len(fidelities)
    kl = 0.0
    for k in range(bins):
        p_ansatz = (counts[k] + 1e-12) / (total + bins * 1e-12)
        a, b = k / bins, (k + 1) / bins
        p_haar = (1.0 - a) ** (d - 1) - (1.0 - b) ** (d - 1)
        if p_haar > 0:
            kl += p_ansatz * math.log(p_ansatz / p_haar)
    return {
        "kl_divergence": kl,
        "frame_potential": frame_potential(fidelities),
        "haar_frame_potential": 2.0 / (d * (d + 1)),
        "mean_fidelity": sum(fidelities) / total,
        "samples": float(samples),
        "bins": float(bins),
        "n_qubits": float(n_qubits),
    }
