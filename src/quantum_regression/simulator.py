"""Exact statevector + density-matrix simulators, from scratch.

Qubit ordering: qubit 0 is the most significant bit of the basis index.
Only small systems are sensible here (this is a research codebase,
not an HPC simulator): statevector memory is 2^n complex amplitudes,
density matrix 4^n. n <= 8 is comfortable.
"""
from __future__ import annotations

import cmath
import math

Complex = complex


def _check_qubit(q: int, n: int) -> None:
    if not 0 <= q < n:
        raise ValueError(f"qubit {q} out of range for n={n}")


class Statevector:
    def __init__(self, n_qubits: int):
        if not 1 <= n_qubits <= 12:
            raise ValueError("n_qubits must be in [1, 12]")
        self.n = n_qubits
        self.amp: list[Complex] = [0j] * (1 << n_qubits)
        self.amp[0] = 1.0 + 0j

    def copy(self) -> "Statevector":
        other = Statevector(self.n)
        other.amp = list(self.amp)
        return other

    def _bit(self, q: int) -> int:
        return 1 << (self.n - 1 - q)

    def apply_1q(self, q: int, m: tuple) -> "Statevector":
        """m = ((a, b), (c, d)) 2x2 unitary."""
        _check_qubit(q, self.n)
        bit = self._bit(q)
        (a, b), (c, d) = m
        amp = self.amp
        for i in range(len(amp)):
            if i & bit:
                continue
            j = i | bit
            x, y = amp[i], amp[j]
            amp[i] = a * x + b * y
            amp[j] = c * x + d * y
        return self

    def h(self, q: int):
        s = 1.0 / math.sqrt(2.0)
        return self.apply_1q(q, ((s, s), (s, -s)))

    def rx(self, q: int, theta: float):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return self.apply_1q(q, ((c, -1j * s), (-1j * s, c)))

    def ry(self, q: int, theta: float):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return self.apply_1q(q, ((c, -s), (s, c)))

    def rz(self, q: int, theta: float):
        return self.apply_1q(q, ((cmath.exp(-0.5j * theta), 0),
                                  (0, cmath.exp(0.5j * theta))))

    def cnot(self, control: int, target: int):
        _check_qubit(control, self.n)
        _check_qubit(target, self.n)
        if control == target:
            raise ValueError("control and target must differ")
        cb, tb = self._bit(control), self._bit(target)
        amp = self.amp
        for i in range(len(amp)):
            if (i & cb) and not (i & tb):
                j = i | tb
                amp[i], amp[j] = amp[j], amp[i]
        return self

    def cz(self, q1: int, q2: int):
        _check_qubit(q1, self.n)
        _check_qubit(q2, self.n)
        b1, b2 = self._bit(q1), self._bit(q2)
        for i in range(len(self.amp)):
            if (i & b1) and (i & b2):
                self.amp[i] = -self.amp[i]
        return self

    def probabilities(self) -> list[float]:
        return [abs(a) ** 2 for a in self.amp]

    def expectation_z(self, q: int) -> float:
        """<Z_q> in [-1, 1]."""
        _check_qubit(q, self.n)
        bit = self._bit(q)
        return sum(((-1.0) if (i & bit) else 1.0) * abs(a) ** 2
                   for i, a in enumerate(self.amp))

    def fidelity(self, other: "Statevector") -> float:
        """|<psi|phi>|^2."""
        if self.n != other.n:
            raise ValueError("qubit count mismatch")
        inner = sum(a.conjugate() * b for a, b in zip(self.amp, other.amp))
        return abs(inner) ** 2

    def norm(self) -> float:
        return math.sqrt(sum(abs(a) ** 2 for a in self.amp))


class DensityMatrix:
    """Density-matrix simulator with depolarizing noise.

    rho is a flat list of 4^n complex numbers (row-major).
    Depolarizing channel after a gate on qubit q:
        rho -> (1-p) rho + p * (I_q/2 (x) Tr_q[rho])
    implemented exactly via partial trace + re-embedding.
    """

    def __init__(self, n_qubits: int):
        if not 1 <= n_qubits <= 7:
            raise ValueError("density matrix: n_qubits must be in [1, 7]")
        self.n = n_qubits
        self.dim = 1 << n_qubits
        self.rho: list[Complex] = [0j] * (self.dim * self.dim)
        self.rho[0] = 1.0 + 0j

    @classmethod
    def from_statevector(cls, sv: Statevector) -> "DensityMatrix":
        dm = cls(sv.n)
        d = dm.dim
        for i in range(d):
            for j in range(d):
                dm.rho[i * d + j] = sv.amp[i] * sv.amp[j].conjugate()
        return dm

    def _bit(self, q: int) -> int:
        return 1 << (self.n - 1 - q)

    def apply_1q(self, q: int, m: tuple) -> "DensityMatrix":
        """rho -> U rho U^dagger for a single-qubit U."""
        _check_qubit(q, self.n)
        bit, d = self._bit(q), self.dim
        (a, b), (c, dd) = m
        # left multiply rows
        rho = self.rho
        for col in range(d):
            for i in range(d):
                if i & bit:
                    continue
                j = i | bit
                x, y = rho[i * d + col], rho[j * d + col]
                rho[i * d + col] = a * x + b * y
                rho[j * d + col] = c * x + dd * y
        # right multiply by U^dagger (columns)
        ac, bc, cc, dc = a.conjugate(), b.conjugate(), c.conjugate(), dd.conjugate()
        for row in range(d):
            base = row * d
            for i in range(d):
                if i & bit:
                    continue
                j = i | bit
                x, y = rho[base + i], rho[base + j]
                rho[base + i] = x * ac + y * bc
                rho[base + j] = x * cc + y * dc
        return self

    def ry(self, q: int, theta: float):
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        return self.apply_1q(q, ((c, -s), (s, c)))

    def rz(self, q: int, theta: float):
        return self.apply_1q(q, ((cmath.exp(-0.5j * theta), 0),
                                  (0, cmath.exp(0.5j * theta))))

    def h(self, q: int):
        s = 1.0 / math.sqrt(2.0)
        return self.apply_1q(q, ((s, s), (s, -s)))

    def cnot(self, control: int, target: int):
        _check_qubit(control, self.n)
        _check_qubit(target, self.n)
        cb, tb, d = self._bit(control), self._bit(target), self.dim
        perm = []
        for i in range(d):
            perm.append(i ^ tb if (i & cb) else i)
        old = self.rho
        self.rho = [old[perm[i] * d + perm[j]] for i in range(d) for j in range(d)]
        return self

    def cz(self, q1: int, q2: int):
        b1, b2, d = self._bit(q1), self._bit(q2), self.dim
        sign = [-1.0 if (i & b1) and (i & b2) else 1.0 for i in range(d)]
        self.rho = [self.rho[i * d + j] * sign[i] * sign[j]
                    for i in range(d) for j in range(d)]
        return self

    def depolarize(self, q: int, p: float) -> "DensityMatrix":
        """Single-qubit depolarizing channel with strength p in [0, 1]."""
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        if p == 0.0:
            return self
        _check_qubit(q, self.n)
        bit, d = self._bit(q), self.dim
        rho = self.rho
        # reduced state on the rest: R[i][j] = rho[i][j] + rho[i|bit][j|bit]
        # for i, j with qubit q = 0. Then noise term = (I/2) (x) R.
        new = [0j] * (d * d)
        for i in range(d):
            for j in range(d):
                val = (1 - p) * rho[i * d + j]
                if (i & bit) == (j & bit):
                    i0, j0 = i & ~bit, j & ~bit
                    reduced = rho[i0 * d + j0] + rho[(i0 | bit) * d + (j0 | bit)]
                    val += p * 0.5 * reduced
                new[i * d + j] = val
        self.rho = new
        return self

    def expectation_z(self, q: int) -> float:
        _check_qubit(q, self.n)
        bit, d = self._bit(q), self.dim
        return sum(((-1.0) if (i & bit) else 1.0) * self.rho[i * d + i].real
                   for i in range(d))

    def purity(self) -> float:
        """Tr(rho^2): 1 for pure states, 1/2^n for maximally mixed."""
        d = self.dim
        return sum(abs(self.rho[i * d + j]) ** 2
                   for i in range(d) for j in range(d)).real

    def trace(self) -> float:
        d = self.dim
        return sum(self.rho[i * d + i] for i in range(d)).real
