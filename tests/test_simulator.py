import math

from quantum_regression.simulator import DensityMatrix, Statevector


def test_bell_state():
    sv = Statevector(2)
    sv.h(0)
    sv.cnot(0, 1)
    probs = sv.probabilities()
    assert abs(probs[0] - 0.5) < 1e-12
    assert abs(probs[3] - 0.5) < 1e-12
    assert abs(probs[1]) < 1e-12 and abs(probs[2]) < 1e-12
    assert abs(sv.expectation_z(0)) < 1e-12


def test_ry_rotation():
    sv = Statevector(1)
    sv.ry(0, math.pi)
    assert abs(sv.expectation_z(0) + 1.0) < 1e-12
    sv2 = Statevector(1)
    sv2.ry(0, math.pi / 2)
    assert abs(sv2.expectation_z(0)) < 1e-12


def test_cz_phase_and_fidelity():
    a = Statevector(2); a.h(0); a.h(1)
    b = Statevector(2); b.h(0); b.h(1); b.cz(0, 1)
    assert abs(a.fidelity(a) - 1.0) < 1e-12
    assert 0.0 <= a.fidelity(b) < 1.0


def test_norm_preserved():
    sv = Statevector(3)
    for q in range(3):
        sv.h(q); sv.ry(q, 0.7); sv.rz(q, -0.3)
    sv.cnot(0, 1); sv.cnot(1, 2); sv.cz(0, 2)
    assert abs(sv.norm() - 1.0) < 1e-12


def test_density_matrix_pure_then_noisy():
    sv = Statevector(2); sv.h(0); sv.cnot(0, 1)
    dm = DensityMatrix.from_statevector(sv)
    assert abs(dm.trace() - 1.0) < 1e-12
    assert abs(dm.purity() - 1.0) < 1e-9
    dm.depolarize(0, 1.0)
    dm.depolarize(1, 1.0)
    assert abs(dm.trace() - 1.0) < 1e-9
    assert abs(dm.purity() - 0.25) < 1e-9  # maximally mixed, 2 qubits
    assert abs(dm.expectation_z(0)) < 1e-9


def test_depolarizing_shrinks_expectation():
    dm = DensityMatrix(1)
    assert abs(dm.expectation_z(0) - 1.0) < 1e-12
    dm.depolarize(0, 0.4)
    assert abs(dm.expectation_z(0) - 0.6) < 1e-12
