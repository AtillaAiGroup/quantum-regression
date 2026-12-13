import math

from quantum_regression.data import make_sine, train_test_split
from quantum_regression.feature_maps import FEATURE_MAPS
from quantum_regression.kernel import QuantumKernelRidge, RBFKernelRidge, RidgeRegression, solve_linear
from quantum_regression.metrics import evaluate, r2, rmse
from quantum_regression.vqr import VariationalQuantumRegressor


def test_solve_linear():
    x = solve_linear([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
    assert abs(x[0] - 1.0) < 1e-9 and abs(x[1] - 3.0) < 1e-9


def test_feature_maps_normalised():
    for name, fn in FEATURE_MAPS.items():
        sv = fn([0.4, -0.9, 1.2]) if name == "angle" else fn([0.4, -0.9, 1.2], reps=2)
        assert abs(sv.norm() - 1.0) < 1e-9, name


def test_metrics():
    assert rmse([1, 2], [1, 2]) == 0.0
    assert abs(r2([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-12
    assert r2([1, 2, 3], [2, 2, 2]) < 0.01


def test_classical_baselines_learn_sine():
    ds = make_sine(n=240)
    train, test = train_test_split(ds)
    rbf = RBFKernelRidge().fit(train.X, train.y)
    assert evaluate(test.y, rbf.predict(test.X))["r2"] > 0.8
    ridge = RidgeRegression().fit(train.X, train.y)
    assert evaluate(test.y, ridge.predict(test.X))["r2"] < 0.6


def test_quantum_kernel_learns_radialish():
    ds = make_sine(n=200)
    train, test = train_test_split(ds)
    qk = QuantumKernelRidge("angle").fit(train.X, train.y)
    assert evaluate(test.y, qk.predict(test.X))["r2"] > 0.4


def test_vqr_training_reduces_loss():
    ds = make_sine(n=120)
    train, test = train_test_split(ds)
    vqr = VariationalQuantumRegressor(2, layers=2, epochs=25).fit(train.X, train.y)
    assert vqr.loss_history_[-1] < vqr.loss_history_[0]
    preds = vqr.predict(test.X)
    assert len(preds) == len(test.y)
    assert all(math.isfinite(p) for p in preds)


def test_vqr_noise_changes_predictions():
    ds = make_sine(n=80)
    vqr = VariationalQuantumRegressor(2, layers=2, epochs=5).fit(ds.X, ds.y)
    clean = vqr.predict(ds.X[:10])
    noisy = vqr.predict_noisy(ds.X[:10], noise_p=0.2)
    assert clean != noisy
