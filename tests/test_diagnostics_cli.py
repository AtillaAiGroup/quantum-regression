from quantum_regression.cli import main
from quantum_regression.data import DATASETS
from quantum_regression.diagnostics import barren_plateau_scan, gradient_variance
from quantum_regression.ensemble import HybridEnsemble
from quantum_regression.report import render_html


def test_datasets_deterministic():
    a = DATASETS["sine"](n=50)
    b = DATASETS["sine"](n=50)
    assert a.X == b.X and a.y == b.y


def test_gradient_variance_positive():
    r = gradient_variance(3, layers=2, samples=20)
    assert r["grad_variance"] > 0
    rows = barren_plateau_scan(qubits=(2, 4), layers_list=(1,), samples=20)
    assert len(rows) == 2


def test_hybrid_ensemble_weights_sum_to_one():
    ds = DATASETS["sine"](n=160)
    ens = HybridEnsemble(epochs=10).fit(ds.X[40:], ds.y[40:], ds.X[:40], ds.y[:40])
    assert abs(sum(ens.weights_.values()) - 1.0) < 1e-9
    assert len(ens.predict(ds.X[:5])) == 5


def test_cli_barren(capsys):
    assert main(["barren"]) == 0
    assert "Barren-plateau" in capsys.readouterr().out


def test_report_html():
    bench = {"datasets": {"sine": {
        "models": {"vqr": {"rmse": 0.2, "mae": 0.1, "r2": 0.9}},
        "ensemble_weights": {"vqr": 1.0},
        "noise_sweep": [{"noise_p": 0.0, "rmse": 0.2, "r2": 0.9}]}},
        "barren_plateau": [{"n_qubits": 2, "layers": 1,
                            "grad_variance": 0.1, "grad_std": 0.3}]}
    html = render_html(bench)
    assert "Quantum Regression" in html
    assert "No quantum-advantage claim" in html
