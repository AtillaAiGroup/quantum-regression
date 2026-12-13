"""Benchmark pipeline: every model, same split, honest comparison."""
from __future__ import annotations

from .data import DATASETS, train_test_split
from .diagnostics import barren_plateau_scan
from .ensemble import HybridEnsemble
from .kernel import QuantumKernelRidge, RBFKernelRidge, RidgeRegression
from .metrics import evaluate
from .vqr import VariationalQuantumRegressor


def run_dataset(name: str, n: int = 240, epochs: int = 80) -> dict:
    ds = DATASETS[name](n=n)
    train, test = train_test_split(ds)
    # carve validation from train for ensemble weights
    n_val = int(0.25 * len(train.y))
    X_tr, y_tr = train.X[n_val:], train.y[n_val:]
    X_val, y_val = train.X[:n_val], train.y[:n_val]
    d = len(ds.feature_names)

    models = {
        "ridge_linear": RidgeRegression(),
        "rbf_kernel_ridge": RBFKernelRidge(),
        "quantum_kernel_zz": QuantumKernelRidge("zz"),
        "quantum_kernel_iqp": QuantumKernelRidge("iqp"),
        "vqr": VariationalQuantumRegressor(d, layers=4, epochs=epochs),
    }
    results = {"dataset": name, "n_train": len(y_tr), "n_val": n_val,
               "n_test": len(test.y), "models": {}}
    fitted = {}
    for model_name, model in models.items():
        model.fit(X_tr, y_tr)
        fitted[model_name] = model
        results["models"][model_name] = evaluate(test.y, model.predict(test.X))

    ens = HybridEnsemble(epochs=epochs).fit(X_tr, y_tr, X_val, y_val)
    results["models"]["hybrid_ensemble"] = evaluate(test.y, ens.predict(test.X))
    results["ensemble_weights"] = ens.weights_

    # noise robustness of the trained VQR (depolarizing sweep)
    vqr = fitted["vqr"]
    results["noise_sweep"] = []
    for p in (0.0, 0.01, 0.03, 0.05, 0.10):
        pred = vqr.predict(test.X) if p == 0 else vqr.predict_noisy(test.X, p)
        m = evaluate(test.y, pred)
        results["noise_sweep"].append({"noise_p": p, "rmse": m["rmse"], "r2": m["r2"]})
    results["_test"] = test
    results["_ensemble"] = ens
    return results


def run_benchmark(n: int = 240, epochs: int = 80) -> dict:
    out = {"datasets": {}, "barren_plateau": barren_plateau_scan()}
    for name in DATASETS:
        out["datasets"][name] = run_dataset(name, n=n, epochs=epochs)
    return out


def format_dataset(results: dict) -> str:
    lines = [f"Dataset: {results['dataset']}  train={results['n_train']} "
             f"val={results['n_val']} test={results['n_test']}",
             f"{'model':<24}{'RMSE':>8}{'MAE':>8}{'R2':>8}"]
    for name, m in results["models"].items():
        lines.append(f"{name:<24}{m['rmse']:>8.3f}{m['mae']:>8.3f}{m['r2']:>8.3f}")
    lines.append("Ensemble weights: " + ", ".join(
        f"{k}={v:.1f}" for k, v in results["ensemble_weights"].items()))
    lines.append("VQR noise sweep (depolarizing p): " + "  ".join(
        f"p={r['noise_p']}: RMSE {r['rmse']:.3f}" for r in results["noise_sweep"]))
    return "\n".join(lines)


def format_barren(rows: list[dict]) -> str:
    lines = ["Barren-plateau scan: Var[d(mean Z)/d(theta0)] over random inits",
             f"{'qubits':>7}{'layers':>8}{'grad_var':>12}{'grad_std':>10}"]
    for r in rows:
        lines.append(f"{r['n_qubits']:>7}{r['layers']:>8}"
                     f"{r['grad_variance']:>12.5f}{r['grad_std']:>10.4f}")
    return "\n".join(lines)
