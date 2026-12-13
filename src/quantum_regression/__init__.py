"""Quantum Regression: variational quantum regression, quantum
kernels and hybrid ensembles -- exact simulation, stdlib only.

No quantum-advantage claim: classical ridge/RBF baselines ship in the
same package and are benchmarked side by side.
"""
from .data import DATASETS, make_friedman, make_interaction, make_radial, make_sine
from .diagnostics import barren_plateau_scan, gradient_variance
from .ensemble import HybridEnsemble
from .kernel import QuantumKernelRidge, RBFKernelRidge, RidgeRegression
from .pipeline import run_benchmark, run_dataset
from .simulator import DensityMatrix, Statevector
from .vqr import VariationalQuantumRegressor

__version__ = "0.1.0"
__all__ = [
    "DATASETS", "make_sine", "make_interaction", "make_radial", "make_friedman",
    "barren_plateau_scan", "gradient_variance", "HybridEnsemble",
    "QuantumKernelRidge", "RBFKernelRidge", "RidgeRegression",
    "run_benchmark", "run_dataset", "DensityMatrix", "Statevector",
    "VariationalQuantumRegressor", "__version__",
]
