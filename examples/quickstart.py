"""Quickstart: train a VQR and a quantum kernel on the sine benchmark."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from quantum_regression import QuantumKernelRidge, VariationalQuantumRegressor, make_sine
from quantum_regression.data import train_test_split
from quantum_regression.metrics import evaluate

ds = make_sine()
train, test = train_test_split(ds)

vqr = VariationalQuantumRegressor(2, layers=3, epochs=60).fit(train.X, train.y)
print("VQR           ", evaluate(test.y, vqr.predict(test.X)))

qk = QuantumKernelRidge("zz").fit(train.X, train.y)
print("Quantum kernel", evaluate(test.y, qk.predict(test.X)))
