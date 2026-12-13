# Quantum Regression: Variational Circuits, Quantum Kernels and Hybrid Ensembles under Noise

![Measured results](docs/assets/results.svg)

![Architecture](docs/assets/architecture.svg)


[![CI](https://github.com/AtillaAiGroup/quantum-regression/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/quantum-regression/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

**AtillAI** · [atillai.ir](https://atillai.ir)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtillaAiGroup/quantum-regression/blob/main/notebooks/quantum_regression.ipynb)

## Abstract

We release a dependency-free implementation and controlled benchmark of
quantum regression methods under exact simulation: a variational quantum
regressor (VQR) with data re-uploading and parameter-shift gradients,
fidelity-kernel ridge regression with ZZ and IQP-style feature maps, and a
hybrid quantum–classical ensemble whose blend weights are selected on
validation data. All quantum models are evaluated against linear ridge and
RBF kernel ridge on identical splits across four seeded synthetic regression
tasks with known ground truth. We additionally characterise (i) degradation
of the trained VQR under exact depolarizing noise via density-matrix
simulation, and (ii) barren-plateau behaviour through gradient-variance
scaling in qubit count and circuit depth. At the scale studied (2–3 qubits,
126 training points), the RBF kernel is the strongest single model; the IQP
quantum kernel exceeds it on one task and the hybrid ensemble improves over
both constituents on two tasks. No quantum advantage is claimed; the
contribution is a fully inspectable, reproducible reference implementation
in which every gradient, kernel and noise channel is explicit.

## Method

**Simulators.** Exact statevector simulation (H, Rx, Ry, Rz, CNOT, CZ;
⟨Z⟩ readout; fidelity) and exact density-matrix simulation with the
single-qubit depolarizing channel
ρ → (1−p)ρ + p·(I_q/2 ⊗ Tr_q ρ), implemented via partial trace.

**Variational quantum regressor.** Each of 4 layers re-encodes the input
(Ry(0.8x), data re-uploading [2]), applies trainable Ry(θ) rotations and a
CNOT ring. Readout ŷ = a·mean_q⟨Z_q⟩ + b. Gradients are exact
parameter-shift estimates [4]; optimisation is Adam with 3 restarts selected
by training loss (seed sensitivity is substantial and is reported, not
hidden).

**Quantum kernel ridge.** K(x, x′) = |⟨φ(x)|φ(x′)⟩|² [1] with ZZ, IQP-style
and angle feature maps; dual ridge solve by Gaussian elimination
(λ = 0.05, input scale 0.5).

**Hybrid ensemble.** VQR + IQP quantum kernel + RBF kernel; weights by
exhaustive simplex grid search (step 0.1) on a validation split.

**Diagnostics.** Gradient variance Var[∂(mean Z)/∂θ₀] over 60 random
initialisations for 2–6 qubits and depths 1/3 [3]; depolarizing-noise sweep
p ∈ {0, 0.01, 0.03, 0.05, 0.10} applied to the trained VQR.

Full details: [docs/methods.md](docs/methods.md) ·
[docs/data.md](docs/data.md).

## Experiments

Four synthetic tasks (analytic target + Gaussian noise, n = 240,
train/val/test = 126/42/72, identical splits for all models; test R²,
higher is better):

| dataset | ridge | RBF kernel | Q-kernel ZZ | Q-kernel IQP | VQR | hybrid |
|---|---|---|---|---|---|---|
| sine | 0.514 | **0.973** | 0.572 | 0.653 | 0.692 | **0.973** |
| interaction | −0.072 | **0.873** | −0.136 | 0.721 | −0.528 | **0.873** |
| radial | −0.025 | 0.977 | 0.759 | 0.915 | 0.743 | **0.981** |
| friedman | 0.748 | 0.942 | −0.023 | **0.951** | 0.078 | **0.954** |

**Findings.** (1) RBF kernel ridge dominates at this scale. (2) Feature-map
choice is decisive: the IQP map is competitive throughout and best on
`friedman`, whereas the ZZ map with default scaling is weak. (3) The VQR is
the weakest learner — few parameters and a difficult optimisation landscape.
(4) The hybrid ensemble improves on its constituents only when a quantum
member earns validation weight (radial, friedman).

**Barren plateaus.** Gradient variance decreases monotonically with qubit
count and depth (layers = 3: 0.104 at 2 qubits → 0.004 at 6 qubits),
reproducing the scaling predicted by McClean et al. [3].

**Noise.** Depolarizing noise degrades the trained VQR where it fits well
(sine RMSE 0.452 → 0.689 and radial 0.239 → 0.379 at p = 0.10). Where the VQR underfits, small
noise marginally reduces RMSE, consistent with a regularisation effect;
values are reported as measured.

## Reproduce

```bash
git clone https://github.com/AtillaAiGroup/quantum-regression
cd quantum-regression
PYTHONPATH=src python3 -m quantum_regression benchmark --report dashboard.html
PYTHONPATH=src python3 -m quantum_regression demo --dataset interaction
PYTHONPATH=src python3 -m quantum_regression barren
python3 -m pytest tests/ -q        # pytest is the only test dependency
```

```python
from quantum_regression import VariationalQuantumRegressor, make_sine
from quantum_regression.data import train_test_split
from quantum_regression.metrics import evaluate

ds = make_sine()
train, test = train_test_split(ds)
model = VariationalQuantumRegressor(2, layers=4, epochs=80).fit(train.X, train.y)
print(evaluate(test.y, model.predict(test.X)))
```

Runtime dependencies: none (Python ≥ 3.10 standard library only).

## Repository structure

```
src/quantum_regression/
  simulator.py      statevector + density-matrix simulation, depolarizing noise
  feature_maps.py   angle / ZZ / IQP-style feature maps
  vqr.py            variational quantum regressor (parameter-shift, Adam)
  kernel.py         quantum kernel ridge; ridge and RBF baselines
  ensemble.py       hybrid quantum–classical ensemble
  diagnostics.py    barren-plateau gradient-variance scan
  data.py           seeded synthetic benchmarks
  pipeline.py       benchmark protocol
  report.py         HTML dashboard generation
  cli.py            command-line interface
tests/  docs/  examples/  notebooks/
```

## References

[1] V. Havlíček et al., "Supervised learning with quantum-enhanced feature
spaces," *Nature* 567, 209–212 (2019).

[2] A. Pérez-Salinas et al., "Data re-uploading for a universal quantum
classifier," *Quantum* 4, 226 (2020).

[3] J. R. McClean et al., "Barren plateaus in quantum neural network
training landscapes," *Nature Communications* 9, 4812 (2018).

[4] M. Schuld et al., "Evaluating analytic gradients on quantum hardware,"
*Physical Review A* 99, 032331 (2019).

## Citation

```bibtex
@software{atillai_quantum_regression_2026,
  author       = {{AtillAI}},
  title        = {Quantum Regression: Variational Circuits, Quantum Kernels
                  and Hybrid Ensembles under Noise},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/AtillaAiGroup/quantum-regression}
}
```

## چکیده (فارسی)

پیاده‌سازی بدون وابستگی و بنچمارک کنترل‌شده روش‌های رگرسیون کوانتومی تحت
شبیه‌سازی دقیق: رگرسور کوانتومی وردشی با بازبارگذاری داده و گرادیان
پارامتر-شیفت، رگرسیون هسته وفاداری با نگاشت‌های ZZ و IQP، و ترکیب هیبریدی
کوانتومی–کلاسیک؛ همراه با تحلیل اثر نویز دپولاریزه و مقیاس‌پذیری واریانس
گرادیان (فلات بایرن). در مقیاس مطالعه‌شده، هسته RBF قوی‌ترین مدل منفرد است
و هیچ ادعای برتری کوانتومی مطرح نمی‌شود.

## Licence

MIT. Research software; exact simulation of small circuits only.
Developed by [AtillAI](https://atillai.ir).
