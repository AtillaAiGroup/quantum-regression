# Benchmark data

All datasets are **synthetic and seeded** (analytic target + Gaussian
noise), generated in `src/quantum_regression/data.py`. Features ~ U(−π, π).

| dataset | target | d | noise σ |
|---|---|---|---|
| sine | sin(x₁) + 0.5·cos(2x₂) | 2 | 0.08 |
| interaction | sin(x₁x₂/2) + 0.3·x₃²/π | 3 | 0.08 |
| radial | 2·exp(−(x₁²+x₂²)/4) − 0.5 | 2 | 0.06 |
| friedman | sin(πx₁′x₂′) + 2(x₃′−½)² + 0.5x₁′, x′∈[0,1] | 3 | 0.06 |

Default protocol: n=240, 70/30 train/test split (seed 7), then the
first 25% of train is carved out as validation for ensemble weights
(train 126 / val 42 / test 72). Every model sees identical splits.
Because targets include noise, the achievable R² ceiling is < 1.
