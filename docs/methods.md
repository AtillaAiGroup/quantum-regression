# Methods

## Simulators
- **Statevector**: exact amplitudes, gates H/Rx/Ry/Rz/CNOT/CZ,
  ⟨Z_q⟩ readout, fidelity |⟨ψ|φ⟩|². Qubit 0 = most significant bit.
- **Density matrix**: ρ as a flat 4^n array; single-qubit depolarizing
  channel ρ → (1−p)ρ + p·(I_q/2 ⊗ Tr_q ρ) implemented exactly via
  partial trace. Purity Tr(ρ²) is reported in tests (1 = pure,
  1/2^n = maximally mixed).

## Models
1. **Variational Quantum Regressor (VQR)** — data re-uploading
   (Pérez-Salinas et al., 2020): each layer re-encodes x with Ry(0.8x),
   applies trainable Ry(θ) per qubit and a CNOT ring. Readout
   ŷ = a·mean_q⟨Z_q⟩ + b. Exact **parameter-shift gradients**
   (shift π/2), Adam optimiser. Optionally trained/evaluated under
   depolarizing noise on the density-matrix path.
2. **Quantum kernel ridge** — fidelity kernel K(x,x′)=|⟨φ(x)|φ(x′)⟩|²
   (Havlíček et al., *Nature* 2019) with ZZ / IQP-style / angle feature
   maps; dual ridge solve by Gaussian elimination. Input scale 0.5 and
   λ=0.05 defaults were chosen on the synthetic benchmarks (documented
   in the README — tune them for your data).
3. **Classical baselines** — linear ridge and RBF kernel ridge, same
   splits, always shown. At 2–3 qubits / ~126 training points the RBF
   baseline is strong; that is the honest context for every quantum
   number here.
4. **Hybrid ensemble** — VQR + quantum kernel + RBF, blend weights by
   exhaustive simplex grid search (step 0.1) on a validation split.

## Diagnostics
- **Barren plateaus**: Var[∂⟨Z₀⟩/∂θ₀] over random initialisations vs
  qubit count/depth (McClean et al., 2018), exact parameter-shift.
- **Noise sweep**: trained VQR re-evaluated at depolarizing
  p ∈ {0, .01, .03, .05, .10}.

## What this is not
Exact classical simulation of tiny circuits. No quantum advantage is
claimed or expected at this scale; the value is a transparent,
dependency-free codebase where every gradient, kernel and noise
channel can be inspected line by line.
