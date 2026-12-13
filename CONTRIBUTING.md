# Contributing

Issues and PRs welcome. Ground rules:

1. **Zero runtime dependencies** — stdlib Python ≥ 3.10 only
   (pytest is test-only).
2. **Honest benchmarks** — any new quantum model ships next to the
   classical ridge/RBF baselines on identical splits; no
   quantum-advantage claims from small exact simulations.
3. **Tests** — `python -m pytest tests/ -q` must pass; add a test for
   new gates/models (check normalisation / trace / purity invariants).
4. Keep circuits small and documented; cite the paper behind a method.
