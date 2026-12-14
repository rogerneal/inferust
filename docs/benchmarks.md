# Performance vs. statsmodels: MixedLM

`statsmodels`' `MixedLM` being much slower than R's `lme4` is a known, open
community complaint — fitting a random-intercept model that `lme4` handles in
milliseconds can take statsmodels several times longer on the same data. This
document quantifies the actual gap between `statsmodels.MixedLM` and
inferust's `mixed::MixedLinearModel` (exposed to Python as
`inferust.MixedLinear`), on the same machine, the same synthetic data, and
the same model (random intercept, REML), rather than relying on cross-library
anecdotes.

## How to reproduce

```bash
cd python
source .venv/bin/activate   # or: pip install statsmodels numpy maturin
maturin develop --release -q
python3 ../scripts/benchmark_mixedlm.py
```

The script generates grouped data with a known fixed-effect and
random-intercept structure at three sizes, fits both libraries on identical
data, and reports wall-clock fit time.

## Results

Measured in this repository's cloud dev container (so absolute numbers will
vary by machine; the *relative* gap is the point):

| Config                   | inferust (release) | statsmodels | Speedup |
|--------------------------|--------------------:|------------:|--------:|
| 200 obs / 20 groups      |               1.6 ms |      20.5 ms |  12.6x |
| 2,000 obs / 100 groups   |              12.0 ms |      78.9 ms |   6.6x |
| 10,000 obs / 400 groups  |              54.6 ms |     293.8 ms |   5.4x |

inferust is **5–13x faster** than statsmodels on this benchmark across an
order of magnitude of data sizes, with the gap narrowing (but not closing) as
data grows, consistent with both implementations having the same asymptotic
complexity in the number of groups but different constant factors.

## Why the gap exists

This isn't a difference in algorithm (both use REML via an EM-style
iteration over the random-intercept variance component); it comes from two
concrete implementation choices inferust made early on, found and fixed
within this crate's own test-driven performance work:

- **No full per-group submatrix materialization.** An earlier internal
  revision of inferust's own `MixedLinearModel` EM/profile-REML loop built a
  `DMatrix` per group via `from_rows` + per-row `clone_owned`, purely to sum
  a handful of scalars — the group-level sufficient statistics (`X'X`,
  `X'y`, counts) are accumulated directly instead, with no extra allocation
  per EM iteration.
- **A single shared IRLS/GLS kernel.** The REML log-likelihood, its
  derivative, and the final coefficient/variance solve all reuse the same
  per-group accumulation helper, rather than re-deriving per-group matrices
  at each of the multiple places the EM loop needs them.

Neither change altered the fitted values, standard errors, or log-likelihood
inferust reports — only how many intermediate allocations and redundant
matrix builds the inner loop performs per iteration. That's the general
shape of the performance bugs this project has found so far in its own
iterative estimators (the same pattern was also found and fixed in
`QuantileRegression`'s IRLS loop, and in `Gamma`/`InverseGaussian` GLM's
covariance accumulation) — not a fundamentally different algorithm, just
removing avoidable work from a hot loop that is already run to convergence.
