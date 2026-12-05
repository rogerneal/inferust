# inferust (Python bindings)

Python bindings for [inferust](https://github.com/rogerneal/inferust), a
statsmodels-style statistics library written in Rust.

This is a growing slice of the full Rust crate: OLS, WLS, logistic, Probit,
Poisson, Gamma, InverseGaussian, NegativeBinomial, MultinomialLogit,
OrderedLogit, ZeroInflatedPoisson, KaplanMeier, CoxPh, MixedLinear, and Gee.
More models (time series, panel fixed-effects) will be added over time
following the same pattern.

```python
import inferust

model = inferust.Ols()
result = model.fit([[1.0], [2.0], [3.0], [4.0], [5.0]], [2.1, 3.9, 6.2, 7.8, 10.1])
print(result.coefficients)
print(result.summary())
```

```python
import inferust

model = inferust.Logistic()
result = model.fit(x, y)
print(result.coefficients, result.p_values)
```

```python
import inferust

# Weighted least squares
result = inferust.Wls().fit(x, y, weights)

# Binary probit
result = inferust.Probit().fit(x, binary_y)

# Gamma / inverse-Gaussian GLMs for positive, right-skewed outcomes
result = inferust.Gamma().fit(x, positive_y)
result = inferust.InverseGaussian().fit(x, positive_y)

# Overdispersed counts
result = inferust.NegativeBinomial().fit(x, count_y)

# Unordered / ordered categorical outcomes
result = inferust.MultinomialLogit().fit(x, class_labels)
result = inferust.OrderedLogit().fit(x, ordered_labels)

# Counts with excess zeros (separate count + inflation design matrices)
result = inferust.ZeroInflatedPoisson().fit(x, count_y, inflation_x)

# Survival analysis
km = inferust.KaplanMeier().fit(times, event_indicators)
cox = inferust.CoxPh().fit(times, event_indicators, x)

# Random-intercept mixed linear model
result = inferust.MixedLinear().fit_random_intercept(x, y, groups)

# Population-averaged GEE (binomial or poisson family)
result = inferust.Gee(family="poisson").fit(x, y, clusters)
```

## Building from source

This package is built with [maturin](https://www.maturin.rs/):

```bash
pip install maturin
maturin develop
```
