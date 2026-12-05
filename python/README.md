# inferust (Python bindings)

Python bindings for [inferust](https://github.com/rogerneal/inferust), a
statsmodels-style statistics library written in Rust.

This is an early slice of the full Rust crate: OLS, logistic regression, and
Poisson regression. More models will be added over time following the same
pattern.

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

## Building from source

This package is built with [maturin](https://www.maturin.rs/):

```bash
pip install maturin
maturin develop
```
