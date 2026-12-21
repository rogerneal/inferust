# inferust

[![Crates.io](https://img.shields.io/crates/v/inferust.svg)](https://crates.io/crates/inferust)
[![Docs.rs](https://docs.rs/inferust/badge.svg)](https://docs.rs/inferust)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/rogerneal/inferust/ci.yml?branch=master)](https://github.com/rogerneal/inferust/actions)

Fit statistical models in Rust and get a full summary: coefficients, standard errors, p-values, confidence intervals, and fit statistics.

inferust is a statsmodels-style library. You can run OLS and other regressions, GLMs, time series, survival models, and hypothesis tests without leaving Rust.

A growing slice (OLS, WLS, logistic, Probit, Poisson, Gamma, InverseGaussian, Tweedie, NegativeBinomial, MultinomialLogit, OrderedLogit, ZeroInflatedPoisson, ZeroInflatedNegativeBinomial, KaplanMeier, CoxPh, MixedLinear, GlmmBinomial, GlmmPoisson, GlmmGamma, GlmmNegativeBinomial, Gee, Arima, Sarima, Sarimax, Var, Vecm, Varmax, Gam, Iv2Sls, LocalLevelModel, RobustLinearModel, ExponentialSmoothing, Stl, PropensityScore, MiceImputer, TTestPower, TTestIndPower, NormalIndPower, FTestAnovaPower, QuantileRegression, Ridge, Lasso, ElasticNet, RollingOls, RecursiveOls, Gls, Fgls, and PanelOls, plus a formula-based `DataFrame` (now covering the full model surface: OLS, WLS, quantile, logistic, Poisson, Probit, negative binomial, multinomial/ordered logit, zero-inflated Poisson, Gamma, inverse-Gaussian, Huber robust, panel fixed/random effects, and mixed models), hypothesis tests, contingency tables, regression diagnostics, MANOVA, PCA, seasonal decomposition, evaluation metrics, correlation, descriptive statistics, imputation, proportion inference, a full-featured SVG/ASCII `Plot` builder, and panel random effects / Hausman specification testing) is also usable directly from **Python**, via `pip install inferust`; see [Installation → Python](#python) below.

---

## Features

| Module | What you get | Python equivalent |
|--------|-------------|-------------------|
| `regression::Ols` / `Wls` / `Gls` / `Fgls` / `QuantileRegression` | OLS, weighted least squares, GLS with known covariance, AR(1) feasible GLS, and quantile regression with fast/stable solvers, robust/HAC/cluster SEs, confidence intervals, influence diagnostics, residual diagnostics, Durbin-Watson, Jarque-Bera, condition numbers, t/z stats, p-values, R², adj-R², pseudo R¹, F-stat, AIC, BIC | `statsmodels.OLS().fit()`, `statsmodels.WLS().fit()`, `statsmodels.GLS().fit()`, `statsmodels.GLSAR()`, `statsmodels.QuantReg().fit()` |
| `regression::RollingOls` / `RecursiveOls` | Rolling-window coefficient paths and recursive OLS with CUSUM stability diagnostics | `statsmodels.regression.rolling.RollingOLS`, `statsmodels.regression.recursive_ls.RecursiveLS` basics |
| `regression::Ridge` / `Lasso` / `ElasticNet` | L2/L1/mixed-penalty regularized regression (closed-form ridge, coordinate-descent lasso/elastic net), never penalizing the intercept | `statsmodels.OLS().fit_regularized()`, scikit-learn's `Ridge`/`Lasso`/`ElasticNet` |
| `regression::RidgeCV` / `LassoCV` / `ElasticNetCV` | k-fold cross-validated selection of the regularization strength (and, for elastic net, the L1 ratio), refit on the full data at the selected hyperparameters | scikit-learn's `RidgeCV`/`LassoCV`/`ElasticNetCV` |
| `hypothesis::ttest` | One-sample, two-sample Welch, paired t-tests with 95% CI | `scipy.stats.ttest_*` |
| `hypothesis::chisq` / `contingency` | Goodness-of-fit, independence, 2x2 odds/risk ratios, McNemar, and CMH | `scipy.stats.chisquare`, `chi2_contingency`, `statsmodels.stats.contingency_tables` |
| `hypothesis::anova` | One-way ANOVA table (SS, MS, F, p) and two-way factorial ANOVA with interaction, Type I and Type II sums of squares | `scipy.stats.f_oneway`, `statsmodels.stats.anova.anova_lm` |
| `hypothesis::tukey` | Tukey HSD post-hoc pairwise comparisons (Tukey-Kramer adjusted) | `statsmodels.stats.multicomp.pairwise_tukeyhsd` |
| `hypothesis::multicomp` | Multiple-testing p-value correction (Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli) | `statsmodels.stats.multitest.multipletests` |
| `descriptive::Summary` | mean, std, variance, min/max, quartiles, skewness, excess kurtosis | `pd.Series.describe()` |
| `data::DataFrame` | named numeric/string columns, `formula!` macro, `Design` matrices, and formula-based OLS/WLS/quantile/GLM/panel/robust/mixed fitting plus `predict` / `predict_interval` | `statsmodels.formula.api` basics |
| `glm::Logistic` / `Poisson` / `Gamma` | binary logistic, Poisson count, and Gamma (positive continuous) regression with MLE/IRLS estimates, Wald inference, covariance, residual diagnostics, likelihood-ratio tests, prediction intervals, classification metrics, and post-estimation helpers | `statsmodels.Logit().fit()`, `statsmodels.GLM(..., Poisson()).fit()`, `statsmodels.GLM(..., Gamma()).fit()` |
| `glm::Tweedie` | compound Poisson-Gamma regression for responses with an exact-zero mass plus a continuous positive tail (insurance claim severity, zero-heavy spend) | `statsmodels.GLM(..., Tweedie(var_power=p)).fit()` |
| `mixed::GlmmBinomial` / `GlmmPoisson` / `GlmmGamma` / `GlmmNegativeBinomial` | generalized linear mixed models: a GLM with a random intercept (and optional random slope) per group, fit via PQL; `GlmmNegativeBinomial` additionally estimates the NB2 dispersion `alpha` | no direct equivalent — statsmodels has no GLMM, and the `glmm` crate has no mixed negative-binomial model; closest is R's `lme4::glmer` / `glmer.nb` |
| `discrete::ZeroInflatedNegativeBinomial` | overdispersed, zero-heavy count regression (ZIP's variance assumption often underfits real count data) | `statsmodels.discrete.count_model.ZeroInflatedNegativeBinomialP` |
| `gam::GaussianGam` / `LogisticGam` / `PoissonGam` | additive regression with spline basis expansion, for a Gaussian, binary, or count response, with statsmodels-style summaries on the expanded design | `statsmodels.gam.GLMGam` with the matching family |
| `gmm::Iv2Sls` | instrumental variables regression via two-stage least squares with t inference and summary output | `statsmodels.sandbox.regression.gmm.IV2SLS`, `statsmodels.gmm` basics |
| `discrete` | Probit, ordered logit, negative binomial, multinomial logit, and zero-inflated Poisson starters | `statsmodels.discrete` basics |
| `glm_family` | generic Gaussian/Binomial/Poisson/Gamma GLM dispatch | `statsmodels.GLM` basics |
| `multivariate` | one-way MANOVA and PCA starters | `statsmodels.multivariate` basics |
| `imputation` | mean imputation and MICE-style chained equations | `statsmodels.imputation.mice` basics |
| `treatment` | propensity scores, IPW ATE/ATT, and balance diagnostics | `statsmodels.treatment` basics |
| `statespace` | linear-Gaussian Kalman filter, RTS smoother, `Z`/`T`/`R`/`H`/`Q` accessors, and forecasts | `statsmodels.tsa.statespace` basics |
| `time_series` | AR, ARIMA, SARIMA/SARIMAX, VAR, VECM, VARMAX starters plus ACF, PACF, Ljung-Box, ADF, and KPSS diagnostics, and forecast standard errors with confidence intervals for ARIMA/SARIMA/VAR | `statsmodels.tsa` basics, `get_forecast().conf_int()`, `VARResults.forecast_interval` |
| `seasonal` | classical seasonal decomposition (additive and multiplicative centered moving averages) and STL | `statsmodels.tsa.seasonal.seasonal_decompose`, `STL` |
| `smoothing` | simple exponential smoothing, Holt's linear and damped trend, and Holt-Winters additive/multiplicative seasonality with fitted values, SSE, and forecasts | `statsmodels.tsa.holtwinters` |
| `power` | power and sample-size solving for one/two-sample t-tests, two-sample z-tests, and one-way ANOVA, plus noncentral t/F/χ² CDFs | `statsmodels.stats.power` |
| `proportion` | one- and two-sample proportion z-tests, five confidence-interval methods (normal, Wilson, Clopper-Pearson, Agresti-Coull, Jeffreys), and Cohen's h | `statsmodels.stats.proportion` |
| `graphics` | dependency-light SVG line, scatter, residual, and ACF plots | `statsmodels.graphics` basics |
| `diagnostics` | VIF, Breusch-Pagan, White, RESET diagnostics | `statsmodels.stats.diagnostic`, `outliers_influence` basics |
| `evaluation` | regression metrics; classification metrics (confusion matrix, ROC AUC/curve, precision-recall curve/average precision, log loss, Brier score); k-fold/train-test-split/cross-validation utilities; bootstrap intervals for the mean or an arbitrary statistic; permutation tests | `sklearn.metrics`, `sklearn.model_selection`, `scipy.stats.bootstrap`/`permutation_test` |
| `preprocessing::StandardScaler` / `MinMaxScaler` | fit/transform/inverse_transform feature scaling: zero-mean unit-variance standardization, and rescaling into an arbitrary `[min, max]` range | `sklearn.preprocessing.StandardScaler`, `MinMaxScaler` |
| `robust` | Huber, Tukey biweight, and Hampel robust linear regression | `statsmodels.RLM` basics |
| `gee` | independence-working-correlation GEE starters | `statsmodels.GEE` basics |
| `mixed` | random-intercept mixed linear model starter | `statsmodels.MixedLM` basics |
| `survival::CoxPh` / `KaplanMeier` | Cox proportional-hazards regression (Breslow or Efron tie handling via `.efron_ties()`), Schoenfeld residuals and a Grambsch-Therneau-style proportional-hazards test, and the Kaplan-Meier survival curve estimator | `statsmodels.PHReg(..., ties=...)`, `statsmodels.SurvfuncRight`, `lifelines.CoxPHFitter.compute_residuals(kind="schoenfeld")` / `cox.zph` |
| `survival::AftRegression` | parametric accelerated failure time regression: Weibull, log-normal, or exponential error, fit by MLE | `lifelines.WeibullAFTFitter`, `LogNormalAFTFitter` |
| `pls::PlsRegression` | partial least squares regression (NIPALS) for collinear or high-dimensional predictors | `sklearn.cross_decomposition.PLSRegression` |
| `cluster::KMeans` / `AgglomerativeClustering` | k-means++ clustering with multiple restarts, and hierarchical clustering (single/complete/average/Ward linkage) | `sklearn.cluster.KMeans`, `sklearn.cluster.AgglomerativeClustering` |
| `tree::DecisionTreeRegressor` / `DecisionTreeClassifier` / `RandomForest` | CART decision trees and bagged random forests, for regression and binary classification | `sklearn.tree.DecisionTree*`, `sklearn.ensemble.RandomForest*` |
| `tree::GradientBoostingRegressor` / `GradientBoostingClassifier` | gradient-boosted decision trees (Friedman's algorithm; squared-error or binary log-loss) | `sklearn.ensemble.GradientBoosting*` |
| `cluster::Dbscan` | density-based clustering (core points, density-reachability, noise) | `sklearn.cluster.DBSCAN` |
| `naive_bayes::GaussianNB` / `MultinomialNB` / `BernoulliNB` | Naive Bayes classifiers for continuous, count, and binary-presence features | `sklearn.naive_bayes.{GaussianNB,MultinomialNB,BernoulliNB}` |
| `calibration::PlattScaling` / `IsotonicRegression` | probability calibration: sigmoid (Platt) and pool-adjacent-violators isotonic regression | `sklearn.calibration.CalibratedClassifierCV` |
| `survival::concordance_index` | Harrell's C-index for censored survival data | `sksurv.metrics.concordance_index_censored` |
| `imputation::KnnImputer` | k-nearest-neighbors missing-value imputation | `sklearn.impute.KNNImputer` |
| `evaluation::permutation_importance` / `grid_search` | model-agnostic permutation feature importance, and a generic cross-validated hyperparameter search | `sklearn.inspection.permutation_importance`, `sklearn.model_selection.GridSearchCV` |
| `time_series::auto_arima` | automatic `(p, d, q)` order selection via ADF-guided differencing and an AIC/BIC-ranked grid search | `pmdarima.auto_arima`, R's `forecast::auto.arima` |
| `panel` | entity FE, time FE, two-way FE, random effects (Swamy–Arora), and Hausman FE vs RE | `linearmodels.panel.PanelOLS`, `RandomEffects` |
| `correlation` | Pearson, Spearman, full correlation matrix | `df.corr()` |

Fitted-model persistence (save/reload via `serde`) is available for a representative set of result types — regression, trees/ensembles, clustering, PCA, Naive Bayes, and calibration — behind the optional `serde` Cargo feature.

---

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
inferust = "0.9"
```

### Python

A growing slice of the crate (`Ols`, `Wls`, `Logistic`, `Probit`, `Poisson`,
`Gamma`, `InverseGaussian`, `NegativeBinomial`, `MultinomialLogit`,
`OrderedLogit`, `ZeroInflatedPoisson`, `KaplanMeier`, `CoxPh`, `MixedLinear`,
`Gee`, `Arima`, `Sarima`, `Sarimax`, `Var`, `Vecm`, `Varmax`, `Gam`,
`LogisticGam`, `PoissonGam`,
`Iv2Sls`, `LocalLevelModel`, `RobustLinearModel`, `ExponentialSmoothing`,
`Stl`, `PropensityScore`, `MiceImputer`, `TTestPower`, `TTestIndPower`,
`NormalIndPower`, `FTestAnovaPower`, `Plot`, `PanelOls`, plus hypothesis tests,
contingency tables, regression diagnostics, MANOVA, PCA, seasonal
decomposition, evaluation metrics, correlation, descriptive statistics,
imputation, proportion inference, a full-featured SVG/ASCII `Plot` builder, and panel random effects / Hausman specification testing) is available to Python, published on PyPI as
[`inferust`](https://pypi.org/project/inferust/), with type stubs for
IDE/mypy support:

```bash
pip install inferust   # or: uv pip install inferust
```

```python
import inferust

result = inferust.Ols().fit(x, y)
print(result.summary())

result = inferust.Logistic().fit(x, binary_y)
result = inferust.Probit().fit(x, binary_y)
result = inferust.Gamma().fit(x, positive_y)

# R-style formula API
df = inferust.DataFrame()
df.add_column("y", y)
df.add_column("x1", x1)
result = df.ols("y ~ x1")
```

The bindings are built with [PyO3](https://pyo3.rs)/[maturin](https://www.maturin.rs/)
from [`python/`](python/); to build from source instead of installing the
published wheel:

```bash
cd python
pip install maturin   # or: uv pip install maturin
maturin develop
```

More models will be added to the Python surface following the same pattern.

---

## Quick start

### OLS Regression

```rust
use inferust::regression::Ols;

let x = vec![
    vec![2.0, 3.1],
    vec![5.0, 3.7],
    vec![8.0, 3.5],
    vec![11.0, 3.6],
];
let y = vec![55.0, 70.0, 80.0, 90.0];

let result = Ols::new()
    .with_feature_names(vec!["hours_studied".into(), "prior_gpa".into()])
    .fit(&x, &y)
    .unwrap();

result.print_summary();
```

Output:
```
═══════════════════════════════════════════════════════════════════
                     OLS Regression Results
═══════════════════════════════════════════════════════════════════
 Dep. variable: y          Observations  : 4
 R²           : 0.998102   Adj. R²       : 0.994305
 F-statistic  : 262.7732   F p-value     : 0.039405
 AIC          : 14.7316    BIC           : 12.0167
───────────────────────────────────────────────────────────────────
Variable               Coef       Std Err         t      P>|t|
───────────────────────────────────────────────────────────────────
const              -5.654762    5.033740    -1.1234   0.460565
hours_studied       4.130952    0.177951    23.2141   0.027430  *
prior_gpa           8.166667    1.490421     5.4793   0.115581
───────────────────────────────────────────────────────────────────
 Significance codes:  *** p<0.001  ** p<0.01  * p<0.05  . p<0.1
═══════════════════════════════════════════════════════════════════
```

The printed OLS/WLS summary also includes statsmodels-style residual diagnostics
out of the box: Durbin-Watson, Jarque-Bera with `Prob(JB)`, residual skewness,
kurtosis, and the design-matrix condition number.

### Formula-based fitting

```rust
use inferust::data::DataFrame;

let frame = DataFrame::new()
    .with_column("hours", vec![2.0, 5.0, 8.0, 11.0]).unwrap()
    .with_column("gpa", vec![3.1, 3.7, 3.5, 3.6]).unwrap()
    .with_column("score", vec![55.0, 70.0, 80.0, 90.0]).unwrap();

let result = frame.ols("score ~ hours + gpa").unwrap();
```

Formula support includes numeric `response ~ x1 + x2` terms, treatment dummy expansion for numeric-coded or string categorical columns with `C(group)`, interactions, offsets, and no-intercept formulas. The same frame also fits `gamma`, `glm(family)`, `quantile`, `robust`, `panel_fe` / `panel_re`, and `mixed`, and can `predict` / `predict_interval` from a fitted result.

Every other model (GLMs, GAM/IV, panel, discrete/multivariate/treatment, time series, hypothesis tests, and more) follows the same `::new().fit(&x, &y)` shape — see **[EXAMPLES.md](EXAMPLES.md)** for a runnable snippet per module, or [docs.rs](https://docs.rs/inferust) for the full API with doctested examples on every public type.

---

## OLS builder options

```rust
use inferust::regression::{Ols, OlsCovariance, OlsSolver};

let result = Ols::new()                         // intercept on by default
    .with_feature_names(vec!["x1".into()])        // label columns
    .with_solver(OlsSolver::Cholesky)             // default fast path
    .with_covariance(OlsCovariance::Hc1)          // robust standard errors
    .fit(&x, &y)
    .unwrap();

let intervals = result.confidence_intervals(0.05).unwrap();
let influence = result.influence();
let diagnostics = result.diagnostics().unwrap();

Ols::new()
    .stable()                                    // SVD solver for tougher designs
    .robust()                                    // shorthand for HC1 covariance
    .fit(&x, &y)
    .unwrap();
```

`inferust` defaults to a Cholesky solve of the normal system; call `.stable()` / `.with_solver(OlsSolver::Svd)` for tougher or poorly conditioned designs. `OlsResult` also exposes `.predict(&x)` and all raw fields (`coefficients`, `residuals`, `r_squared`, `p_values`, etc.) for programmatic use. The test suite pins statsmodels-derived reference values for every reported statistic.

---

## Benchmarks

Reproducible benchmark scripts compare `inferust` with Python `statsmodels` on
deterministic synthetic data (`cargo run --release --example bench_all` /
`bench_ols` / `bench_smoke`, with matching `scripts/bench_*.py` counterparts).
See [bench/README.md](bench/README.md) for full commands and Docker-based
reproducible runs.

**inferust vs statsmodels (same synthetic data, 10,000 rows, release build,
measured 2026-12-06 via `cargo run --release --example bench_all` /
`scripts/bench_all_statsmodels.py` on this machine):**

| Estimator | inferust median | statsmodels median | Result |
|---|---:|---:|---|
| ols | 1.028 ms | 2.071 ms | 2.0× faster |
| wls | 0.782 ms | 1.055 ms | 1.3× faster |
| ridge | 0.457 ms | 0.836 ms | 1.8× faster |
| lasso | 0.521 ms | 3.448 ms | 6.6× faster |
| elastic_net | 0.487 ms | 4.823 ms | 9.9× faster |
| quantile_reg | 181.650 ms | 31.534 ms | 5.8× **slower** |
| rolling_ols | 39.398 ms | 592.434 ms | 15.0× faster |
| recursive_ols | 2.237 ms | 48.715 ms | 21.8× faster |
| fgls | 3.327 ms | 3.429 ms | ~parity |
| robust_lm | 6.658 ms | 21.533 ms | 3.2× faster |
| logistic | 4.609 ms | 8.909 ms | 1.9× faster |
| poisson | 4.685 ms | 7.273 ms | 1.6× faster |
| gamma_glm | 654.497 ms | 8.613 ms | 76.0× **slower** |
| probit | 3.614 ms | 9.799 ms | 2.7× faster |
| neg_binomial | 9.999 ms | 64.302 ms | 6.4× faster |
| mnlogit | 10.892 ms | 10.443 ms | ~parity |
| ordered_logit | 946.499 ms | 199.898 ms | 4.7× **slower** |
| zip | 35.046 ms | 51.134 ms | 1.5× faster |
| gee | 8.534 ms | 101.404 ms | 11.9× faster |
| mixed_lm | 171.537 ms | 645.282 ms | 3.8× faster |
| kaplan_meier | 1.235 ms | 10.348 ms | 8.4× faster |
| cox_ph | 3.925 ms | 461.522 ms | 117.6× faster |
| ttest_2samp | 0.024 ms | 0.527 ms | 22.0× faster |
| mann_whitney | 0.044 ms | 0.583 ms | 13.2× faster |

Most estimators are faster than statsmodels, several substantially so, but this
is not universal: **`gamma_glm`, `ordered_logit`, and `quantile_reg` are
currently slower**, by a wide margin for `gamma_glm` in particular. These are
real, unoptimized paths (not measurement noise - rerun the scripts yourself to
confirm) and are open follow-up work, not something to paper over.

Numbers vary by machine and BLAS/LAPACK — treat this as a local smoke check,
not a universal claim, and reproduce it on your own hardware before relying on
it. See [bench/README.md](bench/README.md) for full commands and Docker-based
reproducible runs.

---

## Error handling

All fallible functions return `inferust::Result<T>` (an alias for `Result<T, InferustError>`):

```rust
use inferust::InferustError;

match result {
    Err(InferustError::SingularMatrix)           => { /* perfect multicollinearity */ }
    Err(InferustError::InsufficientData { .. })  => { /* too few rows */ }
    Err(InferustError::DimensionMismatch { .. }) => { /* X rows ≠ y length */ }
    Err(InferustError::InvalidInput(msg))        => { /* other input problem */ }
    Ok(r) => { /* use result */ }
}
```

---

## Dependencies

| Crate | Purpose |
|-------|---------|
| [`nalgebra`](https://crates.io/crates/nalgebra) | Matrix operations for OLS normal equations -  no LAPACK required |
| [`statrs`](https://crates.io/crates/statrs) | Student's t, F, and χ² distributions for p-values and confidence intervals |
| [`thiserror`](https://crates.io/crates/thiserror) | Ergonomic error types |

---

## Roadmap

Remaining statsmodels-parity gaps (small, intentionally-documented reporting/
convention differences - see "Known gaps" in [docs/parity.md](docs/parity.md))
are tracked there. Released features are in [CHANGELOG.md](CHANGELOG.md).

Contributions welcome -  open an issue or PR!

---

## License

MIT -  see [LICENSE](LICENSE).
