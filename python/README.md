# inferust (Python bindings)

Python bindings for [inferust](https://github.com/rogerneal/inferust), a
statsmodels-style statistics library written in Rust.

This is a growing slice of the full Rust crate: OLS, WLS, logistic, Probit,
Poisson, Gamma, InverseGaussian, NegativeBinomial, MultinomialLogit,
OrderedLogit, ZeroInflatedPoisson, KaplanMeier, CoxPh, MixedLinear, Gee,
Arima, Sarima, Sarimax, Var, Vecm, Varmax, Gam, Iv2Sls, LocalLevelModel,
RobustLinearModel, ExponentialSmoothing, SimpleExpSmoothing, Stl, PropensityScore, MiceImputer,
TTestPower, TTestIndPower, NormalIndPower, FTestAnovaPower, Plot,
QuantileRegression, Ridge, Lasso, ElasticNet, RollingOls, RecursiveOls,
Gls, Fgls, and PanelOls, plus a `DataFrame` for R-style formula
fitting (`"y ~ x1 + C(group)"`) that now covers the full model surface
(OLS, WLS, quantile, logistic, Poisson, Probit, negative binomial,
multinomial/ordered logit, zero-inflated Poisson, Gamma,
inverse-Gaussian, Huber robust, panel fixed/random effects, and mixed
models) plus data-manipulation helpers (`nrows`, `column`,
`categorical_column`, `drop_missing`). Also includes the hypothesis-testing module
(t-tests, chi-squared, ANOVA, Tukey HSD, multiple-testing corrections,
Mann-Whitney, Kruskal-Wallis, Wilcoxon signed-rank, sign test, KS tests,
Shapiro-Wilk, Anderson-Darling, Lilliefors, Wald linear-restriction tests),
contingency-table statistics (2x2 tables, odds/risk ratios, McNemar, CMH),
regression diagnostics (VIF, Breusch-Pagan, White, RESET), MANOVA/PCA,
seasonal decomposition (classical and STL), evaluation metrics
(regression/classification, bootstrap intervals), correlation (Pearson,
Spearman, correlation matrices), descriptive statistics, MICE-style
imputation, power analysis, proportion inference, SVG plotting, and panel
random effects / Hausman specification testing. Ships with type stubs
(`.pyi`) for IDE/mypy support. More models will be added over time
following the same pattern.

## Testing and correctness

The Rust crate has a mature parity harness checking its output against real
`statsmodels`/`scipy`/`linearmodels` runs on fixed fixtures (see
[`../docs/parity.md`](../docs/parity.md)). `tests/test_parity.py` in this
package reuses those same fixtures to verify the *Python bindings themselves*
reproduce the same values, at the same tolerances, as the Rust test for each
estimator - not just that they run and return finite output.

Every fixture the Rust parity suite covers, including `forecast_ci` and
`holt_winters`, is now also parity-tested from Python.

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
print(km.survival_at(5.0))
cox = inferust.CoxPh().fit(times, event_indicators, x)
lr = inferust.log_rank_test(times_a, events_a, times_b, events_b)

# Random-intercept mixed linear model
result = inferust.MixedLinear().fit_random_intercept(x, y, groups)

# Population-averaged GEE (binomial or poisson family)
result = inferust.Gee(family="poisson").fit(x, y, clusters)

# Time series
result = inferust.Arima(p=1, d=0, q=1).fit(y)
forecast = result.forecast(y, steps=5)

# Forecasts with standard errors and confidence intervals (also on
# SarimaResult and VarResult)
fc = result.forecast_with_ci(y, steps=5, alpha=0.05)
print(fc.mean, fc.lower, fc.upper)

var_result = inferust.Var(lags=1).fit([y1, y2])
var_fc = var_result.forecast_with_ci([y1, y2], steps=5, alpha=0.05)  # one ForecastResult per variable

# Seasonal ARIMA, with or without exogenous regressors
sarima_result = inferust.Sarima(p=1, d=0, q=1, ps=1, ds=0, qs=0, s=12).fit(y)
sarimax_result = inferust.Sarimax(p=1, d=0, q=0, ps=0, ds=1, qs=0, s=12).fit(y, x)

# Cointegration (VECM) and vector ARMA with exogenous regressors (VARMAX)
vecm_result = inferust.Vecm(lags=1, rank=1).fit([y1, y2])
varmax_result = inferust.Varmax(lags=1).fit([y1, y2], exog)

# VAR orthogonalized impulse responses
irf = var_result.impulse_response(periods=10)

# Time series diagnostics: ACF/PACF, Ljung-Box, ADF, KPSS, Granger, Engle-Granger
inferust.acf(y, max_lag=10)
inferust.pacf(y, max_lag=10)
inferust.ljung_box(y, max_lag=10)
inferust.adf_test(y, lags=1)
inferust.kpss_test(y, lags=4, trend=False)
inferust.granger_causality(y, x, lag=2)
inferust.engle_granger(y, x, lags=1)

# Panel fixed effects
result = inferust.PanelOls().fit_entity_fe(x, y, entities)

# Panel random effects (Swamy-Arora) and the Hausman specification test
re_result = inferust.PanelOls().fit_random_effects(x, y, entities)
hausman = inferust.PanelOls().hausman_test(x, y, entities)

# Gaussian additive model with spline terms
model = inferust.Gam()
model.smooth(0, knots=[2.0, 4.0, 6.0])
gam_result = model.fit(x, y)

# Instrumental variables / 2SLS
iv_result = inferust.Iv2Sls().fit(x, y, instruments)

# Local-level (random-walk-plus-noise) structural time series model
ll_result = inferust.LocalLevelModel(observation_variance=1.0, level_variance=0.1).fit(y)
ll_forecast = ll_result.forecast(steps=5)

# MANOVA and PCA
manova_result = inferust.one_way_manova([group1, group2])
pca_result = inferust.pca(x)
transformed = pca_result.transform(x, components=2)

# Formula API via DataFrame
df = inferust.DataFrame()
df.add_column("y", y)
df.add_column("x1", x1)
result = df.ols("y ~ x1")
result = df.glm("y ~ x1", family="poisson")

# The DataFrame formula API also covers the rest of the model surface
wls_result = df.wls("y ~ x1", "weight_col")
quantile_result = df.quantile("y ~ x1", 0.5)
logistic_result = df.logistic("bin_y ~ x1")
poisson_result = df.poisson("count_y ~ x1")
robust_result = df.robust("y ~ x1")
fe_result = df.panel_fe("y ~ x1", "entity_col")
re_result = df.panel_re("y ~ x1", "entity_col")
mixed_result = df.mixed("y ~ x1", "group_col")

# Quantile regression (median regression with quantile=0.5)
qr_result = inferust.QuantileRegression(0.5).fit(x, y)

# Ridge / Lasso / Elastic Net regularized regression
ridge_result = inferust.Ridge(alpha=1.0).fit(x, y)
lasso_result = inferust.Lasso(alpha=0.1).fit(x, y)
enet_result = inferust.ElasticNet(alpha=0.1, l1_ratio=0.5).fit(x, y)

# Rolling OLS (per-window coefficient paths) and recursive OLS + CUSUM
rolling_result = inferust.RollingOls(window=12).fit(x, y)
recursive_result = inferust.RecursiveOls().fit(x, y)
is_unstable = recursive_result.cusum_reject()

# GLS (explicit n x n error covariance) and feasible GLS (AR(1) errors)
gls_result = inferust.Gls().fit(x, y, omega)  # omega is a flat n*n list
fgls_result = inferust.Fgls().fit(x, y)

# Post-estimation: predict on new rows directly from a fitted result
new_preds = ols_result.predict(new_x)
new_probs = logistic_result.predict_proba(new_x)
ci = ols_result.confidence_intervals(alpha=0.05)

# OLS covariance options and diagnostics
robust_model = inferust.Ols()
robust_model.robust()  # HC1
robust_result = robust_model.fit(x, y)

hac_model = inferust.Ols()
hac_model.hac(lags=2)  # Newey-West
hac_result = hac_model.fit(x, y)

cluster_model = inferust.Ols()
cluster_model.cluster_robust(groups)
cluster_result = cluster_model.fit(x, y)

other_model = inferust.Ols()
other_model.with_covariance("hc3")  # "nonrobust", "hc0", "hc1", "hc2", "hc3"
other_model.stable()  # SVD solver instead of Cholesky

diagnostics = ols_result.diagnostics()  # Durbin-Watson, Jarque-Bera, skew/kurtosis, condition number
influence = ols_result.influence()  # leverage, studentized residuals, Cook's distance, DFFITS
```

```python
import inferust

# Hypothesis tests
inferust.ttest_two_sample(a, b)
inferust.chisq_independence(table)
inferust.mann_whitney(a, b)
inferust.anova_one_way([group1, group2, group3])
inferust.tukey_hsd([group1, group2, group3])

# Studentized range distribution (underlies Tukey HSD)
inferust.studentized_range_cdf(q=3.5, k=4, nu=20)
inferust.studentized_range_p_value(q=3.5, k=4, nu=20)
inferust.studentized_range_critical_value(alpha=0.05, k=4, nu=20)

# Noncentral t/F distributions (used internally by power analysis)
inferust.noncentral_t_cdf(t=1.5, df=10, nc=0.5)
inferust.noncentral_f_cdf(f=2.0, df1=3, df2=20, nc=1.0)
inferust.multicomp_adjust(p_values, alpha=0.05, method="holm")
inferust.wald_linear(beta, cov, r, q)

# Contingency tables
inferust.table2x2([[a, b], [c, d]])
inferust.mcnemar([[a, b], [c, d]])
inferust.cochran_mantel_haenszel(strata)

# Regression diagnostics
inferust.variance_inflation_factors(x)
inferust.breusch_pagan(residuals, x)
inferust.reset_test(y, x, powers=[2, 3])
```

## Building from source

This package is built with [maturin](https://www.maturin.rs/):

```bash
pip install maturin
maturin develop
```
