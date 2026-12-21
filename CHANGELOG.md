# Changelog

All notable changes to `inferust` are documented here. This project follows semantic versioning while the crate is pre-1.0: minor releases may still refine APIs, and patch releases should stay compatible within the active public surface.

## [0.13.0] - 2026-12-21

### Added

- **`tree::GradientBoostingRegressor` / `GradientBoostingClassifier`** —
  gradient-boosted decision trees (Friedman's algorithm), matching
  `sklearn.ensemble.GradientBoosting{Regressor,Classifier}` in spirit.
  The regressor (squared-error loss) and classifier (binary log-loss,
  with a proper Newton leaf correction keyed off each tree's raw
  mean-residual leaf output) both verified to match scikit-learn's
  `predict`/`predict_proba` output exactly on matching data and
  hyperparameters. The underlying tree stages use a plain
  variance-reduction split criterion rather than `sklearn`'s
  `friedman_mse`, so stage-by-stage splits (and hence predictions) can
  diverge on data where the two criteria disagree.
- **`cluster::Dbscan`** — density-based clustering, matching
  `sklearn.cluster.DBSCAN`. Verified to match `labels_` and
  `core_sample_indices_` exactly on a toy three-cluster-plus-noise
  dataset.
- **`naive_bayes` module** — `GaussianNB`, `MultinomialNB`, and
  `BernoulliNB`, matching `sklearn.naive_bayes`'s classes of the same
  names (including `BernoulliNB`'s `binarize` threshold). All three
  verified to match scikit-learn's `predict_proba` to full float
  precision on fixture data, and all support any number of classes.
- **`survival::concordance_index`** — Harrell's C-index for censored
  survival data, matching `sksurv.metrics.concordance_index_censored`.
  Verified to match exactly on both a small hand-built fixture and a
  25-observation randomized dataset.
- **`multivariate::PcaResult::inverse_transform` / `transform_whiten` /
  `inverse_transform_whiten`** — round-trip reconstruction and optional
  whitening for the existing `pca()`, matching
  `sklearn.decomposition.PCA(whiten=True)` and its `inverse_transform`.
  Verified to match scikit-learn's scores, explained variance, and
  whitened output exactly (up to the usual harmless eigenvector sign
  ambiguity).
- **`imputation::KnnImputer`** — k-nearest-neighbors imputation using
  `sklearn`'s NaN-aware Euclidean distance convention, matching
  `sklearn.impute.KNNImputer`. Verified to match exactly on a fixture
  with partial row overlap.
- **`evaluation::permutation_importance`** — model-agnostic permutation
  feature importance, matching `sklearn.inspection.permutation_importance`'s
  definition (mean score drop from shuffling each feature, repeated
  `n_repeats` times).
- **`evaluation::grid_search`** — a generic cross-validated hyperparameter
  search over any `Clone` parameter type and any `fit_predict`/metric
  closures, built on the existing `cross_val_score`. Verified to select
  the identical hyperparameter as the purpose-built `RidgeCV` on matching
  data, folds, and seed.
- **`calibration` module** — `PlattScaling` (sigmoid calibration, Platt
  1999/2000) and `IsotonicRegression` (pool-adjacent-violators), the two
  methods behind `sklearn.calibration.CalibratedClassifierCV`. Platt's
  `(a, b)` verified to match `sklearn.calibration._sigmoid_calibration`'s
  Newton/L-BFGS-B solution; isotonic regression verified to match
  `sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")` exactly,
  including its tie-breaking (weighted-average) handling of duplicate
  `x` values. `IsotonicRegressionResult::predict` always clips outside
  the training range rather than returning `NaN`.
- **Optional `serde` feature** — `Serialize`/`Deserialize` derives (via
  `#[cfg_attr(feature = "serde", ...)]`, zero cost when the feature is
  off) for a representative set of fitted-model result types spanning
  regression (`RegularizedResult`, `RegularizedCvResult`), trees and
  ensembles (`DecisionTreeResult`, `RandomForestResult`,
  `GradientBoostingResult`), clustering (`KMeansResult`,
  `DbscanResult`), dimensionality reduction (`PcaResult`), Naive Bayes
  (`GaussianNbResult`, `MultinomialNbResult`, `BernoulliNbResult`), and
  calibration (`PlattScalingResult`, `IsotonicRegressionResult`) —
  enabling a fitted model to be saved and reloaded. Each has a
  round-trip test confirming `predict`/`predict_proba` is unchanged
  after a `serde_json` serialize/deserialize cycle. Not yet every
  fitted-result type in the crate (notably `OlsResult` and its relatives
  are not yet covered, owing to their larger, more interconnected field
  sets).

### Fixed

- **`imputation::KnnImputer`'s own doc example** had an incorrect
  assertion (`result.data[1][1] < 4.0`) that happened to pass by
  accident; the two nearest neighbors by column-0 distance are actually
  one from each cluster, so the correct (and now asserted) filled value
  is exactly `4.0`.

## [0.12.0] - 2026-12-18

### Added

- **`survival::CoxPhResult::schoenfeld_residuals`** and
  **`proportional_hazards_test`** — per-event Schoenfeld residuals and a
  Grambsch-Therneau-style test for a time-varying (non-proportional)
  covariate effect, matching `lifelines.CoxPHFitter.compute_residuals(kind="schoenfeld")`
  / R's `cox.zph`. Verified to machine precision (`2.22e-16`) against an
  independent from-scratch Python/numpy Cox PH + Schoenfeld-residual
  reference implementation.
- **`evaluation::roc_auc_score`, `roc_curve`, `precision_recall_curve`,
  `log_loss`, `brier_score_loss`** — binary classification metrics
  matching `sklearn.metrics`' functions of the same names. All five
  verified to match scikit-learn's own output exactly on the same data,
  including `average_precision` (a step-function, not trapezoidal,
  integral of the precision-recall curve).
- **`preprocessing` module** — `StandardScaler` and `MinMaxScaler`, the
  standard fit/transform/inverse_transform feature-scaling pair matching
  `sklearn.preprocessing`'s classes of the same names.
- **`regression::RidgeCV`, `LassoCV`, `ElasticNetCV`** — k-fold
  cross-validated regularization-strength (and, for elastic net,
  L1-ratio) selection on top of the existing `Ridge`/`Lasso`/`ElasticNet`
  estimators, matching scikit-learn's `*CV` variants. Each refits on the
  full dataset at the selected hyperparameters and reports the full
  cross-validated score grid via `cv_scores`.

## [0.11.0] - 2026-12-17

### Added

- **`mixed::GlmmNegativeBinomial`** — negative binomial (NB2) GLMM with a
  random intercept (and random intercept + slope), fit by alternating PQL
  with a method-of-moments update of the `alpha` dispersion parameter
  (exposed as `GlmmResult.dispersion` / `GlmmSlopeResult.dispersion`, which
  reports `1.0` for the existing Binomial/Poisson/Gamma GLMM families).
  Closes a gap neither `statsmodels` (no GLMM at all) nor the `glmm` crate
  (no mixed negative-binomial model) cover. Verified on simulated
  gamma-Poisson-mixture data that both the fixed effects and `alpha`
  recover their true values within sampling noise.
- **Python bindings for the ten estimators/utilities added in 0.10.0**:
  `RobustLinearModel(norm=...)` now accepts `"tukey_biweight"` and
  `"hampel"`; and `AftRegression`, `PlsRegression`, `KMeans`,
  `AgglomerativeClustering`, `DecisionTreeRegressor`,
  `DecisionTreeClassifier`, `RandomForest`, `k_fold_split`,
  `train_test_split`, `bootstrap_statistic_interval`, `permutation_test`
  (the latter two take a Python callable for the statistic), and
  `auto_arima` are now all available from the `inferust` PyPI package,
  with full type stubs in `inferust.pyi`.
- **`GlmmNegativeBinomial` Python binding** — `inferust.GlmmNegativeBinomial`,
  matching the Rust API above.

## [0.10.0] - 2026-12-16

### Added

Ten substantial additions aimed at closing remaining feature gaps against
`scikit-learn`, `statsmodels`, and `lifelines`:

- **`robust::RobustNorm::TukeyBiweight` / `Hampel`** — two additional
  redescending M-estimator norms for `robust::RobustLinearModel`,
  alongside the existing Huber norm. Verified exactly against
  `statsmodels.RLM(M=TukeyBiweight())` / `RLM(M=Hampel())`.
- **`survival::AftRegression`** — parametric accelerated failure time (AFT)
  survival regression (`weibull()`, `log_normal()`, `exponential()`),
  fit by quasi-Newton (BFGS) maximum likelihood on the censored
  log-likelihood, matching `lifelines.WeibullAFTFitter` /
  `LogNormalAFTFitter`. Verified to ~1e-7 against an independent
  `scipy.optimize` MLE reference for all three distributions.
- **`pls::PlsRegression`** — partial least squares regression (NIPALS
  algorithm), useful for collinear or high-dimensional predictors.
  Verified against `sklearn.cross_decomposition.PLSRegression`
  (predictions match to ~1e-9).
- **`cluster::KMeans`** — k-means++ initialised Lloyd's-algorithm
  clustering with multiple restarts. Verified to match
  `sklearn.cluster.KMeans`'s optimal inertia exactly on a synthetic
  three-cluster dataset.
- **`cluster::AgglomerativeClustering`** — hierarchical clustering with
  single/complete/average/Ward linkage and a dendrogram cut into a flat
  labeling (`AgglomerativeResult::labels`).
- **`tree::DecisionTreeRegressor` / `DecisionTreeClassifier`** — CART
  decision trees (variance / Gini impurity criteria). Verified against
  `sklearn.tree.DecisionTreeRegressor`: predictions match exactly
  (identical greedy splits) on a synthetic dataset.
- **`tree::RandomForest`** — bagged ensemble of CART trees with feature
  subsampling, for both regression and binary classification.
- **`evaluation::k_fold_split` / `train_test_split` / `cross_val_score`**
  — cross-validation utilities matching
  `sklearn.model_selection.{KFold, train_test_split, cross_val_score}`
  in spirit, generic over any `fit_predict` closure.
- **`evaluation::bootstrap_statistic_interval`** — bootstrap confidence
  interval for an arbitrary user-supplied statistic (generalizing the
  existing mean-only `bootstrap_mean_interval`).
- **`evaluation::permutation_test`** — two-sample permutation test for an
  arbitrary statistic, matching `scipy.stats.permutation_test` in spirit.
- **`time_series::auto_arima`** — automatic `(p, d, q)` order selection
  for `Arima`: integration order via sequential ADF unit-root testing,
  then an exhaustive AIC/BIC-ranked grid search over `p` and `q`,
  matching `pmdarima.auto_arima` / R's `forecast::auto.arima` in spirit.

These new estimators are Rust-only in this release; Python bindings are
expected in a following release.

## Python package [0.25.0] - 2026-12-17

### Added

Python bindings for everything added in `inferust` 0.10.0 and 0.11.0
below: `RobustLinearModel(norm=...)`, `AftRegression`, `PlsRegression`,
`KMeans`, `AgglomerativeClustering`, `DecisionTreeRegressor`,
`DecisionTreeClassifier`, `RandomForest`, `k_fold_split`,
`train_test_split`, `bootstrap_statistic_interval`, `permutation_test`,
`auto_arima`, and `GlmmNegativeBinomial`.

## Python package [0.24.0] - 2026-12-16

### Added

Python bindings for everything added in `inferust` 0.9.10 below:
`CoxPh(ties="efron")`, `LogisticGam`/`LogisticGamResult`, and
`PoissonGam`/`PoissonGamResult`.

## [0.9.10] - 2026-12-16

### Fixed

- **`survival::CoxPh`: tied event times were handled incorrectly.** The
  previous implementation processed tied observations one at a time in a
  backward cumulative pass, so a tied event's risk-set denominator did not
  include its co-tied observations consistently — the result matched
  neither Breslow's nor Efron's standard approximation, and silently
  drifted further from both as more ties occurred. Confirmed with a real
  `statsmodels.PHReg` reference on tied data (60 obs, 21 unique times):
  the old code gave a coefficient of `0.1389` where Breslow gives
  `0.1349` and Efron gives `0.1360` — correct for neither. Rewrote both
  the partial log-likelihood and the score/Hessian to group explicitly by
  distinct time (see new `TieMethod`), now matching `statsmodels.PHReg`
  exactly (`ties="breslow"`, the existing default) to ~1e-11. The
  existing fixture had no ties at all, so this had never been caught;
  added a tied-time fixture and parity test (`parity_cox_ph_tied`) to
  close that gap.

### Added

- `survival::TieMethod` and `CoxPh::efron_ties()` / `CoxPh::with_ties()`:
  Efron's (1977) tie-handling approximation, matching R's
  `survival::coxph` and Python's `lifelines` defaults (both more accurate
  than Breslow, which remains `CoxPh`'s default to match
  `statsmodels.PHReg`). Verified against `statsmodels.PHReg(...,
  ties="efron")` to ~1e-11.
- `gam::LogisticGam` / `gam::PoissonGam`: additive models for a binary or
  count response with a nonlinear predictor effect, dispatched through
  the existing truncated-power spline design to `Logistic`/`Poisson`
  IRLS (unpenalized only). `GaussianGam` alone couldn't fit this shape of
  data at all; matches `statsmodels.GLMGam(..., family=...)` with the
  corresponding family. Verified exactly against `statsmodels.GLM` fit
  on the identical design (no basis mismatch, since GLMGam itself uses
  B-splines).

## Python package [0.23.0] - 2026-12-14

### Added

Python bindings for everything added in `inferust` 0.9.9 below: `GlmmGamma`
(`fit_random_intercept`, `fit_random_intercept_slope`).

### Fixed

Same correctness fixes as `inferust` 0.9.9 below (`Tweedie`, GLMM, ZIP/ZINB
input validation) — these were already enforced on the Rust side and are
inherited automatically through the bindings.

## [0.9.9] - 2026-12-14

### Added

- `mixed::GlmmGamma`: Gamma GLMM (log link) with a random intercept or
  random intercept + slope, fit via the same PQL scheme as `GlmmBinomial`/
  `GlmmPoisson`. Closes the remaining family gap against the `glmm` crate,
  which also covers Gamma. `GlmmFamily`'s internal weight computation was
  generalized from assuming a canonical link (true for Binomial/Poisson,
  not for Gamma's default log link) to a correct, link-agnostic formula
  (`mu_and_dmu_deta` + `variance` composed into the IRLS weight), with no
  change in behavior for the existing two families.
- README and `EXAMPLES.md`: documented `Tweedie`, `GlmmBinomial`/
  `GlmmPoisson`/`GlmmGamma`, and `ZeroInflatedNegativeBinomial` — all three
  were implemented in earlier releases but never had runnable examples or
  a feature-table entry.

### Fixed

- `Tweedie::fit` silently returned `Ok` with `NaN` coefficients when `x`
  contained a non-finite value; it now returns a clear `InvalidInput`
  error, matching every other estimator's input validation.
- `ZeroInflatedPoisson::fit` / `ZeroInflatedNegativeBinomial::fit`: a
  mismatched `inflation_x` row count was reported as if `x` itself were
  the wrong size (`x.len().max(inflation_x.len())` masked which input was
  actually wrong); it now names `inflation_x` explicitly with its real
  row count.
- `ZeroInflatedPoisson::fit` / `ZeroInflatedNegativeBinomial::fit`: an
  all-zero response previously failed with an opaque, implementation-
  leaking error (`"poisson regression failed to converge"`) from an
  internal pre-fit step; it now returns a clear, domain-specific error
  explaining that the count and zero-inflation submodels aren't
  separately identifiable with no positive counts.
- `mixed`: GLMM fitting now validates that every predictor value is
  finite before fitting, for the same reason as the `Tweedie` fix above.
- Audited `Tweedie`, GLMM (`Binomial`/`Gamma`), and `ZeroInflatedPoisson`/
  `ZeroInflatedNegativeBinomial` against singular/perfectly-collinear
  designs; all already fail with a clear `singular matrix` error rather
  than returning garbage — no change needed there.

## Python package [0.22.0] - 2026-12-14

### Added

Python bindings for everything added in `inferust` 0.9.8 below:
`ZeroInflatedNegativeBinomial`/`ZeroInflatedNegativeBinomialResult`,
`DataFrame.fit_logistic`/`fit_probit`/`fit_negative_binomial`/`fit_glm` and
their `*FormulaFit` result types (`LogisticFormulaFit`, `ProbitFormulaFit`,
`NegativeBinomialFormulaFit`, `GlmFormulaFit`), and
`GlmmBinomial.fit_random_intercept_slope` /
`GlmmPoisson.fit_random_intercept_slope`.

## [0.9.8] - 2026-12-14

### Added

- **`discrete::ZeroInflatedNegativeBinomial`**: a zero-inflated NB2 model
  (EM algorithm), closing the gap against statsmodels'
  `ZeroInflatedNegativeBinomialP` — `ZeroInflatedPoisson` alone has no
  separate dispersion parameter, so it understates uncertainty on
  overdispersed count data with excess zeros (claims, support tickets,
  defect counts with occasional spikes). Verified against a new
  statsmodels reference fixture (`zinb_small`, with an inflation
  probability that is itself a logistic function of the covariates, so the
  inflation slopes are identifiable rather than pure noise) to 1e-3 on
  coefficients and alpha, matching the precision already established for
  `ZeroInflatedPoisson`.

- **`mixed::GlmmBinomial`/`GlmmPoisson` random-intercept-and-slope PQL
  fits** (`fit_random_intercept_slope`): generalizes the existing
  random-intercept-only GLMM support to a 2-dimensional per-group random
  effect (intercept + one slope), via per-group 2×2 Woodbury blocks in the
  same PQL EM loop. Validated by parameter recovery on simulated data
  (q=50 groups, both intercept and slope variance recovered to within
  tolerance).

- **`DataFrame::fit_logistic`/`fit_probit`/`fit_negative_binomial`/`fit_glm`**:
  generalizes the formula API's schema-aware out-of-sample prediction
  (previously only `fit_ols`) to every other common classification/count
  model. Each returns a `FormulaFit<R>` that remembers the fitted
  categorical level order, so `.predict()`/`.predict_interval()` on new
  rows encode a categorical column exactly as training data was encoded —
  even if the new rows list the same levels in a different order — instead
  of requiring the caller to one-hot encode new data by hand.

### Changed

Added `docs/benchmarks.md` and `scripts/benchmark_mixedlm.py`, quantifying
`MixedLinearModel`'s speed advantage over `statsmodels.MixedLM` (5–13x
across three data sizes, same machine, same data) — a known community
complaint about statsmodels vs. R's `lme4` that this crate's own earlier
performance fixes (removing redundant per-group matrix allocation in the
EM/profile-REML loop) already addressed.

## Python package [0.21.0] - 2026-12-14

### Added

Python bindings for the two new estimator families below (`inferust` 0.9.7):
`Tweedie`/`TweedieResult`, `GlmmBinomial`/`GlmmPoisson`/`GlmmResult`.

## [0.9.7] - 2026-12-14

### Added

Two new estimator families, closing the two biggest gaps identified against
competing Rust crates and `statsmodels`:

- **`glm::Tweedie`**: a Tweedie GLM (log link, configurable variance power
  `p`, default 1.5) for right-skewed non-negative outcomes with a point mass
  at zero (insurance claims, rainfall, ...). Closes the gap against
  `anofox-regression`, which has Tweedie but was otherwise inferust's
  closest Rust competitor. Verified against a new statsmodels reference
  fixture (`tweedie_glm`, including a dataset with an exact zero) to 1e-5 on
  coefficients/standard errors and 1e-4 on deviance/dispersion. Log-likelihood
  (and the AIC/BIC/LRT derived from it) use the standard Dunn–Smyth
  saddlepoint approximation, since the exact Tweedie density has no closed
  form for non-integer `1 < p < 2`.

- **`mixed::GlmmBinomial`** / **`mixed::GlmmPoisson`**: random-intercept
  GLMMs (logistic-normal and Poisson-normal), fit by penalized
  quasi-likelihood (Breslow & Clayton 1993). Closes a gap against
  `statsmodels`, which has no GLMM at all (only a variational-Bayes
  approximation with a different estimand), and matches the model class the
  `glmm` Rust crate and R's `lme4::glmer` cover. No exact reference
  implementation exists to pin against, so these are validated by parameter
  recovery on simulated data instead (true fixed effects and random-intercept
  variance recovered to within 0.2 and 0.3 respectively over 1,000
  observations across 40 groups).

## Python package [0.20.0] - 2026-12-14

### Added

`VarmaxResult.forecast_with_ci()` now succeeds for a model fit with
`.with_ma(q)` (the exact-MLE path) instead of raising a `ValueError`. See
`inferust` 0.9.6 below for the Rust-side change; this is the same fix,
automatically available to Python since the binding is a plain delegation
to the Rust method.

## [0.9.6] - 2026-12-14

### Added

Closes #5: `VarmaxResult::forecast_with_ci` now supports the `.with_ma(q)`
exact-MLE path (previously it returned `Err` for any `ma_lags > 0` model;
only the plain OLS-fit path worked).

Implemented via the standard Kalman forecast-error-variance recursion over
the same state space the exact-MLE fit already filters through at fit time:
`cov_{n+h|n} = T·cov_{n+h-1|n}·T' + R·Σ·R'`, seeded from the filtered state
covariance `cov_{n|n}` at the last observation (now carried forward on
`VarmaxResult`), with the per-variable forecast variance read off
`Z·cov_{n+h|n}·Z'`.

Verified against a new statsmodels reference fixture
(`varmax_exact_mle_forecast_ci`, generated via `VARMAXResults.get_forecast`)
pinning point forecasts, standard errors, and 95% intervals to 1e-3 — the
same tolerance as the existing fitted-coefficient parity test for this
model, despite the two implementations being independently fit (not run
from shared parameters).

## [0.9.5] - 2026-12-13

### Fixed

Continued the estimator-suite benchmarking pass (same methodology as
0.9.4) and found two more real bugs, both in iterative inner loops that
discarded almost everything they computed except a coefficient vector:

- **QuantileRegression (IRLS), ~10x** - every IRLS iteration ran a full
  `Wls::fit` call: an SVD-based solve plus the entire OLS diagnostic
  suite (standard errors, t/p-values, R^2, F-statistic, AIC/BIC,
  leverage/hat values, condition number via eigendecomposition, full
  covariance matrix) - all unused except `.coefficients`, on every one
  of the ~124 iterations a typical fit takes. Replaced the inner loop
  with the crate's shared `irls_weighted_solve` helper (the same weighted
  normal-equations solve every other IRLS-based estimator here uses),
  reusing one design matrix built before the loop; the full diagnostics
  are still computed once, after convergence, exactly as before.
  `quantile_reg` at n=10,000: ~180ms -> ~17ms. No change to any parity
  test's expected values (`cargo test --release --test
  parity_regression_quantile`).
- **MixedLinearModel (EM + profile REML), ~2.7x** - the EM M-step, the
  GLS accumulator, the exact REML log-likelihood, and the profile-REML
  line search over gamma each rebuilt a per-group submatrix
  (`DMatrix::from_rows` + a `clone_owned` per row) purely to compute
  `X_i'X_i`, `X_i'1` and `X_i'y` - sums that don't need a submatrix at
  all. With 500 groups and the profile-REML search alone evaluating its
  objective roughly 165 times, that's on the order of 10^5 unnecessary
  matrix allocations. Added a shared `group_moments` helper that
  accumulates those sums directly from the rows, with no submatrix
  allocation, and used it at all four call sites. `mixed_lm` at
  n=10,000: ~207ms -> ~76ms. No change to any parity test's expected
  values (`cargo test --release --test parity_mixed`).

No Python-facing API change in either fix.

## [0.9.4] - 2026-12-13

### Fixed

Benchmarked the full estimator suite at n=10,000 (`cargo run --release
--example bench_all`) looking for outliers against comparable peer
estimators, and found two real bugs:

- **Gamma/InverseGaussian GLM, ~260x** - their final covariance-matrix
  computation built a dense n x n diagonal weight matrix
  (`DMatrix::from_diagonal`) and multiplied it out (`X' * diag(w) * X`),
  rather than using the crate's own `accumulate_xtwx` helper (the
  column-major, cache-friendly `X' diag(w) X` accumulation already used
  by every GLM's IRLS inner loop, and by Logistic/Poisson here too).
  `gamma_glm` at n=10,000: 635ms -> 2.6ms.
- **OrderedLogit, ~55x** - the optimizer computed a BHHH (outer-product)
  Hessian every iteration and then discarded it, taking a plain,
  curvature-unscaled gradient-ascent step instead. That step is too small
  to converge: the loop always ran the full `max_iter` (200) iterations
  plus thousands of O(n) Armijo backtracking evaluations, dominated by
  `exp()` calls in the logistic CDF/PDF. Switched to a BHHH/Gauss-Newton
  step (solve `bhhh * direction = grad`, the standard use for an
  outer-product Hessian approximation), keeping the same Armijo
  backtracking as a safeguard. `ordered_logit` at n=10,000: 830ms -> 15ms;
  typically converges in under 20 iterations instead of always hitting
  200. No change to any parity test's expected values (`cargo test
  --release` and the statsmodels-fixture parity suite both pass unchanged).

## Python package [0.19.0] - 2026-12-13

### Added

Closes a round of Python-binding gaps found by auditing the Rust crate's
public API against `python/src/lib.rs`: several result types and one
whole model had real, tested Rust implementations with zero Python
exposure.

- **`LogisticResult`/`PoissonResult`/`GammaResult`/`InverseGaussianResult`**:
  `.residuals()` (response/Pearson/deviance, as `GlmResiduals`) and
  `.likelihood_ratio_test()` (as `LikelihoodRatioTest`), against the
  intercept-only null model.
- **`PoissonResult`/`GammaResult`**: `.fitted_mean_intervals(alpha)` and
  `.predict_mean_intervals(x, alpha)`, both returning
  `list[GlmPredictionInterval]` (mean/lower/upper on the response scale).
- **`LogisticResult.classification_metrics(threshold)`** - accuracy,
  precision, recall, F1, log loss, and Brier score at a probability
  threshold, as `BinaryClassificationMetrics`.
- **`LogisticResult.average_marginal_effects_summary(alpha)`** - delta-method
  average marginal effects with standard errors, z-statistics, p-values,
  and Wald CIs, as a list of `LogisticMarginalEffect`.
- **`AutoRegressive(lags)` / `AutoRegressiveResult`** - a whole model class
  (AR(p) fit by OLS, with `.forecast(history, steps)`) that existed in the
  Rust crate but had never been bound to Python at all.

## [0.9.3] - 2026-12-13

### Fixed

- **`InverseGaussianResult`** was missing `.residuals()` and
  `.likelihood_ratio_test()` - every other GLM family (`Logistic`,
  `Poisson`, `Gamma`) already had both. Added for parity, verified against
  the model's own deviance (sum of squared deviance residuals equals
  `.deviance`) since no statsmodels fixture exists yet for
  inverse-Gaussian residuals.

## Python package [0.18.0] - 2026-12-06

### Added

- **`VarmaxResult.forecast_with_ci(history, exog_future, alpha)`** - forecast
  standard errors and confidence intervals for `Varmax`, matching the
  `forecast_with_ci` already bound for `Arima`/`Sarima`/`Var`. Only
  supported for a model fit without `.with_ma(q)` (see the Rust crate's
  [0.9.2] entry below); raises on an exact-MLE VARMA fit rather than
  returning an approximate answer.

## [0.9.2] - 2026-12-06

### Fixed

- **OLS condition number** - `condition_number` now matches statsmodels'
  actual numerical path: eigenvalues of `X'X` via symmetric
  eigendecomposition, then `sqrt(max/min)`, rather than a more accurate
  singular-value ratio derived from a QR/Cholesky factor. The two methods
  are mathematically equivalent on a well-conditioned design but diverge
  on a near-singular one, since forming `X'X` squares the underlying
  conditioning; inferust now reproduces statsmodels' numbers (including
  its drift) on both. Closes #7.

### Added

- **`VarmaxResult::forecast_with_ci`** - forecast standard errors and
  `1 - alpha` confidence intervals for `Varmax`, for a model fit without
  `.with_ma(q)` (plain per-equation OLS). Computed via the same companion-
  matrix Psi-weight approach as `VarResult::forecast_with_ci`, treating
  future exogenous inputs as deterministic. The exact-MLE path
  (`.with_ma(q)`) has no equivalent yet - it would need the fitted Kalman
  filter's own state-space forecast-variance recursion - so
  `forecast_with_ci` returns `Err(InvalidInput)` there instead of an
  approximate value. Partially closes #5 (the OLS path only).

## Python package [0.17.0] - 2026-12-06

### Added

Closes the three Python-binding gaps surfaced by writing
`python/tests/test_parity.py` in 0.16.1, so every one of the Rust crate's
`tests/fixtures/statsmodels/*.json` fixtures is now parity-tested from
Python too (`forecast_ci` and `holt_winters` are no longer excluded).

- **`OlsResult.ssr`** - the residual sum of squares, previously computed
  Rust-side but not exposed to Python.
- **`sarima_forecast_standard_errors(ar, ma, d, seasonal_ar, seasonal_ma, ds, s, sigma2, steps)`**,
  a standalone function newly bound from `inferust::time_series`, plus
  **`ArimaResult.forecast_with_ci()`**, **`SarimaResult.forecast_with_ci()`**,
  and **`VarResult.forecast_with_ci()`**, all returning a new
  **`ForecastResult`** class (`mean`, `se`, `lower`, `upper`, `alpha`).
  Previously only point forecasts without standard errors or confidence
  intervals were reachable from Python.
- **`ExponentialSmoothing.initial_level()` / `.initial_trend()` /
  `.initial_seasonal()`** setters, for fitting with known (rather than
  estimated) initial states, and a new **`SimpleExpSmoothing`** class
  (level-only exponential smoothing), both newly bound from
  `inferust::smoothing`.

This is a version bump of the separately-versioned `inferust` PyPI package only;
the Rust crate's public API is unchanged.

## Python package [0.16.1] - 2026-12-06

### Added

- **Python-level parity test suite** (`python/tests/test_parity.py`),
  closing the one real correctness gap in the binding layer: the
  Rust crate's own statsmodels-fixture parity harness
  (`tests/parity_*.rs`, documented in `docs/parity.md`) was exhaustively
  tested, but nothing verified that the *Python bindings* reproduced the
  same results, only that they returned finite, correctly-shaped output.
  This suite reuses the crate's existing 82 `tests/fixtures/statsmodels/*.json`
  fixtures directly, calling the equivalent Python binding on each
  fixture's embedded dataset and asserting against the same expected
  values and tolerances as the corresponding Rust test - covering
  regression (OLS/WLS/GLS/FGLS/ridge/lasso/elastic net/rolling/recursive/
  quantile/robust/IV2SLS), GLM/discrete models, survival analysis, time
  series (ACF/PACF/Ljung-Box/ADF/Granger/Engle-Granger/ARIMA/SARIMAX/VECM/
  VARMAX, including exact-MLE variants), hypothesis tests, contingency
  tables, regression diagnostics, PCA/MANOVA, panel data, GAM, MICE
  imputation, propensity-score weighting, and mixed/GEE models - 78 tests
  in total.
- Surfaced three real Python-binding gaps found while writing this suite
  (none of which block the suite itself, since each is worked around or
  noted, but they're worth closing in a future binding round): no Python
  binding for `sarima_forecast_standard_errors` / `VarResult::forecast_with_ci`
  (blocking a Python-level `forecast_ci` parity test entirely); no
  `ExponentialSmoothing.initial_level()/initial_trend()/initial_seasonal()`
  setters and no `SimpleExpSmoothing` class at all (blocking a Python-level
  `holt_winters` fixed-parameter parity test entirely); and `OlsResult` has
  no direct `ssr` getter (worked around in the one test that needed it by
  summing squared residuals in Python instead).

This is a version bump of the separately-versioned `inferust` PyPI package only;
the Rust crate's public API is unchanged.

## Python package [0.16.0] - 2026-12-06

### Added

- **Noncentral t/F distribution CDFs**, newly bound from `inferust::power`:
  `noncentral_t_cdf(t, df, nc)` and `noncentral_f_cdf(f, df1, df2, nc)`.
  These underlie the power/sample-size classes (`TTestPower`,
  `TTestIndPower`, `NormalIndPower`, `FTestAnovaPower`) and were
  explicitly documented in the crate's own module table but previously
  reachable only indirectly through them.

This is a version bump of the separately-versioned `inferust` PyPI package only;
the Rust crate's public API is unchanged.

## Python package [0.15.0] - 2026-12-06

### Added

- **Studentized range distribution**, newly bound from
  `inferust::hypothesis::tukey`: `studentized_range_cdf(q, k, nu)`,
  `studentized_range_p_value(q, k, nu)`, and
  `studentized_range_critical_value(alpha, k, nu)`. This is the
  distribution underlying `tukey_hsd`'s p-values and critical values,
  previously only reachable indirectly through that function.

This is a version bump of the separately-versioned `inferust` PyPI package only;
the Rust crate's public API is unchanged.

## Python package [0.14.0] - 2026-12-06

### Added

- **`Ols` covariance options**, newly bound from `inferust::regression::Ols`
  and `inferust::covariance::CovType`: `.robust()` (HC1), `.with_covariance(method)`
  (`"nonrobust"`, `"hc0"`, `"hc1"`, `"hc2"`, `"hc3"`), `.hac(lags)` (Newey-West),
  `.cluster_robust(groups)`, and `.stable()` (SVD solver). `Ols` is now a
  Python-side builder: construct it, call zero or more of these setters, then
  `.fit(x, y)` builds the underlying Rust `Ols` fresh from the accumulated
  options.
- **`OlsResult.diagnostics()`** returning a new `OlsDiagnostics` class
  (`durbin_watson`, `jarque_bera`, `jarque_bera_p_value`, `skewness`,
  `kurtosis`, `condition_number`), and **`OlsResult.influence()`** returning
  a new `OlsInfluence` class (`leverage`, `studentized_residuals`,
  `cooks_distance`, `dffits_internal`) — both previously unbound despite
  being documented, implemented Rust-side methods on `OlsResult`.

This is a version bump of the separately-versioned `inferust` PyPI package only;
the Rust crate's public API is unchanged.

## Python package [0.13.0] - 2026-12-06

### Added

- **Time series diagnostics, newly bound from `inferust::time_series`**:
  `acf`, `pacf` (with `method="ols"/"durbin_levinson"/"yule_walker"`),
  `ljung_box`, `adf_test` (Augmented Dickey-Fuller), `kpss_test`,
  `granger_causality`, and `engle_granger` (cointegration). These were
  documented in the crate's own module table and README as part of the
  time-series surface but had no Python bindings at all.
- **`VarResult.impulse_response(periods)`** - orthogonalized impulse
  responses (Cholesky identification), previously unbound.

This is a version bump of the separately-versioned `inferust` PyPI
package only; the Rust crate's public API is unchanged.

## Python package [0.12.0] - 2026-12-06

### Added

- **`MultinomialLogitResult.predict_proba` / `OrderedLogitResult.predict_proba`**
  - per-class predicted probabilities, newly bound from the Rust results'
  existing `predict_proba` methods.
- **`KaplanMeierResult.survival_at(t)`** - interpolated survival
  probability at an arbitrary time `t`.
- **`log_rank_test(times1, events1, times2, events2)`** - two-sample
  log-rank test comparing survival curves, returning a new `LogRankResult`
  (`statistic`, `p_value`).

This is a version bump of the separately-versioned `inferust` PyPI
package only; the Rust crate's public API is unchanged.

## Python package [0.11.0] - 2026-12-06

### Added

- **Post-estimation `.predict()` / `.predict_proba()` / `.confidence_intervals()`**
  on fitted result objects that previously had none in Python: `OlsResult`,
  `LogisticResult`, `PoissonResult`, `GammaResult`, `InverseGaussianResult`,
  `ProbitResult`, `QuantileRegressionResult`, `RegularizedResult` (Ridge/
  Lasso/ElasticNet), and `GlsResult` (GLS/FGLS). Predicting on new rows
  previously required re-fitting or going through the `DataFrame` formula
  API with a `predict` helper that didn't exist in Python either.

### Fixed

- **`DataFrame.glm(family="binomial"/"poisson"/"gamma"/"inverse_gaussian")`
  dispatch** now reuses the same centralized result-conversion helpers as
  the standalone `Logistic`/`Poisson`/`Gamma`/`InverseGaussian` classes,
  removing duplicated struct-literal construction that would otherwise
  have needed a fourth manual update site for every future field addition
  (as already happened once for `OlsResult.covariance_matrix`).

This is a version bump of the separately-versioned `inferust` PyPI
package only; the Rust crate's public API is unchanged.

## Python package [0.10.0] - 2026-12-06

### Added

- **`Ridge` / `Lasso` / `ElasticNet`** - regularized linear regression
  (closed-form ridge; coordinate-descent lasso/elastic net), newly bound
  from `inferust::regression::regularized`, returning a shared
  `RegularizedResult`.
- **`RollingOls` / `RollingOlsResult`** - OLS fit inside a sliding window,
  producing per-window coefficient/SE/R² paths (`.slopes()` helper).
- **`RecursiveOls` / `RecursiveOlsResult`** - incremental OLS via the
  Sherman-Morrison update, with recursive residuals and a CUSUM
  structural-stability test (`.cusum_reject()`).
- **`Gls` / `Fgls`** - generalized least squares given an explicit n×n
  error covariance matrix, and feasible GLS with an estimated AR(1) error
  structure (Cochrane-Orcutt style), sharing a new `GlsResult`.

This is a version bump of the separately-versioned `inferust` PyPI
package only; the Rust crate's public API is unchanged.

## Python package [0.9.0] - 2026-12-06

### Added

- **`QuantileRegressionResult` / `QuantileRegression`** - linear quantile
  regression via IRLS, newly bound from `inferust::regression::quantile`
  (`quantile=0.5` gives median regression).
- **`DataFrame` formula API greatly expanded** - the Python `DataFrame`
  previously only exposed `.ols()` and `.glm()`; it now also has `.wls()`,
  `.quantile()`, `.logistic()`, `.poisson()`, `.probit()`,
  `.negative_binomial()`, `.multinomial()`, `.ordered_logit()`, `.zip()`,
  `.gamma()`, `.inverse_gaussian()`, `.robust()`, `.panel_fe()`,
  `.panel_time_fe()`, `.panel_re()`, and `.mixed()`, matching the full
  formula-fitting surface already present in the Rust `DataFrame`.
- **`DataFrame` data-manipulation helpers** - `.nrows()`, `.column(name)`,
  `.categorical_column(name)`, and `.drop_missing()`.

This is a version bump of the separately-versioned `inferust` PyPI
package only; the Rust crate's public API is unchanged.

## Python package [0.8.0] - 2026-12-06

### Added

- **`OlsResult.covariance_matrix`** - the coefficient covariance matrix is
  now exposed on `OlsResult` (previously only used internally by the Rust
  crate).
- **`PanelOls` builder options** - `.within_df(enabled)`,
  `.cluster_entity()`, `.cluster(groups)`, and `.robust()`, matching the
  Rust builder's covariance configuration for the fixed-effects fitters.
- **`PanelOls.fit_random_effects`** - entity random-effects GLS via the
  Swamy-Arora estimator, returning a new `PanelReResult`.
- **`PanelOls.hausman_test`** - Hausman specification test comparing
  entity fixed-effects and random-effects slopes, returning a new
  `HausmanResult`.

  All built and verified end to end; 1 new pytest case covers the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.7.0] - 2026-12-06

### Added

- **`Plot`** - full-featured SVG/ASCII plot builder: line, scatter, bar,
  step, and shaded-band series, plus horizontal reference lines, built
  via a mutable builder (`.title`, `.xlabel`, `.ylabel`, `.width`,
  `.height`, `.line`, `.scatter`, `.bar`, `.step`, `.band`, `.hline`)
  and rendered with `.to_svg()` or written directly with `.save(path)`.

  All built and verified end to end; 1 new pytest case covers the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.6.0] - 2026-12-06

### Added

- **Power analysis** - `TTestPower`, `TTestIndPower`, `NormalIndPower`,
  and `FTestAnovaPower`, each with `.power(...)` and `.solve_nobs(...)`.
- **Proportion inference** - `proportions_ztest`, `proportion_confint`
  (normal/Wald, Wilson, Clopper-Pearson, Agresti-Coull, Jeffreys), and
  `proportion_effectsize` (Cohen's h).
- **SVG plotting** - `line_plot_svg`, `scatter_plot_svg`,
  `residual_plot_svg`, and `acf_plot_svg`, configurable via `PlotOptions`.

  All built and verified end to end; 1 new pytest case covers the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.5.0] - 2026-12-06

### Added

- **`MiceImputer`** - mean imputation and chained-equations (MICE-style)
  imputation for matrices with missing cells (`.mean_impute(data)`,
  `.fit_transform(data)`), where missing cells are `None`.
- **`PropensityScore`** and **`balance_diagnostics`** - propensity-score
  fitting, inverse-probability-weighted ATE/ATT estimation (`.ipw`), and
  standardized mean-difference covariate balance diagnostics.
- **Evaluation metrics** - `regression_metrics` (MAE/MSE/RMSE/MAPE/R²),
  `confusion_matrix`, and `bootstrap_mean_interval`.
- **`RobustLinearModel`** - Huber robust linear regression via IRLS, with
  sandwich standard errors.
- **Correlation** - `pearson`, `spearman`, and `correlation_matrix`.
- **`describe`** - descriptive statistics (mean, std, variance, quartiles,
  skewness, excess kurtosis).
- **`ExponentialSmoothing`** - Holt-Winters exponential smoothing (SES,
  Holt's linear trend, and seasonal variants), with `.forecast(steps)`.
- **`seasonal_decompose`** and **`Stl`** - classical and STL seasonal
  decomposition.

  All built and verified end to end; 1 new pytest case covers the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.4.0] - 2026-12-06

### Added

- **`Gam`** - Gaussian additive model with truncated-power spline terms,
  built via `.linear(column)` / `.smooth(column, knots, degree=3)` /
  `.no_intercept()` / `.penalized(lambda_=None)`, then `.fit(x, y)`. The
  result exposes the underlying `OlsResult` as `.ols`, plus `.lambda_`,
  `.edf`, `.gcv`, and `.predict(x)`.
- **`Iv2Sls`** - instrumental-variables / two-stage-least-squares
  regression (`.fit(x, y, instruments)`), with the usual coefficient,
  standard-error, and fit-statistic fields plus `.predict(x)`.
- **`LocalLevelModel`** - local-level (random-walk-plus-noise) structural
  time series model fit by the Kalman filter
  (`LocalLevelModel(observation_variance, level_variance).fit(y)`), with
  `.level`, `.fitted_values`, `.log_likelihood`, and `.forecast(steps)`.
- **`one_way_manova`** and **`pca`** - one-way MANOVA (Wilks' lambda with
  Rao's F approximation) and principal component analysis
  (`PcaResult.transform(x, components)`).

  All built and verified end to end; 1 new pytest case covers the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.3.0] - 2026-12-06

### Added

- **Remaining time-series and hypothesis-testing bindings** - the
  `python/` package now also exposes `Sarima`, `Sarimax` (seasonal ARIMA,
  with and without exogenous regressors), `Vecm` (Johansen cointegration),
  and `Varmax` (vector ARMA with exogenous regressors and `.forecast`),
  bringing the bound time-series surface to parity with the Rust crate's
  `time_series` module.
- **Hypothesis-testing module** - `ttest_one_sample`, `ttest_two_sample`,
  `ttest_paired`, `chisq_goodness_of_fit`, `chisq_independence`,
  `mann_whitney`, `kruskal_wallis`, `ks_one_sample`, `ks_two_sample`,
  `shapiro_wilk`, `wilcoxon_signed_rank`, `sign_test`, `anderson_darling`,
  `lilliefors`, `anova_one_way`, `anova_two_way`, `multicomp_adjust`
  (Bonferroni/Holm/Benjamini-Hochberg/Benjamini-Yekutieli), `tukey_hsd`,
  and `wald_linear`.
- **Contingency-table statistics** - `table2x2`, `odds_ratio_ci`,
  `mcnemar`, and `cochran_mantel_haenszel`.
- **Regression diagnostics** - `variance_inflation_factors`,
  `breusch_pagan`, `white_test`, and `reset_test`.

  All built and verified end to end; 4 new pytest cases cover the added
  surface. This is a version bump of the separately-versioned `inferust`
  PyPI package only; the Rust crate's public API is unchanged.

## Python package [0.2.0] - 2026-12-05

### Added

- **Expanded Python bindings** - the `pyo3`/`maturin`-based `python/`
  package now exposes 19 models, up from 3 (`Ols`, `Logistic`, `Poisson`):
  adds `Wls`, `Probit`, `Gamma`, `InverseGaussian`, `NegativeBinomial`,
  `MultinomialLogit`, `OrderedLogit`, `ZeroInflatedPoisson`, `KaplanMeier`,
  `CoxPh`, `MixedLinear` (random-intercept LMM via `fit_random_intercept`),
  `Gee` (population-averaged GEE with `family="binomial"|"poisson"` and
  `working_correlation="independence"|"exchangeable"|"ar1"`), `Arima` (CSS
  or exact MLE, with `.forecast`), `Var` (with `.forecast`), and `PanelOls`
  (entity/time/two-way fixed effects), plus a formula-based `DataFrame`
  (`.ols(formula)` and `.glm(formula, family=...)`, R-style syntax e.g.
  `"y ~ x1 + C(group)"`). All built and verified end to end.
- **Type stubs** - `python/inferust.pyi` and a `py.typed` marker, picked up
  automatically by maturin so the built wheel ships as a typed `inferust`
  package (IDE/mypy support).
- **Python test suite** - `python/tests/test_bindings.py` (pytest), wired
  into a new `python-bindings` CI job that builds the wheel and runs it on
  every push/PR touching `python/`.
- **Multi-platform wheel workflow** - `.github/workflows/publish-python.yml`
  builds Linux/macOS/Windows wheels via `maturin-action` and publishes to
  PyPI through trusted publishing (OIDC) on a `python-v*.*.*` tag. Requires
  a one-time trusted-publisher setup on pypi.org before it can publish.

  This is a version bump of the separately-versioned `inferust` PyPI
  package only; the Rust crate's public API is unchanged.

## [0.9.1] - 2026-12-05

### Fixed

- **OLS and GLM performance at large n** - `OLS`'s leverage/HC-covariance
  loops and the shared IRLS normal-equations accumulation (used by every
  `Logistic`/`Poisson`/`Gamma`/`InverseGaussian`/`Probit`/`NegativeBinomial`
  fit iteration) walked the column-major design matrix in row-major order,
  causing a cache miss on nearly every element access at large `n`.
  Reorganized both to iterate over the small coefficient-pair dimension
  outer and rows inner over contiguous column slices, exploiting symmetry
  to halve the work. Also stopped recomputing a full SVD of the n-row
  design matrix just to report OLS's condition number - it is now derived
  from the already-computed Cholesky factor - and removed a redundant full
  copy of the design matrix when there are no per-observation weights.
  Benchmarked against statsmodels at `n = 100,000`: OLS and Poisson GLM,
  which previously lost to statsmodels at that scale, are now 1.2-1.8x
  faster, with no change to any parity test's expected values.
- **Multinomial logit Hessian** - `discrete::MultinomialLogit`'s per-Newton-
  iteration Hessian had the same O(n * classes^2 * features^2) cache-hostile
  access pattern; it's now computed block-by-block via a scaled copy of the
  design matrix plus one GEMM per class pair, exploiting the Hessian's block
  symmetry to halve the work.

### Added

- **Python bindings (early slice)** - a `pyo3`/`maturin`-based `python/`
  package exposing `Ols`, `Logistic`, and `Poisson` to Python, built and
  verified end to end (including error propagation) against the crate's
  existing models. Published to PyPI as `inferust` 0.1.0; more models will
  be added incrementally following the same pattern.

## [0.9.0] - 2026-12-04

### Added

- **VARMAX exact MLE** - `Varmax::with_ma(q)` fits VARMA(p,q)+X by joint
  multivariate Kalman-filter MLE over a block-companion state space,
  matching statsmodels' `VARMAX(order=(p, q))` state space exactly (not the
  textbook Hamilton form naively generalized to blocks - see
  `docs/parity.md`). `VarmaxResult` gained `ma_coefficients`, `sigma`,
  `ma_lags`, and `log_likelihood` fields, and `forecast()` now accounts for
  the MA term.

### Fixed

- **VECM Johansen eigenvectors** - the reduced-rank regression symmetrized a
  non-symmetric matrix directly before eigendecomposition, which silently
  produced the wrong eigenvectors (and therefore β/α/Γ). Fixed via a proper
  congruence transform through `S11⁻¹ᐟ²`; β is now Phillips-normalized to
  match statsmodels' `VECM` convention.
- **VARMAX OLS log-likelihood/AIC/BIC** - previously summed per-equation
  marginal log-likelihoods (implicitly assuming a diagonal innovation
  covariance); now uses the true joint multivariate Gaussian density with
  the full, possibly correlated, covariance.

### Changed

- **SARIMAX exact MLE** - `Sarimax::exact_mle()` jointly estimates exog and
  ARMA parameters via a Kalman-filter Gaussian likelihood, pinned against
  statsmodels' `SARIMAX`.
- **README trimmed** - per-module code examples moved to
  [EXAMPLES.md](EXAMPLES.md); the stale in-README changelog section and the
  long "Shipped" roadmap checklist were replaced with pointers to this file
  and `docs/parity.md`.

## [0.8.2] - 2026-09-05

### Changed

- **Crate description** - shorter crates.io / README intro that says what
  inferust does in plain language.

### Fixed

- **OLS HAC / cluster rust-analyzer** - Newey-West and cluster meat use
  explicit `f64` loops so nalgebra `AddAssign` / `Mul` inference no longer
  fails in the IDE.

## [0.8.1] - 2026-09-05

### Fixed

- **Parity harness path** - `scripts/parity_statsmodels.py --out` now accepts
  only a fixture subdirectory name under `tests/fixtures/`, so the write
  path cannot escape the repository.

## [0.8.0] - 2026-09-05

### Added

- **Unified results** - `ModelResult` now exposes `nobs`, `predict`, and
  `predict_interval`. `Prediction` carries mean / SE / Wald bounds.
  `summary()` returns a `Display` value; OLS `summary()` is a `String`.
- **Formula front door** - `Design` alias, plus `DataFrame` methods for
  `gamma`, `glm`, `inverse_gaussian`, `robust`, `panel_fe` / `panel_time_fe`
  / `panel_re`, and `mixed`. `df.predict` / `df.predict_interval` take a
  fitted result and the same formula.
- **State-space engine** - Kalman RTS smoother, `Z`/`T`/`R`/`H`/`Q`
  accessors, and multi-step forecasts. `Sarimax::exact_mle()` jointly
  estimates exog + SARIMA on the Kalman likelihood (default remains
  two-step OLS + SARIMA).
- **Shared `CovType`** - HC0–HC3, HAC, and cluster sandwich on GLM
  (logistic/Poisson/Gamma/IG), discrete (probit/NB2), and panel FE
  (`.robust()` / `.with_covariance()` / `.cluster_robust()`).
  `OlsCovariance` is now an alias for `CovType`.

### Notes

- VARMAX full statespace MLE and VECM β/α/Γ remain future work.

## [0.7.0] - 2026-08-11

### Added

- **ARIMA exact Kalman MLE** - `.exact_mle()` uses a Hamilton-form state-space
  likelihood matching statsmodels SARIMAX filter; L-BFGS with CSS/OLS warm
  start. CSS remains the default. Parity for ARIMA(1,0,0) and ARIMA(1,0,1).
- **Panel SE options** - `PanelOls::within_df(true)` rescales classical SEs to
  absorbed-FE degrees of freedom; `.cluster_entity()` / `.cluster(groups)` wire
  demean-then-cluster-robust OLS. Defaults stay demean-then-OLS.
- **Penalized GAM + GCV** - `GaussianGam::penalized()` / `.smoothing(None|Some(λ))`
  with truncated-power knot penalties and GCV λ selection. Unpenalized OLS
  remains the default.

### Fixed

- **Mixed REML** - exact random-intercept REML log-likelihood after EM, with
  profile polish for variance components; parity pins params/bse/VC/llf.
- **Robust sandwich SEs** - Huber asymptotic covariance matches statsmodels RLM
  `cov='H1'` / `bcov_scaled`, so fixture `bse` is pinned.

### Notes

- SARIMAX / VARMAX full statespace MLE and VECM β/α/Γ remain future work.

## [0.6.0] - 2026-08-11

### Added

- **Inverse Gaussian GLM** - `InverseGaussian` with Log (default) and
  InverseSquared links; wired through `GlmFamily::InverseGaussian` with parity
  against statsmodels (`inverse_gaussian_glm`).
- **Parity breadth** - fixtures and tests for `GaussianGam`, `Iv2Sls`,
  `MiceImputer`, `PropensityScore::ipw`, `Sarimax` (exog OLS), `Vecm`
  (Johansen eigenvalues/trace), and `Varmax` (per-equation OLS).
- **Fuller GEE surfaces** - z/p/rho for GEE Poisson alongside params/bse.
  Robust and mixed inference polish (RLM H1 sandwich; exact REML) land in 0.7.0.

### Notes

- SARIMAX / VARMAX statespace MLE and VECM β/α/Γ remain out of scope; only the
  closed-form pieces above are audited.

## [0.5.0] - 2026-08-11

### Added

- **Panel time fixed effects** - `PanelOls::fit_time_fe` demeans by time period
  then runs OLS without an intercept, matching
  `linearmodels.panel.PanelOLS(time_effects=True)` on coefficients.
- **Panel two-way fixed effects** - `PanelOls::fit_two_way_fe` uses iterative
  entity/time demeaning (method of alternating projections), matching
  linearmodels with `entity_effects=True, time_effects=True` on balanced and
  unbalanced panels.
- **Parity** - `panel_time_fe` and `panel_two_way_fe` fixtures (within-OLS SEs,
  same convention as entity FE).
- **`glm_family` Binomial and Gamma parity** - front-end dispatch audited against
  `logit_small` and `gamma_glm` (params, bse, llf / deviance).
- **README panel example** - entity FE, time FE, two-way FE, RE, and Hausman.

### Fixed

- **Publish workflow** - tagging after a local `cargo publish` no longer fails
  CI when the version already exists on crates.io.
- **`GlmFamily::InverseGaussian`** - no longer silently runs Gamma IRLS; `fit`
  returns an explicit "not implemented" error until a real IG estimator exists.

### Notes

- FE standard errors remain demean-then-OLS, not linearmodels' within-df
  correction.

## [0.4.0] - 2026-08-10

### Added

- **Panel random effects** - `PanelOls::fit_random_effects` implements the
  Swamy–Arora / GLS quasi-demeaning estimator with intercept, matching
  `linearmodels.panel.RandomEffects` (`cov_type="unadjusted"`). Results include
  σ²_e, σ²_u, and per-entity θ.
- **Hausman test** - `hausman_fe_re` compares entity FE slopes to RE slopes using
  the FE-within OLS covariance (the same SE convention as `fit_entity_fe`).
- **Parity** - `panel_re` fixture plus tests for RE params/SEs/variance
  components/θ and the Hausman statistic. Regenerating fixtures needs
  `linearmodels`.

### Notes

- Entity FE was already covered in 0.3.2. Time FE / two-way FE arrive in 0.5.0.
- Hausman uses inferust's within OLS covariance, not linearmodels' within-df
  correction, so it is comparable to a demean-then-OLS FE fit.

## [0.3.2] - 2026-08-10

### Added

- **PCA parity** - fixture and tests against `statsmodels.multivariate.pca.PCA`
  (covariance / demean / eig), covering mean, loadings (sign-aligned), explained
  variance and ratio, and scores.
- **One-way MANOVA parity** - fixture and tests against
  `statsmodels.multivariate.manova.MANOVA` for Wilks' λ, Rao F, degrees of
  freedom, and p-value.
- **Panel entity FE parity** - fixture and tests for `PanelOls::fit_entity_fe`.
  Coefficients match `linearmodels.panel.PanelOLS(entity_effects=True)`;
  within standard errors match demean-then-OLS (inferust's implementation).

### Fixed

- **MANOVA F approximation** - replaced the single-root shortcut
  (`df_error = n − g − p + 1`) with Rao's F approximation so Wilks' λ inference
  matches statsmodels. Wilks' λ itself was already correct.
- **CI Actions on Node 20** - bumped `actions/checkout` to v5 and `actions/cache`
  to v5 so GitHub runners stop force-running deprecated Node 20 actions.

### Notes

- Panel random effects remain unimplemented; use `mixed::MixedLinearModel` for
  random intercepts. Regenerating fixtures now also needs `linearmodels` for
  `panel_fe`.

## [0.3.1] - 2026-08-10

Same content as the aborted 0.3.0 upload. That version was published during a GitHub
Actions billing outage that made the release look failed; the git tag and branch were
rolled back, and 0.3.0 should be yanked. crates.io does not reuse version numbers, so
this is 0.3.1.

### Changed

- **Dependency upgrades** - `nalgebra` 0.33 to 0.35, `statrs` 0.17 to 0.19,
  `thiserror` 1 to 2, and `polars` 0.46 to 0.55. No inferust API changed, and all 300
  parity and unit tests pass unmodified.
- **Deduplicated the dependency tree** - `statrs` 0.17 pulled `nalgebra` 0.32 while the
  crate depended on 0.33 directly, so both were compiled, along with two copies of
  `simba`. `statrs` 0.19 shares `nalgebra` 0.35, and `cargo tree --duplicates` is now
  empty.

### Added

- **Declared MSRV** - `rust-version = "1.89"`, the floor set by `nalgebra` 0.35 and
  `statrs` 0.19 and verified with `cargo +1.89 check --all-targets`. A CI job now holds
  the line so it cannot drift silently. The optional `polars` feature pulls
  dependencies needing a newer toolchain, so the floor covers the default feature set.

### Fixed

- **Documentation drift in `docs/parity.md`** - 28 audit-matrix rows still read
  "pending first run" despite their tests passing, and the backlog listed `glm_family`,
  `discrete`, `gee`, `mixed`, `robust`, and the `Var`/`Sarima` forecast paths as having
  no fixtures when each does. Statuses now reflect the suite, nine missing rows were
  added for the discrete, `glm_family`, `gee`, `mixed`, and `robust` fixtures, and the
  backlog lists only genuine gaps, including `panel`, which had been omitted entirely.
- **CI was weaker than the release gate** - it linted only default targets and default
  features, so tests, examples, and the whole `polars` bridge went unchecked, and there
  was no rustdoc or packaging step. It now runs `clippy --all-targets --all-features`,
  `test --all-features`, `cargo doc` with `-D warnings`, and `cargo package`. The polars
  breakage fixed in this release is exactly the class of failure the old gate missed.
- **Polars string columns** - `from_polars` no longer relies on `into_no_null_iter`,
  which stopped satisfying its trait bounds for `StringChunked` in polars 0.55. The
  replacement also closes a latent gap: null string entries now raise the same
  "call drop_nulls first" error that null float columns already did, instead of being
  silently skipped.

### Breaking

- Only for users of the optional `polars` feature: `polars_bridge::from_polars` takes a
  `&polars::prelude::DataFrame`, so callers must move to polars 0.55. The default
  feature set is unaffected, and `nalgebra` and `statrs` are internal only, so nothing
  else changes for downstream code.

### Notes

- **statrs quantile precision is fixed upstream** - the coarse `inverse_cdf` bisection
  documented in 0.2.0 is resolved in statrs 0.19; raw quantiles now round-trip through
  `cdf` to `1e-16` rather than `1e-5`. `power::refine_upper_quantile` and
  `proportion::refine_beta_quantile` are retained and now converge on the first Newton
  step, keeping `cdf(q) == p` pinned to the accurate primitives. `docs/parity.md` has
  been updated so it no longer tells contributors to work around a resolved defect.

## [0.2.0] - 2026-07-30

### Added

- **Power analysis** (`power`) - `TTestPower`, `TTestIndPower`, `NormalIndPower`, and
  `FTestAnovaPower` with achieved-power and sample-size solving, plus noncentral t, F,
  and chi-square CDFs. Mirrors `statsmodels.stats.power`.
- **Proportion inference** (`proportion`) - one- and two-sample z-tests, five
  confidence-interval methods (normal, Wilson, Clopper-Pearson, Agresti-Coull,
  Jeffreys), and Cohen's h effect size. Mirrors `statsmodels.stats.proportion`.
- **Seasonal decomposition** (`seasonal`) - classical additive and multiplicative
  decomposition via centered moving averages, and `Stl` with optional robustness
  iterations. Mirrors `statsmodels.tsa.seasonal`.
- **Exponential smoothing** (`smoothing`) - `SimpleExpSmoothing`, `Holt` with optional
  damped trend, and `ExponentialSmoothing` with additive or multiplicative seasonality,
  reporting fitted values, SSE, AIC/BIC, and forecasts. Mirrors
  `statsmodels.tsa.holtwinters`.
- **Two-way ANOVA** - `hypothesis::anova::two_way` with interaction and Type I or
  Type II sums of squares for unbalanced factorial designs.
- **Forecast intervals** - `sarima_forecast_standard_errors` plus `forecast_with_ci`
  on `ArimaResult`, `SarimaResult`, and `VarResult`, matching
  `get_forecast().conf_int()` and `VARResults.forecast_interval`.
- **Case study example** - `examples/case_studies.rs` walks applied credit-risk,
  epidemiological, and panel-count workflows end to end.
- **Parity coverage** - new fixtures and test suites for all of the above:
  `parity_power`, `parity_proportion`, `parity_seasonal`, `parity_smoothing`, and new
  cases in `parity_hypothesis` and `parity_timeseries`. The suite grows from 249 to
  300 tests.

### Fixed

- **Quantile precision** - `statrs`' `FisherSnedecor`, `ChiSquared`, and `Beta`
  `inverse_cdf` terminate a bisection near `1e-5`, which cost about `5e-6` in ANOVA
  power and `2.6e-5` in Clopper-Pearson bounds. Both are now polished with Newton
  steps on the CDF, bringing ANOVA power to `1e-9` and the exact proportion intervals
  to `1e-10` against statsmodels.
- **STL iteration defaults** - `Stl` followed Cleveland's original Fortran, which runs
  2 inner passes (1 when robust). statsmodels' `STL.fit` instead defaults to 5 inner
  passes (2 when robust), so the two decompositions stopped at different points and
  agreed only to about three decimal places. Matching statsmodels' counts brings
  trend, seasonal, and resid to `1e-12` for the default fit and `2e-11` for the
  robust fit. Both counts remain overridable via `inner_iter` and `outer_iter`.

### Notes

- One divergence from statsmodels is documented in `docs/parity.md`: Holt-Winters
  forecasts differ at horizons where `h % period == 0`, because statsmodels
  overwrites the seasonal state derived from the final observation when it extends
  the state array for forecasting. inferust continues the standard recursion.

## [0.1.22] - 2026-07-06

### Changed

- **PACF default** -  `pacf()` now uses `PacfMethod::YuleWalker` (statsmodels `method="ywm"`);
  OLS-AR remains available via `PacfMethod::Ols` or `pacf_with_method`.
- **ZIP result layout** -  count and inflation coefficient blocks now match statsmodels
  `ZeroInflatedPoisson` parameter order.
- **Ordered logit** -  batched linear-predictor accumulation in the gradient loop.

### Fixed

- **Discrete parity** -  ZIP block mapping, multinomial parameter layout, ordered-logit
  threshold checks; tightened NB2/ZIP/MNLogit tolerances.
- **Docs** -  replaced em dashes with hyphens in user-facing README, CHANGELOG, and
  crate metadata (crates.io listing).

## [0.1.21] - 2026-07-06

### Added

- **Full benchmark suite** -  `examples/bench_all.rs`, statsmodels counterpart, Docker images;
  see `bench/README.md`.
- **CI smoke benchmark** -  `examples/bench_smoke.rs` (OLS, Logistic, Poisson).
- **Shared IRLS kernel** (`src/irls.rs`) -  incremental `X'WX` accumulation reused across GLM/discrete fits.
- **PACF methods** -  `PacfMethod::{Ols, DurbinLevinson, YuleWalker}` and `pacf_ywm()`.

### Changed

- **Cox PH** -  backward risk-set cumulative pass (O(n·p²) per Newton step vs O(n²·p²)).
- **Probit / NB2 / Gamma / ZIP EM** -  avoid per-iteration design-matrix clones; ZIP EM defaults 50 outer / 5 inner IRLS steps.
- **Robust LM** -  quickselect MAD; sandwich meat without n×n diagonal matrices.
- **Ordered logit** -  line search uses LL-only evaluations.

## [0.1.20] - 2026-07-06

### Added

- **GEE parity** -  `gee_poisson` statsmodels fixture and `tests/parity_gee.rs`.
- **Generic GLM parity** -  `tests/parity_glm_family.rs`; `GlmFamily::InverseGaussian`
  dispatch and `GlmResult::coefficients()`.
- **VAR impulse responses** -  `VarResult::impulse_response` with Cholesky identification.
- **OLS column-major API** -  `Ols::fit_column_major` for BLAS-friendly layouts.
- **Post-estimation trait** -  `post_estimation::ModelResult` and
  `wald_linear_contrast` across OLS/GLM results.
- **Polars bridge** -  optional `polars` feature with `polars_bridge::from_polars`.
- **Panel FE** -  `panel::PanelOls::fit_entity_fe` and `two_way_cluster_ids` helper.

## [0.1.19] - 2026-07-06

### Added

- **MixedLM random slopes** -  `MixedLinearModel::fit_random_intercept_slope`
  estimates group-specific random intercepts and a random slope on one covariate,
  reporting `random_slopes` and `variance_components.var_slope`.

## [0.1.18] - 2026-07-06

### Added

- **Discrete-choice parity harness** -  statsmodels reference fixtures and
  `tests/parity_discrete.rs` for Probit, Negative Binomial, Multinomial Logit,
  Ordered Logit, and Zero-Inflated Poisson.
- **Formula API for discrete models** -  `DataFrame::probit`,
  `negative_binomial`, `multinomial`, `ordered_logit`, and `zip`.

## [0.1.17] - 2026-07-06

### Added

- **State-space Kalman filter** (`statespace::LinearGaussianModel`) -  multivariate
  linear-Gaussian filtering with exact Gaussian log-likelihood for ARMA models.
- **Exact ARIMA MLE** -  `Arima::exact_mle()` / `ArimaMethod::ExactMle` fits
  MA components via state-space MLE instead of conditional sum of squares.
  `Sarima::exact_mle()` uses the same engine when seasonal orders are zero.

## [0.1.16] - 2026-06-22

### Added

- **Discrete choice models -  full MLE rewrites** (`src/discrete.rs`):
  - `Probit` -  IRLS with Fisher scoring weights φ²/(Φ(1−Φ)), proper SE/z/p/AIC/BIC/pseudo-R²
  - `NegativeBinomial` -  NB2 alternating IRLS (β) + Newton (overdispersion α); uses `digamma` for score; log-likelihood reported
  - `MultinomialLogit` -  true K-class softmax Newton-Raphson (not one-vs-rest); log-sum-exp stable; full (K-1)p×(K-1)p Hessian
  - `OrderedLogit` -  proportional-odds model; reparameterized cutpoints (log-gap encoding) for ordering constraint; gradient ascent with Armijo backtracking line search; BHHH outer-product covariance
  - `ZeroInflatedPoisson` -  EM algorithm; E-step posterior structural-zero probabilities; M-step weighted IRLS for count and inflation models

## [0.1.15] - 2026-06-22

### Fixed

- **`GammaLink::Identity` IRLS divergence** -  linear predictor `eta` is now
  clamped to `1e-8` after each IRLS update, keeping it in the Gamma
  distribution's support and preventing divergence when early iterates go
  negative.
- **`GEE` working correlation** -  replaced the independence-only stub with a
  full GEE estimator supporting `Independence`, `Exchangeable`, and `AR(1)`
  working correlation structures. Standard errors are now the empirical
  sandwich estimator, valid even when the working correlation is
  mis-specified. Result type changed to `GeeResult` (flat struct) with
  `coefficients`, `robust_std_errors`, `z_statistics`, `p_values`, `rho`,
  and `cluster_count`.
- **`MixedLinearModel` variance-component estimation** -  replaced the
  group-mean-residual stub with an EM-algorithm REML estimator for
  random-intercept LMMs. Now reports variance components (`var_random`,
  `var_residual`, `icc`), EBLUP random intercepts, GLS-based fixed-effect
  standard errors, t/p values, and approximate REML log-likelihood.
  `MixedLinearResult` now carries `coefficients`, `std_errors`,
  `t_statistics`, `p_values`, `variance_components`, `iterations`, and
  `reml_loglik`.
- **`RobustLinearModel` standard errors** -  added sandwich (HC) standard
  errors computed from the M-estimator bread (`X'WX`) and meat (`X'ψ²X`).
  `RobustLinearResult` now exposes `robust_std_errors`, `robust_t_statistics`,
  and `robust_p_values` alongside the existing WLS-derived `fit.std_errors`.
- **`docs/parity.md`** -  removed stale GLS "bse/t/p excluded" note (that
  sigma² bug was fixed in 0.1.14).

## [0.1.14] - 2026-06-21

### Added

- **Parity coverage -  nonparametric tests**: `ks_one_sample`, `ks_two_sample`,
  `kruskal_wallis`, `shapiro_wilk` now have scipy reference fixtures and
  integration tests in `tests/parity_hypothesis.rs`.
- **Parity coverage -  chi-squared goodness-of-fit**: `hypothesis::chisq::goodness_of_fit`
  now tested against `scipy.stats.chisquare`.
- **Parity coverage -  survival**: `KaplanMeier` (survival probabilities, n_events,
  n_censored) and `log_rank_test` (χ² statistic, p-value) now tested against
  `statsmodels.duration.survfunc.SurvfuncRight` and `scipy.stats.logrank` in
  `tests/parity_survival.rs`.
- **Parity coverage -  contingency tables**: `mcnemar` and `odds_ratio_ci` / `table2x2`
  now tested against `statsmodels.stats.contingency_tables.mcnemar` and
  `scipy.stats.contingency.odds_ratio` in `tests/parity_contingency.rs`.
- **Parity coverage -  diagnostics**: `variance_inflation_factors`, `breusch_pagan`,
  `white_test`, and `reset_test` now tested against statsmodels equivalents in
  `tests/parity_diagnostics.rs`.

### Notes

- KS p-values differ by up to 3 % from scipy due to different asymptotic series
  (Marsaglia 2003 vs. scipy's implementation); tolerances documented in test file.
- Shapiro-Wilk p-values differ substantially (Royston approximation vs. AS R94);
  tests verify W-statistic agreement and directional p-value agreement only.
- VIF differs by < 1 % because statsmodels always adds an intercept to the
  auxiliary regression while inferust does not.

## [0.1.13] - 2026-06-21

### Added

- **Multiple-testing corrections** -  `hypothesis::multicomp::adjust(p_values, alpha, method)`
  with `Bonferroni`, `Holm`, `BenjaminiHochberg`, and `BenjaminiYekutieli`,
  matching `statsmodels.stats.multitest.multipletests` exactly.
- **Tukey HSD post-hoc test** -  `hypothesis::tukey::tukey_hsd(groups, names, alpha)`
  for family-wise-error-rate-controlled pairwise comparisons after ANOVA, with
  the Tukey-Kramer adjustment for unequal group sizes. Matches
  `statsmodels.stats.multicomp.pairwise_tukeyhsd` on mean differences and
  standard errors; the q-critical value, p-values, and confidence intervals
  depend on the studentized range distribution, which inferust computes via
  quadrature (~1e-9 accurate) rather than statsmodels' interpolated table
  (~1e-3 accurate) -  see `docs/parity.md`.
- **Ridge, Lasso, and ElasticNet regression** -  `regression::{Ridge, Lasso,
  ElasticNet}` with closed-form ridge and coordinate-descent lasso/elastic
  net (soft-thresholding), following the scikit-learn/glmnet convention of
  never penalizing the intercept.
- **Gamma GLM** -  `glm::Gamma` for positive, right-skewed continuous outcomes
  (costs, durations, claim sizes), with `InversePower` (canonical), `Log`,
  and `Identity` links, IRLS/Fisher-scoring fitting, and the same covariance,
  residual, likelihood-ratio, and prediction-interval helpers as
  `Logistic`/`Poisson`. `glm_family::GlmFamily` gained a `Gamma` variant.
- **Granger causality F-test** -  `time_series::granger_causality(y, x, lag)` for
  whether lagged values of `x` help predict `y`.
- **Engle-Granger cointegration test** -  `time_series::engle_granger(y, x, lags)`
  for two-step residual-based cointegration testing with one regressor.
- **Wilcoxon signed-rank** and **sign test** -  `hypothesis::nonparametric::wilcoxon_signed_rank`
  and `::sign_test` for paired-sample inference; signed-rank handles zero
  differences and ties.
- **Anderson-Darling** and **Lilliefors** normality tests -  added to
  `hypothesis::nonparametric` alongside Shapiro-Wilk. Both estimate mean and
  variance from the sample.
- **Wald linear-restriction tests** -  `hypothesis::wald_linear(beta, cov, R, q, df)`
  plus convenience `.wald_test(R, q)` methods on `OlsResult`, `LogisticResult`,
  and `PoissonResult`. Returns both the χ² and finite-sample F forms.
- `OlsResult.covariance_matrix` is now exposed (was previously available only as
  `std_errors`).
- Parity fixtures and Rust integration tests for every feature above.

- **statsmodels parity harness** -  `scripts/parity_statsmodels.py` generates
  reference JSON fixtures from `statsmodels` / `scipy.stats` on deterministic
  LCG-built datasets; integration tests under `tests/parity_*.rs` load each
  fixture and compare every output at a per-field tolerance.
- **Parity audit doc** -  `docs/parity.md` defines the parity contract, the
  tolerance policy, the per-module status matrix, and the prioritized backlog
  of estimators still needing parity coverage.
- First-pass parity coverage: OLS (Nonrobust, HC0–HC3), WLS, Logit, Poisson,
  Cox PH, ACF/PACF/Ljung-Box, ADF, one- and two-sample t-tests, one-way ANOVA,
  Mann-Whitney U, chi-squared independence, Pearson/Spearman, descriptive
  summary statistics. ARIMA covered structurally (CSS vs MLE differ by design).
- Parity coverage for the Tier 1 additions above: `multicomp`, `tukey_hsd`,
  `ridge_small`/`lasso_small`/`elastic_net_small`, and `gamma_glm` (both
  links) fixtures and `tests/parity_*.rs` assertions.

## [0.1.12] - 2026-05-06

### Added

- Added `formula!` macro for Rust-native formula strings such as `formula!(y ~ x1 + C(group))`.
- Added string categorical columns to `DataFrame` via `with_categorical_column` / `add_categorical_column`, with `C(column)` treatment-dummy expansion.
- Added `regression::QuantileRegression` with IRLS fitting, asymptotic inference, pseudo R1, confidence intervals, summary output, prediction, and formula fitting via `DataFrame::quantile`.
- Added `statespace` with scalar Kalman filtering and a local-level state-space model.
- Added `gam::GaussianGam` with spline-basis additive regression.
- Added `gmm::Iv2Sls` for instrumental-variables / two-stage least-squares regression.
- Added ordered logit and zero-inflated Poisson starters to `discrete`.
- Added `multivariate` with one-way MANOVA and PCA starters.
- Added `treatment` with propensity-score IPW treatment effects and balance diagnostics.
- Added `imputation::MiceImputer` with mean imputation and chained-equation regression passes.
- Added `contingency` with 2x2 odds/risk ratios, odds-ratio intervals, McNemar, and Cochran-Mantel-Haenszel.
- Added one-way cluster-robust covariance for `Ols` and `Wls`.
- Added formula transforms (`log`, `sqrt`, `exp`) and `DataFrame::drop_missing()`.

## [0.1.10] - 2026-05-01

### Added

#### GLS / FGLS (`regression`)
- **Generalized Least Squares** (`Gls`) for arbitrary known error covariance Ω: Cholesky-factored (XᵀΩ⁻¹X)⁻¹ XᵀΩ⁻¹y transform with full Wald inference and summary.
- **Feasible GLS** (`Fgls`) via iterative Cochrane-Orcutt with Prais-Winsten first-observation correction; converges in ≤ 50 iterations, exposes estimated AR(1) autocorrelation ρ.

#### Rolling / Recursive OLS (`regression`)
- **Rolling OLS** (`RollingOls`) -  independent OLS within a sliding window; returns per-window coefficients, standard errors, R², and `.slopes()` helper for a time-path of a single coefficient.
- **Recursive OLS** (`RecursiveOls`) -  Sherman-Morrison rank-1 covariance update; computes recursive residuals, CUSUM path, and Brown-Durbin-Evans (1975) boundaries; `.cusum_reject()` and `.print_cusum()` helpers.

#### Seasonal Models (`time_series`)
- **SARIMA(p,d,q)(P,D,Q,s)** -  multiplicative seasonal differencing, CSS estimation, Adam optimiser; `SarimaResult::forecast(history, steps)` with correct multi-level undifferencing.
- **SARIMAX** -  exogenous regressors projected out via OLS before SARIMA fit on residuals; exposes `exog_coefficients` alongside the full `SarimaResult`.
- **VECM** (`Vecm`) -  Johansen reduced-rank regression via symmetrized generalized EVP; trace statistics, cointegrating vectors β, adjustment speeds α, short-run matrices Γ, and `print_summary`.
- **VARMAX** (`Varmax`) -  VAR extended with exogenous columns in each equation's OLS regressor matrix; `VarmaxResult::forecast(history, exog_future)`.

#### Plot module (`plot`)
- New `Plot` builder with `line`, `scatter`, `bar`, `step`, `band`, `hline` series types.
- Convenience constructors: `Plot::acf`, `Plot::survival`, `Plot::residuals`.
- `to_svg() -> String` renders a self-contained SVG with clip-path, axis labels, title, and per-series legend.
- `save(path)` writes the SVG file; `print_ascii()` renders a 70 × 20 grid to the terminal.

## [0.1.9] - 2026-05-01

### Fixed

- Relaxed the Kruskal-Wallis small-sample test expectation to the attainable chi-squared p-value for three groups of size three.
- Stabilized the Shapiro-Wilk p-value approximation for small near-normal samples.
- Added light diagonal regularization for Cox PH information-matrix solves in near-singular fixtures.
- Added Durbin-Watson, Jarque-Bera, skew, kurtosis, and condition number diagnostics to the default OLS/WLS printed summary.
- Cleaned up clippy warnings in release-touched modules and refreshed completed README roadmap items.

## [0.1.8] - 2026-05-01

### Added

- Exposed `regression::Gls` / `Fgls` and `RollingOls` / `RecursiveOls` from the public regression module.
- Added seasonal time-series starters: `Sarima`, `Sarimax`, `Vecm`, and `Varmax`, with forecasts and summary helpers where applicable.
- Added `graphics` SVG plotting helpers for line, scatter, residual, and ACF plots.

### Fixed

- Hardened GLS/SARIMAX fitted-value calculations against nalgebra row/vector shape panics.
- Added regularized matrix-inverse fallbacks for collinear starter VAR/VECM/VARMAX examples.

## [0.1.7] - 2026-05-01

### Added

#### Survival Analysis (`survival`)
- **Kaplan-Meier estimator** with Greenwood confidence intervals, restricted mean survival time (RMST), and median survival time.
- **Log-rank test** for comparing two survival curves (chi-squared statistic + p-value).
- **Cox Proportional Hazards regression** via Newton-Raphson partial likelihood maximisation: coefficients, hazard ratios, standard errors, Wald z-statistics, p-values, HR confidence intervals, log-likelihood, and likelihood-ratio test.

#### ARIMA / Time Series (`time_series`)
- **Full ARIMA(p,d,q)** estimation via Conditional Sum of Squares (CSS) with Adam optimiser and finite-difference gradients; replaces prior AR-only stub.
- `ArimaResult::forecast(history, steps)` with correct multi-level undifferencing using stored tails.
- **VAR (Vector Autoregression)** for multivariate time series with `VarResult::forecast()`.
- **ADF (Augmented Dickey-Fuller) unit-root test** with MacKinnon (1994) critical values and asymptotic p-value.
- **KPSS stationarity test** (level and trend) with Bartlett-kernel long-run variance and Kwiatkowski (1992) critical values.

#### Nonparametric Hypothesis Tests (`hypothesis::nonparametric`)
- **Mann-Whitney U test** with normal approximation and tie correction.
- **Kruskal-Wallis H test** with tie correction and chi-squared p-value.
- **Kolmogorov-Smirnov one-sample test** (vs. N(μ,σ)) and **two-sample test** (Marsaglia asymptotic p-value).
- **Shapiro-Wilk normality test** -  Royston (1992) algorithm, valid for n = 3 … 5000.

#### Newey-West HAC Standard Errors (`regression`)
- `OlsCovariance::Hac { lags }` variant and `.hac(lags)` builder for both `Ols` and `Wls`.
- Bartlett-kernel HAC sandwich estimator -  suitable for autocorrelated residuals in time-series regressions.

#### Formula API improvements (`data`)
- `FormulaTerm` enum: `Numeric`, `Categorical`, `Interaction`, `Offset` -  replacing the prior flat string list.
- `Formula::parse()` supports: `C(var)` inline one-hot encoding; `x1:x2` interaction; `x1*x2` shorthand (main effects + interaction); `offset(var)` Poisson exposure; `- 1` / `+ 0` no-intercept; duplicate-term deduplication.
- `DesignMatrices` carries `intercept: bool` and `offset: Option<Vec<f64>>` so downstream models consume them automatically.
- `DataFrame::poisson()` now threads the offset through to `Poisson::with_offset()` when present.

## [0.1.6] - 2026-04-30

### Added
- Logistic regression post-estimation helpers for coefficient confidence intervals, covariance matrices, odds ratios, fitted probabilities, and delta-method average marginal-effect inference.
- Poisson count regression with MLE estimates, Wald inference, covariance matrices, fitted values, likelihood metrics, deviance, Pearson chi-square, AIC/BIC, incidence-rate ratios, prediction, formula fitting, and statsmodels parity tests.
- GLM residual diagnostics, likelihood-ratio tests, logistic classification metrics, logistic linear predictors, Poisson linear predictors, null deviances, offsets/exposure, and response-scale Poisson mean intervals.
- First-pass coverage for the remaining statsmodels roadmap: Probit, Negative Binomial, Multinomial Logit, generic GLM dispatch, categorical formula encoding, AR/ARIMA(p,d,0), Huber robust regression, independence GEE, and random-intercept mixed linear models.
- Cross-cutting diagnostics and evaluation utilities: VIF, Breusch-Pagan, White, RESET, ACF, PACF, Ljung-Box, regression metrics, confusion matrices, and bootstrap mean intervals.
- Runnable examples for diagnostics and discrete models.

### Changed
- Hardened starter modules with additional edge-case tests, validation checks, and rustdoc coverage.
- Added changelog coverage for prior releases and a standing place to record future versions before publication.

## [0.1.5] - 2026-04-29

### Added
- Weighted least squares via `regression::Wls`.
- Formula-based `DataFrame` fitting for OLS, WLS, and logistic models.
- Binary logistic regression with statsmodels-compatible coefficient estimates, Wald inference, log-likelihood, pseudo-R², AIC, BIC, and probability prediction.
- OLS HC0-HC3 robust covariance estimators, confidence intervals, influence measures, and residual diagnostics.
- Statsmodels-derived regression parity tests covering classical and robust OLS, diagnostics, influence, WLS, formulas, and logistic regression.

## [0.1.4] - 2026-04-29

### Changed
- Expanded README and crate-level docs for solver strategy, benchmark usage, robust inference, and statsmodels parity coverage.

## [0.1.3] - 2026-04-29

### Added
- Cholesky OLS fast path and SVD stable solver option.
- Benchmark tooling for inferust-vs-statsmodels timing comparisons.

### Fixed
- Aligned OLS information criteria calculations with statsmodels references.

## [0.1.2] - 2026-04-29

### Changed
- Cleaned crate metadata, repository links, CI badge references, package contents, and release documentation for crates.io publication.

## [0.1.1] - 2026-04-29

### Added
- Initial crates.io release stream with statistical modules for regression, hypothesis tests, descriptive statistics, and correlation utilities.

## [0.1.0] - 2026-04-29

### Added
- Initial repository version of `inferust` as a statsmodels-inspired Rust statistics crate.
