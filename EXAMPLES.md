# Examples

Runnable snippets for modules beyond the OLS / formula quick start in
[README.md](README.md). Every public type also has a doctested example on
[docs.rs](https://docs.rs/inferust).

## Weighted least squares

```rust
use inferust::regression::Wls;

let weights = vec![1.0, 0.8, 1.2, 1.5];
let result = Wls::new()
    .with_feature_names(vec!["hours_studied".into(), "prior_gpa".into()])
    .fit(&x, &y, &weights)
    .unwrap();

result.print_summary();
```

## Quantile regression

```rust
use inferust::regression::QuantileRegression;

let result = QuantileRegression::new(0.5)
    .with_feature_names(vec!["hours_studied".into(), "prior_gpa".into()])
    .fit(&x, &y)
    .unwrap();

let intervals = result.confidence_intervals(0.05).unwrap();
result.print_summary();
```

Formula users can call `frame.quantile("score ~ hours + gpa", 0.5)`, matching
the common `statsmodels.formula.api.quantreg(...).fit(q=0.5)` workflow.

## GAM, IV, and state-space starters

```rust
use inferust::gam::{GaussianGam, SplineTerm};

let gam = GaussianGam::new()
    .smooth(SplineTerm::cubic(0, vec![2.0, 4.0]).named("s(hours)"))
    .fit(&x, &y)
    .unwrap();

let smooth_predictions = gam.predict(&x).unwrap();
```

`GaussianGam` only fits a continuous, roughly-normal response. For a binary
or count response with a nonlinear predictor effect (a dose-response curve,
an age effect on event counts), use `LogisticGam` / `PoissonGam` instead —
same spline-term builder, dispatched to [`Logistic`](EXAMPLES.md) /
[`Poisson`](EXAMPLES.md) IRLS on the expanded design (unpenalized only):

```rust
use inferust::gam::{LogisticGam, SplineTerm};

let logistic_gam = LogisticGam::new()
    .smooth(SplineTerm::new(0, vec![0.0], 1).named("s(dose)"))
    .fit(&x, &binary_y)
    .unwrap();

let probabilities = logistic_gam.predict(&x).unwrap();
```

```rust
use inferust::gmm::Iv2Sls;

let iv = Iv2Sls::new()
    .with_feature_names(vec!["price".into()])
    .fit(&x, &y, &instruments)
    .unwrap();
```

```rust
use inferust::statespace::LocalLevel;

let state = LocalLevel::new(0.25, 0.05).fit(&y).unwrap();
let next = state.forecast(3).unwrap();
```

## Discrete, multivariate, and treatment effects

```rust
use inferust::discrete::{OrderedLogit, ZeroInflatedPoisson};

let ordered = OrderedLogit::new().fit(&x, &ordinal_y).unwrap();
let category_probabilities = ordered.predict_proba(&x);

let zip = ZeroInflatedPoisson::new().fit(&x, &counts, &inflation_x).unwrap();
```

## Zero-inflated negative binomial

For overdispersed count data with excess zeros that `ZeroInflatedPoisson`
underfits (claims counts, hospital visits, defect counts):

```rust
use inferust::discrete::ZeroInflatedNegativeBinomial;

let x = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0], vec![6.0]];
let visits = vec![0.0, 3.0, 0.0, 7.0, 2.0, 0.0];

// Same predictors drive both the "always zero" and count submodels here;
// in practice the two `x` matrices can differ.
let zinb = ZeroInflatedNegativeBinomial::new()
    .fit(&x, &visits, &x)
    .unwrap();

let predicted_counts = zinb.predict(&x);
```

## Tweedie regression

Tweedie's compound Poisson-Gamma distribution models a response that is
exactly zero with positive probability and continuously distributed above
zero — the classic case is insurance claim severity, where most policies
have zero claims and the rest have a right-skewed positive loss amount.
`var_power` (strictly between 1 and 2) controls the mean-variance
relationship; `1.5` is a common default:

```rust
use inferust::glm::Tweedie;

let x = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0], vec![6.0]];
let claim_amounts = vec![0.0, 120.5, 0.0, 340.2, 85.0, 0.0];

let tweedie = Tweedie::new()
    .with_var_power(1.5)
    .fit(&x, &claim_amounts)
    .unwrap();

tweedie.print_summary();
```

## Generalized linear mixed models (GLMM)

A GLMM adds a random intercept (and optionally a random slope) per group to
a GLM, for repeated/clustered binary or count outcomes — statsmodels has no
GLMM at all, so this is a capability beyond what `statsmodels.MixedLM`
(Gaussian-only) covers. `GlmmBinomial`, `GlmmPoisson`, `GlmmGamma`, and
`GlmmNegativeBinomial` share the same shape, fit via penalized
quasi-likelihood (PQL):

```rust
use inferust::mixed::GlmmBinomial;

// Four groups (e.g. patients), two visits each, one predictor (e.g. dose).
let x = vec![
    vec![0.0], vec![1.0], vec![0.0], vec![1.0],
    vec![0.0], vec![1.0], vec![0.0], vec![1.0],
];
let outcome = vec![0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
let groups = vec![0, 0, 1, 1, 2, 2, 3, 3];

let glmm = GlmmBinomial::new()
    .fit_random_intercept(&x, &outcome, &groups)
    .unwrap();

println!("fixed effects: {:?}", glmm.coefficients);
println!("random-intercept variance: {}", glmm.variance_random);
```

A random slope on a specific predictor column is available via
`fit_random_intercept_slope(&x, &y, &groups, slope_col)` on any of the four
`Glmm*` types.

`GlmmNegativeBinomial` additionally estimates (or, via `.with_alpha(a)`,
fixes) the NB2 overdispersion parameter, reported as `.dispersion` on the
result (`1.0` for the other three families, whose dispersion this crate
treats as fixed):

```rust
use inferust::mixed::GlmmNegativeBinomial;

let counts = vec![3.0, 5.0, 8.0, 4.0, 6.0, 9.0];
let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![0.0], vec![1.0], vec![2.0]];
let groups = vec![0, 0, 0, 1, 1, 1];

let fit = GlmmNegativeBinomial::new()
    .fit_random_intercept(&x, &counts, &groups)
    .unwrap();

println!("fixed effects: {:?}", fit.coefficients);
println!("alpha (dispersion): {}", fit.dispersion);
```

## Cox proportional hazards and tied event times

`CoxPh` defaults to Breslow's approximation for tied event times (matching
`statsmodels.PHReg`'s default); call `.efron_ties()` for Efron's more
accurate approximation (matching R's `survival::coxph` and Python's
`lifelines` defaults) when several events share the same observed time:

```rust
use inferust::survival::CoxPh;

let times = vec![5.0, 8.0, 8.0, 3.0, 8.0, 12.0];
let events = vec![1, 1, 1, 1, 0, 1];
let x = vec![vec![0.1], vec![0.4], vec![0.2], vec![0.9], vec![0.3], vec![0.5]];

let breslow = CoxPh::new().fit(&times, &events, &x).unwrap();
let efron = CoxPh::new().efron_ties().fit(&times, &events, &x).unwrap();
// breslow.coefficients and efron.coefficients differ whenever ties matter.
```

Check the proportional-hazards assumption with Schoenfeld residuals, matching
`lifelines.CoxPHFitter.compute_residuals(kind="schoenfeld")` / R's `cox.zph`:

```rust
use inferust::survival::CoxPh;

let times = vec![5.0, 8.0, 8.0, 3.0, 8.0, 12.0];
let events = vec![1, 1, 1, 1, 0, 1];
let x = vec![vec![0.1], vec![0.4], vec![0.2], vec![0.9], vec![0.3], vec![0.5]];

let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
let residuals = cox.schoenfeld_residuals(&times, &events, &x).unwrap();
// One row per event (not per censored observation), one column per covariate.

let tests = cox.proportional_hazards_test(&times, &events, &x).unwrap();
for (covariate, (chi_sq, p_value)) in tests.iter().enumerate() {
    // A small p-value flags a covariate whose effect changes over time.
    println!("covariate {covariate}: chi_sq={chi_sq:.3}, p={p_value:.3}");
}
```

## Panel fixed and random effects

```rust
use inferust::panel::{hausman_fe_re, PanelOls};

// entity FE / time FE / two-way FE (no intercept; effects absorbed)
let fe = PanelOls::new().fit_entity_fe(&x, &y, &entities).unwrap();
let tfe = PanelOls::new().fit_time_fe(&x, &y, &times).unwrap();
let tw = PanelOls::new()
    .fit_two_way_fe(&x, &y, &entities, &times)
    .unwrap();

// Swamy–Arora RE (intercept first), then Hausman FE vs RE
let re = PanelOls::new().fit_random_effects(&x, &y, &entities).unwrap();
let hausman = hausman_fe_re(&fe, &re).unwrap();
```

```rust
use inferust::multivariate::{one_way_manova, pca};

let manova = one_way_manova(&[group_a, group_b]).unwrap();
let pca_result = pca(&x).unwrap();
let scores = pca_result.transform(&x, 2).unwrap();
```

```rust
use inferust::treatment::{balance_diagnostics, PropensityScore};

let balance = balance_diagnostics(&x, &treatment).unwrap();
let effects = PropensityScore::new().ipw(&x, &treatment, &outcome).unwrap();
```

```rust
use inferust::contingency::{mcnemar, odds_ratio_ci, table2x2};
use inferust::imputation::MiceImputer;

let effects = table2x2([[12.0, 5.0], [4.0, 20.0]]).unwrap();
let interval = odds_ratio_ci([[12.0, 5.0], [4.0, 20.0]], 0.05).unwrap();
let paired = mcnemar([[20.0, 12.0], [3.0, 25.0]], true).unwrap();

let filled = MiceImputer::new().fit_transform(&possibly_missing).unwrap();
```

## GLS and rolling regression

```rust
use inferust::regression::{Fgls, RollingOls};

let fgls = Fgls::new()
    .with_feature_names(vec!["x".into()])
    .fit(&x, &y)
    .unwrap();

let rolling = RollingOls::new(12).fit(&x, &y).unwrap();
let slopes = rolling.slopes();
```

## Logistic regression

```rust
use inferust::glm::Logistic;

let result = Logistic::new()
    .with_feature_names(vec!["x1".into(), "x2".into()])
    .fit(&x, &binary_y)
    .unwrap();

let probabilities = result.predict_proba(&x);
let intervals = result.confidence_intervals(0.05).unwrap();
let odds_ratios = result.odds_ratios();
let marginal_effects = result.average_marginal_effects();
let marginal_effect_table = result.average_marginal_effects_summary(0.05).unwrap();
let residuals = result.residuals();
let metrics = result.classification_metrics(0.5).unwrap();
let lr_test = result.likelihood_ratio_test().unwrap();
```

You can also use `DataFrame::logistic("clicked ~ visits + age")` for formula-based fitting. Logistic results expose fitted probabilities, covariance estimates, response/Pearson/deviance residuals, likelihood-ratio tests, classification metrics, and post-estimation helpers designed to mirror common `statsmodels.Logit` workflows.

## Poisson regression

```rust
use inferust::glm::Poisson;

let result = Poisson::new()
    .with_feature_names(vec!["exposure".into(), "age".into()])
    .fit(&x, &counts)
    .unwrap();

let expected_counts = result.predict(&x);
let intervals = result.confidence_intervals(0.05).unwrap();
let mean_intervals = result.fitted_mean_intervals(0.05).unwrap();
let residuals = result.residuals();
let incidence_rate_ratios = result.incidence_rate_ratios();
let lr_test = result.likelihood_ratio_test().unwrap();
```

Poisson results include covariance estimates, fitted values, response/Pearson/deviance residuals, log-likelihood, null log-likelihood, pseudo-R², deviance, null deviance, Pearson chi-square, AIC, BIC, likelihood-ratio tests, and response-scale mean intervals. `DataFrame::poisson("count ~ exposure + age")` provides formula-based fitting.

## Gamma regression

```rust
use inferust::glm::{Gamma, GammaLink};

let result = Gamma::new()                       // canonical InversePower link
    .with_feature_names(vec!["claim_age".into()])
    .fit(&x, &positive_costs)
    .unwrap();

let log_link = Gamma::new()
    .with_link(GammaLink::Log)
    .fit(&x, &positive_costs)
    .unwrap();

let mean_intervals = result.fitted_mean_intervals(0.05).unwrap();
```

`Gamma` fits positive, right-skewed continuous outcomes (costs, durations, claim sizes) via IRLS, exposing the same covariance, residual, likelihood-ratio, and prediction-interval helpers as `Logistic`/`Poisson`. `GammaLink::InversePower` (default), `Log`, and `Identity` are supported.

## Regularized regression

```rust
use inferust::regression::{ElasticNet, Lasso, Ridge};

let ridge = Ridge::new(0.5).fit(&x, &y).unwrap();
let lasso = Lasso::new(0.1).fit(&x, &y).unwrap();
let elastic_net = ElasticNet::new(0.2, 0.5).fit(&x, &y).unwrap(); // l1_ratio = 0.5

elastic_net.print_summary();
```

Ridge is solved in closed form; Lasso and ElasticNet use cyclical coordinate descent with soft-thresholding. None of the three penalize the intercept (the scikit-learn/glmnet convention) -  see the `regression::regularized` module docs for the exact objective and how to reproduce it in `statsmodels.OLS().fit_regularized()`.

Let cross-validation pick the regularization strength instead of choosing it
by hand, matching scikit-learn's `RidgeCV`/`LassoCV`/`ElasticNetCV`:

```rust
use inferust::regression::{ElasticNetCV, LassoCV, RidgeCV};

let alphas = vec![0.001, 0.01, 0.1, 1.0, 10.0];

let ridge_cv = RidgeCV::new(alphas.clone()).k_folds(5).fit(&x, &y).unwrap();
let lasso_cv = LassoCV::new(alphas.clone()).k_folds(5).fit(&x, &y).unwrap();
let enet_cv = ElasticNetCV::new(alphas, vec![0.2, 0.5, 0.8])
    .k_folds(5)
    .fit(&x, &y)
    .unwrap();

println!("ridge selected alpha = {}", ridge_cv.alpha);
println!("elastic net selected alpha = {}, l1_ratio = {}", enet_cv.alpha, enet_cv.l1_ratio);
// ridge_cv.result / lasso_cv.result / enet_cv.result are the usual
// RegularizedResult, refit on the full data at the selected hyperparameters.
// ridge_cv.cv_scores holds every (alpha, mean_cv_mse) pair that was tried.
```

## Hypothesis tests

```rust
use inferust::hypothesis::{ttest, anova, chisq};

// Paired t-test
let before = vec![72.0, 68.0, 75.0, 80.0, 65.0];
let after  = vec![78.0, 74.0, 80.0, 85.0, 72.0];
ttest::paired(&before, &after).unwrap().print();

// Two-sample Welch t-test
ttest::two_sample(&group_a, &group_b).unwrap().print();

// One-way ANOVA
anova::one_way(&[&group1, &group2, &group3]).unwrap().print();

// Chi-squared goodness-of-fit
chisq::goodness_of_fit(&observed, None).unwrap().print();

// Chi-squared test of independence
chisq::independence(&contingency_table).unwrap().print();
```

## Tukey HSD and multiple-testing corrections

```rust
use inferust::hypothesis::{adjust, tukey_hsd, MultiTestMethod};

// Pairwise post-hoc comparisons after a one-way ANOVA.
let tukey = tukey_hsd(&[&group1, &group2, &group3], None, 0.05).unwrap();
tukey.print();

// Correct a family of p-values for multiple comparisons.
let p_values = vec![0.001, 0.02, 0.03, 0.04, 0.5];
let corrected = adjust(&p_values, 0.05, MultiTestMethod::BenjaminiHochberg).unwrap();
corrected.print();
```

`tukey_hsd` controls the family-wise error rate across every pairwise group comparison using the studentized range distribution (Tukey-Kramer adjusted for unequal group sizes). `adjust` supports `Bonferroni`, `Holm`, `BenjaminiHochberg`, and `BenjaminiYekutieli`.

## Descriptive statistics

```rust
use inferust::descriptive::Summary;

let data = vec![4.2, 7.8, 5.1, 9.3, 3.6, 8.4];
Summary::new(&data).unwrap().print();
// ─────────────────────────────
//  n          : 6
//  mean       : 6.400000
//  std        : 2.282176
//  min        : 3.600000
//  25%        : 4.575000
//  50%        : 6.150000
//  75%        : 8.250000
//  max        : 9.300000
//  skewness   : -0.058732
//  kurtosis   : -1.504070
// ─────────────────────────────
```

## Correlation

```rust
use inferust::correlation;

let r = correlation::pearson(&x, &y).unwrap();
let rs = correlation::spearman(&x, &y).unwrap();

let matrix = correlation::correlation_matrix(&[hours, gpa, scores]).unwrap();
correlation::print_correlation_matrix(&matrix, &["hours", "gpa", "scores"]);
```

## Time series and graphics

```rust
use inferust::graphics::{acf_plot_svg, PlotOptions};
use inferust::time_series::{acf, Sarima, Varmax};

let sarima = Sarima::new(1, 1, 1, 1, 1, 0, 12).fit(&series).unwrap();
let forecast = sarima.forecast(&series, 6).unwrap();

let acf_values = acf(&series, 24).unwrap();
let svg = acf_plot_svg(&acf_values, PlotOptions::default()).unwrap();
```

## VARMAX with an MA term

```rust
use inferust::time_series::Varmax;

let res = Varmax::new(1)
    .with_ma(1)
    .fit(&[y1, y2], &exog)
    .unwrap();

let forecast = res.forecast(&[y1, y2], &exog_future).unwrap();
```

`.with_ma(q)` fits VARMA(p,q)+X by joint Kalman-filter MLE instead of
per-equation OLS, matching statsmodels' `VARMAX(order=(p, q))`.

## Robust regression with Tukey biweight or Hampel norms

```rust
use inferust::robust::{RobustLinearModel, RobustNorm};

// Huber (the default) downweights outliers linearly; these two norms
// redescend to zero weight for the most extreme points.
let fit = RobustLinearModel::new()
    .with_norm(RobustNorm::tukey_biweight())
    .fit(&x, &y)
    .unwrap();

let fit_hampel = RobustLinearModel::new()
    .with_norm(RobustNorm::hampel())
    .fit(&x, &y)
    .unwrap();
```

Matches `statsmodels.RLM(y, X, M=sm.robust.norms.TukeyBiweight())` /
`M=sm.robust.norms.Hampel()`.

## Parametric AFT survival regression

```rust
use inferust::survival::AftRegression;

let times = vec![5.0, 8.0, 12.0, 20.0, 3.0, 7.0, 15.0, 22.0];
let events = vec![1u8, 1, 0, 1, 1, 0, 1, 1]; // 1 = event, 0 = censored
let x = vec![vec![0.0], vec![1.0], vec![0.0], vec![1.0],
             vec![0.0], vec![1.0], vec![0.0], vec![1.0]];

let fit = AftRegression::weibull()
    .with_feature_names(vec!["treatment".into()])
    .fit(&times, &events, &x)
    .unwrap();
fit.print_summary();

let median_survival = fit.predict_median_time(&x).unwrap();
```

Also available: `AftRegression::log_normal()` and `::exponential()`,
matching `lifelines.WeibullAFTFitter` / `LogNormalAFTFitter`. Unlike
`CoxPh`, an AFT model's coefficients act directly on `log(T)`: a
coefficient of `0.5` means a one-unit covariate increase scales survival
time by `exp(0.5)`.

## Partial least squares regression

```rust
use inferust::pls::PlsRegression;

// Useful when predictors are highly collinear or outnumber observations.
let fit = PlsRegression::new(2).fit(&x, &y).unwrap();
let predictions = fit.predict(&x).unwrap();
println!("variance explained per component: {:?}", fit.explained_variance_ratio);
```

Matches `sklearn.cross_decomposition.PLSRegression(n_components=2)`.

## K-means and hierarchical clustering

```rust
use inferust::cluster::{AgglomerativeClustering, KMeans, Linkage};

let points = vec![
    vec![0.0, 0.0], vec![0.1, -0.1], vec![-0.1, 0.1],
    vec![10.0, 10.0], vec![10.1, 9.9], vec![9.9, 10.1],
];

let km = KMeans::new(2).n_init(10).fit(&points).unwrap();
println!("cluster labels: {:?}, inertia: {}", km.labels, km.inertia);

let dendrogram = AgglomerativeClustering::new(Linkage::Ward).fit(&points).unwrap();
let flat_labels = dendrogram.labels(2).unwrap(); // cut into 2 clusters
```

`KMeans` uses k-means++ initialization with multiple restarts, matching
`sklearn.cluster.KMeans`. `AgglomerativeClustering` supports
`Linkage::{Single, Complete, Average, Ward}`, matching
`sklearn.cluster.AgglomerativeClustering`.

## CART decision trees and random forests

```rust
use inferust::tree::{DecisionTreeClassifier, DecisionTreeRegressor, RandomForest};

let tree = DecisionTreeRegressor::new()
    .max_depth(4)
    .min_samples_leaf(2)
    .fit(&x, &y)
    .unwrap();
let predictions = tree.predict(&x).unwrap();
println!("feature importances: {:?}", tree.feature_importances);

// Binary (0.0 / 1.0) response for classification.
let clf = DecisionTreeClassifier::new().fit(&x, &y_binary).unwrap();

// Bagged ensemble with feature subsampling (regression or classification).
let forest = RandomForest::regressor(100)
    .max_depth(6)
    .with_seed(42)
    .fit(&x, &y)
    .unwrap();
let forest_predictions = forest.predict(&x).unwrap();
```

Matches `sklearn.tree.DecisionTreeRegressor` / `DecisionTreeClassifier`
and `sklearn.ensemble.RandomForestRegressor` / `RandomForestClassifier`
(predictions match `sklearn`'s CART trees exactly, split for split, given
the same data and `max_depth`).

## Cross-validation and generic bootstrap/permutation tests

```rust
use inferust::evaluation::{
    bootstrap_statistic_interval, cross_val_score, k_fold_split, permutation_test,
    train_test_split,
};

// k-fold split: (train_indices, test_indices) per fold.
let folds = k_fold_split(y.len(), 5, true, 42).unwrap();

// Single train/test split.
let (train_idx, test_idx) = train_test_split(y.len(), 0.2, true, 42).unwrap();

// Cross-validated score for any fit_predict closure + metric.
let scores = cross_val_score(
    &x, &y, 5, true, 42,
    |x_train, y_train, x_test| my_model_fit_predict(x_train, y_train, x_test),
    |y_true, y_pred| inferust::evaluation::regression_metrics(y_true, y_pred).unwrap().rmse,
).unwrap();

// Bootstrap CI for an arbitrary statistic (not just the mean).
let median_ci = bootstrap_statistic_interval(
    &y,
    |d| { let mut s = d.to_vec(); s.sort_by(|a, b| a.partial_cmp(b).unwrap()); s[s.len() / 2] },
    2000, 0.05, 42,
).unwrap();

// Two-sample permutation test for any statistic.
let (observed, p_value) = permutation_test(
    &group_a, &group_b,
    |a, b| a.iter().sum::<f64>() / a.len() as f64 - b.iter().sum::<f64>() / b.len() as f64,
    2000, 42,
).unwrap();
```

Matches `sklearn.model_selection.{KFold, train_test_split, cross_val_score}`
and `scipy.stats.{bootstrap, permutation_test}` in spirit.

## Automatic ARIMA order selection

```rust
use inferust::time_series::{auto_arima, InformationCriterion};

let result = auto_arima(&series, 5, 2, 5, InformationCriterion::Aic).unwrap();
println!("selected order (p, d, q): {:?}", result.best_order);
result.best_fit.print_summary();

// Every (p, d, q) tried, ranked best-first by the chosen criterion.
for (order, score) in &result.candidates {
    println!("{:?} -> {:.3}", order, score);
}
```

`d` is chosen via sequential ADF unit-root testing; `p` and `q` are then
grid-searched up to the given maxima and ranked by AIC or BIC, matching
`pmdarima.auto_arima` / R's `forecast::auto.arima` in spirit (an
exhaustive grid search rather than their stepwise heuristic).

## Classification metrics: ROC AUC, precision-recall, log loss, Brier score

```rust
use inferust::evaluation::{brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve};

let y_true = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];
let scores = vec![0.1, 0.4, 0.35, 0.8, 0.65, 0.9, 0.2, 0.7];

let auc = roc_auc_score(&y_true, &scores).unwrap();
let curve = roc_curve(&y_true, &scores).unwrap();
println!("AUC = {auc:.3} (curve also reports {:.3})", curve.auc);

let pr = precision_recall_curve(&y_true, &scores).unwrap();
println!("average precision = {:.3}", pr.average_precision);

println!("log loss = {:.3}", log_loss(&y_true, &scores).unwrap());
println!("brier score = {:.3}", brier_score_loss(&y_true, &scores).unwrap());
```

`scores` are predicted probabilities or decision scores for the positive
(`1.0`) class. All five match `sklearn.metrics.{roc_auc_score, roc_curve,
precision_recall_curve, average_precision_score, log_loss,
brier_score_loss}` exactly, including `average_precision`'s step-function
(not trapezoidal) integral of the precision-recall curve.

## Feature scaling: StandardScaler and MinMaxScaler

```rust
use inferust::preprocessing::{MinMaxScaler, StandardScaler};

let x_train = vec![vec![1.0, 10.0], vec![2.0, 20.0], vec![3.0, 30.0], vec![4.0, 40.0]];
let x_test = vec![vec![2.5, 25.0]];

let (scaler, x_train_scaled) = StandardScaler::fit_transform(&x_train).unwrap();
let x_test_scaled = scaler.transform(&x_test).unwrap(); // reuses the training mean/std

let (mm_scaler, x_train_mm) = MinMaxScaler::fit_transform(&x_train, (0.0, 1.0)).unwrap();
let x_test_mm = mm_scaler.transform(&x_test).unwrap();
let x_train_back = mm_scaler.inverse_transform(&x_train_mm).unwrap(); // round-trips exactly
```

Matches `sklearn.preprocessing.{StandardScaler, MinMaxScaler}`: `fit` learns
per-column statistics from the training matrix only, and `transform` reuses
them on new data (never recomputing from the new data itself, which would
leak test-set information). `StandardScaler` uses population variance
(`ddof=0`, scikit-learn's default); a zero-variance column gets `scale = 1.0`
so `transform` just centers it instead of dividing by zero.

## Gradient boosted trees

```rust
use inferust::tree::{GradientBoostingClassifier, GradientBoostingRegressor};

let x: Vec<Vec<f64>> = (0..30).map(|i| vec![i as f64]).collect();
let y: Vec<f64> = (0..30)
    .map(|i| if i < 10 { 1.0 } else if i < 20 { 5.0 } else { 9.0 })
    .collect();

let gbr = GradientBoostingRegressor::new()
    .n_estimators(50)
    .learning_rate(0.1)
    .max_depth(2)
    .fit(&x, &y)
    .unwrap();
let preds = gbr.predict(&x).unwrap();

let xc: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
let yc: Vec<f64> = (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect();
let gbc = GradientBoostingClassifier::new().n_estimators(50).fit(&xc, &yc).unwrap();
let proba = gbc.predict_proba(&xc).unwrap(); // P(y = 1)
let labels = gbc.predict(&xc).unwrap();      // thresholded at 0.5
```

Matches `sklearn.ensemble.GradientBoosting{Regressor,Classifier}` in spirit
(Friedman's gradient boosting algorithm; squared-error loss for the
regressor, binary log-loss with a Newton leaf correction for the
classifier). Verified to match scikit-learn's `predict`/`predict_proba`
exactly on matching data and hyperparameters — though the underlying trees
use a plain variance-reduction split criterion rather than `sklearn`'s
`friedman_mse`, so results can diverge on data where the two criteria pick
different splits.

## DBSCAN clustering

```rust
use inferust::cluster::Dbscan;

let x = vec![
    vec![0.0, 0.0], vec![0.2, 0.1], vec![0.1, -0.1], // cluster 0
    vec![5.0, 5.0], vec![5.1, 5.2],                   // cluster 1
    vec![50.0, 50.0],                                 // noise
];
let result = Dbscan::new(1.0, 2).fit(&x).unwrap();
println!("{} clusters, labels {:?}", result.n_clusters, result.labels); // -1 = noise
```

Matches `sklearn.cluster.DBSCAN`: core points have at least `min_samples`
neighbors (including themselves) within `eps`, clusters grow by expanding
from core points, and anything left over is noise (`-1`).

## Naive Bayes classifiers

```rust
use inferust::naive_bayes::{BernoulliNB, GaussianNB, MultinomialNB};

// Continuous features (e.g. measurements).
let x = vec![vec![1.0], vec![1.2], vec![0.8], vec![5.0], vec![5.2], vec![4.8]];
let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
let fit = GaussianNB::new().fit(&x, &y).unwrap();
let proba = fit.predict_proba(&[vec![1.1]]).unwrap();

// Word/event counts.
let xc = vec![vec![3.0, 0.0], vec![0.0, 4.0]];
let yc = vec![0.0, 1.0];
let mnb = MultinomialNB::new().alpha(1.0).fit(&xc, &yc).unwrap();

// Binary feature presence (e.g. bag-of-words indicators).
let xb = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
let yb = vec![0.0, 1.0];
let bnb = BernoulliNB::new().fit(&xb, &yb).unwrap();
```

Matches `sklearn.naive_bayes.{GaussianNB, MultinomialNB, BernoulliNB}`.
All three support any number of classes and were verified to match
scikit-learn's `predict_proba` to full float precision.

## Harrell's C-index for survival models

```rust
use inferust::survival::concordance_index;

let times = vec![5.0, 6.0, 6.0, 2.0, 4.0, 4.0];
let events = vec![1, 0, 0, 1, 1, 0]; // 1 = event observed, 0 = censored
let risk_scores = vec![1.0, 1.1, 0.9, 3.0, 2.0, 1.5]; // higher = higher risk

let c = concordance_index(&times, &events, &risk_scores).unwrap();
```

Matches `sksurv.metrics.concordance_index_censored` exactly (verified on
both a small hand-built fixture and a 25-observation randomized dataset): a
pair is comparable only when the earlier time is an observed event, ties in
risk score count as half-concordant, and censored-censored pairs never
count.

## PCA reconstruction and whitening

```rust
use inferust::multivariate::pca;

let x = vec![
    vec![1.0, 1.1], vec![2.0, 2.1], vec![3.0, 2.9], vec![4.0, 4.2],
];
let fit = pca(&x).unwrap();

let scores = fit.transform(&x, 1).unwrap();
let reconstructed = fit.inverse_transform(&scores).unwrap(); // lossy with 1 of 2 components

let whitened = fit.transform_whiten(&x, 1).unwrap(); // unit-variance scores
let unwhitened_back = fit.inverse_transform_whiten(&whitened).unwrap();
```

`transform_whiten` matches `sklearn.decomposition.PCA(whiten=True)` exactly
(up to the usual harmless eigenvector sign ambiguity); `inverse_transform`
and `inverse_transform_whiten` invert the (optionally whitened) scores back
to the original feature space.

## K-nearest-neighbors imputation

```rust
use inferust::imputation::KnnImputer;

let data = vec![
    vec![Some(1.0), Some(2.0)],
    vec![Some(1.1), None],       // missing cell to fill
    vec![Some(5.0), Some(6.0)],
    vec![Some(5.1), Some(6.1)],
];
let result = KnnImputer::new(2).fit_transform(&data).unwrap();
```

Matches `sklearn.impute.KNNImputer` exactly: missing cells are filled with
the uniform-weighted mean of the `k` nearest rows, using `sklearn`'s
NaN-aware Euclidean distance (scaled by `total_columns / columns_in_common`
so partial overlap isn't penalized). A row with no overlap at all falls
back to the column mean.

## Permutation importance and generic grid search

```rust
use inferust::evaluation::{grid_search, permutation_importance};
use inferust::regression::Ridge;

let x = vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![3.0, 0.0], vec![4.0, 0.0]];
let y = vec![2.0, 4.0, 6.0, 8.0]; // only the first feature matters

let fit = Ridge::new(0.01).fit(&x, &y).unwrap();
let importance = permutation_importance(
    &x, &y,
    |rows: &[Vec<f64>]| Ridge::new(0.01).fit(&x, &y).unwrap().predict(rows).unwrap(),
    |actual: &[f64], pred: &[f64]| {
        -actual.iter().zip(pred).map(|(a, p)| (a - p).powi(2)).sum::<f64>() / actual.len() as f64
    },
    10,
    42,
).unwrap();
println!("{:?}", importance.importances_mean); // feature 0 dominates

let xg = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0], vec![6.0]];
let yg = vec![2.1, 3.9, 6.2, 7.8, 10.1, 12.0];
let alphas = vec![0.001, 0.01, 0.1, 1.0];
let search = grid_search(
    &xg, &yg, &alphas, 3, true, 42,
    |alpha, x_train, y_train, x_test| Ridge::new(*alpha).fit(x_train, y_train)?.predict(x_test),
    |actual, pred| -actual.iter().zip(pred).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / actual.len() as f64,
).unwrap();
println!("best alpha: {}", search.best_params);
let _ = fit;
```

`permutation_importance` matches `sklearn.inspection.permutation_importance`'s
definition (mean score drop from repeatedly shuffling one feature column at
a time). `grid_search` is a thin, fully generic layer over the existing
`cross_val_score`, usable with any model via closures — verified to select
the identical hyperparameter as the purpose-built `RidgeCV` on matching
data, folds, and seed.

## Probability calibration: Platt scaling and isotonic regression

```rust
use inferust::calibration::{IsotonicRegression, PlattScaling};

// Platt (sigmoid) scaling of raw classifier scores onto calibrated
// probabilities.
let scores = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
let platt = PlattScaling::fit(&scores, &y).unwrap();
let calibrated = platt.predict_proba(&scores);

// Isotonic (pool-adjacent-violators) regression.
let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
let raw = vec![1.0, 3.0, 2.0, 4.0, 5.0]; // not monotone as given
let iso = IsotonicRegression::new().fit(&x, &raw).unwrap();
let fitted = iso.predict(&x); // monotone, pools the x=2/x=3 violation
```

The two methods behind `sklearn.calibration.CalibratedClassifierCV`.
`PlattScaling` matches `sklearn.calibration._sigmoid_calibration`'s
Platt-1999/2000 fit exactly; `IsotonicRegression` matches
`sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")` exactly,
including its weighted-average tie-breaking for duplicate `x` values.
`IsotonicRegressionResult::predict` always clips outside the training
range (never returns `NaN`), which is almost always what a calibration
pipeline wants.

## Saving and reloading a fitted model (optional `serde` feature)

```toml
[dependencies]
inferust = { version = "0.13", features = ["serde"] }
serde_json = "1"
```

```rust
use inferust::tree::DecisionTreeRegressor;

let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
let y: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 5.0 }).collect();
let fit = DecisionTreeRegressor::new().fit(&x, &y).unwrap();

let json = serde_json::to_string(&fit).unwrap();
// ... save `json` to disk, send it over the network, etc. ...
let reloaded: inferust::tree::DecisionTreeResult = serde_json::from_str(&json).unwrap();
assert_eq!(fit.predict(&x).unwrap(), reloaded.predict(&x).unwrap());
```

The `serde` feature (off by default, zero cost when unused) adds
`Serialize`/`Deserialize` to a representative set of fitted-model result
types: regularized regression, decision trees and ensembles (including
gradient boosting), k-means and DBSCAN, PCA, Naive Bayes, and calibration.
`OlsResult` and its relatives aren't covered yet.
