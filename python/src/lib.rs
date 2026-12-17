//! PyO3 bindings for inferust: a first slice of the crate's models exposed
//! to Python (OLS, logistic GLM, Poisson GLM). More models follow the same
//! pattern and can be added incrementally without breaking this surface.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::inferust::data::DataFrame as RsDataFrame;
use ::inferust::discrete::{
    MultinomialLogit as RsMultinomialLogit, NegativeBinomial as RsNegativeBinomial,
    OrderedLogit as RsOrderedLogit, Probit as RsProbit,
    ZeroInflatedNegativeBinomial as RsZeroInflatedNegativeBinomial,
    ZeroInflatedPoisson as RsZeroInflatedPoisson,
};
use ::inferust::gee::{
    Gee as RsGee, GeeFamily as RsGeeFamily, WorkingCorrelation as RsWorkingCorrelation,
};
use ::inferust::glm::{
    Gamma as RsGamma, InverseGaussian as RsInverseGaussian, Logistic as RsLogistic,
    Poisson as RsPoisson, Tweedie as RsTweedie,
};
use ::inferust::glm_family::{GlmFamily as RsGlmFamily, GlmResult as RsGlmResult};
use ::inferust::mixed::{
    GlmmBinomial as RsGlmmBinomial, GlmmGamma as RsGlmmGamma,
    GlmmNegativeBinomial as RsGlmmNegativeBinomial, GlmmPoisson as RsGlmmPoisson,
    MixedLinearModel as RsMixedLinearModel,
};
use ::inferust::panel::PanelOls as RsPanelOls;
use ::inferust::regression::{Ols as RsOls, Wls as RsWls};
use ::inferust::survival::{CoxPh as RsCoxPh, KaplanMeier as RsKaplanMeier};
use ::inferust::time_series::{
    Arima as RsArima, ArimaMethod as RsArimaMethod, AutoRegressive as RsAutoRegressive,
    Sarima as RsSarima, Sarimax as RsSarimax, Var as RsVar, Varmax as RsVarmax, Vecm as RsVecm,
};

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Response, Pearson, and deviance residuals for a GLM fit.
#[pyclass(module = "inferust")]
struct GlmResiduals {
    #[pyo3(get)]
    response: Vec<f64>,
    #[pyo3(get)]
    pearson: Vec<f64>,
    #[pyo3(get)]
    deviance: Vec<f64>,
}

fn glm_residuals_from_rust(r: ::inferust::glm::GlmResiduals) -> GlmResiduals {
    GlmResiduals {
        response: r.response,
        pearson: r.pearson,
        deviance: r.deviance,
    }
}

/// Likelihood-ratio test of a GLM against its intercept-only null model.
#[pyclass(module = "inferust")]
struct LikelihoodRatioTest {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    df: usize,
    #[pyo3(get)]
    p_value: f64,
}

fn likelihood_ratio_test_from_rust(r: ::inferust::glm::LikelihoodRatioTest) -> LikelihoodRatioTest {
    LikelihoodRatioTest {
        statistic: r.statistic,
        df: r.df,
        p_value: r.p_value,
    }
}

/// Binary classification metrics computed from fitted probabilities at a threshold.
#[pyclass(module = "inferust")]
struct BinaryClassificationMetrics {
    #[pyo3(get)]
    threshold: f64,
    #[pyo3(get)]
    true_positives: usize,
    #[pyo3(get)]
    false_positives: usize,
    #[pyo3(get)]
    true_negatives: usize,
    #[pyo3(get)]
    false_negatives: usize,
    #[pyo3(get)]
    accuracy: f64,
    #[pyo3(get)]
    precision: f64,
    #[pyo3(get)]
    recall: f64,
    #[pyo3(get)]
    f1_score: f64,
    #[pyo3(get)]
    log_loss: f64,
    #[pyo3(get)]
    brier_score: f64,
}

fn classification_metrics_from_rust(
    r: ::inferust::glm::BinaryClassificationMetrics,
) -> BinaryClassificationMetrics {
    BinaryClassificationMetrics {
        threshold: r.threshold,
        true_positives: r.true_positives,
        false_positives: r.false_positives,
        true_negatives: r.true_negatives,
        false_negatives: r.false_negatives,
        accuracy: r.accuracy,
        precision: r.precision,
        recall: r.recall,
        f1_score: r.f1_score,
        log_loss: r.log_loss,
        brier_score: r.brier_score,
    }
}

/// Predicted mean with a Wald confidence interval on the response scale.
#[pyclass(module = "inferust")]
struct GlmPredictionInterval {
    #[pyo3(get)]
    mean: f64,
    #[pyo3(get)]
    lower: f64,
    #[pyo3(get)]
    upper: f64,
}

fn glm_prediction_interval_from_rust(
    r: ::inferust::glm::PredictionInterval,
) -> GlmPredictionInterval {
    GlmPredictionInterval {
        mean: r.mean,
        lower: r.lower,
        upper: r.upper,
    }
}

fn glm_prediction_intervals_from_rust(
    rs: Vec<::inferust::glm::PredictionInterval>,
) -> Vec<GlmPredictionInterval> {
    rs.into_iter()
        .map(glm_prediction_interval_from_rust)
        .collect()
}

/// Average marginal effect of a logistic-regression predictor, with its
/// delta-method standard error, z-statistic, p-value, and Wald CI.
#[pyclass(module = "inferust")]
struct LogisticMarginalEffect {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    effect: f64,
    #[pyo3(get)]
    std_error: f64,
    #[pyo3(get)]
    z_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    confidence_interval: (f64, f64),
}

fn logistic_marginal_effect_from_rust(
    r: ::inferust::glm::LogisticMarginalEffect,
) -> LogisticMarginalEffect {
    LogisticMarginalEffect {
        name: r.name,
        effect: r.effect,
        std_error: r.std_error,
        z_statistic: r.z_statistic,
        p_value: r.p_value,
        confidence_interval: r.confidence_interval,
    }
}

/// Result of fitting an [`Ols`] model.
#[pyclass(module = "inferust")]
struct OlsResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    t_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    adj_r_squared: f64,
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    f_p_value: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    ssr: f64,
    #[pyo3(get)]
    condition_number: f64,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    covariance_matrix: Vec<Vec<f64>>,
    summary_text: String,
    inner: ::inferust::regression::OlsResult,
}

/// Summary-level diagnostic statistics for an [`OlsResult`].
#[pyclass(module = "inferust")]
struct OlsDiagnostics {
    #[pyo3(get)]
    durbin_watson: f64,
    #[pyo3(get)]
    jarque_bera: f64,
    #[pyo3(get)]
    jarque_bera_p_value: f64,
    #[pyo3(get)]
    skewness: f64,
    #[pyo3(get)]
    kurtosis: f64,
    #[pyo3(get)]
    condition_number: f64,
}

/// Observation-level influence diagnostics for an [`OlsResult`].
#[pyclass(module = "inferust")]
struct OlsInfluence {
    #[pyo3(get)]
    leverage: Vec<f64>,
    #[pyo3(get)]
    studentized_residuals: Vec<f64>,
    #[pyo3(get)]
    cooks_distance: Vec<f64>,
    #[pyo3(get)]
    dffits_internal: Vec<f64>,
}

#[pymethods]
impl OlsResult {
    fn summary(&self) -> String {
        self.summary_text.clone()
    }

    /// Predict the conditional mean for new predictor rows (no intercept column).
    fn predict(&self, x: Vec<Vec<f64>>) -> Vec<f64> {
        self.inner.predict(&x)
    }

    /// Wald confidence intervals for coefficients at the requested alpha level.
    fn confidence_intervals(&self, alpha: f64) -> PyResult<Vec<(f64, f64)>> {
        self.inner.confidence_intervals(alpha).map_err(to_py_err)
    }

    /// Observation-level influence diagnostics (leverage, studentized
    /// residuals, Cook's distance, DFFITS).
    fn influence(&self) -> OlsInfluence {
        let r = self.inner.influence();
        OlsInfluence {
            leverage: r.leverage,
            studentized_residuals: r.studentized_residuals,
            cooks_distance: r.cooks_distance,
            dffits_internal: r.dffits_internal,
        }
    }

    /// Summary-level diagnostic statistics (Durbin-Watson, Jarque-Bera,
    /// skewness, kurtosis, condition number).
    fn diagnostics(&self) -> PyResult<OlsDiagnostics> {
        self.inner
            .diagnostics()
            .map(|d| OlsDiagnostics {
                durbin_watson: d.durbin_watson,
                jarque_bera: d.jarque_bera,
                jarque_bera_p_value: d.jarque_bera_p_value,
                skewness: d.skewness,
                kurtosis: d.kurtosis,
                condition_number: d.condition_number,
            })
            .map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        self.summary_text.clone()
    }
}

/// Ordinary least squares regression.
///
/// >>> import inferust
/// >>> model = inferust.Ols()
/// >>> result = model.fit([[1.0], [2.0], [3.0], [4.0], [5.0]], [2.1, 3.9, 6.2, 7.8, 10.1])
/// >>> result.coefficients
#[derive(Clone)]
enum OlsCovKind {
    Nonrobust,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Hac(usize),
    Cluster(Vec<usize>),
}

#[pyclass(module = "inferust")]
struct Ols {
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
    stable: bool,
    covariance: OlsCovKind,
}

#[pymethods]
impl Ols {
    #[new]
    #[pyo3(signature = (add_intercept=true, feature_names=None))]
    fn new(add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Ols {
            add_intercept,
            feature_names,
            stable: false,
            covariance: OlsCovKind::Nonrobust,
        }
    }

    /// Use SVD decomposition for coefficient estimation (more stable for
    /// poorly conditioned designs, slower than the default Cholesky path).
    fn stable(&mut self) {
        self.stable = true;
    }

    /// Use HC1 robust standard errors (statsmodels' common robust default).
    fn robust(&mut self) {
        self.covariance = OlsCovKind::Hc1;
    }

    /// Use a specific heteroskedasticity-robust covariance estimator:
    /// one of `"nonrobust"`, `"hc0"`, `"hc1"`, `"hc2"`, or `"hc3"`.
    fn with_covariance(&mut self, method: &str) -> PyResult<()> {
        self.covariance = match method.to_lowercase().as_str() {
            "nonrobust" => OlsCovKind::Nonrobust,
            "hc0" => OlsCovKind::Hc0,
            "hc1" => OlsCovKind::Hc1,
            "hc2" => OlsCovKind::Hc2,
            "hc3" => OlsCovKind::Hc3,
            other => {
                return Err(to_py_err(format!(
                    "unknown covariance method '{other}', expected 'nonrobust', 'hc0', 'hc1', 'hc2', or 'hc3'"
                )))
            }
        };
        Ok(())
    }

    /// Use Newey-West HAC standard errors with the given number of Bartlett
    /// lags (for time series regressions with serially correlated residuals).
    fn hac(&mut self, lags: usize) {
        self.covariance = OlsCovKind::Hac(lags);
    }

    /// Use one-way cluster-robust standard errors.
    fn cluster_robust(&mut self, groups: Vec<usize>) {
        self.covariance = OlsCovKind::Cluster(groups);
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<OlsResult> {
        let mut model = RsOls::new();
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if self.stable {
            model = model.stable();
        }
        model = match &self.covariance {
            OlsCovKind::Nonrobust => {
                model.with_covariance(::inferust::covariance::CovType::Nonrobust)
            }
            OlsCovKind::Hc0 => model.with_covariance(::inferust::covariance::CovType::Hc0),
            OlsCovKind::Hc1 => model.with_covariance(::inferust::covariance::CovType::Hc1),
            OlsCovKind::Hc2 => model.with_covariance(::inferust::covariance::CovType::Hc2),
            OlsCovKind::Hc3 => model.with_covariance(::inferust::covariance::CovType::Hc3),
            OlsCovKind::Hac(lags) => model.hac(*lags),
            OlsCovKind::Cluster(groups) => model.cluster_robust(groups.clone()),
        };
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }
}

/// Weighted least squares regression.
///
/// >>> import inferust
/// >>> model = inferust.Wls()
/// >>> result = model.fit(x, y, weights)
#[pyclass(module = "inferust")]
struct Wls {
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Wls {
    #[new]
    #[pyo3(signature = (add_intercept=true, feature_names=None))]
    fn new(add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Wls {
            add_intercept,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>, weights: Vec<f64>) -> PyResult<OlsResult> {
        let mut model = RsWls::new();
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &weights).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }
}

/// Shared result of [`Ridge`], [`Lasso`], and [`ElasticNet`].
#[pyclass(module = "inferust")]
struct RegularizedResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    l1_ratio: f64,
    #[pyo3(get)]
    n_iter: usize,
    #[pyo3(get)]
    converged: bool,
    inner: ::inferust::regression::RegularizedResult,
}

#[pymethods]
impl RegularizedResult {
    /// Predict for new predictor rows using the fitted coefficients.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

fn regularized_result_from_rust(
    result: ::inferust::regression::RegularizedResult,
) -> RegularizedResult {
    RegularizedResult {
        coefficients: result.coefficients.clone(),
        feature_names: result.feature_names.clone(),
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        r_squared: result.r_squared,
        n: result.n,
        k: result.k,
        alpha: result.alpha,
        l1_ratio: result.l1_ratio,
        n_iter: result.n_iter,
        converged: result.converged,
        inner: result,
    }
}

/// Ridge (L2-penalized) linear regression, closed-form.
///
/// >>> import inferust
/// >>> model = inferust.Ridge(alpha=1.0)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Ridge {
    alpha: f64,
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Ridge {
    #[new]
    #[pyo3(signature = (alpha=1.0, add_intercept=true, feature_names=None))]
    fn new(alpha: f64, add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Ridge {
            alpha,
            add_intercept,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RegularizedResult> {
        let mut model = ::inferust::regression::Ridge::new(self.alpha);
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(regularized_result_from_rust(result))
    }
}

/// Lasso (L1-penalized) linear regression via coordinate descent.
///
/// >>> import inferust
/// >>> model = inferust.Lasso(alpha=0.1)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Lasso {
    alpha: f64,
    add_intercept: bool,
    max_iter: usize,
    tolerance: f64,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Lasso {
    #[new]
    #[pyo3(signature = (alpha=1.0, add_intercept=true, max_iter=5000, tolerance=1e-10, feature_names=None))]
    fn new(
        alpha: f64,
        add_intercept: bool,
        max_iter: usize,
        tolerance: f64,
        feature_names: Option<Vec<String>>,
    ) -> Self {
        Lasso {
            alpha,
            add_intercept,
            max_iter,
            tolerance,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RegularizedResult> {
        let mut model = ::inferust::regression::Lasso::new(self.alpha)
            .max_iter(self.max_iter)
            .tolerance(self.tolerance);
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(regularized_result_from_rust(result))
    }
}

/// Elastic Net regression (convex combination of L1/L2 penalties) via
/// coordinate descent. `l1_ratio=0` is ridge, `l1_ratio=1` is lasso.
///
/// >>> import inferust
/// >>> model = inferust.ElasticNet(alpha=0.1, l1_ratio=0.5)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct ElasticNet {
    alpha: f64,
    l1_ratio: f64,
    add_intercept: bool,
    max_iter: usize,
    tolerance: f64,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl ElasticNet {
    #[new]
    #[pyo3(signature = (alpha=1.0, l1_ratio=0.5, add_intercept=true, max_iter=5000, tolerance=1e-10, feature_names=None))]
    fn new(
        alpha: f64,
        l1_ratio: f64,
        add_intercept: bool,
        max_iter: usize,
        tolerance: f64,
        feature_names: Option<Vec<String>>,
    ) -> Self {
        ElasticNet {
            alpha,
            l1_ratio,
            add_intercept,
            max_iter,
            tolerance,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RegularizedResult> {
        let mut model = ::inferust::regression::ElasticNet::new(self.alpha, self.l1_ratio)
            .max_iter(self.max_iter)
            .tolerance(self.tolerance);
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(regularized_result_from_rust(result))
    }
}

/// Fitted [`RollingOls`] result: per-window coefficient/SE/R² paths.
#[pyclass(module = "inferust")]
struct RollingOlsResult {
    #[pyo3(get)]
    coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    std_errors: Vec<Vec<f64>>,
    #[pyo3(get)]
    r_squared: Vec<f64>,
    #[pyo3(get)]
    mse_resid: Vec<f64>,
    #[pyo3(get)]
    window: usize,
    #[pyo3(get)]
    n_windows: usize,
    #[pyo3(get)]
    feature_names: Vec<String>,
}

#[pymethods]
impl RollingOlsResult {
    fn slopes(&self) -> Vec<f64> {
        self.coefficients
            .iter()
            .map(|c| c.last().copied().unwrap_or(f64::NAN))
            .collect()
    }
}

/// OLS fit inside a sliding window of fixed width, producing per-window
/// coefficient paths that reveal structural change over time.
///
/// >>> import inferust
/// >>> model = inferust.RollingOls(window=8)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct RollingOls {
    window: usize,
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl RollingOls {
    #[new]
    #[pyo3(signature = (window, add_intercept=true, feature_names=None))]
    fn new(window: usize, add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        RollingOls {
            window,
            add_intercept,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RollingOlsResult> {
        let mut model = ::inferust::regression::RollingOls::new(self.window);
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(RollingOlsResult {
            coefficients: result.coefficients,
            std_errors: result.std_errors,
            r_squared: result.r_squared,
            mse_resid: result.mse_resid,
            window: result.window,
            n_windows: result.n_windows,
            feature_names: result.feature_names,
        })
    }
}

/// Fitted [`RecursiveOls`] result: coefficient path, recursive residuals,
/// and the CUSUM structural-stability test.
#[pyclass(module = "inferust")]
struct RecursiveOlsResult {
    #[pyo3(get)]
    coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    recursive_residuals: Vec<f64>,
    #[pyo3(get)]
    cusum: Vec<f64>,
    #[pyo3(get)]
    cusum_boundary: Vec<f64>,
    #[pyo3(get)]
    sigma: f64,
    #[pyo3(get)]
    init_obs: usize,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    feature_names: Vec<String>,
}

#[pymethods]
impl RecursiveOlsResult {
    /// `True` if the CUSUM statistic ever exceeds the 5% boundary.
    fn cusum_reject(&self) -> bool {
        let boundary = self.cusum_boundary.last().copied().unwrap_or(f64::INFINITY);
        self.cusum.iter().any(|&c| c.abs() > boundary)
    }
}

/// OLS fit incrementally one observation at a time (Sherman-Morrison rank-1
/// update), with a recursive-residual CUSUM structural-stability test.
///
/// >>> import inferust
/// >>> model = inferust.RecursiveOls()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct RecursiveOls {
    add_intercept: bool,
    init_obs: Option<usize>,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl RecursiveOls {
    #[new]
    #[pyo3(signature = (add_intercept=true, init_obs=None, feature_names=None))]
    fn new(
        add_intercept: bool,
        init_obs: Option<usize>,
        feature_names: Option<Vec<String>>,
    ) -> Self {
        RecursiveOls {
            add_intercept,
            init_obs,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RecursiveOlsResult> {
        let mut model = ::inferust::regression::RecursiveOls::new();
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(k) = self.init_obs {
            model = model.init_obs(k);
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(RecursiveOlsResult {
            coefficients: result.coefficients,
            recursive_residuals: result.recursive_residuals,
            cusum: result.cusum,
            cusum_boundary: result.cusum_boundary,
            sigma: result.sigma,
            init_obs: result.init_obs,
            n: result.n,
            feature_names: result.feature_names,
        })
    }
}

/// Result of fitting [`Gls`] or [`Fgls`].
#[pyclass(module = "inferust")]
struct GlsResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    t_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    adj_r_squared: f64,
    #[pyo3(get)]
    mse_resid: f64,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    df_resid: usize,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    rho: f64,
    inner: ::inferust::regression::GlsResult,
}

#[pymethods]
impl GlsResult {
    /// Predict for new observations.
    fn predict(&self, x: Vec<Vec<f64>>) -> Vec<f64> {
        self.inner.predict(&x)
    }
}

fn gls_result_from_rust(result: ::inferust::regression::GlsResult) -> GlsResult {
    GlsResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        t_statistics: result.t_statistics.clone(),
        p_values: result.p_values.clone(),
        r_squared: result.r_squared,
        adj_r_squared: result.adj_r_squared,
        mse_resid: result.mse_resid,
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        n: result.n,
        k: result.k,
        df_resid: result.df_resid,
        feature_names: result.feature_names.clone(),
        rho: result.rho,
        inner: result,
    }
}

/// Generalized least squares given an explicit n×n error covariance matrix.
///
/// >>> import inferust
/// >>> model = inferust.Gls()
/// >>> result = model.fit(x, y, omega)  # omega is a flat row-major n*n list
#[pyclass(module = "inferust")]
struct Gls {
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Gls {
    #[new]
    #[pyo3(signature = (add_intercept=true, feature_names=None))]
    fn new(add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Gls {
            add_intercept,
            feature_names,
        }
    }

    /// `omega` is the n x n error covariance matrix, flattened row-major.
    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>, omega: Vec<f64>) -> PyResult<GlsResult> {
        let mut model = ::inferust::regression::Gls::new();
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &omega).map_err(to_py_err)?;
        Ok(gls_result_from_rust(result))
    }
}

/// Feasible GLS: estimates an AR(1) error structure from OLS residuals, then
/// refits via GLS (Cochrane-Orcutt style).
///
/// >>> import inferust
/// >>> model = inferust.Fgls()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Fgls {
    add_intercept: bool,
    max_iter: usize,
    tolerance: f64,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Fgls {
    #[new]
    #[pyo3(signature = (add_intercept=true, max_iter=50, tolerance=1e-8, feature_names=None))]
    fn new(
        add_intercept: bool,
        max_iter: usize,
        tolerance: f64,
        feature_names: Option<Vec<String>>,
    ) -> Self {
        Fgls {
            add_intercept,
            max_iter,
            tolerance,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<GlsResult> {
        let mut model = ::inferust::regression::Fgls::new()
            .max_iter(self.max_iter)
            .tolerance(self.tolerance);
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(gls_result_from_rust(result))
    }
}

/// Result of fitting a [`Logistic`] model.
#[pyclass(module = "inferust")]
struct LogisticResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_probabilities: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::glm::LogisticResult,
}

#[pymethods]
impl LogisticResult {
    /// Predict probabilities for raw X rows, without the intercept column.
    fn predict_proba(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict_proba(&x).map_err(to_py_err)
    }

    /// Wald confidence intervals for coefficients at the requested alpha level.
    fn confidence_intervals(&self, alpha: f64) -> PyResult<Vec<(f64, f64)>> {
        self.inner.confidence_intervals(alpha).map_err(to_py_err)
    }

    /// Response, Pearson, and deviance residuals for the training data.
    fn residuals(&self) -> GlmResiduals {
        glm_residuals_from_rust(self.inner.residuals())
    }

    /// Likelihood-ratio test against the intercept-only model.
    fn likelihood_ratio_test(&self) -> PyResult<LikelihoodRatioTest> {
        self.inner
            .likelihood_ratio_test()
            .map(likelihood_ratio_test_from_rust)
            .map_err(to_py_err)
    }

    /// Classification metrics (accuracy, precision, recall, F1, log loss,
    /// Brier score) at a probability threshold.
    fn classification_metrics(&self, threshold: f64) -> PyResult<BinaryClassificationMetrics> {
        self.inner
            .classification_metrics(threshold)
            .map(classification_metrics_from_rust)
            .map_err(to_py_err)
    }

    /// Delta-method average marginal effects with standard errors and Wald intervals.
    fn average_marginal_effects_summary(
        &self,
        alpha: f64,
    ) -> PyResult<Vec<LogisticMarginalEffect>> {
        self.inner
            .average_marginal_effects_summary(alpha)
            .map(|effects| {
                effects
                    .into_iter()
                    .map(logistic_marginal_effect_from_rust)
                    .collect()
            })
            .map_err(to_py_err)
    }
}

/// Binary logistic regression (GLM with a logit link).
///
/// >>> import inferust
/// >>> model = inferust.Logistic()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Logistic {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Logistic {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        Logistic { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<LogisticResult> {
        let mut model = RsLogistic::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(logistic_result_from_rust(result))
    }
}

/// Result of fitting a [`Poisson`] model.
#[pyclass(module = "inferust")]
struct PoissonResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    deviance: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::glm::PoissonResult,
}

#[pymethods]
impl PoissonResult {
    /// Predict expected counts for raw X rows, without the intercept column.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }

    /// Wald confidence intervals for coefficients at the requested alpha level.
    fn confidence_intervals(&self, alpha: f64) -> PyResult<Vec<(f64, f64)>> {
        self.inner.confidence_intervals(alpha).map_err(to_py_err)
    }

    /// Response, Pearson, and deviance residuals for the training data.
    fn residuals(&self) -> GlmResiduals {
        glm_residuals_from_rust(self.inner.residuals())
    }

    /// Likelihood-ratio test against the intercept-only model.
    fn likelihood_ratio_test(&self) -> PyResult<LikelihoodRatioTest> {
        self.inner
            .likelihood_ratio_test()
            .map(likelihood_ratio_test_from_rust)
            .map_err(to_py_err)
    }

    /// Fitted mean confidence intervals for the training rows.
    fn fitted_mean_intervals(&self, alpha: f64) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .fitted_mean_intervals(alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }

    /// Mean confidence intervals for raw X rows, without the intercept column.
    fn predict_mean_intervals(
        &self,
        x: Vec<Vec<f64>>,
        alpha: f64,
    ) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .predict_mean_intervals(&x, alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }
}

/// Poisson regression (GLM with a log link), for count outcomes.
///
/// >>> import inferust
/// >>> model = inferust.Poisson()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Poisson {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Poisson {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        Poisson { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<PoissonResult> {
        let mut model = RsPoisson::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(poisson_result_from_rust(result))
    }
}

/// Result of fitting a [`Gamma`] model.
#[pyclass(module = "inferust")]
struct GammaResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    deviance: f64,
    #[pyo3(get)]
    dispersion: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::glm::GammaResult,
}

#[pymethods]
impl GammaResult {
    /// Predict the mean response for raw X rows, without the intercept column.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }

    /// Wald confidence intervals for coefficients at the requested alpha level.
    fn confidence_intervals(&self, alpha: f64) -> PyResult<Vec<(f64, f64)>> {
        self.inner.confidence_intervals(alpha).map_err(to_py_err)
    }

    /// Response, Pearson, and deviance residuals for the training data.
    fn residuals(&self) -> GlmResiduals {
        glm_residuals_from_rust(self.inner.residuals())
    }

    /// Likelihood-ratio test against the intercept-only model.
    fn likelihood_ratio_test(&self) -> PyResult<LikelihoodRatioTest> {
        self.inner
            .likelihood_ratio_test()
            .map(likelihood_ratio_test_from_rust)
            .map_err(to_py_err)
    }

    /// Fitted mean confidence intervals for the training rows.
    fn fitted_mean_intervals(&self, alpha: f64) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .fitted_mean_intervals(alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }

    /// Mean confidence intervals for raw X rows, without the intercept column.
    fn predict_mean_intervals(
        &self,
        x: Vec<Vec<f64>>,
        alpha: f64,
    ) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .predict_mean_intervals(&x, alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }
}

/// Gamma regression (GLM with an inverse-power link by default), for
/// positive, right-skewed continuous outcomes.
///
/// >>> import inferust
/// >>> model = inferust.Gamma()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Gamma {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Gamma {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        Gamma { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<GammaResult> {
        let mut model = RsGamma::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(gamma_result_from_rust(result))
    }
}

/// Result of fitting a [`Tweedie`] model.
#[pyclass(module = "inferust")]
struct TweedieResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    deviance: f64,
    #[pyo3(get)]
    dispersion: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    var_power: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::glm::TweedieResult,
}

#[pymethods]
impl TweedieResult {
    /// Response, Pearson, and deviance residuals for the training data.
    fn residuals(&self) -> GlmResiduals {
        glm_residuals_from_rust(self.inner.residuals())
    }

    /// Likelihood-ratio test against the intercept-only model.
    fn likelihood_ratio_test(&self) -> PyResult<LikelihoodRatioTest> {
        self.inner
            .likelihood_ratio_test()
            .map(likelihood_ratio_test_from_rust)
            .map_err(to_py_err)
    }

    /// Fitted mean confidence intervals for the training rows.
    fn fitted_mean_intervals(&self, alpha: f64) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .fitted_mean_intervals(alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }

    /// Mean confidence intervals for raw X rows, without the intercept column.
    fn predict_mean_intervals(
        &self,
        x: Vec<Vec<f64>>,
        alpha: f64,
    ) -> PyResult<Vec<GlmPredictionInterval>> {
        self.inner
            .predict_mean_intervals(&x, alpha)
            .map(glm_prediction_intervals_from_rust)
            .map_err(to_py_err)
    }
}

/// Tweedie regression (log link), for right-skewed non-negative outcomes
/// with a point mass at zero (insurance claims, rainfall, ...). Variance is
/// `V(mu) = mu^var_power`; `var_power` defaults to 1.5 (compound
/// Poisson-Gamma), matching `statsmodels.families.Tweedie()`.
///
/// >>> import inferust
/// >>> model = inferust.Tweedie(var_power=1.5)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Tweedie {
    feature_names: Option<Vec<String>>,
    var_power: f64,
}

#[pymethods]
impl Tweedie {
    #[new]
    #[pyo3(signature = (var_power=1.5, feature_names=None))]
    fn new(var_power: f64, feature_names: Option<Vec<String>>) -> Self {
        Tweedie {
            feature_names,
            var_power,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<TweedieResult> {
        let mut model = RsTweedie::new().with_var_power(self.var_power);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(TweedieResult {
            coefficients: result.coefficients.clone(),
            std_errors: result.std_errors.clone(),
            z_statistics: result.z_statistics.clone(),
            p_values: result.p_values.clone(),
            fitted_values: result.fitted_values.clone(),
            log_likelihood: result.log_likelihood,
            pseudo_r_squared: result.pseudo_r_squared,
            deviance: result.deviance,
            dispersion: result.dispersion,
            aic: result.aic,
            bic: result.bic,
            var_power: result.var_power(),
            feature_names: result.feature_names.clone(),
            inner: result,
        })
    }
}

/// Result of fitting an [`InverseGaussian`] model.
#[pyclass(module = "inferust")]
struct InverseGaussianResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    deviance: f64,
    #[pyo3(get)]
    dispersion: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::glm::InverseGaussianResult,
}

#[pymethods]
impl InverseGaussianResult {
    /// Predict the mean response for raw X rows, without the intercept column.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }

    /// Response, Pearson, and deviance residuals for the training data.
    fn residuals(&self) -> GlmResiduals {
        glm_residuals_from_rust(self.inner.residuals())
    }

    /// Likelihood-ratio test against the intercept-only model.
    fn likelihood_ratio_test(&self) -> PyResult<LikelihoodRatioTest> {
        self.inner
            .likelihood_ratio_test()
            .map(likelihood_ratio_test_from_rust)
            .map_err(to_py_err)
    }
}

/// Inverse-Gaussian regression (GLM with a log link by default), for
/// positive continuous outcomes with strong right skew.
///
/// >>> import inferust
/// >>> model = inferust.InverseGaussian()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct InverseGaussian {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl InverseGaussian {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        InverseGaussian { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<InverseGaussianResult> {
        let mut model = RsInverseGaussian::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(inverse_gaussian_result_from_rust(result))
    }
}

/// Result of fitting a [`Probit`] model.
#[pyclass(module = "inferust")]
struct ProbitResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_probabilities: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    pseudo_r_squared: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::discrete::ProbitResult,
}

#[pymethods]
impl ProbitResult {
    /// Predict probabilities for raw X rows, without the intercept column.
    fn predict_proba(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict_proba(&x).map_err(to_py_err)
    }
}

/// Binary probit regression (Fisher scoring).
///
/// >>> import inferust
/// >>> model = inferust.Probit()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct Probit {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Probit {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        Probit { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<ProbitResult> {
        let mut model = RsProbit::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(probit_result_from_rust(result))
    }
}

/// Result of fitting a [`NegativeBinomial`] model.
#[pyclass(module = "inferust")]
struct NegativeBinomialResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
}

/// NB2 negative binomial count model (log link), for overdispersed counts.
///
/// >>> import inferust
/// >>> model = inferust.NegativeBinomial()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct NegativeBinomial {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl NegativeBinomial {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        NegativeBinomial { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<NegativeBinomialResult> {
        let mut model = RsNegativeBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(NegativeBinomialResult {
            coefficients: result.coefficients.clone(),
            std_errors: result.std_errors.clone(),
            z_statistics: result.z_statistics.clone(),
            p_values: result.p_values.clone(),
            fitted_values: result.fitted_values.clone(),
            alpha: result.alpha,
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
            feature_names: result.feature_names.clone(),
        })
    }
}

/// Result of fitting a [`MultinomialLogit`] model.
#[pyclass(module = "inferust")]
struct MultinomialLogitResult {
    /// Coefficient matrix: (K-1) rows x p columns, one row per non-reference class.
    #[pyo3(get)]
    coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    std_errors: Vec<Vec<f64>>,
    #[pyo3(get)]
    z_statistics: Vec<Vec<f64>>,
    #[pyo3(get)]
    p_values: Vec<Vec<f64>>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::discrete::MultinomialLogitResult,
}

#[pymethods]
impl MultinomialLogitResult {
    /// Predicted class probabilities for each row of `x`: a list of length
    /// n, each element a list of length K (number of classes).
    fn predict_proba(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        self.inner.predict_proba(&x).map_err(to_py_err)
    }
}

/// Multinomial logit (softmax) classifier for an unordered categorical outcome.
///
/// `y` must be non-negative integer class labels; the smallest value is
/// treated as the reference category.
///
/// >>> import inferust
/// >>> model = inferust.MultinomialLogit()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct MultinomialLogit {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl MultinomialLogit {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        MultinomialLogit { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<usize>) -> PyResult<MultinomialLogitResult> {
        let mut model = RsMultinomialLogit::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(multinomial_result_from_rust(result))
    }
}

/// Result of fitting an [`OrderedLogit`] model.
#[pyclass(module = "inferust")]
struct OrderedLogitResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    cutpoints: Vec<f64>,
    #[pyo3(get)]
    cutpoint_std_errors: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::discrete::OrderedLogitResult,
}

#[pymethods]
impl OrderedLogitResult {
    /// Predicted class probabilities for each row of `x`: a list of length
    /// n, each element a list of length K (number of ordered classes).
    fn predict_proba(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        self.inner.predict_proba(&x).map_err(to_py_err)
    }
}

/// Proportional-odds ordered logit for an ordered categorical outcome.
///
/// `y` must be non-negative integer class labels in rank order.
///
/// >>> import inferust
/// >>> model = inferust.OrderedLogit()
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct OrderedLogit {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl OrderedLogit {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        OrderedLogit { feature_names }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<usize>) -> PyResult<OrderedLogitResult> {
        let mut model = RsOrderedLogit::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(ordered_logit_result_from_rust(result))
    }
}

/// Result of fitting a [`ZeroInflatedPoisson`] model.
#[pyclass(module = "inferust")]
struct ZeroInflatedPoissonResult {
    #[pyo3(get)]
    count_coefficients: Vec<f64>,
    #[pyo3(get)]
    count_std_errors: Vec<f64>,
    #[pyo3(get)]
    inflation_coefficients: Vec<f64>,
    #[pyo3(get)]
    inflation_std_errors: Vec<f64>,
    #[pyo3(get)]
    fitted_means: Vec<f64>,
    #[pyo3(get)]
    zero_probabilities: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
}

/// Zero-inflated Poisson model (EM algorithm) for count data with excess zeros.
///
/// Takes two design matrices: `x` for the Poisson count model, and
/// `inflation_x` for the logistic "structural zero" model.
///
/// >>> import inferust
/// >>> model = inferust.ZeroInflatedPoisson()
/// >>> result = model.fit(x, y, inflation_x)
#[pyclass(module = "inferust")]
struct ZeroInflatedPoisson {
    feature_names: Option<Vec<String>>,
    inflation_feature_names: Option<Vec<String>>,
}

#[pymethods]
impl ZeroInflatedPoisson {
    #[new]
    #[pyo3(signature = (feature_names=None, inflation_feature_names=None))]
    fn new(
        feature_names: Option<Vec<String>>,
        inflation_feature_names: Option<Vec<String>>,
    ) -> Self {
        ZeroInflatedPoisson {
            feature_names,
            inflation_feature_names,
        }
    }

    fn fit(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        inflation_x: Vec<Vec<f64>>,
    ) -> PyResult<ZeroInflatedPoissonResult> {
        let mut model = RsZeroInflatedPoisson::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if let Some(names) = &self.inflation_feature_names {
            model = model.with_inflation_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &inflation_x).map_err(to_py_err)?;
        Ok(ZeroInflatedPoissonResult {
            count_coefficients: result.count_coefficients.clone(),
            count_std_errors: result.count_std_errors.clone(),
            inflation_coefficients: result.inflation_coefficients.clone(),
            inflation_std_errors: result.inflation_std_errors.clone(),
            fitted_means: result.fitted_means.clone(),
            zero_probabilities: result.zero_probabilities.clone(),
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
        })
    }
}

/// Result of fitting a [`ZeroInflatedNegativeBinomial`] model.
#[pyclass(module = "inferust")]
struct ZeroInflatedNegativeBinomialResult {
    #[pyo3(get)]
    count_coefficients: Vec<f64>,
    #[pyo3(get)]
    count_std_errors: Vec<f64>,
    #[pyo3(get)]
    inflation_coefficients: Vec<f64>,
    #[pyo3(get)]
    inflation_std_errors: Vec<f64>,
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    fitted_means: Vec<f64>,
    #[pyo3(get)]
    zero_probabilities: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
}

/// Zero-inflated negative binomial model (EM algorithm) for overdispersed
/// count data with excess zeros.
///
/// Closes the gap against statsmodels' `ZeroInflatedNegativeBinomialP`:
/// `ZeroInflatedPoisson` alone cannot absorb overdispersion in the
/// non-structural-zero population, which real count data often has.
///
/// Takes two design matrices: `x` for the NB2 count model, and
/// `inflation_x` for the logistic "structural zero" model.
///
/// >>> import inferust
/// >>> model = inferust.ZeroInflatedNegativeBinomial()
/// >>> result = model.fit(x, y, inflation_x)
#[pyclass(module = "inferust")]
struct ZeroInflatedNegativeBinomial {
    feature_names: Option<Vec<String>>,
    inflation_feature_names: Option<Vec<String>>,
}

#[pymethods]
impl ZeroInflatedNegativeBinomial {
    #[new]
    #[pyo3(signature = (feature_names=None, inflation_feature_names=None))]
    fn new(
        feature_names: Option<Vec<String>>,
        inflation_feature_names: Option<Vec<String>>,
    ) -> Self {
        ZeroInflatedNegativeBinomial {
            feature_names,
            inflation_feature_names,
        }
    }

    fn fit(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        inflation_x: Vec<Vec<f64>>,
    ) -> PyResult<ZeroInflatedNegativeBinomialResult> {
        let mut model = RsZeroInflatedNegativeBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if let Some(names) = &self.inflation_feature_names {
            model = model.with_inflation_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &inflation_x).map_err(to_py_err)?;
        Ok(ZeroInflatedNegativeBinomialResult {
            count_coefficients: result.count_coefficients.clone(),
            count_std_errors: result.count_std_errors.clone(),
            inflation_coefficients: result.inflation_coefficients.clone(),
            inflation_std_errors: result.inflation_std_errors.clone(),
            alpha: result.alpha,
            fitted_means: result.fitted_means.clone(),
            zero_probabilities: result.zero_probabilities.clone(),
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
        })
    }
}

/// A single step of a Kaplan-Meier survival curve.
#[derive(Clone)]
#[pyclass(module = "inferust")]
struct KmStep {
    #[pyo3(get)]
    time: f64,
    #[pyo3(get)]
    n_at_risk: usize,
    #[pyo3(get)]
    n_events: usize,
    #[pyo3(get)]
    survival: f64,
    #[pyo3(get)]
    ci_lower: f64,
    #[pyo3(get)]
    ci_upper: f64,
}

/// Result of fitting a [`KaplanMeier`] estimator.
#[pyclass(module = "inferust")]
struct KaplanMeierResult {
    #[pyo3(get)]
    curve: Vec<KmStep>,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    n_events: usize,
    #[pyo3(get)]
    rmst: f64,
    #[pyo3(get)]
    median_survival: Option<f64>,
}

#[pymethods]
impl KaplanMeierResult {
    /// S(t): interpolated survival probability at time `t`.
    fn survival_at(&self, t: f64) -> f64 {
        let mut s = 1.0;
        for step in &self.curve {
            if step.time > t {
                break;
            }
            s = step.survival;
        }
        s
    }
}

/// Kaplan-Meier survival curve estimator.
///
/// >>> import inferust
/// >>> result = inferust.KaplanMeier().fit(times, events)
#[pyclass(module = "inferust")]
struct KaplanMeier;

#[pymethods]
impl KaplanMeier {
    #[new]
    fn new() -> Self {
        KaplanMeier
    }

    fn fit(&self, times: Vec<f64>, events: Vec<usize>) -> PyResult<KaplanMeierResult> {
        let result = RsKaplanMeier::new()
            .fit(&times, &events)
            .map_err(to_py_err)?;
        Ok(KaplanMeierResult {
            curve: result
                .curve
                .iter()
                .map(|s| KmStep {
                    time: s.time,
                    n_at_risk: s.n_at_risk,
                    n_events: s.n_events,
                    survival: s.survival,
                    ci_lower: s.ci_lower,
                    ci_upper: s.ci_upper,
                })
                .collect(),
            n: result.n,
            n_events: result.n_events,
            rmst: result.rmst,
            median_survival: result.median_survival,
        })
    }
}

/// Result of the two-sample log-rank test.
#[pyclass(module = "inferust")]
struct LogRankResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
}

/// Log-rank test comparing two groups' survival curves.
///
/// >>> import inferust
/// >>> result = inferust.log_rank_test(times1, events1, times2, events2)
#[pyfunction]
fn log_rank_test(
    times1: Vec<f64>,
    events1: Vec<usize>,
    times2: Vec<f64>,
    events2: Vec<usize>,
) -> PyResult<LogRankResult> {
    let result = ::inferust::survival::log_rank_test(&times1, &events1, &times2, &events2)
        .map_err(to_py_err)?;
    Ok(LogRankResult {
        statistic: result.statistic,
        p_value: result.p_value,
    })
}

/// Result of fitting a [`CoxPh`] model.
#[pyclass(module = "inferust")]
struct CoxPhResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    hazard_ratios: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    hr_ci: Vec<(f64, f64)>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    lr_statistic: f64,
    #[pyo3(get)]
    lr_p_value: f64,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    n_events: usize,
}

/// Cox proportional-hazards regression (Newton-Raphson on the partial likelihood).
///
/// `ties` selects the tied-event-time approximation: `"breslow"` (the
/// default, matching `statsmodels.PHReg(..., ties="breslow")`) or
/// `"efron"` (matching R's `survival::coxph` and Python's `lifelines`
/// defaults, more accurate when several events share the same time).
///
/// >>> import inferust
/// >>> model = inferust.CoxPh()
/// >>> result = model.fit(times, events, x)
/// >>> result_efron = inferust.CoxPh(ties="efron").fit(times, events, x)
#[pyclass(module = "inferust")]
struct CoxPh {
    feature_names: Option<Vec<String>>,
    efron_ties: bool,
}

#[pymethods]
impl CoxPh {
    #[new]
    #[pyo3(signature = (feature_names=None, ties=None))]
    fn new(feature_names: Option<Vec<String>>, ties: Option<&str>) -> PyResult<Self> {
        let efron_ties = match ties {
            None | Some("breslow") => false,
            Some("efron") => true,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "ties must be \"breslow\" or \"efron\", got {other:?}"
                )));
            }
        };
        Ok(CoxPh {
            feature_names,
            efron_ties,
        })
    }

    fn fit(&self, times: Vec<f64>, events: Vec<usize>, x: Vec<Vec<f64>>) -> PyResult<CoxPhResult> {
        let mut model = RsCoxPh::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if self.efron_ties {
            model = model.efron_ties();
        }
        let result = model.fit(&times, &events, &x).map_err(to_py_err)?;
        Ok(CoxPhResult {
            coefficients: result.coefficients.clone(),
            hazard_ratios: result.hazard_ratios.clone(),
            std_errors: result.std_errors.clone(),
            z_statistics: result.z_statistics.clone(),
            p_values: result.p_values.clone(),
            hr_ci: result.hr_ci.clone(),
            log_likelihood: result.log_likelihood,
            lr_statistic: result.lr_statistic,
            lr_p_value: result.lr_p_value,
            feature_names: result.feature_names.clone(),
            n: result.n,
            n_events: result.n_events,
        })
    }
}

/// Result of fitting a [`MixedLinear`] random-intercept model.
#[pyclass(module = "inferust")]
struct MixedLinearResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    t_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    random_intercepts: std::collections::BTreeMap<usize, f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    var_random: f64,
    #[pyo3(get)]
    var_residual: f64,
    #[pyo3(get)]
    icc: f64,
    #[pyo3(get)]
    group_count: usize,
    #[pyo3(get)]
    reml_loglik: f64,
}

/// Random-intercept linear mixed model, fit by EM + exact profile REML.
///
/// `groups` assigns each row to a cluster (e.g. subject or site) sharing a
/// random intercept.
///
/// >>> import inferust
/// >>> model = inferust.MixedLinear()
/// >>> result = model.fit_random_intercept(x, y, groups)
#[pyclass(module = "inferust")]
struct MixedLinear {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl MixedLinear {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        MixedLinear { feature_names }
    }

    fn fit_random_intercept(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
    ) -> PyResult<MixedLinearResult> {
        let mut model = RsMixedLinearModel::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept(&x, &y, &groups)
            .map_err(to_py_err)?;
        Ok(MixedLinearResult {
            coefficients: result.coefficients.clone(),
            std_errors: result.std_errors.clone(),
            t_statistics: result.t_statistics.clone(),
            p_values: result.p_values.clone(),
            feature_names: result.feature_names.clone(),
            random_intercepts: result.random_intercepts.clone(),
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            var_random: result.variance_components.var_random,
            var_residual: result.variance_components.var_residual,
            icc: result.variance_components.icc,
            group_count: result.group_count,
            reml_loglik: result.reml_loglik,
        })
    }
}

/// Result of fitting a [`GlmmBinomial`] or [`GlmmPoisson`] random-intercept
/// model.
#[pyclass(module = "inferust")]
struct GlmmResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    random_intercepts: std::collections::BTreeMap<usize, f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    variance_random: f64,
    #[pyo3(get)]
    group_count: usize,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    dispersion: f64,
}

fn glmm_result_from_rust(result: ::inferust::mixed::GlmmResult) -> GlmmResult {
    GlmmResult {
        coefficients: result.coefficients,
        std_errors: result.std_errors,
        z_statistics: result.z_statistics,
        p_values: result.p_values,
        feature_names: result.feature_names,
        random_intercepts: result.random_intercepts,
        fitted_values: result.fitted_values,
        variance_random: result.variance_random,
        group_count: result.group_count,
        iterations: result.iterations,
        dispersion: result.dispersion,
    }
}

/// Result of a [`GlmmBinomial::fit_random_intercept_slope`] or
/// [`GlmmPoisson::fit_random_intercept_slope`] fit.
#[pyclass(module = "inferust")]
struct GlmmSlopeResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    random_intercepts: std::collections::BTreeMap<usize, f64>,
    #[pyo3(get)]
    random_slopes: std::collections::BTreeMap<usize, f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    variance_random: f64,
    #[pyo3(get)]
    variance_slope: f64,
    #[pyo3(get)]
    group_count: usize,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    dispersion: f64,
}

fn glmm_slope_result_from_rust(result: ::inferust::mixed::GlmmSlopeResult) -> GlmmSlopeResult {
    GlmmSlopeResult {
        coefficients: result.coefficients,
        std_errors: result.std_errors,
        z_statistics: result.z_statistics,
        p_values: result.p_values,
        feature_names: result.feature_names,
        random_intercepts: result.random_intercepts,
        random_slopes: result.random_slopes,
        fitted_values: result.fitted_values,
        variance_random: result.variance_random,
        variance_slope: result.variance_slope,
        group_count: result.group_count,
        iterations: result.iterations,
        dispersion: result.dispersion,
    }
}

/// Binomial (logistic) GLMM with a random intercept, fit by penalized
/// quasi-likelihood (PQL). Closes a gap neither `statsmodels` (no GLMM) nor
/// most Rust crates other than `glmm` cover.
///
/// `groups` assigns each row to a cluster sharing a random intercept; `y`
/// must be 0/1.
///
/// >>> import inferust
/// >>> model = inferust.GlmmBinomial()
/// >>> result = model.fit_random_intercept(x, y, groups)
#[pyclass(module = "inferust")]
struct GlmmBinomial {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl GlmmBinomial {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        GlmmBinomial { feature_names }
    }

    fn fit_random_intercept(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
    ) -> PyResult<GlmmResult> {
        let mut model = RsGlmmBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept(&x, &y, &groups)
            .map_err(to_py_err)?;
        Ok(glmm_result_from_rust(result))
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column, closing the gap against the `glmm` Rust
    /// crate's random-slope support.
    fn fit_random_intercept_slope(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
        slope_col: usize,
    ) -> PyResult<GlmmSlopeResult> {
        let mut model = RsGlmmBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept_slope(&x, &y, &groups, slope_col)
            .map_err(to_py_err)?;
        Ok(glmm_slope_result_from_rust(result))
    }
}

/// Poisson GLMM with a random intercept, fit by the same PQL scheme as
/// [`GlmmBinomial`]. `y` must be non-negative counts.
///
/// >>> import inferust
/// >>> model = inferust.GlmmPoisson()
/// >>> result = model.fit_random_intercept(x, y, groups)
#[pyclass(module = "inferust")]
struct GlmmPoisson {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl GlmmPoisson {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        GlmmPoisson { feature_names }
    }

    fn fit_random_intercept(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
    ) -> PyResult<GlmmResult> {
        let mut model = RsGlmmPoisson::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept(&x, &y, &groups)
            .map_err(to_py_err)?;
        Ok(glmm_result_from_rust(result))
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    fn fit_random_intercept_slope(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
        slope_col: usize,
    ) -> PyResult<GlmmSlopeResult> {
        let mut model = RsGlmmPoisson::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept_slope(&x, &y, &groups, slope_col)
            .map_err(to_py_err)?;
        Ok(glmm_slope_result_from_rust(result))
    }
}

/// Gamma GLMM (log link) with a random intercept, fit by the same PQL
/// scheme as [`GlmmBinomial`]. `y` must be strictly positive.
///
/// >>> import inferust
/// >>> model = inferust.GlmmGamma()
/// >>> result = model.fit_random_intercept(x, y, groups)
#[pyclass(module = "inferust")]
struct GlmmGamma {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl GlmmGamma {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        GlmmGamma { feature_names }
    }

    fn fit_random_intercept(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
    ) -> PyResult<GlmmResult> {
        let mut model = RsGlmmGamma::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept(&x, &y, &groups)
            .map_err(to_py_err)?;
        Ok(glmm_result_from_rust(result))
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    fn fit_random_intercept_slope(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
        slope_col: usize,
    ) -> PyResult<GlmmSlopeResult> {
        let mut model = RsGlmmGamma::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model
            .fit_random_intercept_slope(&x, &y, &groups, slope_col)
            .map_err(to_py_err)?;
        Ok(glmm_slope_result_from_rust(result))
    }
}

/// Negative binomial (NB2) GLMM with a random intercept, fit by alternating
/// PQL with a method-of-moments update of the `alpha` dispersion parameter
/// (see `GlmmResult.dispersion`). Closes a gap neither `statsmodels` nor
/// the `glmm` crate cover (a *mixed* negative-binomial model).
///
/// Pass `alpha` to fix the dispersion instead of estimating it from the data.
///
/// >>> import inferust
/// >>> model = inferust.GlmmNegativeBinomial()
/// >>> result = model.fit_random_intercept(x, y, groups)
/// >>> result.dispersion  # estimated alpha
#[pyclass(module = "inferust")]
struct GlmmNegativeBinomial {
    feature_names: Option<Vec<String>>,
    alpha: Option<f64>,
}

#[pymethods]
impl GlmmNegativeBinomial {
    #[new]
    #[pyo3(signature = (feature_names=None, alpha=None))]
    fn new(feature_names: Option<Vec<String>>, alpha: Option<f64>) -> Self {
        GlmmNegativeBinomial {
            feature_names,
            alpha,
        }
    }

    fn fit_random_intercept(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
    ) -> PyResult<GlmmResult> {
        let mut model = RsGlmmNegativeBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if let Some(alpha) = self.alpha {
            model = model.with_alpha(alpha);
        }
        let result = model
            .fit_random_intercept(&x, &y, &groups)
            .map_err(to_py_err)?;
        Ok(glmm_result_from_rust(result))
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    fn fit_random_intercept_slope(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        groups: Vec<usize>,
        slope_col: usize,
    ) -> PyResult<GlmmSlopeResult> {
        let mut model = RsGlmmNegativeBinomial::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if let Some(alpha) = self.alpha {
            model = model.with_alpha(alpha);
        }
        let result = model
            .fit_random_intercept_slope(&x, &y, &groups, slope_col)
            .map_err(to_py_err)?;
        Ok(glmm_slope_result_from_rust(result))
    }
}

/// Result of fitting a [`Gee`] model.
#[pyclass(module = "inferust")]
struct GeeResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    robust_std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    rho: f64,
    #[pyo3(get)]
    cluster_count: usize,
}

/// Population-averaged GEE regression (binomial or Poisson family) with
/// sandwich-corrected standard errors, robust to working-correlation
/// misspecification.
///
/// `family` is `"binomial"` or `"poisson"`; `working_correlation` is one of
/// `"independence"` (default), `"exchangeable"`, or `"ar1"`.
///
/// >>> import inferust
/// >>> model = inferust.Gee(family="poisson")
/// >>> result = model.fit(x, y, clusters)
#[pyclass(module = "inferust")]
struct Gee {
    family: String,
    working_correlation: String,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Gee {
    #[new]
    #[pyo3(signature = (family, working_correlation="independence".to_string(), feature_names=None))]
    fn new(
        family: String,
        working_correlation: String,
        feature_names: Option<Vec<String>>,
    ) -> Self {
        Gee {
            family,
            working_correlation,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>, clusters: Vec<usize>) -> PyResult<GeeResult> {
        let family = match self.family.to_lowercase().as_str() {
            "binomial" => RsGeeFamily::Binomial,
            "poisson" => RsGeeFamily::Poisson,
            other => {
                return Err(to_py_err(format!(
                    "unknown GEE family '{other}', expected 'binomial' or 'poisson'"
                )))
            }
        };
        let corr = match self.working_correlation.to_lowercase().as_str() {
            "independence" => RsWorkingCorrelation::Independence,
            "exchangeable" => RsWorkingCorrelation::Exchangeable,
            "ar1" => RsWorkingCorrelation::Ar1,
            other => {
                return Err(to_py_err(format!(
                    "unknown working correlation '{other}', expected 'independence', 'exchangeable', or 'ar1'"
                )))
            }
        };
        let mut model = RsGee::new(family).with_working_correlation(corr);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &clusters).map_err(to_py_err)?;
        Ok(GeeResult {
            coefficients: result.coefficients.clone(),
            robust_std_errors: result.robust_std_errors.clone(),
            z_statistics: result.z_statistics.clone(),
            p_values: result.p_values.clone(),
            feature_names: result.feature_names.clone(),
            rho: result.rho,
            cluster_count: result.cluster_count,
        })
    }
}

/// Result of fitting an [`AutoRegressive`] AR(p) model.
#[pyclass(module = "inferust")]
struct AutoRegressiveResult {
    #[pyo3(get)]
    intercept: f64,
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    sigma2: f64,
    #[pyo3(get)]
    n: usize,
    inner: ::inferust::time_series::AutoRegressiveResult,
}

#[pymethods]
impl AutoRegressiveResult {
    /// Forecast `steps` observations ahead using the last values from `history`.
    fn forecast(&self, history: Vec<f64>, steps: usize) -> PyResult<Vec<f64>> {
        self.inner.forecast(&history, steps).map_err(to_py_err)
    }
}

/// AR(p) model fitted by OLS. For a full ARIMA(p, d, q) model use [`Arima`].
///
/// >>> import inferust
/// >>> model = inferust.AutoRegressive(lags=2)
/// >>> result = model.fit(y)
#[pyclass(module = "inferust")]
struct AutoRegressive {
    lags: usize,
}

#[pymethods]
impl AutoRegressive {
    #[new]
    fn new(lags: usize) -> Self {
        AutoRegressive { lags }
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<AutoRegressiveResult> {
        let result = RsAutoRegressive::new(self.lags)
            .fit(&y)
            .map_err(to_py_err)?;
        Ok(AutoRegressiveResult {
            intercept: result.intercept,
            coefficients: result.coefficients.clone(),
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            sigma2: result.sigma2,
            n: result.n,
            inner: result,
        })
    }
}

/// Result of fitting an [`Arima`] model.
#[pyclass(module = "inferust")]
struct ArimaResult {
    #[pyo3(get)]
    intercept: f64,
    #[pyo3(get)]
    ar_coefficients: Vec<f64>,
    #[pyo3(get)]
    ma_coefficients: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    sigma2: f64,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    p: usize,
    #[pyo3(get)]
    d: usize,
    #[pyo3(get)]
    q: usize,
    inner: ::inferust::time_series::ArimaResult,
}

/// Point forecast, standard errors, and confidence interval bounds for one
/// variable over a sequence of horizons.
#[pyclass(module = "inferust")]
struct ForecastResult {
    #[pyo3(get)]
    mean: Vec<f64>,
    #[pyo3(get)]
    se: Vec<f64>,
    #[pyo3(get)]
    lower: Vec<f64>,
    #[pyo3(get)]
    upper: Vec<f64>,
    #[pyo3(get)]
    alpha: f64,
}

fn forecast_result_from_rust(result: ::inferust::time_series::ForecastResult) -> ForecastResult {
    ForecastResult {
        mean: result.mean,
        se: result.se,
        lower: result.lower,
        upper: result.upper,
        alpha: result.alpha,
    }
}

#[pymethods]
impl ArimaResult {
    /// Forecast `steps` observations ahead on the original (un-differenced) scale.
    ///
    /// `history` should be the full original series passed to `Arima.fit`.
    fn forecast(&self, history: Vec<f64>, steps: usize) -> PyResult<Vec<f64>> {
        self.inner.forecast(&history, steps).map_err(to_py_err)
    }

    /// Forecast with standard errors and `1 - alpha` confidence intervals on
    /// the original (un-differenced) scale.
    fn forecast_with_ci(
        &self,
        history: Vec<f64>,
        steps: usize,
        alpha: f64,
    ) -> PyResult<ForecastResult> {
        self.inner
            .forecast_with_ci(&history, steps, alpha)
            .map(forecast_result_from_rust)
            .map_err(to_py_err)
    }
}

/// ARIMA(p, d, q) model, fit by conditional sum of squares (default) or exact
/// Gaussian MLE via a state-space Kalman filter.
///
/// >>> import inferust
/// >>> model = inferust.Arima(p=1, d=0, q=1)
/// >>> result = model.fit(y)
/// >>> result.forecast(y, steps=5)
#[pyclass(module = "inferust")]
struct Arima {
    p: usize,
    d: usize,
    q: usize,
    exact_mle: bool,
}

#[pymethods]
impl Arima {
    #[new]
    #[pyo3(signature = (p, d, q, exact_mle=false))]
    fn new(p: usize, d: usize, q: usize, exact_mle: bool) -> Self {
        Arima { p, d, q, exact_mle }
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<ArimaResult> {
        let mut model = RsArima::new(self.p, self.d, self.q);
        if self.exact_mle {
            model = model.with_method(RsArimaMethod::ExactMle);
        }
        let result = model.fit(&y).map_err(to_py_err)?;
        Ok(ArimaResult {
            intercept: result.intercept,
            ar_coefficients: result.ar_coefficients.clone(),
            ma_coefficients: result.ma_coefficients.clone(),
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            sigma2: result.sigma2,
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
            n: result.n,
            p: result.p,
            d: result.d,
            q: result.q,
            inner: result,
        })
    }
}

/// Result of fitting a [`Var`] model.
#[pyclass(module = "inferust")]
struct VarResult {
    #[pyo3(get)]
    coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    residuals: Vec<Vec<f64>>,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    lags: usize,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    inner: ::inferust::time_series::VarResult,
}

#[pymethods]
impl VarResult {
    /// Forecast `steps` observations ahead for each of the k variables.
    ///
    /// `history` is a list of k series (each the full series passed to `Var.fit`).
    /// Returns a list of k lists, each of length `steps`.
    fn forecast(&self, history: Vec<Vec<f64>>, steps: usize) -> PyResult<Vec<Vec<f64>>> {
        self.inner.forecast(&history, steps).map_err(to_py_err)
    }

    /// Orthogonalized impulse responses for `periods` horizons (Cholesky
    /// identification). Returns `irf[horizon][shocked_var][response_var]`.
    fn impulse_response(&self, periods: usize) -> PyResult<Vec<Vec<Vec<f64>>>> {
        self.inner.impulse_response(periods).map_err(to_py_err)
    }

    /// Forecast each variable with standard errors and `1 - alpha`
    /// confidence intervals. Returns one [`ForecastResult`] per variable.
    fn forecast_with_ci(
        &self,
        history: Vec<Vec<f64>>,
        steps: usize,
        alpha: f64,
    ) -> PyResult<Vec<ForecastResult>> {
        self.inner
            .forecast_with_ci(&history, steps, alpha)
            .map(|results| results.into_iter().map(forecast_result_from_rust).collect())
            .map_err(to_py_err)
    }
}

/// VAR(p) model for k-variate time series: each variable regressed on p lags
/// of all k variables by OLS.
///
/// >>> import inferust
/// >>> model = inferust.Var(lags=1)
/// >>> result = model.fit([y1, y2])
/// >>> result.forecast([y1, y2], steps=5)
#[pyclass(module = "inferust")]
struct Var {
    lags: usize,
}

#[pymethods]
impl Var {
    #[new]
    fn new(lags: usize) -> Self {
        Var { lags }
    }

    fn fit(&self, series: Vec<Vec<f64>>) -> PyResult<VarResult> {
        let result = RsVar::new(self.lags).fit(&series).map_err(to_py_err)?;
        Ok(VarResult {
            coefficients: result.coefficients.clone(),
            residuals: result.residuals.clone(),
            n: result.n,
            k: result.k,
            lags: result.lags,
            aic: result.aic,
            bic: result.bic,
            inner: result,
        })
    }
}

/// Panel OLS with entity, time, or two-way fixed effects, fit by the within
/// (demeaning) transform. Returns the same result type as [`Ols`], with no
/// intercept (absorbed by the fixed effects).
///
/// >>> import inferust
/// >>> model = inferust.PanelOls()
/// >>> result = model.fit_entity_fe(x, y, entities)
#[pyclass(module = "inferust")]
struct PanelOls {
    feature_names: Option<Vec<String>>,
    within_df: bool,
    cluster_entity: bool,
    cluster_groups: Option<Vec<usize>>,
    robust: bool,
}

#[pymethods]
impl PanelOls {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        PanelOls {
            feature_names,
            within_df: false,
            cluster_entity: false,
            cluster_groups: None,
            robust: false,
        }
    }

    /// Use residual degrees of freedom that account for absorbed fixed effects.
    fn within_df(&mut self, enabled: bool) {
        self.within_df = enabled;
    }

    /// Cluster-robust SEs by the absorbing factor ids.
    fn cluster_entity(&mut self) {
        self.cluster_entity = true;
    }

    /// Cluster-robust SEs with an explicit group vector (length n).
    fn cluster(&mut self, groups: Vec<usize>) {
        self.cluster_groups = Some(groups);
    }

    /// HC1 robust standard errors on the within regression.
    fn robust(&mut self) {
        self.robust = true;
    }

    fn fit_entity_fe(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        entities: Vec<usize>,
    ) -> PyResult<OlsResult> {
        let result = self
            .build()
            .fit_entity_fe(&x, &y, &entities)
            .map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    fn fit_time_fe(&self, x: Vec<Vec<f64>>, y: Vec<f64>, times: Vec<usize>) -> PyResult<OlsResult> {
        let result = self
            .build()
            .fit_time_fe(&x, &y, &times)
            .map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    fn fit_two_way_fe(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        entities: Vec<usize>,
        times: Vec<usize>,
    ) -> PyResult<OlsResult> {
        let result = self
            .build()
            .fit_two_way_fe(&x, &y, &entities, &times)
            .map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    fn fit_random_effects(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        entities: Vec<usize>,
    ) -> PyResult<PanelReResult> {
        let result = self
            .build()
            .fit_random_effects(&x, &y, &entities)
            .map_err(to_py_err)?;
        Ok(panel_re_result_from_rust(result))
    }

    /// Hausman specification test (H0: random effects is consistent),
    /// fitting entity FE and RE internally and comparing their slopes.
    fn hausman_test(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        entities: Vec<usize>,
    ) -> PyResult<HausmanResult> {
        let model = self.build();
        let fe = model.fit_entity_fe(&x, &y, &entities).map_err(to_py_err)?;
        let re = model
            .fit_random_effects(&x, &y, &entities)
            .map_err(to_py_err)?;
        ::inferust::panel::hausman_fe_re(&fe, &re)
            .map(|r| HausmanResult {
                statistic: r.statistic,
                df: r.df,
                p_value: r.p_value,
                diff: r.diff,
            })
            .map_err(to_py_err)
    }
}

impl PanelOls {
    fn build(&self) -> RsPanelOls {
        let mut model = RsPanelOls::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        model = model.within_df(self.within_df);
        if let Some(groups) = &self.cluster_groups {
            model = model.cluster(groups.clone());
        } else if self.cluster_entity {
            model = model.cluster_entity();
        } else if self.robust {
            model = model.robust();
        }
        model
    }
}

#[pyclass(module = "inferust")]
struct PanelReResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    t_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    covariance_matrix: Vec<Vec<f64>>,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    adj_r_squared: f64,
    #[pyo3(get)]
    ssr: f64,
    #[pyo3(get)]
    sigma2_e: f64,
    #[pyo3(get)]
    sigma2_u: f64,
    #[pyo3(get)]
    theta: Vec<f64>,
    #[pyo3(get)]
    entities: Vec<usize>,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    n_entities: usize,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
}

fn panel_re_result_from_rust(r: ::inferust::panel::PanelReResult) -> PanelReResult {
    PanelReResult {
        coefficients: r.coefficients,
        std_errors: r.std_errors,
        t_statistics: r.t_statistics,
        p_values: r.p_values,
        covariance_matrix: r.covariance_matrix,
        r_squared: r.r_squared,
        adj_r_squared: r.adj_r_squared,
        ssr: r.ssr,
        sigma2_e: r.sigma2_e,
        sigma2_u: r.sigma2_u,
        theta: r.theta,
        entities: r.entities,
        n: r.n,
        n_entities: r.n_entities,
        k: r.k,
        feature_names: r.feature_names,
        fitted_values: r.fitted_values,
        residuals: r.residuals,
    }
}

#[pyclass(module = "inferust")]
struct HausmanResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    df: usize,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    diff: Vec<f64>,
}

fn ols_result_from_rust(result: ::inferust::regression::OlsResult) -> OlsResult {
    OlsResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        t_statistics: result.t_statistics.clone(),
        p_values: result.p_values.clone(),
        r_squared: result.r_squared,
        adj_r_squared: result.adj_r_squared,
        f_statistic: result.f_statistic,
        f_p_value: result.f_p_value,
        aic: result.aic,
        bic: result.bic,
        ssr: result.ssr,
        condition_number: result.condition_number,
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        feature_names: result.feature_names.clone(),
        covariance_matrix: result.covariance_matrix.clone(),
        summary_text: result.summary(),
        inner: result,
    }
}

fn poisson_result_from_rust(result: ::inferust::glm::PoissonResult) -> PoissonResult {
    PoissonResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_values: result.fitted_values.clone(),
        log_likelihood: result.log_likelihood,
        pseudo_r_squared: result.pseudo_r_squared,
        deviance: result.deviance,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn gamma_result_from_rust(result: ::inferust::glm::GammaResult) -> GammaResult {
    GammaResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_values: result.fitted_values.clone(),
        log_likelihood: result.log_likelihood,
        pseudo_r_squared: result.pseudo_r_squared,
        deviance: result.deviance,
        dispersion: result.dispersion,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn inverse_gaussian_result_from_rust(
    result: ::inferust::glm::InverseGaussianResult,
) -> InverseGaussianResult {
    InverseGaussianResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_values: result.fitted_values.clone(),
        log_likelihood: result.log_likelihood,
        pseudo_r_squared: result.pseudo_r_squared,
        deviance: result.deviance,
        dispersion: result.dispersion,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn probit_result_from_rust(result: ::inferust::discrete::ProbitResult) -> ProbitResult {
    ProbitResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_probabilities: result.fitted_probabilities.clone(),
        log_likelihood: result.log_likelihood,
        pseudo_r_squared: result.pseudo_r_squared,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn negative_binomial_result_from_rust(
    result: ::inferust::discrete::NegativeBinomialResult,
) -> NegativeBinomialResult {
    NegativeBinomialResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_values: result.fitted_values.clone(),
        alpha: result.alpha,
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
    }
}

fn multinomial_result_from_rust(
    result: ::inferust::discrete::MultinomialLogitResult,
) -> MultinomialLogitResult {
    MultinomialLogitResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn ordered_logit_result_from_rust(
    result: ::inferust::discrete::OrderedLogitResult,
) -> OrderedLogitResult {
    OrderedLogitResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        cutpoints: result.cutpoints.clone(),
        cutpoint_std_errors: result.cutpoint_std_errors.clone(),
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

fn zip_result_from_rust(
    result: ::inferust::discrete::ZeroInflatedPoissonResult,
) -> ZeroInflatedPoissonResult {
    ZeroInflatedPoissonResult {
        count_coefficients: result.count_coefficients.clone(),
        count_std_errors: result.count_std_errors.clone(),
        inflation_coefficients: result.inflation_coefficients.clone(),
        inflation_std_errors: result.inflation_std_errors.clone(),
        fitted_means: result.fitted_means.clone(),
        zero_probabilities: result.zero_probabilities.clone(),
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
    }
}

fn mixed_linear_result_from_rust(
    result: ::inferust::mixed::MixedLinearResult,
) -> MixedLinearResult {
    MixedLinearResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        t_statistics: result.t_statistics.clone(),
        p_values: result.p_values.clone(),
        feature_names: result.feature_names.clone(),
        random_intercepts: result.random_intercepts.clone(),
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        var_random: result.variance_components.var_random,
        var_residual: result.variance_components.var_residual,
        icc: result.variance_components.icc,
        group_count: result.group_count,
        reml_loglik: result.reml_loglik,
    }
}

fn robust_linear_result_from_rust(
    py: Python<'_>,
    result: ::inferust::robust::RobustLinearResult,
) -> PyResult<RobustLinearResult> {
    Ok(RobustLinearResult {
        fit: Py::new(py, ols_result_from_rust(result.fit))?,
        weights: result.weights,
        iterations: result.iterations,
        robust_std_errors: result.robust_std_errors,
        robust_t_statistics: result.robust_t_statistics,
        robust_p_values: result.robust_p_values,
    })
}

fn quantile_result_from_rust(
    result: ::inferust::regression::quantile::QuantileRegressionResult,
) -> QuantileRegressionResult {
    QuantileRegressionResult {
        quantile: result.quantile,
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        objective: result.objective,
        pseudo_r1: result.pseudo_r1,
        sparsity: result.sparsity,
        n: result.n,
        df_resid: result.df_resid,
        iterations: result.iterations,
        converged: result.converged,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

/// Result of fitting a [`QuantileRegression`] model.
#[pyclass(module = "inferust")]
struct QuantileRegressionResult {
    #[pyo3(get)]
    quantile: f64,
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    z_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    objective: f64,
    #[pyo3(get)]
    pseudo_r1: f64,
    #[pyo3(get)]
    sparsity: f64,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    df_resid: usize,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::regression::quantile::QuantileRegressionResult,
}

#[pymethods]
impl QuantileRegressionResult {
    /// Predict conditional quantiles for new predictor rows.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }

    /// Two-sided confidence intervals for coefficients.
    fn confidence_intervals(&self, alpha: f64) -> PyResult<Vec<(f64, f64)>> {
        self.inner.confidence_intervals(alpha).map_err(to_py_err)
    }
}

/// Linear quantile regression (IRLS). `quantile=0.5` gives median regression,
/// comparable to `statsmodels.formula.api.quantreg(...).fit(q=0.5)`.
///
/// >>> import inferust
/// >>> model = inferust.QuantileRegression(0.5)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct QuantileRegression {
    quantile: f64,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl QuantileRegression {
    #[new]
    #[pyo3(signature = (quantile=0.5, feature_names=None))]
    fn new(quantile: f64, feature_names: Option<Vec<String>>) -> Self {
        QuantileRegression {
            quantile,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<QuantileRegressionResult> {
        let mut model = ::inferust::regression::quantile::QuantileRegression::new(self.quantile);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(quantile_result_from_rust(result))
    }
}

fn glm_result_to_py(py: Python<'_>, result: RsGlmResult) -> PyResult<PyObject> {
    match result {
        RsGlmResult::Gaussian(r) => Ok(Py::new(py, ols_result_from_rust(r))?.into_any()),
        RsGlmResult::Binomial(r) => Ok(Py::new(py, logistic_result_from_rust(r))?.into_any()),
        RsGlmResult::Poisson(r) => Ok(Py::new(py, poisson_result_from_rust(r))?.into_any()),
        RsGlmResult::Gamma(r) => Ok(Py::new(py, gamma_result_from_rust(r))?.into_any()),
        RsGlmResult::InverseGaussian(r) => {
            Ok(Py::new(py, inverse_gaussian_result_from_rust(r))?.into_any())
        }
    }
}

/// Prediction from a [`OlsFormulaFit`], [`LogisticFormulaFit`], or
/// [`GlmFormulaFit`]: a conditional mean, and (when the model supplies one)
/// its standard error and interval bounds.
#[pyclass(module = "inferust")]
struct Prediction {
    #[pyo3(get)]
    mean: Vec<f64>,
    #[pyo3(get)]
    se: Option<Vec<f64>>,
    #[pyo3(get)]
    lower: Option<Vec<f64>>,
    #[pyo3(get)]
    upper: Option<Vec<f64>>,
}

fn prediction_from_rust(p: ::inferust::post_estimation::Prediction) -> Prediction {
    Prediction {
        mean: p.mean,
        se: p.se,
        lower: p.lower,
        upper: p.upper,
    }
}

/// An OLS fit that remembers the formula's categorical schema (`C()` level
/// order), returned by [`DataFrame::fit_ols`]. Unlike `DataFrame.ols()`,
/// `.predict()` here accepts a fresh `DataFrame` of predictor-only rows —
/// including raw string categorical columns — and encodes them exactly as
/// the training data was encoded.
#[pyclass(module = "inferust")]
struct OlsFormulaFit {
    inner: ::inferust::data::FormulaFit<::inferust::regression::OlsResult>,
}

#[pymethods]
impl OlsFormulaFit {
    #[getter]
    fn result(&self) -> OlsResult {
        ols_result_from_rust(self.inner.result.clone())
    }

    fn predict(&self, frame: &DataFrame) -> PyResult<Prediction> {
        self.inner
            .predict(&frame.inner)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }

    fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> PyResult<Prediction> {
        self.inner
            .predict_interval(&frame.inner, alpha)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }
}

/// A logistic-regression fit that remembers the formula's categorical
/// schema. See [`OlsFormulaFit`].
#[pyclass(module = "inferust")]
struct LogisticFormulaFit {
    inner: ::inferust::data::FormulaFit<::inferust::glm::LogisticResult>,
}

#[pymethods]
impl LogisticFormulaFit {
    #[getter]
    fn result(&self) -> LogisticResult {
        logistic_result_from_rust(self.inner.result.clone())
    }

    fn predict(&self, frame: &DataFrame) -> PyResult<Prediction> {
        self.inner
            .predict(&frame.inner)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }

    fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> PyResult<Prediction> {
        self.inner
            .predict_interval(&frame.inner, alpha)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }
}

/// A probit-regression fit that remembers the formula's categorical
/// schema. See [`OlsFormulaFit`].
#[pyclass(module = "inferust")]
struct ProbitFormulaFit {
    inner: ::inferust::data::FormulaFit<::inferust::discrete::ProbitResult>,
}

#[pymethods]
impl ProbitFormulaFit {
    #[getter]
    fn result(&self) -> ProbitResult {
        probit_result_from_rust(self.inner.result.clone())
    }

    fn predict(&self, frame: &DataFrame) -> PyResult<Prediction> {
        self.inner
            .predict(&frame.inner)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }

    fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> PyResult<Prediction> {
        self.inner
            .predict_interval(&frame.inner, alpha)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }
}

/// An NB2 negative-binomial-regression fit that remembers the formula's
/// categorical schema. See [`OlsFormulaFit`].
#[pyclass(module = "inferust")]
struct NegativeBinomialFormulaFit {
    inner: ::inferust::data::FormulaFit<::inferust::discrete::NegativeBinomialResult>,
}

#[pymethods]
impl NegativeBinomialFormulaFit {
    #[getter]
    fn result(&self) -> NegativeBinomialResult {
        negative_binomial_result_from_rust(self.inner.result.clone())
    }

    fn predict(&self, frame: &DataFrame) -> PyResult<Prediction> {
        self.inner
            .predict(&frame.inner)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }

    fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> PyResult<Prediction> {
        self.inner
            .predict_interval(&frame.inner, alpha)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }
}

/// A GLM fit that remembers the formula's categorical schema. See
/// [`OlsFormulaFit`]; `result` is whichever family-specific result type
/// `DataFrame.glm()` would have returned (e.g. `GammaResult` for
/// `family="gamma"`).
#[pyclass(module = "inferust")]
struct GlmFormulaFit {
    #[pyo3(get)]
    result: PyObject,
    inner: ::inferust::data::FormulaFit<RsGlmResult>,
}

#[pymethods]
impl GlmFormulaFit {
    fn predict(&self, frame: &DataFrame) -> PyResult<Prediction> {
        self.inner
            .predict(&frame.inner)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }

    fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> PyResult<Prediction> {
        self.inner
            .predict_interval(&frame.inner, alpha)
            .map(prediction_from_rust)
            .map_err(to_py_err)
    }
}

/// Minimal named-column data frame for R-style formula fitting.
///
/// Formula syntax: `"y ~ x1 + x2"` (main effects), `"y ~ x1 + x2 - 1"` (no
/// intercept), `"y ~ C(group) + x1"` (inline one-hot encoding), `"y ~ x1:x2"`
/// (interaction), `"y ~ x1 * x2"` (main effects + interaction), and
/// `"y ~ log(x) + sqrt(z)"` (numeric transforms).
///
/// >>> import inferust
/// >>> df = inferust.DataFrame()
/// >>> df.add_column("y", y)
/// >>> df.add_column("x1", x1)
/// >>> result = df.ols("y ~ x1")
/// >>> result = df.glm("y ~ x1", family="poisson")
#[pyclass(module = "inferust")]
struct DataFrame {
    inner: RsDataFrame,
}

#[pymethods]
impl DataFrame {
    #[new]
    fn new() -> Self {
        DataFrame {
            inner: RsDataFrame::new(),
        }
    }

    /// Add a numeric column. All columns must have the same length.
    fn add_column(&mut self, name: String, values: Vec<f64>) -> PyResult<()> {
        self.inner.add_column(name, values).map_err(to_py_err)
    }

    /// Add a string/categorical column. Use `C(name)` in a formula to
    /// one-hot encode it (treatment coding, smallest level as reference).
    fn add_categorical_column(&mut self, name: String, values: Vec<String>) -> PyResult<()> {
        self.inner
            .add_categorical_column(name, values)
            .map_err(to_py_err)
    }

    fn ols(&self, formula: &str) -> PyResult<OlsResult> {
        let result = self.inner.ols(formula).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    /// Fit OLS and retain the formula's categorical schema, so `.predict()`
    /// on new rows encodes them exactly as training data was encoded (same
    /// `C()` level order), rather than requiring the caller to one-hot
    /// encode new data by hand.
    fn fit_ols(&self, formula: &str) -> PyResult<OlsFormulaFit> {
        let fit = self.inner.fit_ols(formula).map_err(to_py_err)?;
        Ok(OlsFormulaFit { inner: fit })
    }

    /// Fit binary logistic regression and retain the formula's categorical
    /// schema for safe out-of-sample `.predict()`. See [`DataFrame::fit_ols`].
    fn fit_logistic(&self, formula: &str) -> PyResult<LogisticFormulaFit> {
        let fit = self.inner.fit_logistic(formula).map_err(to_py_err)?;
        Ok(LogisticFormulaFit { inner: fit })
    }

    /// Fit binary probit regression and retain the formula's categorical
    /// schema for safe out-of-sample `.predict()`. See [`DataFrame::fit_ols`].
    fn fit_probit(&self, formula: &str) -> PyResult<ProbitFormulaFit> {
        let fit = self.inner.fit_probit(formula).map_err(to_py_err)?;
        Ok(ProbitFormulaFit { inner: fit })
    }

    /// Fit NB2 negative binomial regression and retain the formula's
    /// categorical schema for safe out-of-sample `.predict()`. See
    /// [`DataFrame::fit_ols`].
    fn fit_negative_binomial(&self, formula: &str) -> PyResult<NegativeBinomialFormulaFit> {
        let fit = self
            .inner
            .fit_negative_binomial(formula)
            .map_err(to_py_err)?;
        Ok(NegativeBinomialFormulaFit { inner: fit })
    }

    /// Fit a GLM and retain the formula's categorical schema for safe
    /// out-of-sample `.predict()`. See [`DataFrame::fit_ols`]; `family` takes
    /// the same values as [`DataFrame::glm`].
    fn fit_glm(&self, py: Python<'_>, formula: &str, family: &str) -> PyResult<GlmFormulaFit> {
        let family = match family.to_lowercase().as_str() {
            "gaussian" => RsGlmFamily::Gaussian,
            "binomial" => RsGlmFamily::Binomial,
            "poisson" => RsGlmFamily::Poisson,
            "gamma" => RsGlmFamily::Gamma,
            "inverse_gaussian" => RsGlmFamily::InverseGaussian,
            other => {
                return Err(to_py_err(format!(
                    "unknown GLM family '{other}', expected 'gaussian', 'binomial', 'poisson', 'gamma', or 'inverse_gaussian'"
                )))
            }
        };
        let fit = self.inner.fit_glm(formula, family).map_err(to_py_err)?;
        let result = glm_result_to_py(py, fit.result.clone())?;
        Ok(GlmFormulaFit { result, inner: fit })
    }

    /// Fit a GLM: `family` is one of `"gaussian"`, `"binomial"`, `"poisson"`,
    /// `"gamma"`, or `"inverse_gaussian"`. The return type varies with the
    /// family (e.g. `LogisticResult` for `"binomial"`).
    fn glm(&self, py: Python<'_>, formula: &str, family: &str) -> PyResult<PyObject> {
        let family = match family.to_lowercase().as_str() {
            "gaussian" => RsGlmFamily::Gaussian,
            "binomial" => RsGlmFamily::Binomial,
            "poisson" => RsGlmFamily::Poisson,
            "gamma" => RsGlmFamily::Gamma,
            "inverse_gaussian" => RsGlmFamily::InverseGaussian,
            other => {
                return Err(to_py_err(format!(
                    "unknown GLM family '{other}', expected 'gaussian', 'binomial', 'poisson', 'gamma', or 'inverse_gaussian'"
                )))
            }
        };
        let result = self.inner.glm(formula, family).map_err(to_py_err)?;
        glm_result_to_py(py, result)
    }

    /// Row count.
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    /// Read back a numeric column.
    fn column(&self, name: &str) -> PyResult<Vec<f64>> {
        self.inner
            .column(name)
            .map(|c| c.to_vec())
            .map_err(to_py_err)
    }

    /// Read back a categorical column.
    fn categorical_column(&self, name: &str) -> PyResult<Vec<String>> {
        self.inner
            .categorical_column(name)
            .map(|c| c.to_vec())
            .map_err(to_py_err)
    }

    /// Return a copy of this DataFrame with rows containing any NaN dropped.
    fn drop_missing(&self) -> PyResult<DataFrame> {
        self.inner
            .drop_missing()
            .map(|inner| DataFrame { inner })
            .map_err(to_py_err)
    }

    /// Fit WLS from a formula and a named weight column.
    fn wls(&self, formula: &str, weights: &str) -> PyResult<OlsResult> {
        let result = self.inner.wls(formula, weights).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    /// Fit quantile regression from a formula. `quantile=0.5` gives median regression.
    fn quantile(&self, formula: &str, quantile: f64) -> PyResult<QuantileRegressionResult> {
        let result = self.inner.quantile(formula, quantile).map_err(to_py_err)?;
        Ok(quantile_result_from_rust(result))
    }

    /// Fit binary logistic regression from a formula.
    fn logistic(&self, formula: &str) -> PyResult<LogisticResult> {
        let result = self.inner.logistic(formula).map_err(to_py_err)?;
        Ok(logistic_result_from_rust(result))
    }

    /// Fit Poisson regression from a formula. An `offset(col)` term in the
    /// formula is applied as a fixed offset (equivalent to `exposure`).
    fn poisson(&self, formula: &str) -> PyResult<PoissonResult> {
        let result = self.inner.poisson(formula).map_err(to_py_err)?;
        Ok(poisson_result_from_rust(result))
    }

    /// Fit binary probit regression from a formula.
    fn probit(&self, formula: &str) -> PyResult<ProbitResult> {
        let result = self.inner.probit(formula).map_err(to_py_err)?;
        Ok(probit_result_from_rust(result))
    }

    /// Fit NB2 negative binomial regression from a formula.
    fn negative_binomial(&self, formula: &str) -> PyResult<NegativeBinomialResult> {
        let result = self.inner.negative_binomial(formula).map_err(to_py_err)?;
        Ok(negative_binomial_result_from_rust(result))
    }

    /// Fit multinomial logit regression from a formula. The response column
    /// must contain integer class labels (0, 1, 2, ...).
    fn multinomial(&self, formula: &str) -> PyResult<MultinomialLogitResult> {
        let result = self.inner.multinomial(formula).map_err(to_py_err)?;
        Ok(multinomial_result_from_rust(result))
    }

    /// Fit proportional-odds ordered logit regression from a formula.
    fn ordered_logit(&self, formula: &str) -> PyResult<OrderedLogitResult> {
        let result = self.inner.ordered_logit(formula).map_err(to_py_err)?;
        Ok(ordered_logit_result_from_rust(result))
    }

    /// Fit a zero-inflated Poisson model from a formula (same predictors for
    /// the count and inflation components).
    fn zip(&self, formula: &str) -> PyResult<ZeroInflatedPoissonResult> {
        let result = self.inner.zip(formula).map_err(to_py_err)?;
        Ok(zip_result_from_rust(result))
    }

    /// Fit Gamma regression from a formula.
    fn gamma(&self, formula: &str) -> PyResult<GammaResult> {
        let result = self.inner.gamma(formula).map_err(to_py_err)?;
        Ok(gamma_result_from_rust(result))
    }

    /// Fit inverse-Gaussian regression from a formula.
    fn inverse_gaussian(&self, formula: &str) -> PyResult<InverseGaussianResult> {
        let result = self.inner.inverse_gaussian(formula).map_err(to_py_err)?;
        Ok(inverse_gaussian_result_from_rust(result))
    }

    /// Fit Huber robust linear regression from a formula.
    fn robust(&self, py: Python<'_>, formula: &str) -> PyResult<RobustLinearResult> {
        let result = self.inner.robust(formula).map_err(to_py_err)?;
        robust_linear_result_from_rust(py, result)
    }

    /// Fit entity fixed-effects panel OLS from a formula and an entity column.
    fn panel_fe(&self, formula: &str, entity: &str) -> PyResult<OlsResult> {
        let result = self.inner.panel_fe(formula, entity).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    /// Fit time fixed-effects panel OLS from a formula and a time column.
    fn panel_time_fe(&self, formula: &str, time: &str) -> PyResult<OlsResult> {
        let result = self.inner.panel_time_fe(formula, time).map_err(to_py_err)?;
        Ok(ols_result_from_rust(result))
    }

    /// Fit random-effects (Swamy-Arora) panel GLS from a formula and an entity column.
    fn panel_re(&self, formula: &str, entity: &str) -> PyResult<PanelReResult> {
        let result = self.inner.panel_re(formula, entity).map_err(to_py_err)?;
        Ok(panel_re_result_from_rust(result))
    }

    /// Fit a random-intercept mixed model from a formula and a group column.
    fn mixed(&self, formula: &str, group: &str) -> PyResult<MixedLinearResult> {
        let result = self.inner.mixed(formula, group).map_err(to_py_err)?;
        Ok(mixed_linear_result_from_rust(result))
    }
}

/// Result of fitting a [`Sarima`] model.
#[pyclass(module = "inferust")]
struct SarimaResult {
    #[pyo3(get)]
    ar_coefficients: Vec<f64>,
    #[pyo3(get)]
    ma_coefficients: Vec<f64>,
    #[pyo3(get)]
    seasonal_ar: Vec<f64>,
    #[pyo3(get)]
    seasonal_ma: Vec<f64>,
    #[pyo3(get)]
    intercept: f64,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    sigma2: f64,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    n: usize,
    inner: ::inferust::time_series::SarimaResult,
}

#[pymethods]
impl SarimaResult {
    /// Forecast `steps` observations ahead on the original (un-differenced) scale.
    fn forecast(&self, history: Vec<f64>, steps: usize) -> PyResult<Vec<f64>> {
        self.inner.forecast(&history, steps).map_err(to_py_err)
    }

    /// Forecast with standard errors and `1 - alpha` confidence intervals on
    /// the original scale.
    fn forecast_with_ci(
        &self,
        history: Vec<f64>,
        steps: usize,
        alpha: f64,
    ) -> PyResult<ForecastResult> {
        self.inner
            .forecast_with_ci(&history, steps, alpha)
            .map(forecast_result_from_rust)
            .map_err(to_py_err)
    }
}

fn sarima_result_from_rust(result: ::inferust::time_series::SarimaResult) -> SarimaResult {
    SarimaResult {
        ar_coefficients: result.ar_coefficients.clone(),
        ma_coefficients: result.ma_coefficients.clone(),
        seasonal_ar: result.seasonal_ar.clone(),
        seasonal_ma: result.seasonal_ma.clone(),
        intercept: result.intercept,
        residuals: result.residuals.clone(),
        fitted_values: result.fitted_values.clone(),
        sigma2: result.sigma2,
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
        n: result.n,
        inner: result,
    }
}

/// SARIMA(p, d, q)(P, D, Q, s) model.
///
/// >>> import inferust
/// >>> model = inferust.Sarima(p=1, d=0, q=1, ps=1, ds=0, qs=0, s=12)
/// >>> result = model.fit(y)
/// >>> result.forecast(y, steps=6)
#[pyclass(module = "inferust")]
struct Sarima {
    p: usize,
    d: usize,
    q: usize,
    ps: usize,
    ds: usize,
    qs: usize,
    s: usize,
    exact_mle: bool,
    max_iter: Option<usize>,
}

#[pymethods]
impl Sarima {
    #[new]
    #[pyo3(signature = (p, d, q, ps, ds, qs, s, exact_mle=false, max_iter=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        p: usize,
        d: usize,
        q: usize,
        ps: usize,
        ds: usize,
        qs: usize,
        s: usize,
        exact_mle: bool,
        max_iter: Option<usize>,
    ) -> Self {
        Sarima {
            p,
            d,
            q,
            ps,
            ds,
            qs,
            s,
            exact_mle,
            max_iter,
        }
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<SarimaResult> {
        let mut model = RsSarima::new(self.p, self.d, self.q, self.ps, self.ds, self.qs, self.s);
        if self.exact_mle {
            model = model.exact_mle();
        }
        if let Some(n) = self.max_iter {
            model = model.max_iter(n);
        }
        let result = model.fit(&y).map_err(to_py_err)?;
        Ok(sarima_result_from_rust(result))
    }
}

/// Result of fitting a [`Sarimax`] model.
#[pyclass(module = "inferust")]
struct SarimaxResult {
    #[pyo3(get)]
    exog_coefficients: Vec<f64>,
    #[pyo3(get)]
    exog_names: Vec<String>,
    #[pyo3(get)]
    sarima: Py<SarimaResult>,
}

/// SARIMAX(p, d, q)(P, D, Q, s) model with exogenous regressors.
///
/// >>> import inferust
/// >>> model = inferust.Sarimax(p=1, d=0, q=0, ps=0, ds=1, qs=0, s=12)
/// >>> result = model.fit(y, x)
/// >>> result.sarima.forecast(y, steps=6)
#[pyclass(module = "inferust")]
struct Sarimax {
    p: usize,
    d: usize,
    q: usize,
    ps: usize,
    ds: usize,
    qs: usize,
    s: usize,
    exact_mle: bool,
    max_iter: Option<usize>,
}

#[pymethods]
impl Sarimax {
    #[new]
    #[pyo3(signature = (p, d, q, ps, ds, qs, s, exact_mle=false, max_iter=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        p: usize,
        d: usize,
        q: usize,
        ps: usize,
        ds: usize,
        qs: usize,
        s: usize,
        exact_mle: bool,
        max_iter: Option<usize>,
    ) -> Self {
        Sarimax {
            p,
            d,
            q,
            ps,
            ds,
            qs,
            s,
            exact_mle,
            max_iter,
        }
    }

    fn fit(&self, py: Python<'_>, y: Vec<f64>, x: Vec<Vec<f64>>) -> PyResult<SarimaxResult> {
        let mut model = RsSarimax::new(self.p, self.d, self.q, self.ps, self.ds, self.qs, self.s);
        if self.exact_mle {
            model = model.exact_mle();
        }
        if let Some(n) = self.max_iter {
            model = model.max_iter(n);
        }
        let result = model.fit(&y, &x).map_err(to_py_err)?;
        Ok(SarimaxResult {
            exog_coefficients: result.exog_coefficients.clone(),
            exog_names: result.exog_names.clone(),
            sarima: Py::new(py, sarima_result_from_rust(result.sarima))?,
        })
    }
}

/// Result of fitting a [`Vecm`] model.
#[pyclass(module = "inferust")]
struct VecmResult {
    #[pyo3(get)]
    eigenvalues: Vec<f64>,
    #[pyo3(get)]
    beta: Vec<Vec<f64>>,
    #[pyo3(get)]
    alpha: Vec<Vec<f64>>,
    #[pyo3(get)]
    gamma: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    trace_statistics: Vec<f64>,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    rank: usize,
    #[pyo3(get)]
    n: usize,
}

/// VECM (Vector Error Correction Model, Johansen reduced-rank regression).
///
/// >>> import inferust
/// >>> model = inferust.Vecm(lags=1, rank=1)
/// >>> result = model.fit([y1, y2])
#[pyclass(module = "inferust")]
struct Vecm {
    lags: usize,
    rank: usize,
}

#[pymethods]
impl Vecm {
    #[new]
    fn new(lags: usize, rank: usize) -> Self {
        Vecm { lags, rank }
    }

    fn fit(&self, series: Vec<Vec<f64>>) -> PyResult<VecmResult> {
        let result = RsVecm::new(self.lags, self.rank)
            .fit(&series)
            .map_err(to_py_err)?;
        Ok(VecmResult {
            eigenvalues: result.eigenvalues.clone(),
            beta: result.beta.clone(),
            alpha: result.alpha.clone(),
            gamma: result.gamma.clone(),
            trace_statistics: result.trace_statistics.clone(),
            k: result.k,
            rank: result.rank,
            n: result.n,
        })
    }
}

/// Result of fitting a [`Varmax`] model.
#[pyclass(module = "inferust")]
struct VarmaxResult {
    #[pyo3(get)]
    coefficients: Vec<Vec<f64>>,
    #[pyo3(get)]
    ma_coefficients: Vec<Vec<Vec<f64>>>,
    #[pyo3(get)]
    sigma: Vec<Vec<f64>>,
    #[pyo3(get)]
    residuals: Vec<Vec<f64>>,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    k_x: usize,
    #[pyo3(get)]
    lags: usize,
    #[pyo3(get)]
    ma_lags: usize,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    inner: ::inferust::time_series::VarmaxResult,
}

#[pymethods]
impl VarmaxResult {
    /// Forecast ahead given endogenous history and future exogenous values
    /// (one row of `exog_future` per forecast step).
    fn forecast(
        &self,
        history: Vec<Vec<f64>>,
        exog_future: Vec<Vec<f64>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        self.inner
            .forecast(&history, &exog_future)
            .map_err(to_py_err)
    }

    /// Forecast with standard errors and `1 - alpha` confidence intervals.
    /// Returns one [`ForecastResult`] per variable. Only supported for a
    /// model fit without `.with_ma(q)`; raises on an exact-MLE VARMA fit.
    fn forecast_with_ci(
        &self,
        history: Vec<Vec<f64>>,
        exog_future: Vec<Vec<f64>>,
        alpha: f64,
    ) -> PyResult<Vec<ForecastResult>> {
        self.inner
            .forecast_with_ci(&history, &exog_future, alpha)
            .map(|results| results.into_iter().map(forecast_result_from_rust).collect())
            .map_err(to_py_err)
    }
}

/// VARMAX(p, q) model: vector ARMA with exogenous regressors.
///
/// >>> import inferust
/// >>> model = inferust.Varmax(lags=1)
/// >>> result = model.fit([y1, y2], exog)
/// >>> result.forecast([y1, y2], exog_future)
#[pyclass(module = "inferust")]
struct Varmax {
    lags: usize,
    ma_lags: usize,
}

#[pymethods]
impl Varmax {
    #[new]
    #[pyo3(signature = (lags, ma_lags=0))]
    fn new(lags: usize, ma_lags: usize) -> Self {
        Varmax { lags, ma_lags }
    }

    fn fit(&self, series: Vec<Vec<f64>>, exog: Vec<Vec<f64>>) -> PyResult<VarmaxResult> {
        let mut model = RsVarmax::new(self.lags);
        if self.ma_lags > 0 {
            model = model.with_ma(self.ma_lags);
        }
        let result = model.fit(&series, &exog).map_err(to_py_err)?;
        Ok(VarmaxResult {
            coefficients: result.coefficients.clone(),
            ma_coefficients: result.ma_coefficients.clone(),
            sigma: result.sigma.clone(),
            residuals: result.residuals.clone(),
            k: result.k,
            k_x: result.k_x,
            lags: result.lags,
            ma_lags: result.ma_lags,
            n: result.n,
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Time series diagnostics: ACF/PACF, Ljung-Box, ADF, KPSS, Granger, Engle-Granger
// ═══════════════════════════════════════════════════════════════════════

/// Sample autocorrelation function for lags 0 to `max_lag` (element 0 is always 1.0).
#[pyfunction]
fn acf(series: Vec<f64>, max_lag: usize) -> PyResult<Vec<f64>> {
    ::inferust::time_series::acf(&series, max_lag).map_err(to_py_err)
}

/// Sample partial autocorrelation function for lags 0 to `max_lag`.
///
/// `method` is one of `"ols"`, `"durbin_levinson"`, or `"yule_walker"`
/// (default; matches statsmodels `method="ywm"`).
#[pyfunction]
#[pyo3(signature = (series, max_lag, method="yule_walker"))]
fn pacf(series: Vec<f64>, max_lag: usize, method: &str) -> PyResult<Vec<f64>> {
    let method = match method.to_lowercase().as_str() {
        "ols" => ::inferust::time_series::PacfMethod::Ols,
        "durbin_levinson" => ::inferust::time_series::PacfMethod::DurbinLevinson,
        "yule_walker" => ::inferust::time_series::PacfMethod::YuleWalker,
        other => {
            return Err(to_py_err(format!(
                "unknown PACF method '{other}', expected 'ols', 'durbin_levinson', or 'yule_walker'"
            )))
        }
    };
    ::inferust::time_series::pacf_with_method(&series, max_lag, method).map_err(to_py_err)
}

/// Result of a single-lag Ljung-Box test.
#[pyclass(module = "inferust")]
struct LjungBoxResult {
    #[pyo3(get)]
    lag: usize,
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
}

/// Ljung-Box test for autocorrelation at each lag from 1 to `max_lag`.
#[pyfunction]
fn ljung_box(series: Vec<f64>, max_lag: usize) -> PyResult<Vec<LjungBoxResult>> {
    ::inferust::time_series::ljung_box(&series, max_lag)
        .map(|rs| {
            rs.into_iter()
                .map(|r| LjungBoxResult {
                    lag: r.lag,
                    statistic: r.statistic,
                    p_value: r.p_value,
                })
                .collect()
        })
        .map_err(to_py_err)
}

/// Result of an Augmented Dickey-Fuller unit root test.
#[pyclass(module = "inferust")]
struct AdfResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    lags: usize,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    critical_values: (f64, f64, f64),
}

/// Augmented Dickey-Fuller unit root test. H0: the series has a unit root.
/// `lags = 0` gives the simple Dickey-Fuller test.
#[pyfunction]
fn adf_test(y: Vec<f64>, lags: usize) -> PyResult<AdfResult> {
    ::inferust::time_series::adf_test(&y, lags)
        .map(|r| AdfResult {
            statistic: r.statistic,
            p_value: r.p_value,
            lags: r.lags,
            n: r.n,
            critical_values: (
                r.critical_values[0],
                r.critical_values[1],
                r.critical_values[2],
            ),
        })
        .map_err(to_py_err)
}

/// Result of a KPSS stationarity test.
#[pyclass(module = "inferust")]
struct KpssResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    lags: usize,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    critical_values: (f64, f64, f64),
    #[pyo3(get)]
    trend: bool,
}

/// KPSS stationarity test. H0: the series is stationary. Set `trend=True`
/// for the trend-stationarity variant.
#[pyfunction]
#[pyo3(signature = (y, lags, trend=false))]
fn kpss_test(y: Vec<f64>, lags: usize, trend: bool) -> PyResult<KpssResult> {
    ::inferust::time_series::kpss_test(&y, lags, trend)
        .map(|r| KpssResult {
            statistic: r.statistic,
            lags: r.lags,
            n: r.n,
            critical_values: (
                r.critical_values[0],
                r.critical_values[1],
                r.critical_values[2],
            ),
            trend: r.trend,
        })
        .map_err(to_py_err)
}

/// Result of a Granger causality test.
#[pyclass(module = "inferust")]
struct GrangerCausalityResult {
    #[pyo3(get)]
    lag: usize,
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    ssr_restricted: f64,
    #[pyo3(get)]
    ssr_unrestricted: f64,
    #[pyo3(get)]
    df_num: usize,
    #[pyo3(get)]
    df_den: usize,
}

/// Granger causality test: does `x` Granger-cause `y` at `lag` lags?
#[pyfunction]
fn granger_causality(y: Vec<f64>, x: Vec<f64>, lag: usize) -> PyResult<GrangerCausalityResult> {
    ::inferust::time_series::granger_causality(&y, &x, lag)
        .map(|r| GrangerCausalityResult {
            lag: r.lag,
            f_statistic: r.f_statistic,
            p_value: r.p_value,
            ssr_restricted: r.ssr_restricted,
            ssr_unrestricted: r.ssr_unrestricted,
            df_num: r.df_num,
            df_den: r.df_den,
        })
        .map_err(to_py_err)
}

/// Result of an Engle-Granger two-step cointegration test.
#[pyclass(module = "inferust")]
struct EngleGrangerResult {
    #[pyo3(get)]
    stage1_coefficients: Vec<f64>,
    #[pyo3(get)]
    stage1_residuals: Vec<f64>,
    #[pyo3(get)]
    adf_statistic: f64,
    #[pyo3(get)]
    adf_lags: usize,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    critical_values: (f64, f64, f64),
}

/// Engle-Granger two-step cointegration test for a single regressor.
/// `lags` controls the augmentation lags in the second-stage ADF regression
/// on the residuals (`0` for a plain Dickey-Fuller specification).
#[pyfunction]
fn engle_granger(y: Vec<f64>, x: Vec<f64>, lags: usize) -> PyResult<EngleGrangerResult> {
    ::inferust::time_series::engle_granger(&y, &x, lags)
        .map(|r| EngleGrangerResult {
            stage1_coefficients: r.stage1_coefficients,
            stage1_residuals: r.stage1_residuals,
            adf_statistic: r.adf_statistic,
            adf_lags: r.adf_lags,
            p_value: r.p_value,
            critical_values: (
                r.critical_values[0],
                r.critical_values[1],
                r.critical_values[2],
            ),
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Hypothesis tests
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct TTestResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    df: f64,
    #[pyo3(get)]
    mean_diff: f64,
    #[pyo3(get)]
    conf_interval: (f64, f64),
    #[pyo3(get)]
    test_name: String,
}

fn ttest_result_from_rust(r: ::inferust::hypothesis::ttest::TTestResult) -> TTestResult {
    TTestResult {
        statistic: r.statistic,
        p_value: r.p_value,
        df: r.df,
        mean_diff: r.mean_diff,
        conf_interval: r.conf_interval,
        test_name: r.test_name,
    }
}

/// One-sample t-test: H0: mean(data) == mu.
#[pyfunction]
fn ttest_one_sample(data: Vec<f64>, mu: f64) -> PyResult<TTestResult> {
    ::inferust::hypothesis::ttest::one_sample(&data, mu)
        .map(ttest_result_from_rust)
        .map_err(to_py_err)
}

/// Two-sample (independent, Welch) t-test.
#[pyfunction]
fn ttest_two_sample(a: Vec<f64>, b: Vec<f64>) -> PyResult<TTestResult> {
    ::inferust::hypothesis::ttest::two_sample(&a, &b)
        .map(ttest_result_from_rust)
        .map_err(to_py_err)
}

/// Paired t-test.
#[pyfunction]
fn ttest_paired(before: Vec<f64>, after: Vec<f64>) -> PyResult<TTestResult> {
    ::inferust::hypothesis::ttest::paired(&before, &after)
        .map(ttest_result_from_rust)
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct ChiSqResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    df: f64,
}

fn chisq_result_from_rust(r: ::inferust::hypothesis::chisq::ChiSqResult) -> ChiSqResult {
    ChiSqResult {
        statistic: r.statistic,
        p_value: r.p_value,
        df: r.df,
    }
}

/// Chi-squared goodness-of-fit test. `expected=None` assumes a uniform distribution.
#[pyfunction]
#[pyo3(signature = (observed, expected=None))]
fn chisq_goodness_of_fit(observed: Vec<f64>, expected: Option<Vec<f64>>) -> PyResult<ChiSqResult> {
    ::inferust::hypothesis::chisq::goodness_of_fit(&observed, expected.as_deref())
        .map(chisq_result_from_rust)
        .map_err(to_py_err)
}

/// Chi-squared test of independence on a contingency table (list of rows).
#[pyfunction]
fn chisq_independence(table: Vec<Vec<f64>>) -> PyResult<ChiSqResult> {
    ::inferust::hypothesis::chisq::independence(&table)
        .map(chisq_result_from_rust)
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct MannWhitneyResult {
    #[pyo3(get)]
    u_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n1: usize,
    #[pyo3(get)]
    n2: usize,
}

/// Mann-Whitney U (Wilcoxon rank-sum) test.
#[pyfunction]
fn mann_whitney(a: Vec<f64>, b: Vec<f64>) -> PyResult<MannWhitneyResult> {
    ::inferust::hypothesis::nonparametric::mann_whitney(&a, &b)
        .map(|r| MannWhitneyResult {
            u_statistic: r.u_statistic,
            p_value: r.p_value,
            n1: r.n1,
            n2: r.n2,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct KruskalWallisResult {
    #[pyo3(get)]
    h_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    df: usize,
    #[pyo3(get)]
    group_sizes: Vec<usize>,
}

/// Kruskal-Wallis H test across groups.
#[pyfunction]
fn kruskal_wallis(groups: Vec<Vec<f64>>) -> PyResult<KruskalWallisResult> {
    let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
    ::inferust::hypothesis::nonparametric::kruskal_wallis(&refs)
        .map(|r| KruskalWallisResult {
            h_statistic: r.h_statistic,
            p_value: r.p_value,
            df: r.df,
            group_sizes: r.group_sizes,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct KsResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n: usize,
}

/// One-sample Kolmogorov-Smirnov test against N(mean, std). Estimates
/// mean/std from the data when omitted.
#[pyfunction]
#[pyo3(signature = (data, mean=None, std=None))]
fn ks_one_sample(data: Vec<f64>, mean: Option<f64>, std: Option<f64>) -> PyResult<KsResult> {
    ::inferust::hypothesis::nonparametric::ks_one_sample(&data, mean, std)
        .map(|r| KsResult {
            statistic: r.statistic,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

/// Two-sample Kolmogorov-Smirnov test.
#[pyfunction]
fn ks_two_sample(a: Vec<f64>, b: Vec<f64>) -> PyResult<KsResult> {
    ::inferust::hypothesis::nonparametric::ks_two_sample(&a, &b)
        .map(|r| KsResult {
            statistic: r.statistic,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct ShapiroWilkResult {
    #[pyo3(get)]
    w_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n: usize,
}

/// Shapiro-Wilk normality test (Royston approximation).
#[pyfunction]
fn shapiro_wilk(data: Vec<f64>) -> PyResult<ShapiroWilkResult> {
    ::inferust::hypothesis::nonparametric::shapiro_wilk(&data)
        .map(|r| ShapiroWilkResult {
            w_statistic: r.w_statistic,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct WilcoxonSignedRankResult {
    #[pyo3(get)]
    w_plus: f64,
    #[pyo3(get)]
    w_minus: f64,
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n: usize,
}

/// Wilcoxon signed-rank test on paired samples.
#[pyfunction]
fn wilcoxon_signed_rank(a: Vec<f64>, b: Vec<f64>) -> PyResult<WilcoxonSignedRankResult> {
    ::inferust::hypothesis::nonparametric::wilcoxon_signed_rank(&a, &b)
        .map(|r| WilcoxonSignedRankResult {
            w_plus: r.w_plus,
            w_minus: r.w_minus,
            statistic: r.statistic,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct SignTestResult {
    #[pyo3(get)]
    positives: usize,
    #[pyo3(get)]
    negatives: usize,
    #[pyo3(get)]
    zeros: usize,
    #[pyo3(get)]
    p_value: f64,
}

/// Paired sign test: H0: P(a > b) = 0.5.
#[pyfunction]
fn sign_test(a: Vec<f64>, b: Vec<f64>) -> PyResult<SignTestResult> {
    ::inferust::hypothesis::nonparametric::sign_test(&a, &b)
        .map(|r| SignTestResult {
            positives: r.positives,
            negatives: r.negatives,
            zeros: r.zeros,
            p_value: r.p_value,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct AndersonDarlingResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    adjusted: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n: usize,
}

/// Anderson-Darling normality test.
#[pyfunction]
fn anderson_darling(data: Vec<f64>) -> PyResult<AndersonDarlingResult> {
    ::inferust::hypothesis::nonparametric::anderson_darling(&data)
        .map(|r| AndersonDarlingResult {
            statistic: r.statistic,
            adjusted: r.adjusted,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct LillieforsResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    n: usize,
}

/// Lilliefors test of normality (KS with estimated mean/std).
#[pyfunction]
fn lilliefors(data: Vec<f64>) -> PyResult<LillieforsResult> {
    ::inferust::hypothesis::nonparametric::lilliefors(&data)
        .map(|r| LillieforsResult {
            statistic: r.statistic,
            p_value: r.p_value,
            n: r.n,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct AnovaResult {
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    df_between: f64,
    #[pyo3(get)]
    df_within: f64,
    #[pyo3(get)]
    ss_between: f64,
    #[pyo3(get)]
    ss_within: f64,
    #[pyo3(get)]
    ms_between: f64,
    #[pyo3(get)]
    ms_within: f64,
}

/// One-way ANOVA across groups.
#[pyfunction]
fn anova_one_way(groups: Vec<Vec<f64>>) -> PyResult<AnovaResult> {
    let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
    ::inferust::hypothesis::anova::one_way(&refs)
        .map(|r| AnovaResult {
            f_statistic: r.f_statistic,
            p_value: r.p_value,
            df_between: r.df_between,
            df_within: r.df_within,
            ss_between: r.ss_between,
            ss_within: r.ss_within,
            ms_between: r.ms_between,
            ms_within: r.ms_within,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
#[derive(Clone)]
struct TwoWayAnovaRow {
    #[pyo3(get)]
    source: String,
    #[pyo3(get)]
    df: f64,
    #[pyo3(get)]
    sum_sq: f64,
    #[pyo3(get)]
    mean_sq: f64,
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
}

#[pyclass(module = "inferust")]
struct TwoWayAnovaResult {
    #[pyo3(get)]
    rows: Vec<TwoWayAnovaRow>,
    #[pyo3(get)]
    residual_df: f64,
    #[pyo3(get)]
    residual_ss: f64,
    #[pyo3(get)]
    residual_ms: f64,
    #[pyo3(get)]
    ss_type: String,
}

/// Two-way (factorial) ANOVA with interaction. `ss_type` is `"1"` or `"2"`
/// (Type I / Type II sums of squares).
#[pyfunction]
#[pyo3(signature = (y, factor_a, factor_b, ss_type="2"))]
fn anova_two_way(
    y: Vec<f64>,
    factor_a: Vec<String>,
    factor_b: Vec<String>,
    ss_type: &str,
) -> PyResult<TwoWayAnovaResult> {
    let ss = match ss_type {
        "1" | "I" | "typeI" => ::inferust::hypothesis::anova::SsType::TypeI,
        "2" | "II" | "typeII" => ::inferust::hypothesis::anova::SsType::TypeII,
        other => {
            return Err(to_py_err(format!(
                "unknown ss_type '{other}', expected '1' or '2'"
            )))
        }
    };
    let a_refs: Vec<&str> = factor_a.iter().map(|s| s.as_str()).collect();
    let b_refs: Vec<&str> = factor_b.iter().map(|s| s.as_str()).collect();
    let result =
        ::inferust::hypothesis::anova::two_way(&y, &a_refs, &b_refs, ss).map_err(to_py_err)?;
    Ok(TwoWayAnovaResult {
        rows: result
            .rows
            .into_iter()
            .map(|r| TwoWayAnovaRow {
                source: r.source,
                df: r.df,
                sum_sq: r.sum_sq,
                mean_sq: r.mean_sq,
                f_statistic: r.f_statistic,
                p_value: r.p_value,
            })
            .collect(),
        residual_df: result.residual_df,
        residual_ss: result.residual_ss,
        residual_ms: result.residual_ms,
        ss_type: format!("{:?}", result.ss_type),
    })
}

#[pyclass(module = "inferust")]
struct MultiTestResult {
    #[pyo3(get)]
    reject: Vec<bool>,
    #[pyo3(get)]
    p_values_corrected: Vec<f64>,
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    method: String,
    #[pyo3(get)]
    alpha_bonferroni: f64,
    #[pyo3(get)]
    alpha_sidak: f64,
}

/// Adjust p-values for multiple comparisons. `method` is one of
/// `"bonferroni"`, `"holm"`, `"fdr_bh"`, `"fdr_by"`.
#[pyfunction]
fn multicomp_adjust(p_values: Vec<f64>, alpha: f64, method: &str) -> PyResult<MultiTestResult> {
    let m = match method.to_lowercase().as_str() {
        "bonferroni" => ::inferust::hypothesis::multicomp::MultiTestMethod::Bonferroni,
        "holm" => ::inferust::hypothesis::multicomp::MultiTestMethod::Holm,
        "fdr_bh" | "benjamini_hochberg" => {
            ::inferust::hypothesis::multicomp::MultiTestMethod::BenjaminiHochberg
        }
        "fdr_by" | "benjamini_yekutieli" => {
            ::inferust::hypothesis::multicomp::MultiTestMethod::BenjaminiYekutieli
        }
        other => {
            return Err(to_py_err(format!(
                "unknown method '{other}', expected 'bonferroni', 'holm', 'fdr_bh', or 'fdr_by'"
            )))
        }
    };
    let result =
        ::inferust::hypothesis::multicomp::adjust(&p_values, alpha, m).map_err(to_py_err)?;
    Ok(MultiTestResult {
        reject: result.reject,
        p_values_corrected: result.p_values_corrected,
        alpha: result.alpha,
        method: format!("{:?}", result.method),
        alpha_bonferroni: result.alpha_bonferroni,
        alpha_sidak: result.alpha_sidak,
    })
}

#[pyclass(module = "inferust")]
#[derive(Clone)]
struct TukeyComparison {
    #[pyo3(get)]
    group_a: String,
    #[pyo3(get)]
    group_b: String,
    #[pyo3(get)]
    mean_diff: f64,
    #[pyo3(get)]
    std_error: f64,
    #[pyo3(get)]
    q_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    conf_low: f64,
    #[pyo3(get)]
    conf_high: f64,
    #[pyo3(get)]
    reject: bool,
}

#[pyclass(module = "inferust")]
struct TukeyHsdResult {
    #[pyo3(get)]
    comparisons: Vec<TukeyComparison>,
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    df_within: f64,
    #[pyo3(get)]
    mse_within: f64,
    #[pyo3(get)]
    q_critical: f64,
}

/// Tukey HSD post-hoc test across groups, with optional group names.
#[pyfunction]
#[pyo3(signature = (groups, alpha=0.05, names=None))]
fn tukey_hsd(
    groups: Vec<Vec<f64>>,
    alpha: f64,
    names: Option<Vec<String>>,
) -> PyResult<TukeyHsdResult> {
    let refs: Vec<&[f64]> = groups.iter().map(|g| g.as_slice()).collect();
    let result = ::inferust::hypothesis::tukey::tukey_hsd(&refs, names.as_deref(), alpha)
        .map_err(to_py_err)?;
    Ok(TukeyHsdResult {
        comparisons: result
            .comparisons
            .into_iter()
            .map(|c| TukeyComparison {
                group_a: c.group_a,
                group_b: c.group_b,
                mean_diff: c.mean_diff,
                std_error: c.std_error,
                q_statistic: c.q_statistic,
                p_value: c.p_value,
                conf_low: c.conf_low,
                conf_high: c.conf_high,
                reject: c.reject,
            })
            .collect(),
        alpha: result.alpha,
        df_within: result.df_within,
        mse_within: result.mse_within,
        q_critical: result.q_critical,
    })
}

/// CDF of the studentized range distribution: `P(Q <= q)` for the range of
/// `k` iid standard normal variables divided by an independent scale
/// estimate with `nu` degrees of freedom. Pass `nu = float("inf")` for the
/// known-variance limiting case.
#[pyfunction]
fn studentized_range_cdf(q: f64, k: f64, nu: f64) -> PyResult<f64> {
    ::inferust::hypothesis::tukey::studentized_range_cdf(q, k, nu).map_err(to_py_err)
}

/// Upper-tail p-value for an observed studentized range statistic.
#[pyfunction]
fn studentized_range_p_value(q: f64, k: f64, nu: f64) -> PyResult<f64> {
    ::inferust::hypothesis::tukey::studentized_range_p_value(q, k, nu).map_err(to_py_err)
}

/// Critical value `q*` such that `P(Q <= q*) = 1 - alpha`.
#[pyfunction]
fn studentized_range_critical_value(alpha: f64, k: f64, nu: f64) -> PyResult<f64> {
    ::inferust::hypothesis::tukey::studentized_range_critical_value(alpha, k, nu).map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct WaldTestResult {
    #[pyo3(get)]
    chi2_statistic: f64,
    #[pyo3(get)]
    chi2_p_value: f64,
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    f_p_value: f64,
    #[pyo3(get)]
    df_num: usize,
    #[pyo3(get)]
    df_den: Option<usize>,
    #[pyo3(get)]
    r_beta: Vec<f64>,
    #[pyo3(get)]
    q: Vec<f64>,
}

/// Wald test of the linear restriction `R @ beta = q`, given `beta`'s
/// covariance matrix. Pass `df_resid` for finite-sample OLS to also get the
/// F-statistic p-value.
#[pyfunction]
#[pyo3(signature = (beta, cov, r, q, df_resid=None))]
fn wald_linear(
    beta: Vec<f64>,
    cov: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    q: Vec<f64>,
    df_resid: Option<usize>,
) -> PyResult<WaldTestResult> {
    ::inferust::hypothesis::wald::wald_linear(&beta, &cov, &r, &q, df_resid)
        .map(|res| WaldTestResult {
            chi2_statistic: res.chi2_statistic,
            chi2_p_value: res.chi2_p_value,
            f_statistic: res.f_statistic,
            f_p_value: res.f_p_value,
            df_num: res.df_num,
            df_den: res.df_den,
            r_beta: res.r_beta,
            q: res.q,
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Contingency tables
// ═══════════════════════════════════════════════════════════════════════

fn to_2x2(table: Vec<Vec<f64>>) -> PyResult<[[f64; 2]; 2]> {
    if table.len() != 2 || table[0].len() != 2 || table[1].len() != 2 {
        return Err(to_py_err("table must be a 2x2 list of lists"));
    }
    Ok([[table[0][0], table[0][1]], [table[1][0], table[1][1]]])
}

#[pyclass(module = "inferust")]
struct Table2x2Result {
    #[pyo3(get)]
    a: f64,
    #[pyo3(get)]
    b: f64,
    #[pyo3(get)]
    c: f64,
    #[pyo3(get)]
    d: f64,
    #[pyo3(get)]
    odds_ratio: f64,
    #[pyo3(get)]
    risk_ratio: f64,
    #[pyo3(get)]
    risk_difference: f64,
    #[pyo3(get)]
    log_odds_ratio_se: f64,
}

/// Analyze a 2x2 table `[[a, b], [c, d]]`: odds ratio, risk ratio, risk difference.
#[pyfunction]
fn table2x2(table: Vec<Vec<f64>>) -> PyResult<Table2x2Result> {
    let t = to_2x2(table)?;
    ::inferust::contingency::table2x2(t)
        .map(|r| Table2x2Result {
            a: r.a,
            b: r.b,
            c: r.c,
            d: r.d,
            odds_ratio: r.odds_ratio,
            risk_ratio: r.risk_ratio,
            risk_difference: r.risk_difference,
            log_odds_ratio_se: r.log_odds_ratio_se,
        })
        .map_err(to_py_err)
}

/// Confidence interval for the odds ratio of a 2x2 table.
#[pyfunction]
fn odds_ratio_ci(table: Vec<Vec<f64>>, alpha: f64) -> PyResult<(f64, f64)> {
    let t = to_2x2(table)?;
    ::inferust::contingency::odds_ratio_ci(t, alpha).map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct McNemarResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    discordant_pairs: f64,
}

/// McNemar test for paired 2x2 tables.
#[pyfunction]
#[pyo3(signature = (table, correction=true))]
fn mcnemar(table: Vec<Vec<f64>>, correction: bool) -> PyResult<McNemarResult> {
    let t = to_2x2(table)?;
    ::inferust::contingency::mcnemar(t, correction)
        .map(|r| McNemarResult {
            statistic: r.statistic,
            p_value: r.p_value,
            discordant_pairs: r.discordant_pairs,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct CmhResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    common_odds_ratio: f64,
    #[pyo3(get)]
    strata: usize,
}

/// Cochran-Mantel-Haenszel common odds-ratio test across 2x2 strata.
#[pyfunction]
fn cochran_mantel_haenszel(strata: Vec<Vec<Vec<f64>>>) -> PyResult<CmhResult> {
    let tables: PyResult<Vec<[[f64; 2]; 2]>> = strata.into_iter().map(to_2x2).collect();
    let tables = tables?;
    ::inferust::contingency::cochran_mantel_haenszel(&tables)
        .map(|r| CmhResult {
            statistic: r.statistic,
            p_value: r.p_value,
            common_odds_ratio: r.common_odds_ratio,
            strata: r.strata,
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Regression diagnostics
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct VifResult {
    #[pyo3(get)]
    variable: String,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    vif: f64,
}

/// Variance inflation factors for each regressor column.
#[pyfunction]
#[pyo3(signature = (x, names=None))]
fn variance_inflation_factors(
    x: Vec<Vec<f64>>,
    names: Option<Vec<String>>,
) -> PyResult<Vec<VifResult>> {
    ::inferust::diagnostics::variance_inflation_factors(&x, names.as_deref())
        .map(|rows| {
            rows.into_iter()
                .map(|r| VifResult {
                    variable: r.variable,
                    r_squared: r.r_squared,
                    vif: r.vif,
                })
                .collect()
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct DiagnosticTestResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    f_statistic: Option<f64>,
    #[pyo3(get)]
    f_p_value: Option<f64>,
}

fn diagnostic_test_from_rust(r: ::inferust::diagnostics::DiagnosticTest) -> DiagnosticTestResult {
    DiagnosticTestResult {
        statistic: r.statistic,
        p_value: r.p_value,
        f_statistic: r.f_statistic,
        f_p_value: r.f_p_value,
    }
}

/// Breusch-Pagan test for heteroskedasticity.
#[pyfunction]
fn breusch_pagan(residuals: Vec<f64>, x: Vec<Vec<f64>>) -> PyResult<DiagnosticTestResult> {
    ::inferust::diagnostics::breusch_pagan(&residuals, &x)
        .map(diagnostic_test_from_rust)
        .map_err(to_py_err)
}

/// White's test for heteroskedasticity.
#[pyfunction]
fn white_test(residuals: Vec<f64>, x: Vec<Vec<f64>>) -> PyResult<DiagnosticTestResult> {
    ::inferust::diagnostics::white_test(&residuals, &x)
        .map(diagnostic_test_from_rust)
        .map_err(to_py_err)
}

/// Ramsey RESET test for functional-form misspecification.
#[pyfunction]
fn reset_test(y: Vec<f64>, x: Vec<Vec<f64>>, powers: Vec<u32>) -> PyResult<DiagnosticTestResult> {
    ::inferust::diagnostics::reset_test(&y, &x, &powers)
        .map(diagnostic_test_from_rust)
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Generalized additive model (GAM)
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting a [`Gam`] model.
#[pyclass(module = "inferust")]
struct GamResult {
    #[pyo3(get)]
    ols: Py<OlsResult>,
    #[pyo3(get, name = "lambda_")]
    lambda: Option<f64>,
    #[pyo3(get)]
    edf: Option<f64>,
    #[pyo3(get)]
    gcv: Option<f64>,
    inner: ::inferust::gam::GamResult,
}

#[pymethods]
impl GamResult {
    /// Predict response means for new rows.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Gaussian additive model with truncated-power spline terms.
///
/// >>> import inferust
/// >>> model = inferust.Gam()
/// >>> model.linear(0)
/// >>> model.smooth(1, knots=[2.0, 4.0, 6.0])
/// >>> result = model.fit(x, y)
/// >>> result.predict(x_new)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct Gam {
    linear_columns: Vec<usize>,
    terms: Vec<(usize, Vec<f64>, usize)>,
    add_intercept: bool,
    smoothing: Option<Option<f64>>,
}

#[pymethods]
impl Gam {
    #[new]
    fn new() -> Self {
        Gam {
            linear_columns: Vec::new(),
            terms: Vec::new(),
            add_intercept: true,
            smoothing: None,
        }
    }

    /// Add an un-smoothed linear predictor column.
    fn linear(&mut self, column: usize) {
        self.linear_columns.push(column);
    }

    /// Add a smooth spline term for a predictor column.
    #[pyo3(signature = (column, knots, degree=3))]
    fn smooth(&mut self, column: usize, knots: Vec<f64>, degree: usize) {
        self.terms.push((column, knots, degree));
    }

    /// Fit without an intercept.
    fn no_intercept(&mut self) {
        self.add_intercept = false;
    }

    /// Enable the knot-column penalty. `lambda_=None` selects it by GCV.
    #[pyo3(signature = (lambda_=None))]
    fn penalized(&mut self, lambda_: Option<f64>) {
        self.smoothing = Some(lambda_);
    }

    fn fit(&self, py: Python<'_>, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<GamResult> {
        let mut model = ::inferust::gam::GaussianGam::new();
        for &col in &self.linear_columns {
            model = model.linear(col);
        }
        for (col, knots, degree) in &self.terms {
            model = model.smooth(::inferust::gam::SplineTerm::new(
                *col,
                knots.clone(),
                *degree,
            ));
        }
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(lambda_opt) = self.smoothing {
            model = model.smoothing(lambda_opt);
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(GamResult {
            ols: Py::new(py, ols_result_from_rust(result.ols.clone()))?,
            lambda: result.lambda,
            edf: result.edf,
            gcv: result.gcv,
            inner: result,
        })
    }
}

/// Fitted logistic additive model.
#[pyclass(module = "inferust")]
struct LogisticGamResult {
    #[pyo3(get)]
    logistic: Py<LogisticResult>,
    inner: ::inferust::gam::LogisticGamResult,
}

#[pymethods]
impl LogisticGamResult {
    /// Predict class-1 probabilities for new rows.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Logistic (binomial) additive model with truncated-power spline terms.
///
/// Unpenalized only: for a binary response with a nonlinear predictor
/// effect, where [`Gam`] (Gaussian) doesn't apply.
///
/// >>> import inferust
/// >>> model = inferust.LogisticGam()
/// >>> model.smooth(0, knots=[0.0])
/// >>> result = model.fit(x, y)
/// >>> result.predict(x_new)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct LogisticGam {
    linear_columns: Vec<usize>,
    terms: Vec<(usize, Vec<f64>, usize)>,
    add_intercept: bool,
}

#[pymethods]
impl LogisticGam {
    #[new]
    fn new() -> Self {
        Self {
            linear_columns: Vec::new(),
            terms: Vec::new(),
            add_intercept: true,
        }
    }

    /// Add an un-smoothed linear predictor column.
    fn linear(&mut self, column: usize) {
        self.linear_columns.push(column);
    }

    /// Add a smooth spline term for a predictor column.
    #[pyo3(signature = (column, knots, degree=3))]
    fn smooth(&mut self, column: usize, knots: Vec<f64>, degree: usize) {
        self.terms.push((column, knots, degree));
    }

    /// Fit without an intercept.
    fn no_intercept(&mut self) {
        self.add_intercept = false;
    }

    fn fit(&self, py: Python<'_>, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<LogisticGamResult> {
        let mut model = ::inferust::gam::LogisticGam::new();
        for &col in &self.linear_columns {
            model = model.linear(col);
        }
        for (col, knots, degree) in &self.terms {
            model = model.smooth(::inferust::gam::SplineTerm::new(
                *col,
                knots.clone(),
                *degree,
            ));
        }
        if !self.add_intercept {
            model = model.no_intercept();
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(LogisticGamResult {
            logistic: Py::new(py, logistic_result_from_rust(result.logistic.clone()))?,
            inner: result,
        })
    }
}

/// Fitted Poisson additive model.
#[pyclass(module = "inferust")]
struct PoissonGamResult {
    #[pyo3(get)]
    poisson: Py<PoissonResult>,
    inner: ::inferust::gam::PoissonGamResult,
}

#[pymethods]
impl PoissonGamResult {
    /// Predict expected counts for new rows.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Poisson (count) additive model with truncated-power spline terms.
///
/// Unpenalized only: for a count response with a nonlinear predictor
/// effect, where [`Gam`] (Gaussian) doesn't apply.
///
/// >>> import inferust
/// >>> model = inferust.PoissonGam()
/// >>> model.smooth(0, knots=[0.0])
/// >>> result = model.fit(x, y)
/// >>> result.predict(x_new)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct PoissonGam {
    linear_columns: Vec<usize>,
    terms: Vec<(usize, Vec<f64>, usize)>,
    add_intercept: bool,
}

#[pymethods]
impl PoissonGam {
    #[new]
    fn new() -> Self {
        Self {
            linear_columns: Vec::new(),
            terms: Vec::new(),
            add_intercept: true,
        }
    }

    /// Add an un-smoothed linear predictor column.
    fn linear(&mut self, column: usize) {
        self.linear_columns.push(column);
    }

    /// Add a smooth spline term for a predictor column.
    #[pyo3(signature = (column, knots, degree=3))]
    fn smooth(&mut self, column: usize, knots: Vec<f64>, degree: usize) {
        self.terms.push((column, knots, degree));
    }

    /// Fit without an intercept.
    fn no_intercept(&mut self) {
        self.add_intercept = false;
    }

    fn fit(&self, py: Python<'_>, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<PoissonGamResult> {
        let mut model = ::inferust::gam::PoissonGam::new();
        for &col in &self.linear_columns {
            model = model.linear(col);
        }
        for (col, knots, degree) in &self.terms {
            model = model.smooth(::inferust::gam::SplineTerm::new(
                *col,
                knots.clone(),
                *degree,
            ));
        }
        if !self.add_intercept {
            model = model.no_intercept();
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(PoissonGamResult {
            poisson: Py::new(py, poisson_result_from_rust(result.poisson.clone()))?,
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Instrumental variables / 2SLS (GMM starter)
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting an [`Iv2Sls`] model.
#[pyclass(module = "inferust")]
struct IvRegressionResult {
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    t_statistics: Vec<f64>,
    #[pyo3(get)]
    p_values: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    r_squared: f64,
    #[pyo3(get)]
    ssr: f64,
    #[pyo3(get)]
    mse_resid: f64,
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    k: usize,
    #[pyo3(get)]
    instruments: usize,
    #[pyo3(get)]
    df_resid: usize,
    #[pyo3(get)]
    overidentification_df: usize,
    #[pyo3(get)]
    feature_names: Vec<String>,
    inner: ::inferust::gmm::IvRegressionResult,
}

#[pymethods]
impl IvRegressionResult {
    /// Predict fitted values for new rows of `x`.
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Linear instrumental-variables regression fit by two-stage least squares.
///
/// `instruments` is the full instrument matrix excluding the intercept: for
/// models with exogenous controls, include those controls alongside the
/// excluded instruments.
///
/// >>> import inferust
/// >>> model = inferust.Iv2Sls()
/// >>> result = model.fit(x, y, instruments)
#[pyclass(module = "inferust")]
struct Iv2Sls {
    no_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Iv2Sls {
    #[new]
    #[pyo3(signature = (no_intercept=false, feature_names=None))]
    fn new(no_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Iv2Sls {
            no_intercept,
            feature_names,
        }
    }

    fn fit(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        instruments: Vec<Vec<f64>>,
    ) -> PyResult<IvRegressionResult> {
        let mut model = ::inferust::gmm::Iv2Sls::new();
        if self.no_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y, &instruments).map_err(to_py_err)?;
        Ok(IvRegressionResult {
            coefficients: result.coefficients.clone(),
            std_errors: result.std_errors.clone(),
            t_statistics: result.t_statistics.clone(),
            p_values: result.p_values.clone(),
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            r_squared: result.r_squared,
            ssr: result.ssr,
            mse_resid: result.mse_resid,
            n: result.n,
            k: result.k,
            instruments: result.instruments,
            df_resid: result.df_resid,
            overidentification_df: result.overidentification_df,
            feature_names: result.feature_names.clone(),
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// State-space: local-level model
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting a [`LocalLevelModel`].
#[pyclass(module = "inferust")]
struct LocalLevelResult {
    #[pyo3(get)]
    level: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    inner: ::inferust::statespace::LocalLevelResult,
}

#[pymethods]
impl LocalLevelResult {
    /// Forecast `steps` observations ahead from the last filtered state.
    fn forecast(&self, steps: usize) -> PyResult<Vec<f64>> {
        self.inner.forecast(steps).map_err(to_py_err)
    }
}

/// Local-level (random-walk-plus-noise) structural time series model, fit by
/// the Kalman filter: `y[t] = level[t] + eps[t]`, `level[t+1] = level[t] + eta[t]`.
///
/// >>> import inferust
/// >>> model = inferust.LocalLevelModel(observation_variance=1.0, level_variance=0.1)
/// >>> result = model.fit(y)
/// >>> result.forecast(steps=5)
#[pyclass(module = "inferust")]
struct LocalLevelModel {
    observation_variance: f64,
    level_variance: f64,
    initial_level: Option<f64>,
    initial_variance: Option<f64>,
}

#[pymethods]
impl LocalLevelModel {
    #[new]
    #[pyo3(signature = (observation_variance, level_variance, initial_level=None, initial_variance=None))]
    fn new(
        observation_variance: f64,
        level_variance: f64,
        initial_level: Option<f64>,
        initial_variance: Option<f64>,
    ) -> Self {
        LocalLevelModel {
            observation_variance,
            level_variance,
            initial_level,
            initial_variance,
        }
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<LocalLevelResult> {
        let mut model =
            ::inferust::statespace::LocalLevel::new(self.observation_variance, self.level_variance);
        if let Some(level) = self.initial_level {
            model = model.initial_level(level);
        }
        if let Some(variance) = self.initial_variance {
            model = model.initial_variance(variance);
        }
        let result = model.fit(&y).map_err(to_py_err)?;
        Ok(LocalLevelResult {
            level: result.level().to_vec(),
            fitted_values: result.fitted_values().to_vec(),
            log_likelihood: result.filter.log_likelihood,
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Multivariate: MANOVA, PCA
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct ManovaResult {
    #[pyo3(get)]
    wilks_lambda: f64,
    #[pyo3(get)]
    f_statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    df_hypothesis: f64,
    #[pyo3(get)]
    df_error: f64,
    #[pyo3(get)]
    groups: usize,
    #[pyo3(get)]
    responses: usize,
}

/// One-way MANOVA (Wilks' lambda with Rao's F approximation). Each group is
/// an n x p matrix of response rows.
#[pyfunction]
fn one_way_manova(groups: Vec<Vec<Vec<f64>>>) -> PyResult<ManovaResult> {
    ::inferust::multivariate::one_way_manova(&groups)
        .map(|r| ManovaResult {
            wilks_lambda: r.wilks_lambda,
            f_statistic: r.f_statistic,
            p_value: r.p_value,
            df_hypothesis: r.df_hypothesis,
            df_error: r.df_error,
            groups: r.groups,
            responses: r.responses,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct PcaResult {
    #[pyo3(get)]
    components: Vec<Vec<f64>>,
    #[pyo3(get)]
    explained_variance: Vec<f64>,
    #[pyo3(get)]
    explained_variance_ratio: Vec<f64>,
    #[pyo3(get)]
    mean: Vec<f64>,
    inner: ::inferust::multivariate::PcaResult,
}

#[pymethods]
impl PcaResult {
    /// Project rows of `x` onto the first `components` principal components.
    fn transform(&self, x: Vec<Vec<f64>>, components: usize) -> PyResult<Vec<Vec<f64>>> {
        self.inner.transform(&x, components).map_err(to_py_err)
    }
}

/// Principal component analysis via the covariance eigendecomposition.
#[pyfunction]
fn pca(x: Vec<Vec<f64>>) -> PyResult<PcaResult> {
    ::inferust::multivariate::pca(&x)
        .map(|r| PcaResult {
            components: r.components.clone(),
            explained_variance: r.explained_variance.clone(),
            explained_variance_ratio: r.explained_variance_ratio.clone(),
            mean: r.mean.clone(),
            inner: r,
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Imputation: MICE
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct ImputationResult {
    #[pyo3(get)]
    data: Vec<Vec<f64>>,
    #[pyo3(get)]
    column_means: Vec<f64>,
    #[pyo3(get)]
    imputed_cells: usize,
}

fn imputation_result_from_rust(r: ::inferust::imputation::ImputationResult) -> ImputationResult {
    ImputationResult {
        data: r.data,
        column_means: r.column_means,
        imputed_cells: r.imputed_cells,
    }
}

fn to_option_matrix(data: Vec<Vec<Option<f64>>>) -> Vec<Vec<Option<f64>>> {
    data
}

fn logistic_result_from_rust(result: ::inferust::glm::LogisticResult) -> LogisticResult {
    LogisticResult {
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        z_statistics: result.z_statistics.clone(),
        p_values: result.p_values.clone(),
        fitted_probabilities: result.fitted_probabilities.clone(),
        log_likelihood: result.log_likelihood,
        pseudo_r_squared: result.pseudo_r_squared,
        aic: result.aic,
        bic: result.bic,
        feature_names: result.feature_names.clone(),
        inner: result,
    }
}

/// Chained-equations imputer using linear regressions with mean-imputation fallback.
///
/// Missing cells are represented as `None` in the input matrix.
#[pyclass(module = "inferust")]
struct MiceImputer {
    iterations: usize,
}

#[pymethods]
impl MiceImputer {
    #[new]
    #[pyo3(signature = (iterations=5))]
    fn new(iterations: usize) -> Self {
        MiceImputer { iterations }
    }

    fn mean_impute(&self, data: Vec<Vec<Option<f64>>>) -> PyResult<ImputationResult> {
        let data = to_option_matrix(data);
        ::inferust::imputation::MiceImputer::new()
            .mean_impute(&data)
            .map(imputation_result_from_rust)
            .map_err(to_py_err)
    }

    fn fit_transform(&self, data: Vec<Vec<Option<f64>>>) -> PyResult<ImputationResult> {
        let data = to_option_matrix(data);
        ::inferust::imputation::MiceImputer::new()
            .iterations(self.iterations)
            .fit_transform(&data)
            .map(imputation_result_from_rust)
            .map_err(to_py_err)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Treatment: propensity scores, IPW, balance diagnostics
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct IpwResult {
    #[pyo3(get)]
    ate: f64,
    #[pyo3(get)]
    att: f64,
    #[pyo3(get)]
    treated_mean: f64,
    #[pyo3(get)]
    control_mean: f64,
    #[pyo3(get)]
    propensity_scores: Vec<f64>,
    #[pyo3(get)]
    propensity_model: Py<LogisticResult>,
}

#[pyclass(module = "inferust")]
struct BalanceDiagnostic {
    #[pyo3(get)]
    column: usize,
    #[pyo3(get)]
    treated_mean: f64,
    #[pyo3(get)]
    control_mean: f64,
    #[pyo3(get)]
    standardized_mean_difference: f64,
}

/// Propensity-score treatment-effect workflow.
///
/// >>> import inferust
/// >>> model = inferust.PropensityScore()
/// >>> result = model.ipw(x, treatment, outcome)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct PropensityScore {
    feature_names: Vec<String>,
}

#[pymethods]
impl PropensityScore {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        PropensityScore {
            feature_names: feature_names.unwrap_or_default(),
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, treatment: Vec<f64>) -> PyResult<LogisticResult> {
        ::inferust::treatment::PropensityScore::new()
            .with_feature_names(self.feature_names.clone())
            .fit(&x, &treatment)
            .map(logistic_result_from_rust)
            .map_err(to_py_err)
    }

    fn ipw(
        &self,
        py: Python<'_>,
        x: Vec<Vec<f64>>,
        treatment: Vec<f64>,
        outcome: Vec<f64>,
    ) -> PyResult<IpwResult> {
        let result = ::inferust::treatment::PropensityScore::new()
            .with_feature_names(self.feature_names.clone())
            .ipw(&x, &treatment, &outcome)
            .map_err(to_py_err)?;
        Ok(IpwResult {
            ate: result.ate,
            att: result.att,
            treated_mean: result.treated_mean,
            control_mean: result.control_mean,
            propensity_scores: result.propensity_scores,
            propensity_model: Py::new(py, logistic_result_from_rust(result.propensity_model))?,
        })
    }
}

/// Standardized mean-difference diagnostics for raw covariate balance.
#[pyfunction]
fn balance_diagnostics(x: Vec<Vec<f64>>, treatment: Vec<f64>) -> PyResult<Vec<BalanceDiagnostic>> {
    ::inferust::treatment::balance_diagnostics(&x, &treatment)
        .map(|rows| {
            rows.into_iter()
                .map(|r| BalanceDiagnostic {
                    column: r.column,
                    treated_mean: r.treated_mean,
                    control_mean: r.control_mean,
                    standardized_mean_difference: r.standardized_mean_difference,
                })
                .collect()
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Evaluation: regression/classification metrics, bootstrap intervals
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct RegressionMetricsResult {
    #[pyo3(get)]
    mae: f64,
    #[pyo3(get)]
    mse: f64,
    #[pyo3(get)]
    rmse: f64,
    #[pyo3(get)]
    mape: f64,
    #[pyo3(get)]
    r_squared: f64,
}

#[pyfunction]
fn regression_metrics(y_true: Vec<f64>, y_pred: Vec<f64>) -> PyResult<RegressionMetricsResult> {
    ::inferust::evaluation::regression_metrics(&y_true, &y_pred)
        .map(|r| RegressionMetricsResult {
            mae: r.mae,
            mse: r.mse,
            rmse: r.rmse,
            mape: r.mape,
            r_squared: r.r_squared,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct ConfusionMatrixResult {
    #[pyo3(get)]
    threshold: f64,
    #[pyo3(get)]
    true_positives: usize,
    #[pyo3(get)]
    false_positives: usize,
    #[pyo3(get)]
    true_negatives: usize,
    #[pyo3(get)]
    false_negatives: usize,
}

#[pyfunction]
fn confusion_matrix(
    y_true: Vec<f64>,
    probabilities: Vec<f64>,
    threshold: f64,
) -> PyResult<ConfusionMatrixResult> {
    ::inferust::evaluation::confusion_matrix(&y_true, &probabilities, threshold)
        .map(|r| ConfusionMatrixResult {
            threshold: r.threshold,
            true_positives: r.true_positives,
            false_positives: r.false_positives,
            true_negatives: r.true_negatives,
            false_negatives: r.false_negatives,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct BootstrapIntervalResult {
    #[pyo3(get)]
    estimate: f64,
    #[pyo3(get)]
    lower: f64,
    #[pyo3(get)]
    upper: f64,
}

#[pyfunction]
fn bootstrap_mean_interval(
    data: Vec<f64>,
    resamples: usize,
    alpha: f64,
) -> PyResult<BootstrapIntervalResult> {
    ::inferust::evaluation::bootstrap_mean_interval(&data, resamples, alpha)
        .map(|r| BootstrapIntervalResult {
            estimate: r.estimate,
            lower: r.lower,
            upper: r.upper,
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Robust regression (Huber M-estimator)
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct RobustLinearResult {
    #[pyo3(get)]
    fit: Py<OlsResult>,
    #[pyo3(get)]
    weights: Vec<f64>,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    robust_std_errors: Vec<f64>,
    #[pyo3(get)]
    robust_t_statistics: Vec<f64>,
    #[pyo3(get)]
    robust_p_values: Vec<f64>,
}

/// Robust linear regression via iteratively reweighted least squares.
///
/// `norm` selects the M-estimator: `"huber"` (default, using `tuning`),
/// `"tukey_biweight"` (bisquare, matching `statsmodels.robust.norms.TukeyBiweight`),
/// or `"hampel"` (matching `statsmodels.robust.norms.Hampel`).
///
/// >>> import inferust
/// >>> model = inferust.RobustLinearModel(tuning=1.345)
/// >>> result = model.fit(x, y)
/// >>> tukey_model = inferust.RobustLinearModel(norm="tukey_biweight")
#[pyclass(module = "inferust")]
struct RobustLinearModel {
    tuning: f64,
    max_iter: usize,
    feature_names: Option<Vec<String>>,
    norm: String,
}

#[pymethods]
impl RobustLinearModel {
    #[new]
    #[pyo3(signature = (tuning=1.345, max_iter=50, feature_names=None, norm=None))]
    fn new(
        tuning: f64,
        max_iter: usize,
        feature_names: Option<Vec<String>>,
        norm: Option<&str>,
    ) -> PyResult<Self> {
        let norm = match norm {
            None | Some("huber") => "huber",
            Some("tukey_biweight") => "tukey_biweight",
            Some("hampel") => "hampel",
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "norm must be \"huber\", \"tukey_biweight\", or \"hampel\", got {other:?}"
                )));
            }
        }
        .to_string();
        Ok(RobustLinearModel {
            tuning,
            max_iter,
            feature_names,
            norm,
        })
    }

    fn fit(&self, py: Python<'_>, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RobustLinearResult> {
        let rust_norm = match self.norm.as_str() {
            "tukey_biweight" => ::inferust::robust::RobustNorm::tukey_biweight(),
            "hampel" => ::inferust::robust::RobustNorm::hampel(),
            _ => ::inferust::robust::RobustNorm::Huber {
                tuning: self.tuning,
            },
        };
        let mut model = ::inferust::robust::RobustLinearModel::new()
            .with_norm(rust_norm)
            .max_iter(self.max_iter);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(RobustLinearResult {
            fit: Py::new(py, ols_result_from_rust(result.fit))?,
            weights: result.weights,
            iterations: result.iterations,
            robust_std_errors: result.robust_std_errors,
            robust_t_statistics: result.robust_t_statistics,
            robust_p_values: result.robust_p_values,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Correlation
// ═══════════════════════════════════════════════════════════════════════

#[pyfunction]
fn pearson(x: Vec<f64>, y: Vec<f64>) -> PyResult<f64> {
    ::inferust::correlation::pearson(&x, &y).map_err(to_py_err)
}

#[pyfunction]
fn spearman(x: Vec<f64>, y: Vec<f64>) -> PyResult<f64> {
    ::inferust::correlation::spearman(&x, &y).map_err(to_py_err)
}

#[pyfunction]
fn correlation_matrix(variables: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
    ::inferust::correlation::correlation_matrix(&variables).map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Descriptive statistics
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct Summary {
    #[pyo3(get)]
    n: usize,
    #[pyo3(get)]
    mean: f64,
    #[pyo3(get)]
    std: f64,
    #[pyo3(get)]
    variance: f64,
    #[pyo3(get)]
    min: f64,
    #[pyo3(get)]
    max: f64,
    #[pyo3(get)]
    median: f64,
    #[pyo3(get)]
    q1: f64,
    #[pyo3(get)]
    q3: f64,
    #[pyo3(get)]
    skewness: f64,
    #[pyo3(get)]
    kurtosis: f64,
}

#[pyfunction]
fn describe(data: Vec<f64>) -> PyResult<Summary> {
    ::inferust::descriptive::Summary::new(&data)
        .map(|r| Summary {
            n: r.n,
            mean: r.mean,
            std: r.std,
            variance: r.variance,
            min: r.min,
            max: r.max,
            median: r.median,
            q1: r.q1,
            q3: r.q3,
            skewness: r.skewness,
            kurtosis: r.kurtosis,
        })
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Exponential smoothing (SES / Holt / Holt-Winters)
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct ExponentialSmoothingResult {
    #[pyo3(get)]
    alpha: f64,
    #[pyo3(get)]
    beta: f64,
    #[pyo3(get)]
    gamma: f64,
    #[pyo3(get)]
    phi: f64,
    #[pyo3(get)]
    level: f64,
    #[pyo3(get)]
    trend: f64,
    #[pyo3(get)]
    season: Vec<f64>,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    sse: f64,
    #[pyo3(get)]
    aic: f64,
    #[pyo3(get)]
    bic: f64,
    #[pyo3(get)]
    n: usize,
    inner: ::inferust::smoothing::ExponentialSmoothingResult,
}

#[pymethods]
impl ExponentialSmoothingResult {
    fn forecast(&self, steps: usize) -> PyResult<Vec<f64>> {
        self.inner.forecast(steps).map_err(to_py_err)
    }
}

fn exp_smoothing_result_from_rust(
    r: ::inferust::smoothing::ExponentialSmoothingResult,
) -> ExponentialSmoothingResult {
    ExponentialSmoothingResult {
        alpha: r.alpha,
        beta: r.beta,
        gamma: r.gamma,
        phi: r.phi,
        level: r.level,
        trend: r.trend,
        season: r.season.clone(),
        fitted_values: r.fitted_values.clone(),
        residuals: r.residuals.clone(),
        sse: r.sse,
        aic: r.aic,
        bic: r.bic,
        n: r.n,
        inner: r,
    }
}

fn seasonal_component_from_str(s: &str) -> PyResult<::inferust::smoothing::SeasonalComponent> {
    match s {
        "none" => Ok(::inferust::smoothing::SeasonalComponent::None),
        "additive" => Ok(::inferust::smoothing::SeasonalComponent::Additive),
        "multiplicative" => Ok(::inferust::smoothing::SeasonalComponent::Multiplicative),
        other => Err(to_py_err(format!(
            "unknown seasonal component '{other}' (expected 'none', 'additive', or 'multiplicative')"
        ))),
    }
}

/// Holt-Winters exponential smoothing (SES / Holt / Holt-Winters).
///
/// >>> import inferust
/// >>> model = inferust.ExponentialSmoothing()
/// >>> model.with_trend()
/// >>> model.with_seasonal("additive", 12)
/// >>> result = model.fit(y)
/// >>> result.forecast(12)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct ExponentialSmoothing {
    trend: bool,
    damped: bool,
    seasonal: Option<(String, usize)>,
    alpha: Option<f64>,
    beta: Option<f64>,
    gamma: Option<f64>,
    phi: Option<f64>,
    initial_level: Option<f64>,
    initial_trend: Option<f64>,
    initial_seasonal: Option<Vec<f64>>,
}

#[pymethods]
impl ExponentialSmoothing {
    #[new]
    fn new() -> Self {
        ExponentialSmoothing::default()
    }

    fn with_trend(&mut self) {
        self.trend = true;
    }

    fn damped(&mut self, damped: bool) {
        self.damped = damped;
    }

    fn with_seasonal(&mut self, kind: String, period: usize) {
        self.seasonal = Some((kind, period));
    }

    #[pyo3(signature = (alpha=None))]
    fn smoothing_level(&mut self, alpha: Option<f64>) {
        self.alpha = alpha;
    }

    #[pyo3(signature = (beta=None))]
    fn smoothing_trend(&mut self, beta: Option<f64>) {
        self.beta = beta;
    }

    #[pyo3(signature = (gamma=None))]
    fn smoothing_seasonal(&mut self, gamma: Option<f64>) {
        self.gamma = gamma;
    }

    #[pyo3(signature = (phi=None))]
    fn damping_trend(&mut self, phi: Option<f64>) {
        self.phi = phi;
    }

    #[pyo3(signature = (level=None))]
    fn initial_level(&mut self, level: Option<f64>) {
        self.initial_level = level;
    }

    #[pyo3(signature = (trend=None))]
    fn initial_trend(&mut self, trend: Option<f64>) {
        self.initial_trend = trend;
    }

    #[pyo3(signature = (seasonal=None))]
    fn initial_seasonal(&mut self, seasonal: Option<Vec<f64>>) {
        self.initial_seasonal = seasonal;
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<ExponentialSmoothingResult> {
        let mut model = ::inferust::smoothing::ExponentialSmoothing::new();
        if self.trend {
            model = model.with_trend(::inferust::smoothing::TrendComponent::Additive);
        }
        model = model.damped(self.damped);
        if let Some((kind, period)) = &self.seasonal {
            model = model.with_seasonal(seasonal_component_from_str(kind)?, *period);
        }
        if let Some(a) = self.alpha {
            model = model.smoothing_level(a);
        }
        if let Some(b) = self.beta {
            model = model.smoothing_trend(b);
        }
        if let Some(g) = self.gamma {
            model = model.smoothing_seasonal(g);
        }
        if let Some(p) = self.phi {
            model = model.damping_trend(p);
        }
        if let Some(l) = self.initial_level {
            model = model.initial_level(l);
        }
        if let Some(t) = self.initial_trend {
            model = model.initial_trend(t);
        }
        if let Some(s) = &self.initial_seasonal {
            model = model.initial_seasonal(s.clone());
        }
        model
            .fit(&y)
            .map(exp_smoothing_result_from_rust)
            .map_err(to_py_err)
    }
}

/// Simple exponential smoothing (level only).
///
/// >>> import inferust
/// >>> model = inferust.SimpleExpSmoothing()
/// >>> result = model.fit(y)
/// >>> result.forecast(5)
#[pyclass(module = "inferust")]
#[derive(Default)]
struct SimpleExpSmoothing {
    alpha: Option<f64>,
    initial_level: Option<f64>,
}

#[pymethods]
impl SimpleExpSmoothing {
    #[new]
    fn new() -> Self {
        SimpleExpSmoothing::default()
    }

    #[pyo3(signature = (alpha=None))]
    fn smoothing_level(&mut self, alpha: Option<f64>) {
        self.alpha = alpha;
    }

    #[pyo3(signature = (level=None))]
    fn initial_level(&mut self, level: Option<f64>) {
        self.initial_level = level;
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<ExponentialSmoothingResult> {
        let mut model = ::inferust::smoothing::SimpleExpSmoothing::new();
        if let Some(a) = self.alpha {
            model = model.smoothing_level(a);
        }
        if let Some(l) = self.initial_level {
            model = model.initial_level(l);
        }
        model
            .fit(&y)
            .map(exp_smoothing_result_from_rust)
            .map_err(to_py_err)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Seasonal decomposition
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct DecompositionResult {
    #[pyo3(get)]
    observed: Vec<f64>,
    #[pyo3(get)]
    trend: Vec<f64>,
    #[pyo3(get)]
    seasonal: Vec<f64>,
    #[pyo3(get)]
    resid: Vec<f64>,
    #[pyo3(get)]
    period: usize,
}

/// Classical seasonal decomposition via centered moving averages.
///
/// `model` is `"additive"` or `"multiplicative"`.
#[pyfunction]
#[pyo3(signature = (y, period, model="additive"))]
fn seasonal_decompose(y: Vec<f64>, period: usize, model: &str) -> PyResult<DecompositionResult> {
    let model = match model {
        "additive" => ::inferust::seasonal::DecompositionModel::Additive,
        "multiplicative" => ::inferust::seasonal::DecompositionModel::Multiplicative,
        other => {
            return Err(to_py_err(format!(
                "unknown model '{other}' (expected 'additive' or 'multiplicative')"
            )))
        }
    };
    ::inferust::seasonal::seasonal_decompose(&y, period, model)
        .map(|r| DecompositionResult {
            observed: r.observed,
            trend: r.trend,
            seasonal: r.seasonal,
            resid: r.resid,
            period: r.period,
        })
        .map_err(to_py_err)
}

#[pyclass(module = "inferust")]
struct StlResult {
    #[pyo3(get)]
    observed: Vec<f64>,
    #[pyo3(get)]
    trend: Vec<f64>,
    #[pyo3(get)]
    seasonal: Vec<f64>,
    #[pyo3(get)]
    resid: Vec<f64>,
    #[pyo3(get)]
    weights: Vec<f64>,
    #[pyo3(get)]
    period: usize,
}

/// Season-Trend decomposition using Loess (STL).
///
/// >>> import inferust
/// >>> result = inferust.Stl(period=12).fit(y)
#[pyclass(module = "inferust")]
struct Stl {
    period: usize,
    robust: bool,
}

#[pymethods]
impl Stl {
    #[new]
    #[pyo3(signature = (period, robust=false))]
    fn new(period: usize, robust: bool) -> Self {
        Stl { period, robust }
    }

    fn fit(&self, y: Vec<f64>) -> PyResult<StlResult> {
        ::inferust::seasonal::Stl::new(self.period)
            .robust(self.robust)
            .fit(&y)
            .map(|r| StlResult {
                observed: r.observed,
                trend: r.trend,
                seasonal: r.seasonal,
                resid: r.resid,
                weights: r.weights,
                period: r.period,
            })
            .map_err(to_py_err)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Power analysis
// ═══════════════════════════════════════════════════════════════════════

fn alternative_from_str(s: &str) -> PyResult<::inferust::power::Alternative> {
    match s {
        "two-sided" => Ok(::inferust::power::Alternative::TwoSided),
        "larger" => Ok(::inferust::power::Alternative::Larger),
        "smaller" => Ok(::inferust::power::Alternative::Smaller),
        other => Err(to_py_err(format!(
            "unknown alternative '{other}' (expected 'two-sided', 'larger', or 'smaller')"
        ))),
    }
}

/// Power calculations for the one-sample (or paired) t-test.
///
/// >>> import inferust
/// >>> inferust.TTestPower().power(effect_size=0.5, nobs=20, alpha=0.05)
#[pyclass(module = "inferust")]
struct TTestPower;

#[pymethods]
impl TTestPower {
    #[new]
    fn new() -> Self {
        TTestPower
    }

    #[pyo3(signature = (effect_size, nobs, alpha, alternative="two-sided"))]
    fn power(&self, effect_size: f64, nobs: f64, alpha: f64, alternative: &str) -> PyResult<f64> {
        ::inferust::power::TTestPower::new()
            .power(effect_size, nobs, alpha, alternative_from_str(alternative)?)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (effect_size, power, alpha, alternative="two-sided"))]
    fn solve_nobs(
        &self,
        effect_size: f64,
        power: f64,
        alpha: f64,
        alternative: &str,
    ) -> PyResult<f64> {
        ::inferust::power::TTestPower::new()
            .solve_nobs(
                effect_size,
                power,
                alpha,
                alternative_from_str(alternative)?,
            )
            .map_err(to_py_err)
    }
}

/// Power calculations for the two-independent-sample t-test.
#[pyclass(module = "inferust")]
struct TTestIndPower;

#[pymethods]
impl TTestIndPower {
    #[new]
    fn new() -> Self {
        TTestIndPower
    }

    #[pyo3(signature = (effect_size, nobs1, alpha, ratio=1.0, alternative="two-sided"))]
    fn power(
        &self,
        effect_size: f64,
        nobs1: f64,
        alpha: f64,
        ratio: f64,
        alternative: &str,
    ) -> PyResult<f64> {
        ::inferust::power::TTestIndPower::new()
            .power(
                effect_size,
                nobs1,
                alpha,
                ratio,
                alternative_from_str(alternative)?,
            )
            .map_err(to_py_err)
    }

    #[pyo3(signature = (effect_size, power, alpha, ratio=1.0, alternative="two-sided"))]
    fn solve_nobs(
        &self,
        effect_size: f64,
        power: f64,
        alpha: f64,
        ratio: f64,
        alternative: &str,
    ) -> PyResult<f64> {
        ::inferust::power::TTestIndPower::new()
            .solve_nobs(
                effect_size,
                power,
                alpha,
                ratio,
                alternative_from_str(alternative)?,
            )
            .map_err(to_py_err)
    }
}

/// Power calculations for the two-sample z-test (e.g. for proportions via
/// `proportion_effectsize`).
#[pyclass(module = "inferust")]
struct NormalIndPower;

#[pymethods]
impl NormalIndPower {
    #[new]
    fn new() -> Self {
        NormalIndPower
    }

    #[pyo3(signature = (effect_size, nobs1, alpha, ratio=1.0, alternative="two-sided"))]
    fn power(
        &self,
        effect_size: f64,
        nobs1: f64,
        alpha: f64,
        ratio: f64,
        alternative: &str,
    ) -> PyResult<f64> {
        ::inferust::power::NormalIndPower::new()
            .power(
                effect_size,
                nobs1,
                alpha,
                ratio,
                alternative_from_str(alternative)?,
            )
            .map_err(to_py_err)
    }

    #[pyo3(signature = (effect_size, power, alpha, ratio=1.0, alternative="two-sided"))]
    fn solve_nobs(
        &self,
        effect_size: f64,
        power: f64,
        alpha: f64,
        ratio: f64,
        alternative: &str,
    ) -> PyResult<f64> {
        ::inferust::power::NormalIndPower::new()
            .solve_nobs(
                effect_size,
                power,
                alpha,
                ratio,
                alternative_from_str(alternative)?,
            )
            .map_err(to_py_err)
    }
}

/// Power calculations for the one-way ANOVA F-test.
#[pyclass(module = "inferust")]
struct FTestAnovaPower;

#[pymethods]
impl FTestAnovaPower {
    #[new]
    fn new() -> Self {
        FTestAnovaPower
    }

    fn power(&self, effect_size: f64, nobs: f64, alpha: f64, k_groups: f64) -> PyResult<f64> {
        ::inferust::power::FTestAnovaPower::new()
            .power(effect_size, nobs, alpha, k_groups)
            .map_err(to_py_err)
    }

    fn solve_nobs(&self, effect_size: f64, power: f64, alpha: f64, k_groups: f64) -> PyResult<f64> {
        ::inferust::power::FTestAnovaPower::new()
            .solve_nobs(effect_size, power, alpha, k_groups)
            .map_err(to_py_err)
    }
}

/// CDF of the noncentral t distribution with `df` degrees of freedom and
/// noncentrality `nc`, evaluated at `t`.
#[pyfunction]
fn noncentral_t_cdf(t: f64, df: f64, nc: f64) -> PyResult<f64> {
    ::inferust::power::noncentral_t_cdf(t, df, nc).map_err(to_py_err)
}

/// CDF of the noncentral F distribution with `(df1, df2)` degrees of freedom
/// and noncentrality `nc`, evaluated at `f`.
#[pyfunction]
fn noncentral_f_cdf(f: f64, df1: f64, df2: f64, nc: f64) -> PyResult<f64> {
    ::inferust::power::noncentral_f_cdf(f, df1, df2, nc).map_err(to_py_err)
}

/// Forecast standard errors for a SARIMA(p,d,q)(P,D,Q,s) process with known
/// parameters, for horizons `1..=steps`. Pass `s=1` and empty seasonal slices
/// (`ds=0`) for plain ARIMA. Matches
/// `statsmodels SARIMAX(...).filter(params).get_forecast(steps).se_mean`.
#[pyfunction]
#[pyo3(signature = (ar, ma, d, seasonal_ar, seasonal_ma, ds, s, sigma2, steps))]
#[allow(clippy::too_many_arguments)]
fn sarima_forecast_standard_errors(
    ar: Vec<f64>,
    ma: Vec<f64>,
    d: usize,
    seasonal_ar: Vec<f64>,
    seasonal_ma: Vec<f64>,
    ds: usize,
    s: usize,
    sigma2: f64,
    steps: usize,
) -> PyResult<Vec<f64>> {
    ::inferust::time_series::sarima_forecast_standard_errors(
        &ar,
        &ma,
        d,
        &seasonal_ar,
        &seasonal_ma,
        ds,
        s,
        sigma2,
        steps,
    )
    .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Proportion inference
// ═══════════════════════════════════════════════════════════════════════

#[pyclass(module = "inferust")]
struct ProportionsZTestResult {
    #[pyo3(get)]
    statistic: f64,
    #[pyo3(get)]
    p_value: f64,
    #[pyo3(get)]
    proportions: Vec<f64>,
}

/// z-test for one or two proportions.
///
/// One sample: pass one `(count, nobs)` pair and `value = p0`. Two samples:
/// pass two pairs; `value` defaults to 0.
#[pyfunction]
#[pyo3(signature = (counts, nobs, value=None, alternative="two-sided"))]
fn proportions_ztest(
    counts: Vec<u64>,
    nobs: Vec<u64>,
    value: Option<f64>,
    alternative: &str,
) -> PyResult<ProportionsZTestResult> {
    ::inferust::proportion::proportions_ztest(
        &counts,
        &nobs,
        value,
        alternative_from_str(alternative)?,
    )
    .map(|r| ProportionsZTestResult {
        statistic: r.statistic,
        p_value: r.p_value,
        proportions: r.proportions,
    })
    .map_err(to_py_err)
}

fn confint_method_from_str(s: &str) -> PyResult<::inferust::proportion::ConfintMethod> {
    match s {
        "normal" => Ok(::inferust::proportion::ConfintMethod::Normal),
        "wilson" => Ok(::inferust::proportion::ConfintMethod::Wilson),
        "beta" => Ok(::inferust::proportion::ConfintMethod::ClopperPearson),
        "agresti_coull" => Ok(::inferust::proportion::ConfintMethod::AgrestiCoull),
        "jeffreys" => Ok(::inferust::proportion::ConfintMethod::Jeffreys),
        other => Err(to_py_err(format!(
            "unknown confint method '{other}' (expected 'normal', 'wilson', 'beta', 'agresti_coull', or 'jeffreys')"
        ))),
    }
}

/// Confidence interval for a binomial proportion. Returns `(lower, upper)`.
///
/// `method` is one of `"normal"`, `"wilson"`, `"beta"` (Clopper-Pearson),
/// `"agresti_coull"`, or `"jeffreys"`.
#[pyfunction]
#[pyo3(signature = (count, nobs, alpha, method="normal"))]
fn proportion_confint(count: u64, nobs: u64, alpha: f64, method: &str) -> PyResult<(f64, f64)> {
    ::inferust::proportion::proportion_confint(count, nobs, alpha, confint_method_from_str(method)?)
        .map_err(to_py_err)
}

/// Cohen's h effect size for two proportions.
#[pyfunction]
fn proportion_effectsize(prop1: f64, prop2: f64) -> PyResult<f64> {
    ::inferust::proportion::proportion_effectsize(prop1, prop2).map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// SVG plotting
// ═══════════════════════════════════════════════════════════════════════

fn plot_options_from_rust(
    width: usize,
    height: usize,
    title: String,
    x_label: String,
    y_label: String,
    color: String,
    background: String,
) -> ::inferust::graphics::PlotOptions {
    ::inferust::graphics::PlotOptions {
        width,
        height,
        title,
        x_label,
        y_label,
        color,
        background,
    }
}

/// Options shared by the SVG plot functions.
#[pyclass(module = "inferust")]
#[derive(Clone)]
struct PlotOptions {
    #[pyo3(get, set)]
    width: usize,
    #[pyo3(get, set)]
    height: usize,
    #[pyo3(get, set)]
    title: String,
    #[pyo3(get, set)]
    x_label: String,
    #[pyo3(get, set)]
    y_label: String,
    #[pyo3(get, set)]
    color: String,
    #[pyo3(get, set)]
    background: String,
}

#[pymethods]
impl PlotOptions {
    #[new]
    #[pyo3(signature = (
        width=720, height=420, title="".to_string(), x_label="".to_string(),
        y_label="".to_string(), color="#2563eb".to_string(), background="#ffffff".to_string()
    ))]
    fn new(
        width: usize,
        height: usize,
        title: String,
        x_label: String,
        y_label: String,
        color: String,
        background: String,
    ) -> Self {
        PlotOptions {
            width,
            height,
            title,
            x_label,
            y_label,
            color,
            background,
        }
    }
}

impl PlotOptions {
    fn to_rust(&self) -> ::inferust::graphics::PlotOptions {
        plot_options_from_rust(
            self.width,
            self.height,
            self.title.clone(),
            self.x_label.clone(),
            self.y_label.clone(),
            self.color.clone(),
            self.background.clone(),
        )
    }
}

/// Render a line plot (SVG string) for values observed at integer positions.
#[pyfunction]
#[pyo3(signature = (y, options=None))]
fn line_plot_svg(y: Vec<f64>, options: Option<PlotOptions>) -> PyResult<String> {
    let opts = options.unwrap_or_else(|| {
        PlotOptions::new(
            720,
            420,
            String::new(),
            String::new(),
            String::new(),
            "#2563eb".into(),
            "#ffffff".into(),
        )
    });
    ::inferust::graphics::line_plot_svg(&y, opts.to_rust()).map_err(to_py_err)
}

/// Render an x/y scatter plot (SVG string).
#[pyfunction]
#[pyo3(signature = (x, y, options=None))]
fn scatter_plot_svg(x: Vec<f64>, y: Vec<f64>, options: Option<PlotOptions>) -> PyResult<String> {
    let opts = options.unwrap_or_else(|| {
        PlotOptions::new(
            720,
            420,
            String::new(),
            String::new(),
            String::new(),
            "#2563eb".into(),
            "#ffffff".into(),
        )
    });
    ::inferust::graphics::scatter_plot_svg(&x, &y, opts.to_rust()).map_err(to_py_err)
}

/// Render residuals against fitted values (SVG string), with a zero line.
#[pyfunction]
#[pyo3(signature = (fitted, residuals, options=None))]
fn residual_plot_svg(
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    options: Option<PlotOptions>,
) -> PyResult<String> {
    let opts = options.unwrap_or_else(|| {
        PlotOptions::new(
            720,
            420,
            String::new(),
            String::new(),
            String::new(),
            "#2563eb".into(),
            "#ffffff".into(),
        )
    });
    ::inferust::graphics::residual_plot_svg(&fitted, &residuals, opts.to_rust()).map_err(to_py_err)
}

/// Render an autocorrelation bar chart (SVG string) for ACF values.
#[pyfunction]
#[pyo3(signature = (acf, options=None))]
fn acf_plot_svg(acf: Vec<f64>, options: Option<PlotOptions>) -> PyResult<String> {
    let opts = options.unwrap_or_else(|| {
        PlotOptions::new(
            720,
            420,
            String::new(),
            String::new(),
            String::new(),
            "#2563eb".into(),
            "#ffffff".into(),
        )
    });
    ::inferust::graphics::acf_plot_svg(&acf, opts.to_rust()).map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Full-featured SVG/ASCII plot builder
// ═══════════════════════════════════════════════════════════════════════

#[derive(Clone)]
enum PlotOp {
    Line(Vec<f64>, Vec<f64>, String),
    Scatter(Vec<f64>, Vec<f64>, String),
    Bar(Vec<f64>, Vec<f64>, String),
    Step(Vec<f64>, Vec<f64>, String),
    Band(Vec<f64>, Vec<f64>, Vec<f64>),
    HLine(f64, bool),
}

/// Full-featured SVG/ASCII plot builder: line, scatter, bar, step, band,
/// and horizontal reference-line series.
///
/// >>> import inferust
/// >>> plot = inferust.Plot()
/// >>> plot.title("Example")
/// >>> plot.line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0], "y = x^2")
/// >>> svg = plot.to_svg()
#[pyclass(module = "inferust")]
#[derive(Default, Clone)]
struct Plot {
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    width: Option<f64>,
    height: Option<f64>,
    ops: Vec<PlotOp>,
}

#[pymethods]
impl Plot {
    #[new]
    fn new() -> Self {
        Plot::default()
    }

    fn title(&mut self, title: String) {
        self.title = Some(title);
    }

    fn xlabel(&mut self, label: String) {
        self.xlabel = Some(label);
    }

    fn ylabel(&mut self, label: String) {
        self.ylabel = Some(label);
    }

    fn width(&mut self, width: f64) {
        self.width = Some(width);
    }

    fn height(&mut self, height: f64) {
        self.height = Some(height);
    }

    #[pyo3(signature = (x, y, label=""))]
    fn line(&mut self, x: Vec<f64>, y: Vec<f64>, label: &str) {
        self.ops.push(PlotOp::Line(x, y, label.to_string()));
    }

    #[pyo3(signature = (x, y, label=""))]
    fn scatter(&mut self, x: Vec<f64>, y: Vec<f64>, label: &str) {
        self.ops.push(PlotOp::Scatter(x, y, label.to_string()));
    }

    #[pyo3(signature = (x, heights, label=""))]
    fn bar(&mut self, x: Vec<f64>, heights: Vec<f64>, label: &str) {
        self.ops.push(PlotOp::Bar(x, heights, label.to_string()));
    }

    #[pyo3(signature = (x, y, label=""))]
    fn step(&mut self, x: Vec<f64>, y: Vec<f64>, label: &str) {
        self.ops.push(PlotOp::Step(x, y, label.to_string()));
    }

    fn band(&mut self, x: Vec<f64>, lo: Vec<f64>, hi: Vec<f64>) {
        self.ops.push(PlotOp::Band(x, lo, hi));
    }

    #[pyo3(signature = (y, dashed=false))]
    fn hline(&mut self, y: f64, dashed: bool) {
        self.ops.push(PlotOp::HLine(y, dashed));
    }

    fn to_svg(&self) -> String {
        self.build().to_svg()
    }

    fn save(&self, path: &str) -> PyResult<()> {
        self.build().save(path).map_err(to_py_err)
    }
}

impl Plot {
    fn build(&self) -> ::inferust::plot::Plot {
        let mut plot = ::inferust::plot::Plot::new();
        if let Some(t) = &self.title {
            plot = plot.title(t.clone());
        }
        if let Some(l) = &self.xlabel {
            plot = plot.xlabel(l.clone());
        }
        if let Some(l) = &self.ylabel {
            plot = plot.ylabel(l.clone());
        }
        if let Some(w) = self.width {
            plot = plot.width(w);
        }
        if let Some(h) = self.height {
            plot = plot.height(h);
        }
        for op in &self.ops {
            plot = match op {
                PlotOp::Line(x, y, label) => plot.line(x, y, label.clone()),
                PlotOp::Scatter(x, y, label) => plot.scatter(x, y, label.clone()),
                PlotOp::Bar(x, heights, label) => plot.bar(x, heights, label.clone()),
                PlotOp::Step(x, y, label) => plot.step(x, y, label.clone()),
                PlotOp::Band(x, lo, hi) => plot.band(x, lo, hi),
                PlotOp::HLine(y, dashed) => plot.hline(*y, *dashed),
            };
        }
        plot
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Parametric AFT survival regression
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting an [`AftRegression`] model.
#[pyclass(module = "inferust")]
struct AftResult {
    #[pyo3(get)]
    distribution: String,
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    std_errors: Vec<f64>,
    #[pyo3(get)]
    scale: f64,
    #[pyo3(get)]
    log_scale_std_error: Option<f64>,
    #[pyo3(get)]
    log_likelihood: f64,
    #[pyo3(get)]
    n_obs: usize,
    #[pyo3(get)]
    n_events: usize,
    inner: ::inferust::survival::AftResult,
}

#[pymethods]
impl AftResult {
    fn predict_log_time(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict_log_time(&x).map_err(to_py_err)
    }

    fn predict_median_time(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict_median_time(&x).map_err(to_py_err)
    }

    fn print_summary(&self) {
        self.inner.print_summary();
    }
}

fn aft_result_from_rust(result: ::inferust::survival::AftResult) -> AftResult {
    use ::inferust::survival::AftDistribution;
    let distribution = match result.distribution {
        AftDistribution::Weibull => "weibull",
        AftDistribution::LogNormal => "log_normal",
        AftDistribution::Exponential => "exponential",
    }
    .to_string();
    AftResult {
        distribution,
        feature_names: result.feature_names.clone(),
        coefficients: result.coefficients.clone(),
        std_errors: result.std_errors.clone(),
        scale: result.scale,
        log_scale_std_error: result.log_scale_std_error,
        log_likelihood: result.log_likelihood,
        n_obs: result.n_obs,
        n_events: result.n_events,
        inner: result,
    }
}

/// Parametric accelerated failure time (AFT) survival regression, matching
/// `lifelines.WeibullAFTFitter` / `LogNormalAFTFitter` in spirit.
///
/// `distribution` is one of `"weibull"`, `"log_normal"`, or `"exponential"`.
///
/// >>> import inferust
/// >>> model = inferust.AftRegression("weibull")
/// >>> result = model.fit(times, events, x)
#[pyclass(module = "inferust")]
struct AftRegression {
    distribution: String,
    feature_names: Option<Vec<String>>,
    max_iter: usize,
}

#[pymethods]
impl AftRegression {
    #[new]
    #[pyo3(signature = (distribution, feature_names=None, max_iter=200))]
    fn new(
        distribution: &str,
        feature_names: Option<Vec<String>>,
        max_iter: usize,
    ) -> PyResult<Self> {
        match distribution {
            "weibull" | "log_normal" | "exponential" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "distribution must be \"weibull\", \"log_normal\", or \"exponential\", got {other:?}"
                )));
            }
        }
        Ok(AftRegression {
            distribution: distribution.to_string(),
            feature_names,
            max_iter,
        })
    }

    fn fit(&self, times: Vec<f64>, events: Vec<u8>, x: Vec<Vec<f64>>) -> PyResult<AftResult> {
        use ::inferust::survival::{AftDistribution, AftRegression as RsAftRegression};
        let dist = match self.distribution.as_str() {
            "weibull" => AftDistribution::Weibull,
            "log_normal" => AftDistribution::LogNormal,
            _ => AftDistribution::Exponential,
        };
        let mut model = RsAftRegression::new(dist).max_iter(self.max_iter);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        model
            .fit(&times, &events, &x)
            .map(aft_result_from_rust)
            .map_err(to_py_err)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Partial least squares regression
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting a [`PlsRegression`] model.
#[pyclass(module = "inferust")]
struct PlsResult {
    #[pyo3(get)]
    feature_names: Vec<String>,
    #[pyo3(get)]
    n_components: usize,
    #[pyo3(get)]
    coefficients: Vec<f64>,
    #[pyo3(get)]
    intercept: f64,
    #[pyo3(get)]
    x_scores: Vec<Vec<f64>>,
    #[pyo3(get)]
    x_loadings: Vec<Vec<f64>>,
    #[pyo3(get)]
    explained_variance_ratio: Vec<f64>,
    inner: ::inferust::pls::PlsResult,
}

#[pymethods]
impl PlsResult {
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Partial least squares (PLS) regression via NIPALS, matching
/// `sklearn.cross_decomposition.PLSRegression` for a single response.
///
/// >>> import inferust
/// >>> model = inferust.PlsRegression(n_components=2)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct PlsRegression {
    n_components: usize,
    feature_names: Option<Vec<String>>,
    scale: bool,
}

#[pymethods]
impl PlsRegression {
    #[new]
    #[pyo3(signature = (n_components, feature_names=None, scale=true))]
    fn new(n_components: usize, feature_names: Option<Vec<String>>, scale: bool) -> Self {
        PlsRegression {
            n_components,
            feature_names,
            scale,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<PlsResult> {
        let mut model = ::inferust::pls::PlsRegression::new(self.n_components);
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        if !self.scale {
            model = model.no_scaling();
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(PlsResult {
            feature_names: result.feature_names.clone(),
            n_components: result.n_components,
            coefficients: result.coefficients.clone(),
            intercept: result.intercept,
            x_scores: result.x_scores.clone(),
            x_loadings: result.x_loadings.clone(),
            explained_variance_ratio: result.explained_variance_ratio.clone(),
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Clustering: KMeans and AgglomerativeClustering
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting a [`KMeans`] model.
#[pyclass(module = "inferust")]
struct KMeansResult {
    #[pyo3(get)]
    centroids: Vec<Vec<f64>>,
    #[pyo3(get)]
    labels: Vec<usize>,
    #[pyo3(get)]
    inertia: f64,
    #[pyo3(get)]
    n_iter: usize,
    inner: ::inferust::cluster::KMeansResult,
}

#[pymethods]
impl KMeansResult {
    fn predict(&self, x: Vec<Vec<f64>>) -> Vec<usize> {
        self.inner.predict(&x)
    }
}

/// K-means clustering (k-means++ init, multi-restart Lloyd's algorithm),
/// matching `sklearn.cluster.KMeans`.
///
/// >>> import inferust
/// >>> model = inferust.KMeans(k=3, n_init=10)
/// >>> result = model.fit(x)
#[pyclass(module = "inferust")]
struct KMeans {
    k: usize,
    max_iter: usize,
    n_init: usize,
    seed: Option<u64>,
}

#[pymethods]
impl KMeans {
    #[new]
    #[pyo3(signature = (k, max_iter=300, n_init=10, seed=None))]
    fn new(k: usize, max_iter: usize, n_init: usize, seed: Option<u64>) -> Self {
        KMeans {
            k,
            max_iter,
            n_init,
            seed,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>) -> PyResult<KMeansResult> {
        let mut model = ::inferust::cluster::KMeans::new(self.k)
            .max_iter(self.max_iter)
            .n_init(self.n_init);
        if let Some(seed) = self.seed {
            model = model.with_seed(seed);
        }
        let result = model.fit(&x).map_err(to_py_err)?;
        Ok(KMeansResult {
            centroids: result.centroids.clone(),
            labels: result.labels.clone(),
            inertia: result.inertia,
            n_iter: result.n_iter,
            inner: result,
        })
    }
}

/// Result of fitting an [`AgglomerativeClustering`] model.
#[pyclass(module = "inferust")]
struct AgglomerativeResult {
    inner: ::inferust::cluster::AgglomerativeResult,
}

#[pymethods]
impl AgglomerativeResult {
    /// Dendrogram merge history as `(left, right, distance, size)` tuples.
    #[getter]
    fn merges(&self) -> Vec<(usize, usize, f64, usize)> {
        self.inner
            .merges
            .iter()
            .map(|m| (m.left, m.right, m.distance, m.size))
            .collect()
    }

    /// Flat cluster labels for a cut producing exactly `n_clusters` groups.
    fn labels(&self, n_clusters: usize) -> PyResult<Vec<usize>> {
        self.inner.labels(n_clusters).map_err(to_py_err)
    }
}

/// Agglomerative hierarchical clustering, matching
/// `sklearn.cluster.AgglomerativeClustering`.
///
/// `linkage` is one of `"single"`, `"complete"`, `"average"`, or `"ward"`.
///
/// >>> import inferust
/// >>> model = inferust.AgglomerativeClustering(linkage="ward")
/// >>> result = model.fit(x)
/// >>> labels = result.labels(n_clusters=2)
#[pyclass(module = "inferust")]
struct AgglomerativeClustering {
    linkage: String,
}

#[pymethods]
impl AgglomerativeClustering {
    #[new]
    #[pyo3(signature = (linkage="ward"))]
    fn new(linkage: &str) -> PyResult<Self> {
        match linkage {
            "single" | "complete" | "average" | "ward" => {}
            other => {
                return Err(PyValueError::new_err(format!(
                    "linkage must be \"single\", \"complete\", \"average\", or \"ward\", got {other:?}"
                )));
            }
        }
        Ok(AgglomerativeClustering {
            linkage: linkage.to_string(),
        })
    }

    fn fit(&self, x: Vec<Vec<f64>>) -> PyResult<AgglomerativeResult> {
        use ::inferust::cluster::Linkage;
        let linkage = match self.linkage.as_str() {
            "single" => Linkage::Single,
            "complete" => Linkage::Complete,
            "average" => Linkage::Average,
            _ => Linkage::Ward,
        };
        let inner = ::inferust::cluster::AgglomerativeClustering::new(linkage)
            .fit(&x)
            .map_err(to_py_err)?;
        Ok(AgglomerativeResult { inner })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// CART decision trees and random forests
// ═══════════════════════════════════════════════════════════════════════

/// Result of fitting a [`DecisionTreeRegressor`] or [`DecisionTreeClassifier`].
#[pyclass(module = "inferust")]
struct DecisionTreeResult {
    #[pyo3(get)]
    feature_importances: Vec<f64>,
    inner: ::inferust::tree::DecisionTreeResult,
}

#[pymethods]
impl DecisionTreeResult {
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// CART regression tree (variance-reduction splits), matching
/// `sklearn.tree.DecisionTreeRegressor`.
///
/// >>> import inferust
/// >>> model = inferust.DecisionTreeRegressor(max_depth=4)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct DecisionTreeRegressor {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
}

#[pymethods]
impl DecisionTreeRegressor {
    #[new]
    #[pyo3(signature = (max_depth=10, min_samples_split=2, min_samples_leaf=1))]
    fn new(max_depth: usize, min_samples_split: usize, min_samples_leaf: usize) -> Self {
        DecisionTreeRegressor {
            max_depth,
            min_samples_split,
            min_samples_leaf,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<DecisionTreeResult> {
        let model = ::inferust::tree::DecisionTreeRegressor::new()
            .max_depth(self.max_depth)
            .min_samples_split(self.min_samples_split)
            .min_samples_leaf(self.min_samples_leaf);
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(DecisionTreeResult {
            feature_importances: result.feature_importances.clone(),
            inner: result,
        })
    }
}

/// CART classification tree for a binary (0/1) response (Gini impurity),
/// matching `sklearn.tree.DecisionTreeClassifier`.
///
/// >>> import inferust
/// >>> model = inferust.DecisionTreeClassifier(max_depth=4)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct DecisionTreeClassifier {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
}

#[pymethods]
impl DecisionTreeClassifier {
    #[new]
    #[pyo3(signature = (max_depth=10, min_samples_split=2, min_samples_leaf=1))]
    fn new(max_depth: usize, min_samples_split: usize, min_samples_leaf: usize) -> Self {
        DecisionTreeClassifier {
            max_depth,
            min_samples_split,
            min_samples_leaf,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<DecisionTreeResult> {
        let model = ::inferust::tree::DecisionTreeClassifier::new()
            .max_depth(self.max_depth)
            .min_samples_split(self.min_samples_split)
            .min_samples_leaf(self.min_samples_leaf);
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(DecisionTreeResult {
            feature_importances: result.feature_importances.clone(),
            inner: result,
        })
    }
}

/// Result of fitting a [`RandomForest`].
#[pyclass(module = "inferust")]
struct RandomForestResult {
    #[pyo3(get)]
    feature_importances: Vec<f64>,
    inner: ::inferust::tree::RandomForestResult,
}

#[pymethods]
impl RandomForestResult {
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&x).map_err(to_py_err)
    }
}

/// Bootstrap-aggregated CART ensemble (regression or classification),
/// matching `sklearn.ensemble.RandomForestRegressor` /
/// `RandomForestClassifier`.
///
/// >>> import inferust
/// >>> model = inferust.RandomForest(n_trees=100, classifier=False)
/// >>> result = model.fit(x, y)
#[pyclass(module = "inferust")]
struct RandomForest {
    n_trees: usize,
    classifier: bool,
    max_depth: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    seed: u64,
}

#[pymethods]
impl RandomForest {
    #[new]
    #[pyo3(signature = (n_trees=100, classifier=false, max_depth=10, min_samples_leaf=1, max_features=None, seed=42))]
    fn new(
        n_trees: usize,
        classifier: bool,
        max_depth: usize,
        min_samples_leaf: usize,
        max_features: Option<usize>,
        seed: u64,
    ) -> Self {
        RandomForest {
            n_trees,
            classifier,
            max_depth,
            min_samples_leaf,
            max_features,
            seed,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<RandomForestResult> {
        let mut model = if self.classifier {
            ::inferust::tree::RandomForest::classifier(self.n_trees)
        } else {
            ::inferust::tree::RandomForest::regressor(self.n_trees)
        };
        model = model
            .max_depth(self.max_depth)
            .min_samples_leaf(self.min_samples_leaf)
            .with_seed(self.seed);
        if let Some(mf) = self.max_features {
            model = model.max_features(mf);
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(RandomForestResult {
            feature_importances: result.feature_importances.clone(),
            inner: result,
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Cross-validation, bootstrap, and permutation-test utilities
// ═══════════════════════════════════════════════════════════════════════

/// Split `n` observation indices into `k` folds, matching
/// `sklearn.model_selection.KFold`. Returns a list of `(train_idx, test_idx)`
/// tuples.
///
/// >>> import inferust
/// >>> folds = inferust.k_fold_split(100, k=5, shuffle=True, seed=0)
#[pyfunction]
#[pyo3(signature = (n, k, shuffle=false, seed=0))]
fn k_fold_split(
    n: usize,
    k: usize,
    shuffle: bool,
    seed: u64,
) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
    ::inferust::evaluation::k_fold_split(n, k, shuffle, seed).map_err(to_py_err)
}

/// Split `n` observation indices into train/test index sets, matching
/// `sklearn.model_selection.train_test_split`.
///
/// >>> import inferust
/// >>> train_idx, test_idx = inferust.train_test_split(100, test_fraction=0.2, shuffle=True, seed=0)
#[pyfunction]
#[pyo3(signature = (n, test_fraction=0.25, shuffle=false, seed=0))]
fn train_test_split(
    n: usize,
    test_fraction: f64,
    shuffle: bool,
    seed: u64,
) -> PyResult<(Vec<usize>, Vec<usize>)> {
    ::inferust::evaluation::train_test_split(n, test_fraction, shuffle, seed).map_err(to_py_err)
}

/// Bootstrap percentile confidence interval for an arbitrary statistic,
/// matching `scipy.stats.bootstrap` in spirit.
///
/// `statistic` is a Python callable `f(sample: list[float]) -> float`.
///
/// >>> import inferust
/// >>> inferust.bootstrap_statistic_interval(data, lambda s: sum(s) / len(s), resamples=2000, alpha=0.05, seed=0)
#[pyfunction]
#[pyo3(signature = (data, statistic, resamples=2000, alpha=0.05, seed=0))]
fn bootstrap_statistic_interval(
    py: Python<'_>,
    data: Vec<f64>,
    statistic: PyObject,
    resamples: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<BootstrapIntervalResult> {
    let call = |sample: &[f64]| -> f64 {
        statistic
            .call1(py, (sample.to_vec(),))
            .and_then(|v| v.extract::<f64>(py))
            .expect("statistic callable must return a float")
    };
    let result =
        ::inferust::evaluation::bootstrap_statistic_interval(&data, call, resamples, alpha, seed)
            .map_err(to_py_err)?;
    Ok(BootstrapIntervalResult {
        estimate: result.estimate,
        lower: result.lower,
        upper: result.upper,
    })
}

/// Two-sample permutation test for a difference-in-statistic null
/// hypothesis, matching `scipy.stats.permutation_test` in spirit. Returns
/// `(observed_statistic, p_value)`.
///
/// `statistic` is a Python callable `f(a: list[float], b: list[float]) -> float`.
///
/// >>> import inferust
/// >>> stat, p = inferust.permutation_test(a, b, lambda x, y: sum(x)/len(x) - sum(y)/len(y), n_permutations=2000, seed=0)
#[pyfunction]
#[pyo3(signature = (group_a, group_b, statistic, n_permutations=2000, seed=0))]
fn permutation_test(
    py: Python<'_>,
    group_a: Vec<f64>,
    group_b: Vec<f64>,
    statistic: PyObject,
    n_permutations: usize,
    seed: u64,
) -> PyResult<(f64, f64)> {
    let call = |a: &[f64], b: &[f64]| -> f64 {
        statistic
            .call1(py, (a.to_vec(), b.to_vec()))
            .and_then(|v| v.extract::<f64>(py))
            .expect("statistic callable must return a float")
    };
    ::inferust::evaluation::permutation_test(&group_a, &group_b, call, n_permutations, seed)
        .map_err(to_py_err)
}

// ═══════════════════════════════════════════════════════════════════════
// Automatic ARIMA order selection
// ═══════════════════════════════════════════════════════════════════════

fn arima_result_from_rust(result: ::inferust::time_series::ArimaResult) -> ArimaResult {
    ArimaResult {
        intercept: result.intercept,
        ar_coefficients: result.ar_coefficients.clone(),
        ma_coefficients: result.ma_coefficients.clone(),
        fitted_values: result.fitted_values.clone(),
        residuals: result.residuals.clone(),
        sigma2: result.sigma2,
        log_likelihood: result.log_likelihood,
        aic: result.aic,
        bic: result.bic,
        n: result.n,
        p: result.p,
        d: result.d,
        q: result.q,
        inner: result,
    }
}

/// Result of an [`auto_arima`] order search.
#[pyclass(module = "inferust")]
struct AutoArimaResult {
    #[pyo3(get)]
    best_order: (usize, usize, usize),
    #[pyo3(get)]
    best_fit: Py<ArimaResult>,
    #[pyo3(get)]
    candidates: Vec<((usize, usize, usize), f64)>,
}

/// Automatic `(p, d, q)` order selection for [`Arima`], matching
/// `pmdarima.auto_arima` / R's `forecast::auto.arima` in spirit: `d` is
/// chosen via repeated ADF testing, then `p` and `q` are chosen by an
/// exhaustive AIC/BIC grid search (not a stepwise heuristic).
///
/// `criterion` is `"aic"` (default) or `"bic"`.
///
/// >>> import inferust
/// >>> result = inferust.auto_arima(y, max_p=5, max_d=2, max_q=5, criterion="aic")
/// >>> result.best_order
#[pyfunction]
#[pyo3(signature = (y, max_p=5, max_d=2, max_q=5, criterion="aic"))]
fn auto_arima(
    py: Python<'_>,
    y: Vec<f64>,
    max_p: usize,
    max_d: usize,
    max_q: usize,
    criterion: &str,
) -> PyResult<AutoArimaResult> {
    use ::inferust::time_series::InformationCriterion;
    let criterion = match criterion {
        "aic" => InformationCriterion::Aic,
        "bic" => InformationCriterion::Bic,
        other => {
            return Err(PyValueError::new_err(format!(
                "criterion must be \"aic\" or \"bic\", got {other:?}"
            )));
        }
    };
    let result = ::inferust::time_series::auto_arima(&y, max_p, max_d, max_q, criterion)
        .map_err(to_py_err)?;
    Ok(AutoArimaResult {
        best_order: result.best_order,
        best_fit: Py::new(py, arima_result_from_rust(result.best_fit))?,
        candidates: result.candidates.clone(),
    })
}

#[pymodule]
fn inferust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Ols>()?;
    m.add_class::<OlsResult>()?;
    m.add_class::<OlsDiagnostics>()?;
    m.add_class::<OlsInfluence>()?;
    m.add_class::<Wls>()?;
    m.add_class::<RegularizedResult>()?;
    m.add_class::<Ridge>()?;
    m.add_class::<Lasso>()?;
    m.add_class::<ElasticNet>()?;
    m.add_class::<RollingOlsResult>()?;
    m.add_class::<RollingOls>()?;
    m.add_class::<RecursiveOlsResult>()?;
    m.add_class::<RecursiveOls>()?;
    m.add_class::<GlsResult>()?;
    m.add_class::<Gls>()?;
    m.add_class::<Fgls>()?;
    m.add_class::<QuantileRegressionResult>()?;
    m.add_class::<QuantileRegression>()?;
    m.add_class::<Logistic>()?;
    m.add_class::<LogisticResult>()?;
    m.add_class::<Poisson>()?;
    m.add_class::<PoissonResult>()?;
    m.add_class::<Gamma>()?;
    m.add_class::<GammaResult>()?;
    m.add_class::<Tweedie>()?;
    m.add_class::<TweedieResult>()?;
    m.add_class::<InverseGaussian>()?;
    m.add_class::<InverseGaussianResult>()?;
    m.add_class::<GlmResiduals>()?;
    m.add_class::<LikelihoodRatioTest>()?;
    m.add_class::<BinaryClassificationMetrics>()?;
    m.add_class::<GlmPredictionInterval>()?;
    m.add_class::<LogisticMarginalEffect>()?;
    m.add_class::<AutoRegressive>()?;
    m.add_class::<AutoRegressiveResult>()?;
    m.add_class::<Probit>()?;
    m.add_class::<ProbitResult>()?;
    m.add_class::<NegativeBinomial>()?;
    m.add_class::<NegativeBinomialResult>()?;
    m.add_class::<MultinomialLogit>()?;
    m.add_class::<MultinomialLogitResult>()?;
    m.add_class::<OrderedLogit>()?;
    m.add_class::<OrderedLogitResult>()?;
    m.add_class::<ZeroInflatedPoisson>()?;
    m.add_class::<ZeroInflatedPoissonResult>()?;
    m.add_class::<ZeroInflatedNegativeBinomial>()?;
    m.add_class::<ZeroInflatedNegativeBinomialResult>()?;
    m.add_class::<KaplanMeier>()?;
    m.add_class::<KaplanMeierResult>()?;
    m.add_class::<LogRankResult>()?;
    m.add_function(wrap_pyfunction!(log_rank_test, m)?)?;
    m.add_class::<KmStep>()?;
    m.add_class::<CoxPh>()?;
    m.add_class::<CoxPhResult>()?;
    m.add_class::<MixedLinear>()?;
    m.add_class::<MixedLinearResult>()?;
    m.add_class::<GlmmBinomial>()?;
    m.add_class::<GlmmPoisson>()?;
    m.add_class::<GlmmGamma>()?;
    m.add_class::<GlmmNegativeBinomial>()?;
    m.add_class::<GlmmResult>()?;
    m.add_class::<GlmmSlopeResult>()?;
    m.add_class::<Gee>()?;
    m.add_class::<GeeResult>()?;
    m.add_class::<Arima>()?;
    m.add_class::<ArimaResult>()?;
    m.add_class::<Var>()?;
    m.add_class::<VarResult>()?;
    m.add_class::<ForecastResult>()?;
    m.add_function(wrap_pyfunction!(sarima_forecast_standard_errors, m)?)?;
    m.add_function(wrap_pyfunction!(acf, m)?)?;
    m.add_function(wrap_pyfunction!(pacf, m)?)?;
    m.add_class::<LjungBoxResult>()?;
    m.add_function(wrap_pyfunction!(ljung_box, m)?)?;
    m.add_class::<AdfResult>()?;
    m.add_function(wrap_pyfunction!(adf_test, m)?)?;
    m.add_class::<KpssResult>()?;
    m.add_function(wrap_pyfunction!(kpss_test, m)?)?;
    m.add_class::<GrangerCausalityResult>()?;
    m.add_function(wrap_pyfunction!(granger_causality, m)?)?;
    m.add_class::<EngleGrangerResult>()?;
    m.add_function(wrap_pyfunction!(engle_granger, m)?)?;
    m.add_class::<PanelOls>()?;
    m.add_class::<PanelReResult>()?;
    m.add_class::<HausmanResult>()?;
    m.add_class::<DataFrame>()?;
    m.add_class::<Prediction>()?;
    m.add_class::<OlsFormulaFit>()?;
    m.add_class::<LogisticFormulaFit>()?;
    m.add_class::<ProbitFormulaFit>()?;
    m.add_class::<NegativeBinomialFormulaFit>()?;
    m.add_class::<GlmFormulaFit>()?;
    m.add_class::<Sarima>()?;
    m.add_class::<SarimaResult>()?;
    m.add_class::<Sarimax>()?;
    m.add_class::<SarimaxResult>()?;
    m.add_class::<Vecm>()?;
    m.add_class::<VecmResult>()?;
    m.add_class::<Varmax>()?;
    m.add_class::<VarmaxResult>()?;
    m.add_class::<TTestResult>()?;
    m.add_class::<ChiSqResult>()?;
    m.add_class::<MannWhitneyResult>()?;
    m.add_class::<KruskalWallisResult>()?;
    m.add_class::<KsResult>()?;
    m.add_class::<ShapiroWilkResult>()?;
    m.add_class::<WilcoxonSignedRankResult>()?;
    m.add_class::<SignTestResult>()?;
    m.add_class::<AndersonDarlingResult>()?;
    m.add_class::<LillieforsResult>()?;
    m.add_class::<AnovaResult>()?;
    m.add_class::<TwoWayAnovaRow>()?;
    m.add_class::<TwoWayAnovaResult>()?;
    m.add_class::<MultiTestResult>()?;
    m.add_class::<TukeyComparison>()?;
    m.add_class::<TukeyHsdResult>()?;
    m.add_class::<WaldTestResult>()?;
    m.add_class::<Table2x2Result>()?;
    m.add_class::<McNemarResult>()?;
    m.add_class::<CmhResult>()?;
    m.add_class::<VifResult>()?;
    m.add_class::<DiagnosticTestResult>()?;
    m.add_function(wrap_pyfunction!(ttest_one_sample, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_two_sample, m)?)?;
    m.add_function(wrap_pyfunction!(ttest_paired, m)?)?;
    m.add_function(wrap_pyfunction!(chisq_goodness_of_fit, m)?)?;
    m.add_function(wrap_pyfunction!(chisq_independence, m)?)?;
    m.add_function(wrap_pyfunction!(mann_whitney, m)?)?;
    m.add_function(wrap_pyfunction!(kruskal_wallis, m)?)?;
    m.add_function(wrap_pyfunction!(ks_one_sample, m)?)?;
    m.add_function(wrap_pyfunction!(ks_two_sample, m)?)?;
    m.add_function(wrap_pyfunction!(shapiro_wilk, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxon_signed_rank, m)?)?;
    m.add_function(wrap_pyfunction!(sign_test, m)?)?;
    m.add_function(wrap_pyfunction!(anderson_darling, m)?)?;
    m.add_function(wrap_pyfunction!(lilliefors, m)?)?;
    m.add_function(wrap_pyfunction!(anova_one_way, m)?)?;
    m.add_function(wrap_pyfunction!(anova_two_way, m)?)?;
    m.add_function(wrap_pyfunction!(multicomp_adjust, m)?)?;
    m.add_function(wrap_pyfunction!(tukey_hsd, m)?)?;
    m.add_function(wrap_pyfunction!(studentized_range_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(studentized_range_p_value, m)?)?;
    m.add_function(wrap_pyfunction!(studentized_range_critical_value, m)?)?;
    m.add_function(wrap_pyfunction!(wald_linear, m)?)?;
    m.add_function(wrap_pyfunction!(table2x2, m)?)?;
    m.add_function(wrap_pyfunction!(odds_ratio_ci, m)?)?;
    m.add_function(wrap_pyfunction!(mcnemar, m)?)?;
    m.add_function(wrap_pyfunction!(cochran_mantel_haenszel, m)?)?;
    m.add_function(wrap_pyfunction!(variance_inflation_factors, m)?)?;
    m.add_function(wrap_pyfunction!(breusch_pagan, m)?)?;
    m.add_function(wrap_pyfunction!(white_test, m)?)?;
    m.add_function(wrap_pyfunction!(reset_test, m)?)?;
    m.add_class::<Gam>()?;
    m.add_class::<GamResult>()?;
    m.add_class::<LogisticGam>()?;
    m.add_class::<LogisticGamResult>()?;
    m.add_class::<PoissonGam>()?;
    m.add_class::<PoissonGamResult>()?;
    m.add_class::<Iv2Sls>()?;
    m.add_class::<IvRegressionResult>()?;
    m.add_class::<LocalLevelModel>()?;
    m.add_class::<LocalLevelResult>()?;
    m.add_class::<ManovaResult>()?;
    m.add_class::<PcaResult>()?;
    m.add_function(wrap_pyfunction!(one_way_manova, m)?)?;
    m.add_function(wrap_pyfunction!(pca, m)?)?;
    m.add_class::<ImputationResult>()?;
    m.add_class::<MiceImputer>()?;
    m.add_class::<IpwResult>()?;
    m.add_class::<BalanceDiagnostic>()?;
    m.add_class::<PropensityScore>()?;
    m.add_function(wrap_pyfunction!(balance_diagnostics, m)?)?;
    m.add_class::<RegressionMetricsResult>()?;
    m.add_function(wrap_pyfunction!(regression_metrics, m)?)?;
    m.add_class::<ConfusionMatrixResult>()?;
    m.add_function(wrap_pyfunction!(confusion_matrix, m)?)?;
    m.add_class::<BootstrapIntervalResult>()?;
    m.add_function(wrap_pyfunction!(bootstrap_mean_interval, m)?)?;
    m.add_class::<RobustLinearResult>()?;
    m.add_class::<RobustLinearModel>()?;
    m.add_function(wrap_pyfunction!(pearson, m)?)?;
    m.add_function(wrap_pyfunction!(spearman, m)?)?;
    m.add_function(wrap_pyfunction!(correlation_matrix, m)?)?;
    m.add_class::<Summary>()?;
    m.add_function(wrap_pyfunction!(describe, m)?)?;
    m.add_class::<ExponentialSmoothingResult>()?;
    m.add_class::<ExponentialSmoothing>()?;
    m.add_class::<SimpleExpSmoothing>()?;
    m.add_class::<DecompositionResult>()?;
    m.add_function(wrap_pyfunction!(seasonal_decompose, m)?)?;
    m.add_class::<StlResult>()?;
    m.add_class::<Stl>()?;
    m.add_class::<TTestPower>()?;
    m.add_class::<TTestIndPower>()?;
    m.add_class::<NormalIndPower>()?;
    m.add_class::<FTestAnovaPower>()?;
    m.add_function(wrap_pyfunction!(noncentral_t_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(noncentral_f_cdf, m)?)?;
    m.add_class::<ProportionsZTestResult>()?;
    m.add_function(wrap_pyfunction!(proportions_ztest, m)?)?;
    m.add_function(wrap_pyfunction!(proportion_confint, m)?)?;
    m.add_function(wrap_pyfunction!(proportion_effectsize, m)?)?;
    m.add_class::<PlotOptions>()?;
    m.add_function(wrap_pyfunction!(line_plot_svg, m)?)?;
    m.add_function(wrap_pyfunction!(scatter_plot_svg, m)?)?;
    m.add_function(wrap_pyfunction!(residual_plot_svg, m)?)?;
    m.add_function(wrap_pyfunction!(acf_plot_svg, m)?)?;
    m.add_class::<Plot>()?;
    m.add_class::<AftResult>()?;
    m.add_class::<AftRegression>()?;
    m.add_class::<PlsResult>()?;
    m.add_class::<PlsRegression>()?;
    m.add_class::<KMeansResult>()?;
    m.add_class::<KMeans>()?;
    m.add_class::<AgglomerativeResult>()?;
    m.add_class::<AgglomerativeClustering>()?;
    m.add_class::<DecisionTreeResult>()?;
    m.add_class::<DecisionTreeRegressor>()?;
    m.add_class::<DecisionTreeClassifier>()?;
    m.add_class::<RandomForestResult>()?;
    m.add_class::<RandomForest>()?;
    m.add_function(wrap_pyfunction!(k_fold_split, m)?)?;
    m.add_function(wrap_pyfunction!(train_test_split, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_statistic_interval, m)?)?;
    m.add_function(wrap_pyfunction!(permutation_test, m)?)?;
    m.add_class::<AutoArimaResult>()?;
    m.add_function(wrap_pyfunction!(auto_arima, m)?)?;
    Ok(())
}
