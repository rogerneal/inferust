//! PyO3 bindings for inferust: a first slice of the crate's models exposed
//! to Python (OLS, logistic GLM, Poisson GLM). More models follow the same
//! pattern and can be added incrementally without breaking this surface.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::inferust::discrete::{
    MultinomialLogit as RsMultinomialLogit, NegativeBinomial as RsNegativeBinomial,
    OrderedLogit as RsOrderedLogit, Probit as RsProbit,
    ZeroInflatedPoisson as RsZeroInflatedPoisson,
};
use ::inferust::gee::{
    Gee as RsGee, GeeFamily as RsGeeFamily, WorkingCorrelation as RsWorkingCorrelation,
};
use ::inferust::glm::{
    Gamma as RsGamma, InverseGaussian as RsInverseGaussian, Logistic as RsLogistic,
    Poisson as RsPoisson,
};
use ::inferust::mixed::MixedLinearModel as RsMixedLinearModel;
use ::inferust::regression::{Ols as RsOls, Wls as RsWls};
use ::inferust::survival::{CoxPh as RsCoxPh, KaplanMeier as RsKaplanMeier};

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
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
    condition_number: f64,
    #[pyo3(get)]
    fitted_values: Vec<f64>,
    #[pyo3(get)]
    residuals: Vec<f64>,
    #[pyo3(get)]
    feature_names: Vec<String>,
    summary_text: String,
}

#[pymethods]
impl OlsResult {
    fn summary(&self) -> String {
        self.summary_text.clone()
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
#[pyclass(module = "inferust")]
struct Ols {
    add_intercept: bool,
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl Ols {
    #[new]
    #[pyo3(signature = (add_intercept=true, feature_names=None))]
    fn new(add_intercept: bool, feature_names: Option<Vec<String>>) -> Self {
        Ols {
            add_intercept,
            feature_names,
        }
    }

    fn fit(&self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<OlsResult> {
        let mut model = RsOls::new();
        if !self.add_intercept {
            model = model.no_intercept();
        }
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
        }
        let result = model.fit(&x, &y).map_err(to_py_err)?;
        Ok(OlsResult {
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
            condition_number: result.condition_number,
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            feature_names: result.feature_names.clone(),
            summary_text: result.summary(),
        })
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
        Ok(OlsResult {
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
            condition_number: result.condition_number,
            fitted_values: result.fitted_values.clone(),
            residuals: result.residuals.clone(),
            feature_names: result.feature_names.clone(),
            summary_text: result.summary(),
        })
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
        Ok(LogisticResult {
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
        })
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
        Ok(PoissonResult {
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
        })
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
        Ok(GammaResult {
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
        Ok(InverseGaussianResult {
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
        })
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
        Ok(ProbitResult {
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
        })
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
        Ok(MultinomialLogitResult {
            coefficients: result.coefficients.clone(),
            std_errors: result.std_errors.clone(),
            z_statistics: result.z_statistics.clone(),
            p_values: result.p_values.clone(),
            log_likelihood: result.log_likelihood,
            aic: result.aic,
            bic: result.bic,
            feature_names: result.feature_names.clone(),
        })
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
        Ok(OrderedLogitResult {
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
        })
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
/// >>> import inferust
/// >>> model = inferust.CoxPh()
/// >>> result = model.fit(times, events, x)
#[pyclass(module = "inferust")]
struct CoxPh {
    feature_names: Option<Vec<String>>,
}

#[pymethods]
impl CoxPh {
    #[new]
    #[pyo3(signature = (feature_names=None))]
    fn new(feature_names: Option<Vec<String>>) -> Self {
        CoxPh { feature_names }
    }

    fn fit(&self, times: Vec<f64>, events: Vec<usize>, x: Vec<Vec<f64>>) -> PyResult<CoxPhResult> {
        let mut model = RsCoxPh::new();
        if let Some(names) = &self.feature_names {
            model = model.with_feature_names(names.clone());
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

#[pymodule]
fn inferust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Ols>()?;
    m.add_class::<OlsResult>()?;
    m.add_class::<Wls>()?;
    m.add_class::<Logistic>()?;
    m.add_class::<LogisticResult>()?;
    m.add_class::<Poisson>()?;
    m.add_class::<PoissonResult>()?;
    m.add_class::<Gamma>()?;
    m.add_class::<GammaResult>()?;
    m.add_class::<InverseGaussian>()?;
    m.add_class::<InverseGaussianResult>()?;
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
    m.add_class::<KaplanMeier>()?;
    m.add_class::<KaplanMeierResult>()?;
    m.add_class::<KmStep>()?;
    m.add_class::<CoxPh>()?;
    m.add_class::<CoxPhResult>()?;
    m.add_class::<MixedLinear>()?;
    m.add_class::<MixedLinearResult>()?;
    m.add_class::<Gee>()?;
    m.add_class::<GeeResult>()?;
    Ok(())
}
