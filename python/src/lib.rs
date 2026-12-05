//! PyO3 bindings for inferust: a first slice of the crate's models exposed
//! to Python (OLS, logistic GLM, Poisson GLM). More models follow the same
//! pattern and can be added incrementally without breaking this surface.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::inferust::glm::{Logistic as RsLogistic, Poisson as RsPoisson};
use ::inferust::regression::Ols as RsOls;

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

#[pymodule]
fn inferust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Ols>()?;
    m.add_class::<OlsResult>()?;
    m.add_class::<Logistic>()?;
    m.add_class::<LogisticResult>()?;
    m.add_class::<Poisson>()?;
    m.add_class::<PoissonResult>()?;
    Ok(())
}
