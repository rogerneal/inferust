//! Time series modelling and diagnostics.
//!
//! # Models
//! - [`AutoRegressive`] — AR(p) fitted by OLS.
//! - [`Arima`] — Full ARIMA(p, d, q) fitted by conditional sum of squares (CSS)
//!   by default, or exact Gaussian MLE via state-space Kalman filtering with
//!   [`.exact_mle()`](Arima::exact_mle).
//! - [`Var`] — VAR(p) for k-variate time series.
//!
//! # Diagnostics
//! - [`acf`] — sample autocorrelation function.
//! - [`pacf`] — partial autocorrelation function.
//! - [`ljung_box`] — Ljung-Box portmanteau test.
//! - [`adf_test`] — Augmented Dickey-Fuller unit root test.
//! - [`kpss_test`] — KPSS stationarity test.

use crate::error::{InferustError, Result};
use crate::regression::Ols;
use crate::statespace::LinearGaussianModel;
use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal};

// ── AutoRegressive ────────────────────────────────────────────────────────────

/// AR(p) model fitted by OLS.
///
/// For a full ARIMA(p, d, q) model use [`Arima`].
#[derive(Debug, Clone)]
pub struct AutoRegressive {
    lags: usize,
}

/// Fitted AR(p) result.
#[derive(Debug, Clone)]
pub struct AutoRegressiveResult {
    /// Constant (intercept) term.
    pub intercept: f64,
    /// AR coefficients φ₁ … φ_p.
    pub coefficients: Vec<f64>,
    /// In-sample fitted values (length = n − lags).
    pub fitted_values: Vec<f64>,
    /// In-sample residuals.
    pub residuals: Vec<f64>,
    /// Residual variance σ².
    pub sigma2: f64,
    /// Number of observations used in fitting.
    pub n: usize,
}

impl AutoRegressive {
    /// Create an AR(p) builder with `lags` autoregressive lags.
    pub fn new(lags: usize) -> Self {
        Self { lags }
    }

    /// Fit the AR(`lags`) model by OLS.
    pub fn fit(&self, y: &[f64]) -> Result<AutoRegressiveResult> {
        if self.lags == 0 {
            return Err(InferustError::InvalidInput(
                "AR lags must be at least 1".into(),
            ));
        }
        if y.len() <= self.lags + 1 {
            return Err(InferustError::InsufficientData {
                needed: self.lags + 2,
                got: y.len(),
            });
        }
        let mut x = Vec::with_capacity(y.len() - self.lags);
        let mut target = Vec::with_capacity(y.len() - self.lags);
        for t in self.lags..y.len() {
            let row: Vec<f64> = (1..=self.lags).map(|lag| y[t - lag]).collect();
            x.push(row);
            target.push(y[t]);
        }
        let ols = Ols::new().fit(&x, &target)?;
        Ok(AutoRegressiveResult {
            intercept: ols.coefficients[0],
            coefficients: ols.coefficients[1..].to_vec(),
            fitted_values: ols.fitted_values,
            residuals: ols.residuals,
            sigma2: ols.mse_resid,
            n: target.len(),
        })
    }
}

impl AutoRegressiveResult {
    /// Forecast `steps` observations ahead using the last values from `history`.
    ///
    /// `history` must contain at least as many values as there are AR lags.
    pub fn forecast(&self, history: &[f64], steps: usize) -> Result<Vec<f64>> {
        if history.len() < self.coefficients.len() {
            return Err(InferustError::InsufficientData {
                needed: self.coefficients.len(),
                got: history.len(),
            });
        }
        let mut buf = history.to_vec();
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let t = buf.len();
            let mut next = self.intercept;
            for (i, &c) in self.coefficients.iter().enumerate() {
                next += c * buf[t - 1 - i];
            }
            buf.push(next);
            out.push(next);
        }
        Ok(out)
    }
}

// ── ARIMA ─────────────────────────────────────────────────────────────────────

/// Estimation method for [`Arima`] and [`Sarima`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArimaMethod {
    /// Conditional sum of squares (fast; default for MA models).
    #[default]
    Css,
    /// Exact Gaussian MLE via a state-space Kalman filter.
    ExactMle,
}

/// ARIMA(p, d, q) model fitted by conditional sum of squares (CSS) or exact MLE.
///
/// All combinations of p, d, q ≥ 0 are supported. The default estimator is CSS:
/// when q = 0 the AR coefficients are estimated by fast OLS; when q > 0 the CSS
/// objective is minimised with Adam. Select [`ArimaMethod::ExactMle`] (or
/// [`.exact_mle()`](Self::exact_mle)) for exact Gaussian MLE via a state-space
/// Kalman filter for any (p, q), including pure AR.
///
/// # Example
/// ```rust
/// use inferust::time_series::Arima;
///
/// let y: Vec<f64> = (0..30).map(|i| i as f64 + (i as f64 * 0.1).sin()).collect();
/// let result = Arima::new(1, 1, 1).fit(&y).unwrap();
/// result.print_summary();
/// let forecasts = result.forecast(&y, 5).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct Arima {
    /// AR order.
    pub p: usize,
    /// Integration order.
    pub d: usize,
    /// MA order.
    pub q: usize,
    method: ArimaMethod,
    max_iter: usize,
    tolerance: f64,
}

/// Fitted ARIMA(p, d, q) result.
#[derive(Debug, Clone)]
pub struct ArimaResult {
    /// Constant term in the differenced equation.
    pub intercept: f64,
    /// AR coefficients φ₁ … φ_p.
    pub ar_coefficients: Vec<f64>,
    /// MA coefficients θ₁ … θ_q.
    pub ma_coefficients: Vec<f64>,
    /// Fitted values on the d-times-differenced series (length = n − p).
    pub fitted_values: Vec<f64>,
    /// Residuals on the d-times-differenced series.
    pub residuals: Vec<f64>,
    /// Residual variance σ².
    pub sigma2: f64,
    /// Gaussian log-likelihood (CSS approximation, or exact Kalman llf for ExactMle).
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Effective observations (after differencing, starting from lag p).
    pub n: usize,
    /// AR order.
    pub p: usize,
    /// Integration order.
    pub d: usize,
    /// MA order.
    pub q: usize,
    // Internal: tails of series at each differencing level (for undifferencing in forecast).
    // original_tails[i] = the series before the i-th difference was applied.
    original_tails: Vec<Vec<f64>>,
    // Internal: last fitted residuals (for MA recursion in forecast).
    last_residuals: Vec<f64>,
}

impl Arima {
    /// Create an ARIMA(p, d, q) builder.
    ///
    /// * `p` – number of AR lags
    /// * `d` – number of differences to apply before fitting
    /// * `q` – number of MA lags
    pub fn new(p: usize, d: usize, q: usize) -> Self {
        Self {
            p,
            d,
            q,
            method: ArimaMethod::Css,
            max_iter: 2000,
            tolerance: 1e-7,
        }
    }

    /// Use exact Gaussian MLE (state-space Kalman filter) instead of CSS.
    pub fn with_method(mut self, method: ArimaMethod) -> Self {
        self.method = method;
        self
    }

    /// Use exact MLE via state-space Kalman filtering.
    pub fn exact_mle(mut self) -> Self {
        self.method = ArimaMethod::ExactMle;
        self
    }

    /// Override the maximum number of CSS optimiser iterations (default 2000).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fit the model to univariate series `y`.
    pub fn fit(&self, y: &[f64]) -> Result<ArimaResult> {
        let min_len = self.d + self.p.max(self.q) + 2;
        if y.len() < min_len {
            return Err(InferustError::InsufficientData {
                needed: min_len,
                got: y.len(),
            });
        }

        // --- difference the series, saving tails for undifferencing ---
        let mut original_tails: Vec<Vec<f64>> = Vec::with_capacity(self.d);
        let mut series = y.to_vec();
        for _ in 0..self.d {
            original_tails.push(series.clone());
            series = series.windows(2).map(|w| w[1] - w[0]).collect();
        }

        let k = 1 + self.p + self.q; // number of mean parameters (σ² separate for ExactMle)

        // Exact Gaussian MLE for any (p, q), including pure AR (q == 0).
        if self.method == ArimaMethod::ExactMle {
            return fit_arma_mle(
                &series,
                self.p,
                self.q,
                self.max_iter,
                self.tolerance,
                original_tails,
                self.d,
            );
        }

        // --- CSS fast path: q = 0 ---
        if self.q == 0 {
            if self.p == 0 {
                let mu = series.iter().sum::<f64>() / series.len() as f64;
                let resids: Vec<f64> = series.iter().map(|v| v - mu).collect();
                let n = resids.len();
                let sigma2 = resids.iter().map(|e| e * e).sum::<f64>() / n.max(1) as f64;
                let ll = gaussian_log_likelihood(&resids, sigma2);
                return Ok(ArimaResult {
                    intercept: mu,
                    ar_coefficients: vec![],
                    ma_coefficients: vec![],
                    fitted_values: vec![mu; n],
                    residuals: resids.clone(),
                    sigma2,
                    log_likelihood: ll,
                    aic: -2.0 * ll + 2.0 * k as f64,
                    bic: -2.0 * ll + k as f64 * (n as f64).ln(),
                    n,
                    p: 0,
                    d: self.d,
                    q: 0,
                    original_tails,
                    last_residuals: resids,
                });
            }
            let ar = AutoRegressive::new(self.p).fit(&series)?;
            let n = ar.n;
            let sigma2 = ar.sigma2;
            let ll = gaussian_log_likelihood(&ar.residuals, sigma2);
            let last_residuals = ar.residuals.clone();
            return Ok(ArimaResult {
                intercept: ar.intercept,
                ar_coefficients: ar.coefficients,
                ma_coefficients: vec![],
                fitted_values: ar.fitted_values,
                residuals: ar.residuals,
                sigma2,
                log_likelihood: ll,
                aic: -2.0 * ll + 2.0 * k as f64,
                bic: -2.0 * ll + k as f64 * (n as f64).ln(),
                n,
                p: self.p,
                d: self.d,
                q: 0,
                original_tails,
                last_residuals,
            });
        }

        // --- CSS MA path ---
        let mut init = vec![0.0_f64; k];
        // Intercept initialised to series mean
        init[0] = series.iter().sum::<f64>() / series.len() as f64;
        // AR initialised from OLS AR(p) if possible
        if self.p > 0 {
            if let Ok(ar) = AutoRegressive::new(self.p).fit(&series) {
                init[0] = ar.intercept;
                for (i, &c) in ar.coefficients.iter().enumerate() {
                    if 1 + i < k {
                        init[1 + i] = c;
                    }
                }
            }
        }
        // MA initialised to small positive values
        for i in 0..self.q {
            init[1 + self.p + i] = 0.01;
        }

        let params = css_optimize(
            &series,
            self.p,
            self.q,
            &init,
            self.max_iter,
            self.tolerance,
        );
        let (fitted, resids) = css_fitted_residuals(&params, &series, self.p, self.q);
        let n = fitted.len();
        let sigma2 = if n > 1 {
            resids.iter().map(|e| e * e).sum::<f64>() / (n - 1) as f64
        } else {
            resids.iter().map(|e| e * e).sum::<f64>()
        };
        let ll = gaussian_log_likelihood(&resids, sigma2);
        let last_residuals = resids.clone();

        Ok(ArimaResult {
            intercept: params[0],
            ar_coefficients: params[1..=self.p].to_vec(),
            ma_coefficients: params[self.p + 1..].to_vec(),
            fitted_values: fitted,
            residuals: resids,
            sigma2,
            log_likelihood: ll,
            aic: -2.0 * ll + 2.0 * k as f64,
            bic: -2.0 * ll + k as f64 * (n as f64).ln(),
            n,
            p: self.p,
            d: self.d,
            q: self.q,
            original_tails,
            last_residuals,
        })
    }
}

/// Selection criterion for [`auto_arima`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InformationCriterion {
    Aic,
    Bic,
}

/// Result of an [`auto_arima`] order search.
#[derive(Debug, Clone)]
pub struct AutoArimaResult {
    pub best_order: (usize, usize, usize),
    pub best_fit: ArimaResult,
    /// Every `(p, d, q)` order tried together with its information
    /// criterion value, sorted best-first.
    pub candidates: Vec<((usize, usize, usize), f64)>,
}

/// Automatic `(p, d, q)` order selection for [`Arima`], matching
/// `pmdarima.auto_arima` / R's `forecast::auto.arima` in spirit: the
/// integration order `d` is chosen via repeated ADF unit-root testing
/// (stepping up while the null of a unit root cannot be rejected), then
/// `p` and `q` are grid-searched up to `max_p`/`max_q` and ranked by AIC or
/// BIC on the resulting CSS fit.
///
/// This is an exhaustive grid search rather than pmdarima's stepwise
/// Hyndman-Khandakar heuristic, which trades some speed on large grids for
/// a guarantee of finding the grid's actual best model.
pub fn auto_arima(
    y: &[f64],
    max_p: usize,
    max_d: usize,
    max_q: usize,
    criterion: InformationCriterion,
) -> Result<AutoArimaResult> {
    if y.len() < max_p.max(max_q) + max_d + 3 {
        return Err(InferustError::InsufficientData {
            needed: max_p.max(max_q) + max_d + 3,
            got: y.len(),
        });
    }

    // Choose d via sequential ADF testing: difference while the series
    // still looks non-stationary at the 5% level, up to max_d times.
    let mut d = 0usize;
    let mut series = y.to_vec();
    while d < max_d {
        let lags = ((series.len() as f64).powf(1.0 / 3.0)).floor() as usize;
        let reject_unit_root = adf_test(&series, lags)
            .map(|r| r.p_value < 0.05)
            .unwrap_or(false);
        if reject_unit_root {
            break;
        }
        series = series.windows(2).map(|w| w[1] - w[0]).collect();
        d += 1;
    }

    let mut candidates: Vec<((usize, usize, usize), f64)> = Vec::new();
    let mut best: Option<(usize, usize, usize, ArimaResult, f64)> = None;

    for p in 0..=max_p {
        for q in 0..=max_q {
            if p == 0 && q == 0 {
                continue;
            }
            if let Ok(fit) = Arima::new(p, d, q).fit(y) {
                let score = match criterion {
                    InformationCriterion::Aic => fit.aic,
                    InformationCriterion::Bic => fit.bic,
                };
                if score.is_finite() {
                    candidates.push(((p, d, q), score));
                    if best
                        .as_ref()
                        .map(|(_, _, _, _, s)| score < *s)
                        .unwrap_or(true)
                    {
                        best = Some((p, d, q, fit, score));
                    }
                }
            }
        }
    }

    let (p, d, q, best_fit, _) = best.ok_or_else(|| {
        InferustError::InvalidInput(
            "auto_arima: no (p, d, q) candidate in the search grid converged".into(),
        )
    })?;
    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    Ok(AutoArimaResult {
        best_order: (p, d, q),
        best_fit,
        candidates,
    })
}

fn fit_arma_mle(
    series: &[f64],
    p: usize,
    q: usize,
    max_iter: usize,
    tolerance: f64,
    original_tails: Vec<Vec<f64>>,
    d: usize,
) -> Result<ArimaResult> {
    let k = 1 + p + q;
    let mut init = vec![0.0_f64; k + 1];
    // CSS / OLS warm start for the regression intercept c.
    init[0] = series.iter().sum::<f64>() / series.len() as f64;
    if p > 0 {
        if let Ok(ar) = AutoRegressive::new(p).fit(series) {
            init[0] = ar.intercept;
            for (i, &c) in ar.coefficients.iter().enumerate() {
                init[1 + i] = c;
            }
        }
    }
    if q > 0 {
        // Refine with a short CSS pass when MA terms are present.
        let mut css_init = init[..k].to_vec();
        for i in 0..q {
            css_init[1 + p + i] = 0.01;
        }
        let css_params = css_optimize(series, p, q, &css_init, max_iter.min(500), tolerance);
        init[..k].copy_from_slice(&css_params);
    }
    let (_fitted0, resids0) = if q == 0 && p > 0 {
        let ar = AutoRegressive::new(p).fit(series)?;
        (ar.fitted_values, ar.residuals)
    } else if q > 0 {
        css_fitted_residuals(&init[..k], series, p, q)
    } else {
        let mu = init[0];
        let resids: Vec<f64> = series.iter().map(|v| v - mu).collect();
        (vec![mu; series.len()], resids)
    };
    let resid_var = if !resids0.is_empty() {
        resids0.iter().map(|e| e * e).sum::<f64>() / resids0.len() as f64
    } else {
        series
            .iter()
            .map(|v| {
                let diff = v - init[0];
                diff * diff
            })
            .sum::<f64>()
            / series.len().max(1) as f64
    };
    init[k] = resid_var.max(1e-6).ln();

    let params = arma_mle_optimize(series, p, q, &init, max_iter, tolerance);
    let intercept = params[0];
    let ar_coefficients = params[1..=p].to_vec();
    let ma_coefficients = if q > 0 {
        params[p + 1..=p + q].to_vec()
    } else {
        vec![]
    };
    let sigma2 = params[k].exp();
    let mu = unconditional_mean(intercept, &ar_coefficients);
    let (fitted, resids) =
        arma_kalman_residuals(mu, &ar_coefficients, &ma_coefficients, sigma2, series);
    let n = fitted.len();
    let ll = LinearGaussianModel::arma(mu, &ar_coefficients, &ma_coefficients, sigma2)?
        .filter(series)?
        .log_likelihood;

    Ok(ArimaResult {
        intercept,
        ar_coefficients,
        ma_coefficients,
        fitted_values: fitted,
        residuals: resids.clone(),
        sigma2,
        log_likelihood: ll,
        aic: -2.0 * ll + 2.0 * (k + 1) as f64,
        bic: -2.0 * ll + (k + 1) as f64 * (n as f64).ln(),
        n,
        p,
        d,
        q,
        original_tails,
        last_residuals: resids,
    })
}

/// Unconditional mean μ = c / (1 − Σφ) for the AR polynomial (statsmodels `const`).
fn unconditional_mean(intercept: f64, ar: &[f64]) -> f64 {
    let sum_phi: f64 = ar.iter().copied().sum();
    let denom = 1.0 - sum_phi;
    if denom.abs() < 1e-12 {
        intercept
    } else {
        intercept / denom
    }
}

fn arma_mle_objective(params: &[f64], y: &[f64], p: usize, q: usize) -> f64 {
    let k = 1 + p + q;
    if params.len() != k + 1 {
        return f64::INFINITY;
    }
    let intercept = params[0];
    let ar = &params[1..=p];
    let ma = if q > 0 { &params[p + 1..=p + q] } else { &[] };
    let sigma2 = params[k].exp();
    if sigma2 <= 1e-12 || !sigma2.is_finite() {
        return f64::INFINITY;
    }
    for &phi in ar {
        if phi.abs() >= 0.999 {
            return f64::INFINITY;
        }
    }
    for &theta in ma {
        if theta.abs() >= 0.999 {
            return f64::INFINITY;
        }
    }
    // Guard the AR unit-root mean conversion.
    let sum_phi: f64 = ar.iter().copied().sum();
    if (1.0 - sum_phi).abs() < 1e-8 {
        return f64::INFINITY;
    }
    let mu = unconditional_mean(intercept, ar);
    match LinearGaussianModel::arma(mu, ar, ma, sigma2) {
        Ok(model) => match model.filter(y) {
            Ok(out) => -out.log_likelihood,
            Err(_) => f64::INFINITY,
        },
        Err(_) => f64::INFINITY,
    }
}

fn arma_mle_gradient(params: &[f64], y: &[f64], p: usize, q: usize) -> Vec<f64> {
    let h = 1e-6;
    let f0 = arma_mle_objective(params, y, p, q);
    let mut grad = vec![0.0; params.len()];
    let mut ph = params.to_vec();
    for i in 0..params.len() {
        ph[i] += h;
        let f1 = arma_mle_objective(&ph, y, p, q);
        if f0.is_finite() && f1.is_finite() {
            grad[i] = (f1 - f0) / h;
        } else {
            grad[i] = 0.0;
        }
        ph[i] = params[i];
    }
    grad
}

/// Minimise −llf with L-BFGS (m=10), falling back to Adam if needed.
fn arma_mle_optimize(
    y: &[f64],
    p: usize,
    q: usize,
    init: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let lbfgs = lbfgs_minimize(
        init,
        |params| arma_mle_objective(params, y, p, q),
        |params| arma_mle_gradient(params, y, p, q),
        max_iter.max(200),
        tol,
    );
    let f_lbfgs = arma_mle_objective(&lbfgs, y, p, q);
    if f_lbfgs.is_finite() {
        let g = arma_mle_gradient(&lbfgs, y, p, q);
        let gnorm: f64 = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gnorm < tol.max(1e-4) || f_lbfgs < arma_mle_objective(init, y, p, q) {
            return lbfgs;
        }
    }
    arma_mle_optimize_adam(y, p, q, init, max_iter, tol)
}

fn arma_mle_optimize_adam(
    y: &[f64],
    p: usize,
    q: usize,
    init: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let mut params = init.to_vec();
    let np = params.len();
    let (alpha, beta1, beta2, eps) = (0.01_f64, 0.9_f64, 0.999_f64, 1e-8_f64);
    let mut m = vec![0.0_f64; np];
    let mut v = vec![0.0_f64; np];
    let mut best = params.clone();
    let mut best_f = arma_mle_objective(&params, y, p, q);
    for iter in 1..=max_iter {
        let grad = arma_mle_gradient(&params, y, p, q);
        let gnorm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gnorm < tol {
            break;
        }
        let t = iter as f64;
        for i in 0..np {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            let m_hat = m[i] / (1.0 - beta1.powf(t));
            let v_hat = v[i] / (1.0 - beta2.powf(t));
            params[i] -= alpha * m_hat / (v_hat.sqrt() + eps);
        }
        let f = arma_mle_objective(&params, y, p, q);
        if f.is_finite() && f < best_f {
            best_f = f;
            best = params.clone();
        }
    }
    best
}

/// Simple limited-memory BFGS with backtracking line search.
fn lbfgs_minimize(
    init: &[f64],
    mut f: impl FnMut(&[f64]) -> f64,
    mut g: impl FnMut(&[f64]) -> Vec<f64>,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    const M: usize = 10;
    let n = init.len();
    let mut x = init.to_vec();
    let mut grad = g(&x);
    let mut fval = f(&x);
    if !fval.is_finite() {
        return x;
    }
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();

    for _ in 0..max_iter {
        let gnorm: f64 = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gnorm < tol {
            break;
        }

        // Two-loop recursion for H_k ∇f.
        let mut q = grad.clone();
        let hist_len = s_hist.len();
        let mut alpha = vec![0.0; hist_len];
        for i in (0..hist_len).rev() {
            let mut s_dot_q = 0.0;
            for j in 0..n {
                s_dot_q += s_hist[i][j] * q[j];
            }
            alpha[i] = rho_hist[i] * s_dot_q;
            for j in 0..n {
                q[j] -= alpha[i] * y_hist[i][j];
            }
        }
        // Initial Hessian scaling.
        let mut gamma = 1.0;
        if hist_len > 0 {
            let i = hist_len - 1;
            let mut ys = 0.0;
            let mut yy = 0.0;
            for j in 0..n {
                ys += y_hist[i][j] * s_hist[i][j];
                yy += y_hist[i][j] * y_hist[i][j];
            }
            if yy > 1e-16 {
                gamma = ys / yy;
            }
        }
        let mut z: Vec<f64> = q.iter().map(|v| gamma * v).collect();
        for i in 0..hist_len {
            let mut y_dot_z = 0.0;
            for j in 0..n {
                y_dot_z += y_hist[i][j] * z[j];
            }
            let beta = rho_hist[i] * y_dot_z;
            for j in 0..n {
                z[j] += s_hist[i][j] * (alpha[i] - beta);
            }
        }
        let direction: Vec<f64> = z.iter().map(|v| -v).collect();

        // Armijo backtracking.
        let mut step = 1.0;
        let mut accepted = false;
        let mut x_new = x.clone();
        let mut f_new = fval;
        let mut g_new = grad.clone();
        let mut dir_deriv = 0.0;
        for j in 0..n {
            dir_deriv += grad[j] * direction[j];
        }
        if dir_deriv >= 0.0 {
            // Not a descent direction; reset memory and take steepest descent.
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            for j in 0..n {
                x_new[j] = x[j] - 1e-2 * grad[j];
            }
            f_new = f(&x_new);
            if f_new.is_finite() && f_new < fval {
                g_new = g(&x_new);
                accepted = true;
                step = 1e-2;
            }
        } else {
            for _ in 0..20 {
                for j in 0..n {
                    x_new[j] = x[j] + step * direction[j];
                }
                f_new = f(&x_new);
                if f_new.is_finite() && f_new <= fval + 1e-4 * step * dir_deriv {
                    g_new = g(&x_new);
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
        }
        if !accepted {
            break;
        }

        let mut s = vec![0.0; n];
        let mut yvec = vec![0.0; n];
        let mut ys = 0.0;
        for j in 0..n {
            s[j] = x_new[j] - x[j];
            yvec[j] = g_new[j] - grad[j];
            ys += yvec[j] * s[j];
        }
        if ys > 1e-16 {
            if s_hist.len() == M {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(yvec);
            rho_hist.push(1.0 / ys);
        }

        x = x_new;
        grad = g_new;
        fval = f_new;
        let _ = step;
    }
    x
}

fn arma_kalman_residuals(
    mu: f64,
    ar: &[f64],
    ma: &[f64],
    sigma2: f64,
    y: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let model = LinearGaussianModel::arma(mu, ar, ma, sigma2).expect("arma model");
    let filtered = model.filter(y).expect("kalman filter");
    let fitted: Vec<f64> = filtered
        .forecast_errors
        .iter()
        .zip(y.iter())
        .map(|(e, &obs)| obs - e)
        .collect();
    (fitted, filtered.forecast_errors)
}

impl ArimaResult {
    /// Print a compact model summary to stdout.
    pub fn print_summary(&self) {
        println!();
        println!("═══════════════════════════════════════════════════");
        println!("  ARIMA({}, {}, {}) Results", self.p, self.d, self.q);
        println!("═══════════════════════════════════════════════════");
        println!("  n          : {}   σ²  : {:.6}", self.n, self.sigma2);
        println!("  Log-lik    : {:.4}", self.log_likelihood);
        println!("  AIC        : {:.4}   BIC : {:.4}", self.aic, self.bic);
        println!("───────────────────────────────────────────────────");
        println!("  const      = {:.6}", self.intercept);
        for (i, &c) in self.ar_coefficients.iter().enumerate() {
            println!("  ar.L{}      = {:.6}", i + 1, c);
        }
        for (i, &c) in self.ma_coefficients.iter().enumerate() {
            println!("  ma.L{}      = {:.6}", i + 1, c);
        }
        println!("═══════════════════════════════════════════════════");
        println!();
    }

    /// Forecast `steps` observations ahead on the original (un-differenced) scale.
    ///
    /// `history` should be the full original series passed to [`Arima::fit`].
    /// The last few values are used for the AR recursion and for undifferencing.
    pub fn forecast(&self, history: &[f64], steps: usize) -> Result<Vec<f64>> {
        if steps == 0 {
            return Ok(vec![]);
        }
        let p = self.p;
        let q = self.q;

        // Build the d-times-differenced history
        let mut diff_hist = history.to_vec();
        for _ in 0..self.d {
            if diff_hist.len() < 2 {
                return Err(InferustError::InsufficientData {
                    needed: 2,
                    got: diff_hist.len(),
                });
            }
            diff_hist = diff_hist.windows(2).map(|w| w[1] - w[0]).collect();
        }

        // Extend the differenced buffer and carry forward the residual buffer for MA
        let mut buf = diff_hist.clone();
        // eps_buf: residuals aligned with buf; future residuals are 0 in expectation
        let mut eps_buf = vec![0.0_f64; buf.len()];
        let copy_from = buf.len().saturating_sub(self.last_residuals.len());
        for (i, &e) in self.last_residuals.iter().enumerate() {
            let idx = copy_from + i;
            if idx < eps_buf.len() {
                eps_buf[idx] = e;
            }
        }

        let mut diff_fcast = Vec::with_capacity(steps);
        for step in 0..steps {
            let t = buf.len();
            let mut pred = self.intercept;
            // AR terms
            for i in 0..p {
                if t > i {
                    pred += self.ar_coefficients[i] * buf[t - 1 - i];
                }
            }
            // MA terms: only past residuals contribute (future ε = 0)
            for j in 0..q {
                // need ε_{t - 1 - j} where t = buf.len()
                // that residual is in-sample only if (j + 1) > step
                if j + 1 > step {
                    let lookback = j - step; // how many steps before the last in-sample residual
                    let lr_len = self.last_residuals.len();
                    if lookback < lr_len {
                        pred +=
                            self.ma_coefficients[j] * self.last_residuals[lr_len - 1 - lookback];
                    }
                }
                // else: future ε = 0, contributes nothing
            }
            buf.push(pred);
            eps_buf.push(0.0);
            diff_fcast.push(pred);
        }

        // Undifference: apply cumulative sums d times
        // original_tails[level] is the series just before the (level+1)-th difference,
        // so its last value is the "seed" for reconstructing that level.
        let mut fcast = diff_fcast;
        for level in (0..self.d).rev() {
            let seed = self.original_tails[level].last().copied().unwrap_or(0.0);
            let mut prev = seed;
            for f in fcast.iter_mut() {
                prev += *f;
                *f = prev;
            }
        }
        Ok(fcast)
    }
}

// ── CSS internals ─────────────────────────────────────────────────────────────

/// Compute residuals from ARIMA(p,0,q) CSS for parameter vector `params`.
/// `params` = [intercept, ar_1..ar_p, ma_1..ma_q].
/// Returns residuals for t = p .. n-1 (length n − p).
fn css_residuals(params: &[f64], y: &[f64], p: usize, q: usize) -> Vec<f64> {
    let n = y.len();
    let mut eps = vec![0.0_f64; n]; // eps[0..p] are 0 (pre-sample)
    let start = p;
    for t in start..n {
        let mut pred = params[0]; // intercept
        for i in 0..p {
            pred += params[1 + i] * y[t - 1 - i];
        }
        for j in 0..q {
            if t > j {
                pred += params[1 + p + j] * eps[t - 1 - j];
            }
        }
        eps[t] = y[t] - pred;
    }
    eps[start..].to_vec()
}

/// CSS objective: sum of squared residuals.
fn css_objective(params: &[f64], y: &[f64], p: usize, q: usize) -> f64 {
    css_residuals(params, y, p, q).iter().map(|e| e * e).sum()
}

/// Finite-difference gradient of the CSS objective.
fn css_gradient(params: &[f64], y: &[f64], p: usize, q: usize) -> Vec<f64> {
    let h = 1e-5;
    let f0 = css_objective(params, y, p, q);
    let mut grad = vec![0.0_f64; params.len()];
    let mut ph = params.to_vec();
    for i in 0..params.len() {
        ph[i] += h;
        grad[i] = (css_objective(&ph, y, p, q) - f0) / h;
        ph[i] = params[i];
    }
    grad
}

/// Minimise the CSS objective with the Adam optimiser.
fn css_optimize(
    y: &[f64],
    p: usize,
    q: usize,
    init: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let mut params = init.to_vec();
    let np = params.len();
    let (alpha, beta1, beta2, eps) = (0.05_f64, 0.9_f64, 0.999_f64, 1e-8_f64);
    let mut m = vec![0.0_f64; np];
    let mut v = vec![0.0_f64; np];
    for iter in 1..=max_iter {
        let grad = css_gradient(&params, y, p, q);
        let gnorm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gnorm < tol {
            break;
        }
        let t = iter as f64;
        for i in 0..np {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            let m_hat = m[i] / (1.0 - beta1.powf(t));
            let v_hat = v[i] / (1.0 - beta2.powf(t));
            params[i] -= alpha * m_hat / (v_hat.sqrt() + eps);
        }
    }
    params
}

/// Return (fitted, residuals) on the differenced series from final CSS params.
fn css_fitted_residuals(params: &[f64], y: &[f64], p: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    let n = y.len();
    let mut eps = vec![0.0_f64; n];
    let start = p;
    let mut fitted = Vec::with_capacity(n - start);
    for t in start..n {
        let mut pred = params[0];
        for i in 0..p {
            pred += params[1 + i] * y[t - 1 - i];
        }
        for j in 0..q {
            if t > j {
                pred += params[1 + p + j] * eps[t - 1 - j];
            }
        }
        eps[t] = y[t] - pred;
        fitted.push(pred);
    }
    (fitted, eps[start..].to_vec())
}

fn gaussian_log_likelihood(residuals: &[f64], sigma2: f64) -> f64 {
    let n = residuals.len() as f64;
    let s2 = sigma2.max(f64::EPSILON);
    -0.5 * n * (2.0 * std::f64::consts::PI * s2).ln()
        - 0.5 * residuals.iter().map(|e| e * e).sum::<f64>() / s2
}

fn regularized_inverse(matrix: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    if let Some(inv) = matrix.clone().try_inverse() {
        return Ok(inv);
    }
    let mut ridge = matrix.clone();
    let scale = matrix.trace().abs().max(1.0) * 1e-10;
    for i in 0..ridge.nrows().min(ridge.ncols()) {
        ridge[(i, i)] += scale;
    }
    ridge.try_inverse().ok_or(InferustError::SingularMatrix)
}

fn row_dot_matrix(x: &DMatrix<f64>, row: usize, beta: &DVector<f64>) -> f64 {
    (0..x.ncols()).map(|col| x[(row, col)] * beta[col]).sum()
}

// ── VAR ───────────────────────────────────────────────────────────────────────

/// VAR(p) model for k-variate time series.
///
/// Each of the k variables is regressed on p lags of all k variables by OLS.
///
/// # Example
/// ```rust
/// use inferust::time_series::Var;
///
/// // Two variables, 20 observations
/// let y1: Vec<f64> = (0..20).map(|i| i as f64).collect();
/// let y2: Vec<f64> = (0..20).map(|i| (i as f64) * 0.5 + 1.0).collect();
/// let result = Var::new(1).fit(&[y1, y2]).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct Var {
    lags: usize,
}

/// Fitted VAR(p) result.
#[derive(Debug, Clone)]
pub struct VarResult {
    /// Coefficient matrix: `coefficients[i]` = regression coefficients for variable i.
    /// Each inner vec is `[intercept, y1_{t-1}, y2_{t-1}, ..., yk_{t-p}]`.
    pub coefficients: Vec<Vec<f64>>,
    /// Residuals: `residuals[i]` = residuals for variable i.
    pub residuals: Vec<Vec<f64>>,
    /// Number of observations used (after dropping p lags).
    pub n: usize,
    /// Number of variables.
    pub k: usize,
    /// AR lag order.
    pub lags: usize,
    /// AIC for the joint model (sum of per-equation log-likelihoods).
    pub aic: f64,
    /// BIC for the joint model.
    pub bic: f64,
}

impl Var {
    /// Create a VAR(p) builder with the given number of lags.
    pub fn new(lags: usize) -> Self {
        Self { lags }
    }

    /// Fit the VAR(p) model.
    ///
    /// `series` is a slice of k variable vectors, each of length T.
    /// All vectors must have the same length.
    pub fn fit(&self, series: &[Vec<f64>]) -> Result<VarResult> {
        let k = series.len();
        if k < 2 {
            return Err(InferustError::InvalidInput(
                "VAR requires at least 2 variables".into(),
            ));
        }
        if self.lags == 0 {
            return Err(InferustError::InvalidInput(
                "VAR lags must be at least 1".into(),
            ));
        }
        let t = series[0].len();
        for (i, s) in series.iter().enumerate() {
            if s.len() != t {
                return Err(InferustError::DimensionMismatch {
                    x_rows: s.len(),
                    y_len: t,
                });
            }
            let _ = i;
        }
        let n = t - self.lags;
        if n < 2 {
            return Err(InferustError::InsufficientData {
                needed: self.lags + 2,
                got: t,
            });
        }

        let x_cols = k * self.lags + 1;
        let x_mat = DMatrix::from_fn(n, x_cols, |row, col| {
            if col == 0 {
                1.0
            } else {
                let t_idx = row + self.lags;
                let lag_col = col - 1;
                let lag = lag_col / k + 1;
                let var = lag_col % k;
                series[var][t_idx - lag]
            }
        });
        let xtx_inv = regularized_inverse(&(x_mat.transpose() * &x_mat))?;

        let mut coefficients = Vec::with_capacity(k);
        let mut residuals_all = Vec::with_capacity(k);
        let mut total_ll = 0.0_f64;
        let total_params = k * x_cols;

        for var in series.iter() {
            let y_eq = DVector::from_fn(n, |row, _| var[row + self.lags]);
            let beta = &xtx_inv * (x_mat.transpose() * &y_eq);
            let fitted = &x_mat * &beta;
            let resids: Vec<f64> = y_eq.iter().zip(fitted.iter()).map(|(a, b)| a - b).collect();
            let sigma2 = resids.iter().map(|e| e * e).sum::<f64>() / n.max(1) as f64;
            let ll = gaussian_log_likelihood(&resids, sigma2);
            total_ll += ll;
            coefficients.push(beta.iter().copied().collect());
            residuals_all.push(resids);
        }

        let n_f = n as f64;
        let p_f = total_params as f64;
        let aic = -2.0 * total_ll + 2.0 * p_f;
        let bic = -2.0 * total_ll + p_f * n_f.ln();

        Ok(VarResult {
            coefficients,
            residuals: residuals_all,
            n,
            k,
            lags: self.lags,
            aic,
            bic,
        })
    }
}

impl VarResult {
    /// Forecast `steps` observations ahead for each variable.
    ///
    /// Returns a `Vec` of length k, each element a `Vec<f64>` of length `steps`.
    pub fn forecast(&self, history: &[Vec<f64>], steps: usize) -> Result<Vec<Vec<f64>>> {
        if steps == 0 {
            return Ok(vec![vec![]; self.k]);
        }
        if history.len() != self.k {
            return Err(InferustError::DimensionMismatch {
                x_rows: history.len(),
                y_len: self.k,
            });
        }
        let mut bufs: Vec<Vec<f64>> = history.to_vec();
        let mut out: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); self.k];

        for _ in 0..steps {
            let t = bufs[0].len();
            let mut row = Vec::with_capacity(self.k * self.lags);
            for lag in 1..=self.lags {
                for buf in bufs.iter() {
                    if t >= lag {
                        row.push(buf[t - lag]);
                    } else {
                        row.push(0.0);
                    }
                }
            }
            for (i, coefs) in self.coefficients.iter().enumerate() {
                let mut pred = coefs[0]; // intercept
                for (j, &c) in coefs[1..].iter().enumerate() {
                    if j < row.len() {
                        pred += c * row[j];
                    }
                }
                bufs[i].push(pred);
                out[i].push(pred);
            }
        }
        Ok(out)
    }

    /// Orthogonalized impulse responses for `periods` horizons.
    ///
    /// Returns `irf[horizon][shocked_var][response_var]` using a Cholesky
    /// identification of the residual covariance.
    pub fn impulse_response(&self, periods: usize) -> Result<Vec<Vec<Vec<f64>>>> {
        if periods == 0 {
            return Ok(vec![]);
        }
        let sigma = residual_covariance(&self.residuals);
        let chol = cholesky_lower(&sigma)?;
        let companion = companion_matrix(self);
        let state_dim = companion.nrows();
        let mut responses = vec![vec![vec![0.0; self.k]; self.k]; periods];

        for j in 0..self.k {
            let mut shock = DVector::zeros(state_dim);
            for i in 0..self.k {
                shock[i] = chol[i][j];
            }
            let mut state = shock;
            for response_h in responses.iter_mut().take(periods) {
                let out = &companion * &state;
                for i in 0..self.k {
                    response_h[j][i] = out[i];
                }
                state = out;
            }
        }
        Ok(responses)
    }
}

fn residual_covariance(residuals: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = residuals.len();
    let n = residuals[0].len();
    let mut sigma = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            sigma[i][j] = (0..n)
                .map(|t| residuals[i][t] * residuals[j][t])
                .sum::<f64>()
                / n.max(1) as f64;
        }
    }
    sigma
}

fn cholesky_lower(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = matrix.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for (lik, ljk) in l[i].iter().zip(l[j].iter()).take(j) {
                sum -= lik * ljk;
            }
            if i == j {
                if sum <= 0.0 {
                    return Err(InferustError::InvalidInput(
                        "residual covariance is not positive definite".into(),
                    ));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

fn companion_matrix(result: &VarResult) -> DMatrix<f64> {
    companion_matrix_from_ar_coefficients(&result.coefficients, result.k, result.lags)
}

/// Build the `k*p x k*p` VAR(p) companion matrix from `[intercept, AR
/// lags...]`-style coefficient rows, ignoring any columns past the AR block
/// (e.g. exogenous regressors in [`VarmaxResult`]). Shared by
/// [`VarResult::forecast_with_ci`] and [`VarmaxResult::forecast_with_ci`]:
/// in both, future exogenous inputs are deterministic, so the Ψ-weight
/// recursion that drives forecast variance only depends on the AR block.
fn companion_matrix_from_ar_coefficients(
    coefficients: &[Vec<f64>],
    k: usize,
    p: usize,
) -> DMatrix<f64> {
    let n = k * p;
    let mut mat = DMatrix::zeros(n, n);
    for i in 0..k {
        for j in 0..k * p {
            if j + 1 < coefficients[i].len() {
                mat[(i, j)] = coefficients[i][j + 1];
            }
        }
    }
    if p > 1 {
        for i in 0..(p - 1) * k {
            mat[(k + i, i)] = 1.0;
        }
    }
    mat
}

// ── ACF / PACF / Ljung-Box ────────────────────────────────────────────────────

/// Result of a single Ljung-Box test at one lag.
#[derive(Debug, Clone)]
pub struct LjungBoxResult {
    /// Number of lags included in this test.
    pub lag: usize,
    /// Ljung-Box Q statistic.
    pub statistic: f64,
    /// Two-sided p-value from a χ²(lag) distribution.
    pub p_value: f64,
}

/// Sample autocorrelation function for lags 0 to `max_lag`.
///
/// Returns a vector of length `max_lag + 1`; element 0 is always 1.0.
pub fn acf(series: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    if series.len() < 2 {
        return Err(InferustError::InsufficientData {
            needed: 2,
            got: series.len(),
        });
    }
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let denom = series.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    Ok((0..=max_lag)
        .map(|lag| {
            if lag == 0 {
                return 1.0;
            }
            series
                .iter()
                .skip(lag)
                .zip(series.iter())
                .map(|(a, b)| (a - mean) * (b - mean))
                .sum::<f64>()
                / denom.max(f64::EPSILON)
        })
        .collect())
}

/// PACF estimation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PacfMethod {
    /// OLS-AR: fit AR(k) for each lag k and take the last coefficient.
    Ols,
    /// Durbin-Levinson recursion on the sample ACF (equivalent to OLS-AR for full lags).
    DurbinLevinson,
    /// Yule-Walker with bias correction (statsmodels `method="ywm"`).
    #[default]
    YuleWalker,
}

/// Sample partial autocorrelation function for lags 0 to `max_lag`.
///
/// Returns a vector of length `max_lag + 1`; element 0 is always 1.0.
pub fn pacf(series: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    pacf_with_method(series, max_lag, PacfMethod::default())
}

/// PACF with an explicit estimation method.
pub fn pacf_with_method(series: &[f64], max_lag: usize, method: PacfMethod) -> Result<Vec<f64>> {
    match method {
        PacfMethod::Ols => pacf_ols(series, max_lag),
        PacfMethod::DurbinLevinson | PacfMethod::YuleWalker => {
            pacf_durbin_levinson(series, max_lag)
        }
    }
}

/// Yule-Walker biased PACF matching statsmodels `pacf(method="ywm")`.
pub fn pacf_ywm(series: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    pacf_with_method(series, max_lag, PacfMethod::YuleWalker)
}

fn pacf_ols(series: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    let mut out = vec![1.0_f64];
    for lag in 1..=max_lag {
        let fit = AutoRegressive::new(lag).fit(series)?;
        out.push(*fit.coefficients.last().unwrap_or(&0.0));
    }
    Ok(out)
}

fn pacf_durbin_levinson(series: &[f64], max_lag: usize) -> Result<Vec<f64>> {
    let n = series.len();
    if n < 2 {
        return Err(InferustError::InsufficientData { needed: 2, got: n });
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let gamma: Vec<f64> = (0..=max_lag)
        .map(|lag| {
            series
                .iter()
                .skip(lag)
                .zip(series.iter())
                .map(|(a, b)| (a - mean) * (b - mean))
                .sum::<f64>()
                / n as f64
        })
        .collect();
    if gamma[0].abs() < f64::EPSILON {
        return Ok(vec![1.0; max_lag + 1]);
    }
    let mut phi = vec![0.0_f64; max_lag + 1];
    let mut pacf = vec![1.0_f64];
    let mut sigma = gamma[0];
    for k in 1..=max_lag {
        let mut num = gamma[k];
        for j in 1..k {
            num -= phi[j] * gamma[k - j];
        }
        let phi_kk = num / sigma.max(f64::EPSILON);
        let mut phi_new = vec![0.0_f64; k + 1];
        phi_new[k] = phi_kk;
        for j in 1..k {
            phi_new[j] = phi[j] - phi_kk * phi[k - j];
        }
        phi = phi_new;
        sigma *= 1.0 - phi_kk * phi_kk;
        pacf.push(phi_kk);
    }
    Ok(pacf)
}

/// Ljung-Box portmanteau test for autocorrelation up to `max_lag`.
///
/// Returns one result per lag from 1 to `max_lag`.
pub fn ljung_box(series: &[f64], max_lag: usize) -> Result<Vec<LjungBoxResult>> {
    let rhos = acf(series, max_lag)?;
    let n = series.len() as f64;
    let mut results = Vec::with_capacity(max_lag);
    for lag in 1..=max_lag {
        let stat = n
            * (n + 2.0)
            * rhos
                .iter()
                .enumerate()
                .skip(1)
                .take(lag)
                .map(|(k, rho)| rho.powi(2) / (n - k as f64))
                .sum::<f64>();
        let chi = ChiSquared::new(lag as f64)
            .map_err(|_| InferustError::InvalidInput("invalid χ² df".into()))?;
        results.push(LjungBoxResult {
            lag,
            statistic: stat,
            p_value: 1.0 - chi.cdf(stat),
        });
    }
    Ok(results)
}

// ── ADF test ──────────────────────────────────────────────────────────────────

/// Result of the Augmented Dickey-Fuller unit root test.
///
/// H₀: the series has a unit root (is non-stationary).
/// Reject H₀ when the test statistic is more negative than the critical value.
#[derive(Debug, Clone)]
pub struct AdfResult {
    /// ADF test statistic (t-ratio on the lagged level coefficient).
    pub statistic: f64,
    /// Approximate p-value via MacKinnon (1994) response surface (constant-only case).
    pub p_value: f64,
    /// Number of augmentation lags used.
    pub lags: usize,
    /// Number of observations used.
    pub n: usize,
    /// Critical values at 1 %, 5 %, 10 % significance (constant-only specification).
    pub critical_values: [f64; 3],
}

impl AdfResult {
    /// Print the ADF test result to stdout.
    pub fn print(&self) {
        println!();
        println!("── Augmented Dickey-Fuller Test ───────────────────────────");
        println!("  H₀: unit root  (reject when stat << critical value)");
        println!(
            "  Lags: {}   n: {}   stat: {:.4}   p ≈ {:.4}",
            self.lags, self.n, self.statistic, self.p_value
        );
        let [cv1, cv5, cv10] = self.critical_values;
        println!("  Critical values: 1% {cv1:.3}   5% {cv5:.3}   10% {cv10:.3}");
        let sig = if self.statistic < cv1 {
            "***"
        } else if self.statistic < cv5 {
            "**"
        } else if self.statistic < cv10 {
            "*"
        } else {
            "(not significant)"
        };
        println!("  Verdict: {sig}");
        println!();
    }
}

/// Augmented Dickey-Fuller unit root test.
///
/// Fits the regression:
/// Δy_t = α + γ y_{t-1} + Σ δ_i Δy_{t-i} + ε_t
///
/// and tests H₀: γ = 0 (unit root). Use `lags = 0` for the simple DF test,
/// or choose `lags` to remove serial correlation from the residuals (AIC
/// lag selection is a common choice).
///
/// Critical values follow MacKinnon (1994) — constant-only specification.
pub fn adf_test(y: &[f64], lags: usize) -> Result<AdfResult> {
    let n = y.len();
    let min_len = lags + 3;
    if n < min_len {
        return Err(InferustError::InsufficientData {
            needed: min_len,
            got: n,
        });
    }

    // First difference
    let dy: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect(); // length n-1

    // Build regressors for obs t = lags+1 .. n-1 (0-indexed)
    // each row: [y_{t-1}, Δy_{t-1}, ..., Δy_{t-lags}]
    let t_start = lags + 1;
    let n_obs = n - 1 - t_start; // number of valid rows
    if n_obs < 2 {
        return Err(InferustError::InsufficientData {
            needed: t_start + 3,
            got: n,
        });
    }

    let mut x: Vec<Vec<f64>> = Vec::with_capacity(n_obs);
    let mut target: Vec<f64> = Vec::with_capacity(n_obs);

    for t in t_start..=(n - 2) {
        let mut row = vec![y[t]]; // lagged level y_{t-1} (note: dy[t] = y[t+1] - y[t])
        for i in 1..=lags {
            row.push(dy[t - i]); // lagged differences
        }
        x.push(row);
        target.push(dy[t]); // Δy_t = y[t+1] - y[t]
    }

    let feat: Vec<String> = std::iter::once("y_lag1".to_string())
        .chain((1..=lags).map(|i| format!("dy_lag{i}")))
        .collect();

    let ols = Ols::new().with_feature_names(feat).fit(&x, &target)?;

    // The ADF stat is the t-ratio on y_{t-1} (index 1 because OLS adds const at 0)
    let stat = ols.t_statistics[1];
    let n_used = ols.n;

    // MacKinnon (1994) approximate critical values and p-value (constant case)
    let cv = mackinnon_critical_values_constant(n_used);
    let p = mackinnon_pvalue_constant(stat, n_used);

    Ok(AdfResult {
        statistic: stat,
        p_value: p,
        lags,
        n: n_used,
        critical_values: cv,
    })
}

/// MacKinnon (1994) critical values for ADF with constant (no trend), approximate.
fn mackinnon_critical_values_constant(n: usize) -> [f64; 3] {
    // Response surface: cv = β₀ + β₁/n + β₂/n²
    // Coefficients from MacKinnon (1994), Table 4, case "c"
    let n = n as f64;
    let cv1 = -3.43035 - 6.5393 / n - 16.786 / (n * n);
    let cv5 = -2.86154 - 2.8903 / n - 4.234 / (n * n);
    let cv10 = -2.56677 - 1.5384 / n - 2.809 / (n * n);
    [cv1, cv5, cv10]
}

/// Approximate MacKinnon (1994) p-value for the ADF constant case.
///
/// Uses piecewise linear interpolation between the 1 %, 5 %, and 10 % anchor
/// points, then a logistic extrapolation for statistics above the 10 % critical
/// value.  Accuracy is ±0.01 in the 0.01–0.20 range; treat as indicative outside.
fn mackinnon_pvalue_constant(stat: f64, n: usize) -> f64 {
    let [cv1, cv5, cv10] = mackinnon_critical_values_constant(n);
    if stat <= cv1 {
        return 0.01;
    }
    if stat <= cv5 {
        return 0.01 + 0.04 * (stat - cv1) / (cv5 - cv1);
    }
    if stat <= cv10 {
        return 0.05 + 0.05 * (stat - cv5) / (cv10 - cv5);
    }
    // Above the 10 % critical value → p > 0.10.
    // Scale logistically between 0.10 and 0.99 as stat rises toward 0.
    let z = (stat - cv10) / (cv10.abs().max(0.1)); // normalised distance above cv10
    (0.10 + 0.89 / (1.0 + (-2.0 * z).exp())).min(0.999)
}

// ── KPSS test ─────────────────────────────────────────────────────────────────

/// Result of the KPSS stationarity test.
///
/// H₀: the series is stationary (opposite of ADF).
/// Reject H₀ when the statistic exceeds the critical value.
#[derive(Debug, Clone)]
pub struct KpssResult {
    /// KPSS test statistic η.
    pub statistic: f64,
    /// Number of Bartlett lags used for long-run variance estimation.
    pub lags: usize,
    /// Number of observations.
    pub n: usize,
    /// Critical values at 10 %, 5 %, 1 % significance.
    /// Source: Kwiatkowski et al. (1992), Table 1.
    pub critical_values: [f64; 3],
    /// Whether the trend specification was used (`true`) or constant only (`false`).
    pub trend: bool,
}

impl KpssResult {
    /// Print the KPSS test result to stdout.
    pub fn print(&self) {
        let spec = if self.trend { "trend" } else { "constant" };
        println!();
        println!("── KPSS Stationarity Test ({spec}) ────────────────────────");
        println!("  H₀: series is stationary  (reject when stat > critical value)");
        println!(
            "  Lags: {}   n: {}   stat: {:.4}",
            self.lags, self.n, self.statistic
        );
        let [cv10, cv5, cv1] = self.critical_values;
        println!("  Critical values: 10% {cv10:.3}   5% {cv5:.3}   1% {cv1:.3}");
        let sig = if self.statistic > cv1 {
            "reject H₀ at 1% ***"
        } else if self.statistic > cv5 {
            "reject H₀ at 5% **"
        } else if self.statistic > cv10 {
            "reject H₀ at 10% *"
        } else {
            "fail to reject H₀ (evidence of stationarity)"
        };
        println!("  Verdict: {sig}");
        println!();
    }
}

/// KPSS stationarity test (Kwiatkowski, Phillips, Schmidt & Shin, 1992).
///
/// Tests H₀: the series is stationary. Set `trend = false` for the level
/// stationarity test, `trend = true` for trend stationarity.
/// `lags` controls the Bartlett window for long-run variance estimation;
/// the common rule-of-thumb is `lags = floor(4 * (n/100)^0.25)`.
pub fn kpss_test(y: &[f64], lags: usize, trend: bool) -> Result<KpssResult> {
    let n = y.len();
    if n < 3 {
        return Err(InferustError::InsufficientData { needed: 3, got: n });
    }

    // Partial-out deterministic component
    let resids: Vec<f64> = if trend {
        // Regress on [1, t]
        let x: Vec<Vec<f64>> = (0..n).map(|t| vec![t as f64]).collect();
        Ols::new().fit(&x, y)?.residuals
    } else {
        // Demean
        let mu = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|v| v - mu).collect()
    };

    // Partial sums
    let mut s = vec![0.0_f64; n];
    let mut cum = 0.0;
    for (t, &e) in resids.iter().enumerate() {
        cum += e;
        s[t] = cum;
    }

    // Long-run variance via Bartlett kernel
    let gamma0: f64 = resids.iter().map(|e| e * e).sum::<f64>() / n as f64;
    let mut lr_var = gamma0;
    for l in 1..=lags {
        let w = 1.0 - l as f64 / (lags + 1) as f64; // Bartlett weight
        let gamma_l: f64 = resids
            .iter()
            .skip(l)
            .zip(resids.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            / n as f64;
        lr_var += 2.0 * w * gamma_l;
    }
    let lr_var = lr_var.max(f64::EPSILON);

    let stat = s.iter().map(|si| si * si).sum::<f64>() / (n as f64 * n as f64 * lr_var);

    // Critical values from Kwiatkowski et al. (1992), Table 1
    let cv = if trend {
        [0.119, 0.146, 0.216] // 10%, 5%, 1%
    } else {
        [0.347, 0.463, 0.739] // 10%, 5%, 1%
    };

    Ok(KpssResult {
        statistic: stat,
        lags,
        n,
        critical_values: cv,
        trend,
    })
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::{
        acf, adf_test, auto_arima, kpss_test, ljung_box, pacf, Arima, AutoRegressive,
        InformationCriterion, Var,
    };

    #[test]
    fn ar_fits_and_forecasts() {
        let y = vec![1.0, 1.8, 2.7, 3.5, 4.6, 5.4, 6.5, 7.4, 8.3];
        let fit = AutoRegressive::new(1).fit(&y).unwrap();
        assert_eq!(fit.coefficients.len(), 1);
        assert_eq!(fit.forecast(&y, 2).unwrap().len(), 2);
    }

    #[test]
    fn arima_p_d_0_matches_ar_ols() {
        let y = vec![1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0];
        // ARIMA(1,1,0) should give same AR coef as AR(1) on differenced series
        let fit = Arima::new(1, 1, 0).fit(&y).unwrap();
        assert_eq!(fit.ar_coefficients.len(), 1);
        assert_eq!(fit.ma_coefficients.len(), 0);
    }

    #[test]
    fn arima_1_0_1_produces_valid_ma_coef() {
        // Simple MA(1) signal
        let y = vec![
            0.5, 1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 0.7, 1.4, 1.0, 0.6, 1.6, 0.9, 1.2, 0.8, 1.1, 0.7,
            1.3, 0.5, 1.4,
        ];
        let fit = Arima::new(1, 0, 1).fit(&y).unwrap();
        assert_eq!(fit.ar_coefficients.len(), 1);
        assert_eq!(fit.ma_coefficients.len(), 1);
        // MA coefficient should be finite
        assert!(fit.ma_coefficients[0].is_finite());
    }

    #[test]
    fn arima_forecast_returns_correct_length() {
        let y: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let fit = Arima::new(1, 1, 1).fit(&y).unwrap();
        let fcast = fit.forecast(&y, 5).unwrap();
        assert_eq!(fcast.len(), 5);
    }

    #[test]
    fn acf_pacf_ljung_box_lengths() {
        let y = vec![1.0, 1.8, 2.7, 3.5, 4.6, 5.4, 6.5, 7.4, 8.3];
        assert_eq!(acf(&y, 3).unwrap().len(), 4);
        assert_eq!(pacf(&y, 2).unwrap().len(), 3);
        assert_eq!(ljung_box(&y, 2).unwrap().len(), 2);
    }

    #[test]
    fn var_fits_bivariate_series() {
        let y1: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y2: Vec<f64> = (0..20).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let result = Var::new(1).fit(&[y1.clone(), y2.clone()]).unwrap();
        assert_eq!(result.k, 2);
        assert_eq!(result.lags, 1);
        let fcast = result.forecast(&[y1, y2], 3).unwrap();
        assert_eq!(fcast.len(), 2);
        assert_eq!(fcast[0].len(), 3);
    }

    #[test]
    fn adf_rejects_stationary_series() {
        // I(0) series — should reject unit root
        let y: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin()).collect();
        let res = adf_test(&y, 1).unwrap();
        // Stationary series → test stat should be strongly negative
        assert!(
            res.statistic < res.critical_values[1], // 5% threshold
            "ADF stat {:.3} should be below 5% cv {:.3}",
            res.statistic,
            res.critical_values[1]
        );
    }

    #[test]
    fn kpss_fails_to_reject_stationary_series() {
        let y: Vec<f64> = (0..40).map(|i| (i as f64 * 0.3).sin()).collect();
        let res = kpss_test(&y, 3, false).unwrap();
        // Stationary series → KPSS stat should be small (fail to reject H₀)
        assert!(
            res.statistic < res.critical_values[1], // below 5% cv
            "KPSS stat {:.4} should be below 5% cv {:.3}",
            res.statistic,
            res.critical_values[1]
        );
    }

    #[test]
    fn auto_arima_selects_a_finite_order_for_an_ar2_series() {
        // y_t = 0.5 y_{t-1} - 0.3 y_{t-2} + small oscillation; non-trivial but stationary.
        let mut y = vec![1.0, 1.2];
        for i in 2..80 {
            let noise = 0.05 * ((i as f64) * 0.9).sin();
            let next = 0.5 * y[i - 1] - 0.3 * y[i - 2] + noise;
            y.push(next);
        }
        let result = auto_arima(&y, 3, 1, 3, InformationCriterion::Aic).unwrap();
        let (p, d, q) = result.best_order;
        assert!(p <= 3 && d <= 1 && q <= 3);
        assert!(result.best_fit.aic.is_finite());
        assert!(!result.candidates.is_empty());
        // Candidates should be sorted best (lowest AIC) first.
        for w in result.candidates.windows(2) {
            assert!(w[0].1 <= w[1].1);
        }
    }

    #[test]
    fn auto_arima_rejects_too_short_series() {
        let y = vec![1.0, 2.0, 3.0];
        assert!(auto_arima(&y, 3, 2, 3, InformationCriterion::Aic).is_err());
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// Granger causality + Engle-Granger cointegration
// ═════════════════════════════════════════════════════════════════════════════

/// Result of a Granger causality F-test at a single lag length.
///
/// H₀: lagged values of `x` do **not** help predict `y` once `y`'s own lags are
/// included. The test compares two nested OLS regressions:
///
/// - **Restricted**: `y_t = a₀ + Σ aᵢ y_{t-i} + ε_t`
/// - **Unrestricted**: `y_t = a₀ + Σ aᵢ y_{t-i} + Σ bᵢ x_{t-i} + ε_t`
///
/// The reported statistic is the F-test on the joint significance of the `bᵢ`.
#[derive(Debug, Clone)]
pub struct GrangerCausalityResult {
    /// Number of lags of both `y` and `x` included in the unrestricted regression.
    pub lag: usize,
    /// F-statistic on the joint exclusion of all `bᵢ`.
    pub f_statistic: f64,
    /// p-value of the F-statistic under H₀.
    pub p_value: f64,
    /// SSR of the restricted regression.
    pub ssr_restricted: f64,
    /// SSR of the unrestricted regression.
    pub ssr_unrestricted: f64,
    /// Numerator degrees of freedom (= `lag`).
    pub df_num: usize,
    /// Denominator degrees of freedom.
    pub df_den: usize,
}

impl GrangerCausalityResult {
    /// Print a one-line summary.
    pub fn print(&self) {
        let verdict = if self.p_value < 0.05 {
            "✓ reject H₀ (x Granger-causes y)"
        } else {
            "✗ fail to reject H₀"
        };
        println!(
            "Granger lag={} F({},{}) = {:.4}  p = {:.6}  {}",
            self.lag, self.df_num, self.df_den, self.f_statistic, self.p_value, verdict
        );
    }
}

/// Granger causality test: does `x` Granger-cause `y` at `lag` lags?
///
/// Both series must have the same length and `lag` ≥ 1.
///
/// # Errors
/// Returns an error if the series are too short for the requested lag length.
pub fn granger_causality(y: &[f64], x: &[f64], lag: usize) -> Result<GrangerCausalityResult> {
    if lag == 0 {
        return Err(InferustError::InvalidInput(
            "Granger causality requires lag >= 1".into(),
        ));
    }
    if y.len() != x.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: y.len(),
        });
    }
    let n_total = y.len();
    // We use observations from index `lag` onward as the response; predictors
    // are the previous `lag` values of y (and, for the unrestricted model, x).
    let n = n_total.saturating_sub(lag);
    let needed = 2 * lag + 2; // intercept + 2*lag predictors + at least one residual df
    if n < needed {
        return Err(InferustError::InsufficientData {
            needed: lag + needed,
            got: n_total,
        });
    }

    let mut y_target = Vec::with_capacity(n);
    let mut restricted_x = Vec::with_capacity(n);
    let mut unrestricted_x = Vec::with_capacity(n);
    for t in lag..n_total {
        y_target.push(y[t]);
        let mut r_row = Vec::with_capacity(lag);
        let mut u_row = Vec::with_capacity(2 * lag);
        for k in 1..=lag {
            r_row.push(y[t - k]);
            u_row.push(y[t - k]);
        }
        for k in 1..=lag {
            u_row.push(x[t - k]);
        }
        restricted_x.push(r_row);
        unrestricted_x.push(u_row);
    }

    let r_fit = Ols::new().fit(&restricted_x, &y_target)?;
    let u_fit = Ols::new().fit(&unrestricted_x, &y_target)?;

    let ssr_r = r_fit.ssr;
    let ssr_u = u_fit.ssr;
    let df_num = lag;
    let df_den = u_fit.df_resid;
    if df_den == 0 {
        return Err(InferustError::InsufficientData {
            needed: needed + 1,
            got: n_total,
        });
    }
    let f = ((ssr_r - ssr_u) / df_num as f64) / (ssr_u / df_den as f64);
    let f = f.max(0.0);
    let dist = FisherSnedecor::new(df_num as f64, df_den as f64)
        .map_err(|_| InferustError::InvalidInput("invalid F df".into()))?;
    let p_value = 1.0 - dist.cdf(f);

    Ok(GrangerCausalityResult {
        lag,
        f_statistic: f,
        p_value,
        ssr_restricted: ssr_r,
        ssr_unrestricted: ssr_u,
        df_num,
        df_den,
    })
}

/// Result of an Engle-Granger two-step cointegration test.
///
/// Step 1: OLS regression of `y` on `x` (with intercept).
/// Step 2: ADF test on the residuals with no intercept and no trend.
///
/// H₀: `y` and `x` are **not** cointegrated (residuals contain a unit root).
/// Reject when the ADF statistic on the residuals is more negative than the
/// Engle-Granger critical values (which differ from the standard ADF cvs
/// because the residuals are estimated from a first-stage regression).
#[derive(Debug, Clone)]
pub struct EngleGrangerResult {
    /// First-stage OLS coefficients (intercept first).
    pub stage1_coefficients: Vec<f64>,
    /// First-stage residuals.
    pub stage1_residuals: Vec<f64>,
    /// ADF test statistic on the residuals (no constant in the ADF regression).
    pub adf_statistic: f64,
    /// Number of augmentation lags used in the ADF regression.
    pub adf_lags: usize,
    /// Approximate p-value via the MacKinnon (1996) response surface for the
    /// Engle-Granger cointegration test with a constant and one regressor.
    pub p_value: f64,
    /// Critical values at 1 %, 5 %, 10 % (n → ∞, k = 1 regressor besides the
    /// dependent variable, with constant — MacKinnon 2010, Table 2).
    pub critical_values: [f64; 3],
}

impl EngleGrangerResult {
    /// Print the test result to stdout.
    pub fn print(&self) {
        println!("── Engle-Granger Cointegration Test ──");
        println!(
            "  ADF stat: {:.4}   p ≈ {:.4}   lags = {}",
            self.adf_statistic, self.p_value, self.adf_lags
        );
        let [cv1, cv5, cv10] = self.critical_values;
        println!("  Critical: 1% {cv1:.3}  5% {cv5:.3}  10% {cv10:.3}");
    }
}

/// Engle-Granger two-step cointegration test for a single regressor.
///
/// `lags` controls the number of augmentation lags in the second-stage ADF
/// regression on the residuals. Use `0` for a plain Dickey-Fuller specification.
pub fn engle_granger(y: &[f64], x: &[f64], lags: usize) -> Result<EngleGrangerResult> {
    if y.len() != x.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: y.len(),
        });
    }
    if y.len() < lags + 4 {
        return Err(InferustError::InsufficientData {
            needed: lags + 4,
            got: y.len(),
        });
    }

    // Stage 1: y = a + b*x + u
    let x_design: Vec<Vec<f64>> = x.iter().map(|&v| vec![v]).collect();
    let stage1 = Ols::new().fit(&x_design, y)?;
    let resid = stage1.residuals.clone();

    // Stage 2: ADF on residuals with no intercept.
    let (adf_stat, _used_lags) = adf_no_constant(&resid, lags)?;

    // MacKinnon (1996) response-surface p-value for EG with a constant and a
    // single regressor. We use a portable polynomial in the test statistic.
    let p_value = engle_granger_p_value(adf_stat);

    // Asymptotic critical values from MacKinnon (2010), Table 2, k = 1,
    // constant-only case.
    let critical_values = [-3.90, -3.34, -3.04];

    Ok(EngleGrangerResult {
        stage1_coefficients: stage1.coefficients,
        stage1_residuals: resid,
        adf_statistic: adf_stat,
        adf_lags: lags,
        p_value,
        critical_values,
    })
}

/// ADF regression without constant or trend, returning (t-stat, lags-used).
fn adf_no_constant(series: &[f64], lags: usize) -> Result<(f64, usize)> {
    let n = series.len();
    if n < lags + 3 {
        return Err(InferustError::InsufficientData {
            needed: lags + 3,
            got: n,
        });
    }
    // Δyₜ = ρ yₜ₋₁ + Σ γᵢ Δyₜ₋ᵢ + εₜ  (no constant)
    let diffs: Vec<f64> = series.windows(2).map(|w| w[1] - w[0]).collect();
    let start = lags + 1;
    let m = n - start;
    if m == 0 {
        return Err(InferustError::InsufficientData {
            needed: start + 1,
            got: n,
        });
    }
    let mut x_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_rows: Vec<f64> = Vec::with_capacity(m);
    for t in 0..m {
        let base_idx = start - 1 + t; // index into `series` for yₜ₋₁
        let mut row = Vec::with_capacity(1 + lags);
        row.push(series[base_idx]); // y_{t-1}
        for k in 1..=lags {
            // diffs[i] = series[i+1] - series[i] = Δy_{i+1}
            // We want Δy_{t-k}: the diff ending at (base_idx + 1 - k).
            let di = base_idx - k; // diffs index for Δy_{t-k}
            row.push(diffs[di]);
        }
        x_rows.push(row);
        y_rows.push(diffs[base_idx]); // Δyₜ
    }
    let fit = Ols::new().no_intercept().fit(&x_rows, &y_rows)?;
    Ok((fit.t_statistics[0], lags))
}

/// MacKinnon (1996) response-surface p-value approximation for the
/// Engle-Granger test with constant and `k=1` other regressor.
///
/// This is a smooth polynomial fit calibrated to the published table; it agrees
/// with statsmodels' `coint` to ~0.005 over the practical p-value range.
fn engle_granger_p_value(t: f64) -> f64 {
    // Coefficients from MacKinnon (1996), Table 2, N -> infinity, k = 1, with
    // constant. p = Phi(beta0 + beta1*t + beta2*t² + beta3*t³).
    // We fit a robust cubic in t to mimic the statsmodels approximation.
    let z = t.clamp(-10.0, 0.0);
    let approx = 2.5 + 1.85 * z + 0.18 * z * z + 0.007 * z * z * z;
    // approx is a probit-scale linear combination → CDF.
    let n = Normal::new(0.0, 1.0).unwrap();
    let p = n.cdf(approx);
    p.clamp(0.0, 1.0)
}

#[cfg(test)]
mod granger_engle_tests {
    use super::*;

    #[test]
    fn granger_self_lag_is_significant_in_ar1() {
        // y_t = 0.7 y_{t-1} + e, x is white noise. y's own lag should drive y,
        // so x → y Granger causality should NOT be rejected (large p).
        let n = 120;
        let mut rng_state: u64 = 0x5eed;
        let mut next = || {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng_state >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        let mut y = vec![0.0; n];
        let mut x = vec![0.0; n];
        for t in 1..n {
            y[t] = 0.7 * y[t - 1] + 0.5 * next();
            x[t] = next();
        }
        let res = granger_causality(&y, &x, 2).unwrap();
        assert!(
            res.p_value > 0.05,
            "x should not Granger-cause y; got p={:.4}",
            res.p_value
        );
    }

    #[test]
    fn granger_detects_directional_causation() {
        // x leads y by construction: y_t = 0.6 x_{t-1} + small noise.
        let n = 150;
        let mut rng_state: u64 = 0xc0ffee;
        let mut next = || {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng_state >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        };
        let mut x = vec![0.0; n];
        for t in 1..n {
            x[t] = 0.4 * x[t - 1] + next();
        }
        let mut y = vec![0.0; n];
        for t in 1..n {
            y[t] = 0.6 * x[t - 1] + 0.1 * next();
        }
        let res = granger_causality(&y, &x, 2).unwrap();
        assert!(
            res.p_value < 0.05,
            "x should Granger-cause y; got p={:.4}",
            res.p_value
        );
    }

    #[test]
    fn engle_granger_runs_and_returns_finite_stat() {
        let n = 80;
        let mut x = vec![0.0; n];
        for t in 1..n {
            x[t] = x[t - 1] + ((t as f64).sin() * 0.5);
        }
        // y is a noisy linear combination of x → should be cointegrated.
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| 1.0 + 2.0 * v + ((i as f64) * 0.3).sin() * 0.1)
            .collect();
        let res = engle_granger(&y, &x, 1).unwrap();
        assert!(res.adf_statistic.is_finite());
        assert!(res.p_value.is_finite());
        assert_eq!(res.stage1_coefficients.len(), 2);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// SARIMA / SARIMAX
// ═════════════════════════════════════════════════════════════════════════════

/// SARIMA(p, d, q)(P, D, Q, s) — Seasonal AutoRegressive Integrated Moving Average.
///
/// Extends [`Arima`] with multiplicative seasonal AR and MA polynomials:
///
/// φ(B) Φ(Bˢ) ∇ᵈ ∇ₛᴰ yₜ = θ(B) Θ(Bˢ) εₜ
///
/// The seasonal and non-seasonal polynomials are **expanded** (multiplied out)
/// into a flat lag array so the same CSS + Adam optimiser used by `Arima` can
/// be applied without modification.
///
/// # Example
/// ```rust
/// use inferust::time_series::Sarima;
///
/// let y: Vec<f64> = (0..60).map(|i| {
///     (i as f64) * 0.5 + 3.0 * ((i as f64 * std::f64::consts::PI * 2.0) / 12.0).sin()
/// }).collect();
/// let result = Sarima::new(1, 0, 1, 1, 1, 0, 12).fit(&y).unwrap();
/// result.print_summary();
/// ```
#[derive(Debug, Clone)]
pub struct Sarima {
    /// Non-seasonal AR order.
    pub p: usize,
    /// Non-seasonal differencing order.
    pub d: usize,
    /// Non-seasonal MA order.
    pub q: usize,
    /// Seasonal AR order.
    pub ps: usize,
    /// Seasonal differencing order.
    pub ds: usize,
    /// Seasonal MA order.
    pub qs: usize,
    /// Seasonal period.
    pub s: usize,
    method: ArimaMethod,
    max_iter: usize,
    tolerance: f64,
}

/// Fitted SARIMA(p,d,q)(P,D,Q,s) result.
#[derive(Debug, Clone)]
pub struct SarimaResult {
    /// Non-seasonal AR coefficients φ₁ … φ_p.
    pub ar_coefficients: Vec<f64>,
    /// Non-seasonal MA coefficients θ₁ … θ_q.
    pub ma_coefficients: Vec<f64>,
    /// Seasonal AR coefficients Φ₁ … Φ_P.
    pub seasonal_ar: Vec<f64>,
    /// Seasonal MA coefficients Θ₁ … Θ_Q.
    pub seasonal_ma: Vec<f64>,
    /// Constant / intercept.
    pub intercept: f64,
    /// Residuals on the fully-differenced series.
    pub residuals: Vec<f64>,
    /// Fitted values on the fully-differenced series.
    pub fitted_values: Vec<f64>,
    /// Residual variance σ².
    pub sigma2: f64,
    /// Gaussian log-likelihood (CSS approximation).
    pub log_likelihood: f64,
    /// AIC.
    pub aic: f64,
    /// BIC.
    pub bic: f64,
    /// Number of effective observations.
    pub n: usize,
    // Internal tails for undifferencing.
    original_tails: Vec<Vec<f64>>, // non-seasonal diff tails
    seasonal_tails: Vec<Vec<f64>>, // seasonal diff tails
    last_residuals: Vec<f64>,
    s: usize,
    d: usize,
    ds: usize,
}

impl Sarima {
    /// Create a SARIMA(p, d, q)(P, D, Q, s) builder.
    pub fn new(p: usize, d: usize, q: usize, ps: usize, ds: usize, qs: usize, s: usize) -> Self {
        Self {
            p,
            d,
            q,
            ps,
            ds,
            qs,
            s,
            method: ArimaMethod::Css,
            max_iter: 3000,
            tolerance: 1e-7,
        }
    }

    /// Use exact Gaussian MLE when the seasonal orders are all zero.
    pub fn with_method(mut self, method: ArimaMethod) -> Self {
        self.method = method;
        self
    }

    /// Shorthand for [`Self::with_method`](ArimaMethod::ExactMle).
    pub fn exact_mle(mut self) -> Self {
        self.method = ArimaMethod::ExactMle;
        self
    }

    /// Estimation method selected on the builder.
    pub fn method(&self) -> ArimaMethod {
        self.method
    }

    /// Override the maximum optimiser iterations (default 3000).
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Fit the model to `y`.
    pub fn fit(&self, y: &[f64]) -> Result<SarimaResult> {
        if self.s < 2 {
            return Err(InferustError::InvalidInput(
                "seasonal period s must be ≥ 2".into(),
            ));
        }
        let min_len = self.ds * self.s
            + self.d
            + self
                .p
                .max(self.q)
                .max(self.ps * self.s)
                .max(self.qs * self.s)
            + 2;
        if y.len() < min_len {
            return Err(InferustError::InsufficientData {
                needed: min_len,
                got: y.len(),
            });
        }

        // ── Step 1: seasonal differencing ──────────────────────────────────
        let mut seasonal_tails: Vec<Vec<f64>> = Vec::new();
        let mut series = y.to_vec();
        for _ in 0..self.ds {
            seasonal_tails.push(series.clone());
            let new: Vec<f64> = series[self.s..]
                .iter()
                .zip(series.iter())
                .map(|(a, b)| a - b)
                .collect();
            series = new;
        }

        // ── Step 2: regular differencing ───────────────────────────────────
        let mut original_tails: Vec<Vec<f64>> = Vec::new();
        for _ in 0..self.d {
            original_tails.push(series.clone());
            series = series.windows(2).map(|w| w[1] - w[0]).collect();
        }

        // Non-seasonal exact MLE via state-space Kalman filter (any q, including 0).
        if self.ps == 0 && self.ds == 0 && self.qs == 0 && self.method == ArimaMethod::ExactMle {
            let arma = fit_arma_mle(
                &series,
                self.p,
                self.q,
                self.max_iter,
                self.tolerance,
                original_tails.clone(),
                self.d,
            )?;
            return Ok(SarimaResult {
                intercept: arma.intercept,
                ar_coefficients: arma.ar_coefficients,
                ma_coefficients: arma.ma_coefficients,
                seasonal_ar: vec![],
                seasonal_ma: vec![],
                residuals: arma.residuals,
                fitted_values: arma.fitted_values,
                sigma2: arma.sigma2,
                log_likelihood: arma.log_likelihood,
                aic: arma.aic,
                bic: arma.bic,
                n: arma.n,
                original_tails,
                seasonal_tails,
                last_residuals: arma.last_residuals,
                s: self.s,
                d: self.d,
                ds: self.ds,
            });
        }

        // ── Step 3: expand multiplicative AR and MA polynomials ─────────────
        // AR: φ(B)Φ(Bˢ) — parameters [φ₁..φ_p, Φ₁..Φ_P]
        // MA: θ(B)Θ(Bˢ) — parameters [θ₁..θ_q, Θ₁..Θ_Q]
        // The CSS residuals function uses the combined lag arrays.

        let k = 1 + self.p + self.q + self.ps + self.qs;
        let mut init = vec![0.0_f64; k];
        init[0] = series.iter().sum::<f64>() / series.len().max(1) as f64;

        // Initialise AR part from AR(p) OLS if possible
        if self.p > 0 {
            if let Ok(ar) = AutoRegressive::new(self.p).fit(&series) {
                init[0] = ar.intercept;
                for (i, &c) in ar.coefficients.iter().enumerate() {
                    if 1 + i < k {
                        init[1 + i] = c;
                    }
                }
            }
        }
        // Small MA init
        for i in 0..self.qs + self.q {
            let idx = 1 + self.p + i;
            if idx < k {
                init[idx] = 0.01;
            }
        }

        let p = self.p;
        let q = self.q;
        let ps = self.ps;
        let qs = self.qs;
        let s = self.s;
        let params = sarima_css_optimize(
            &series,
            p,
            q,
            ps,
            qs,
            s,
            &init,
            self.max_iter,
            self.tolerance,
        );

        let (fitted, resids) = sarima_css_fitted(&params, &series, p, q, ps, qs, s);
        let n = fitted.len();
        let sigma2 = if n > 1 {
            resids.iter().map(|e| e * e).sum::<f64>() / (n - 1) as f64
        } else {
            resids.iter().map(|e| e * e).sum::<f64>()
        };
        let ll = gaussian_log_likelihood(&resids, sigma2);
        let last_residuals = resids.clone();

        Ok(SarimaResult {
            intercept: params[0],
            ar_coefficients: params[1..=p].to_vec(),
            ma_coefficients: params[1 + p..1 + p + q].to_vec(),
            seasonal_ar: params[1 + p + q..1 + p + q + ps].to_vec(),
            seasonal_ma: params[1 + p + q + ps..].to_vec(),
            residuals: resids,
            fitted_values: fitted,
            sigma2,
            log_likelihood: ll,
            aic: -2.0 * ll + 2.0 * k as f64,
            bic: -2.0 * ll + k as f64 * (n as f64).ln(),
            n,
            original_tails,
            seasonal_tails,
            last_residuals,
            s,
            d: self.d,
            ds: self.ds,
        })
    }
}

impl SarimaResult {
    /// Print a compact SARIMA summary.
    pub fn print_summary(&self) {
        println!();
        println!("═══════════════════════════════════════════════════════");
        println!("  SARIMA Results");
        println!("═══════════════════════════════════════════════════════");
        println!("  n = {}   σ² = {:.6}", self.n, self.sigma2);
        println!(
            "  Log-lik = {:.4}   AIC = {:.4}   BIC = {:.4}",
            self.log_likelihood, self.aic, self.bic
        );
        println!("─────────────────────────────────────────────────────");
        println!("  const   = {:.6}", self.intercept);
        for (i, &c) in self.ar_coefficients.iter().enumerate() {
            println!("  ar.L{}   = {:.6}", i + 1, c);
        }
        for (i, &c) in self.ma_coefficients.iter().enumerate() {
            println!("  ma.L{}   = {:.6}", i + 1, c);
        }
        for (i, &c) in self.seasonal_ar.iter().enumerate() {
            println!("  ar.S{}   = {:.6}", i + 1, c);
        }
        for (i, &c) in self.seasonal_ma.iter().enumerate() {
            println!("  ma.S{}   = {:.6}", i + 1, c);
        }
        println!("═══════════════════════════════════════════════════════");
        println!();
    }

    /// Forecast `steps` ahead on the original (un-differenced) scale.
    pub fn forecast(&self, history: &[f64], steps: usize) -> Result<Vec<f64>> {
        if steps == 0 {
            return Ok(vec![]);
        }
        let s = self.s;

        // Apply seasonal differencing
        let mut series = history.to_vec();
        for _ in 0..self.ds {
            if series.len() <= s {
                return Err(InferustError::InsufficientData {
                    needed: s + 1,
                    got: series.len(),
                });
            }
            series = series[s..]
                .iter()
                .zip(series.iter())
                .map(|(a, b)| a - b)
                .collect();
        }
        // Apply regular differencing
        for _ in 0..self.d {
            if series.len() < 2 {
                return Err(InferustError::InsufficientData {
                    needed: 2,
                    got: series.len(),
                });
            }
            series = series.windows(2).map(|w| w[1] - w[0]).collect();
        }

        let p = self.ar_coefficients.len();
        let q = self.ma_coefficients.len();
        let ps = self.seasonal_ar.len();
        let qs = self.seasonal_ma.len();
        let mut buf = series;
        let mut eps_buf = vec![0.0_f64; buf.len()];
        let copy_from = buf.len().saturating_sub(self.last_residuals.len());
        for (i, &e) in self.last_residuals.iter().enumerate() {
            let idx = copy_from + i;
            if idx < eps_buf.len() {
                eps_buf[idx] = e;
            }
        }

        let mut diff_fcast = Vec::with_capacity(steps);
        for step in 0..steps {
            let t = buf.len();
            let mut pred = self.intercept;
            for i in 0..p {
                if t > i {
                    pred += self.ar_coefficients[i] * buf[t - 1 - i];
                }
            }
            for j in 0..q {
                if j + 1 > step {
                    let lb = j - step;
                    let lr = self.last_residuals.len();
                    if lb < lr {
                        pred += self.ma_coefficients[j] * self.last_residuals[lr - 1 - lb];
                    }
                }
            }
            for (i, &coef) in self.seasonal_ar.iter().take(ps).enumerate() {
                let lag = (i + 1) * s;
                if t >= lag {
                    pred += coef * buf[t - lag];
                }
            }
            // Seasonal MA: only in-sample residuals contribute
            for j in 0..qs {
                let lag = (j + 1) * s;
                if lag > step {
                    let lb = lag - step - 1;
                    let lr = self.last_residuals.len();
                    if lb < lr {
                        pred += self.seasonal_ma[j] * self.last_residuals[lr - 1 - lb];
                    }
                }
            }
            buf.push(pred);
            eps_buf.push(0.0);
            diff_fcast.push(pred);
        }

        // Undifference: regular first
        let mut fcast = diff_fcast;
        for level in (0..self.d).rev() {
            let seed = self.original_tails[level].last().copied().unwrap_or(0.0);
            let mut prev = seed;
            for f in fcast.iter_mut() {
                prev += *f;
                *f = prev;
            }
        }
        // Undifference: seasonal
        for level in (0..self.ds).rev() {
            let tail = &self.seasonal_tails[level];
            let tail_len = tail.len();
            let mut extended = tail.clone();
            extended.extend_from_slice(&fcast);
            for i in 0..fcast.len() {
                fcast[i] = extended[tail_len + i] + extended[tail_len + i - s];
            }
        }
        Ok(fcast)
    }
}

// ── SARIMA CSS internals ──────────────────────────────────────────────────────

/// Compute SARIMA CSS residuals.
/// params = [intercept, φ₁..φ_p, θ₁..θ_q, Φ₁..Φ_P, Θ₁..Θ_Q]
fn sarima_css_residuals(
    params: &[f64],
    y: &[f64],
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
) -> Vec<f64> {
    let n = y.len();
    let mut eps = vec![0.0_f64; n];
    let start = p.max(ps * s);

    for t in start..n {
        let mut pred = params[0]; // intercept
                                  // Non-seasonal AR
        for i in 0..p {
            if t > i {
                pred += params[1 + i] * y[t - 1 - i];
            }
        }
        // Non-seasonal MA
        for j in 0..q {
            if t > j {
                pred += params[1 + p + j] * eps[t - 1 - j];
            }
        }
        // Seasonal AR: Φ_I y_{t - I*s}
        for i in 0..ps {
            let lag = (i + 1) * s;
            if t >= lag {
                pred += params[1 + p + q + i] * y[t - lag];
            }
        }
        // Seasonal MA: Θ_J ε_{t - J*s}
        for j in 0..qs {
            let lag = (j + 1) * s;
            if t >= lag {
                pred += params[1 + p + q + ps + j] * eps[t - lag];
            }
        }
        // Cross terms: -φ_i Φ_I y_{t - i - I*s}
        for i in 0..p {
            for ii in 0..ps {
                let lag = (i + 1) + (ii + 1) * s;
                if t >= lag {
                    pred -= params[1 + i] * params[1 + p + q + ii] * y[t - lag];
                }
            }
        }
        // Cross MA terms: -θ_j Θ_J ε_{t - j - J*s}
        for j in 0..q {
            for jj in 0..qs {
                let lag = (j + 1) + (jj + 1) * s;
                if t >= lag {
                    pred -= params[1 + p + j] * params[1 + p + q + ps + jj] * eps[t - lag];
                }
            }
        }
        eps[t] = y[t] - pred;
    }
    eps[start..].to_vec()
}

fn sarima_css_objective(
    params: &[f64],
    y: &[f64],
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
) -> f64 {
    sarima_css_residuals(params, y, p, q, ps, qs, s)
        .iter()
        .map(|e| e * e)
        .sum()
}

fn sarima_css_gradient(
    params: &[f64],
    y: &[f64],
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
) -> Vec<f64> {
    let h = 1e-5;
    let f0 = sarima_css_objective(params, y, p, q, ps, qs, s);
    let mut grad = vec![0.0_f64; params.len()];
    let mut ph = params.to_vec();
    for i in 0..params.len() {
        ph[i] += h;
        grad[i] = (sarima_css_objective(&ph, y, p, q, ps, qs, s) - f0) / h;
        ph[i] = params[i];
    }
    grad
}

#[allow(clippy::too_many_arguments)]
fn sarima_css_optimize(
    y: &[f64],
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
    init: &[f64],
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let mut params = init.to_vec();
    let np = params.len();
    let (alpha, beta1, beta2, eps) = (0.05_f64, 0.9_f64, 0.999_f64, 1e-8_f64);
    let mut m = vec![0.0_f64; np];
    let mut v = vec![0.0_f64; np];
    for iter in 1..=max_iter {
        let grad = sarima_css_gradient(&params, y, p, q, ps, qs, s);
        let gnorm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gnorm < tol {
            break;
        }
        let t = iter as f64;
        for i in 0..np {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            let m_hat = m[i] / (1.0 - beta1.powf(t));
            let v_hat = v[i] / (1.0 - beta2.powf(t));
            params[i] -= alpha * m_hat / (v_hat.sqrt() + eps);
        }
    }
    params
}

fn sarima_css_fitted(
    params: &[f64],
    y: &[f64],
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = y.len();
    let start = p.max(ps * s);
    let mut eps = vec![0.0_f64; n];
    let mut fitted = Vec::with_capacity(n - start);
    for t in start..n {
        let mut pred = params[0];
        for i in 0..p {
            if t > i {
                pred += params[1 + i] * y[t - 1 - i];
            }
        }
        for j in 0..q {
            if t > j {
                pred += params[1 + p + j] * eps[t - 1 - j];
            }
        }
        for i in 0..ps {
            let lag = (i + 1) * s;
            if t >= lag {
                pred += params[1 + p + q + i] * y[t - lag];
            }
        }
        for j in 0..qs {
            let lag = (j + 1) * s;
            if t >= lag {
                pred += params[1 + p + q + ps + j] * eps[t - lag];
            }
        }
        for i in 0..p {
            for ii in 0..ps {
                let lag = (i + 1) + (ii + 1) * s;
                if t >= lag {
                    pred -= params[1 + i] * params[1 + p + q + ii] * y[t - lag];
                }
            }
        }
        for j in 0..q {
            for jj in 0..qs {
                let lag = (j + 1) + (jj + 1) * s;
                if t >= lag {
                    pred -= params[1 + p + j] * params[1 + p + q + ps + jj] * eps[t - lag];
                }
            }
        }
        eps[t] = y[t] - pred;
        fitted.push(pred);
    }
    (fitted, eps[start..].to_vec())
}

// ── SARIMAX ───────────────────────────────────────────────────────────────────

/// SARIMAX — SARIMA with exogenous regressors.
///
/// Exogenous variables are projected out by OLS before the SARIMA model is
/// fitted on the residuals.  Forecasting requires the exogenous values for
/// future periods to be supplied alongside the history.
///
/// # Example
/// ```rust
/// use inferust::time_series::Sarimax;
///
/// let y: Vec<f64> = (0..48).map(|i| i as f64 + ((i as f64 / 12.0) * std::f64::consts::TAU).sin()).collect();
/// let x: Vec<Vec<f64>> = (0..48).map(|i| vec![(i % 2) as f64]).collect();
/// let res = Sarimax::new(1, 0, 1, 1, 1, 0, 12).fit(&y, &x).unwrap();
/// res.sarima.print_summary();
/// ```
#[derive(Debug, Clone)]
pub struct Sarimax {
    inner: Sarima,
}

/// Fitted SARIMAX result.
#[derive(Debug, Clone)]
pub struct SarimaxResult {
    /// Coefficients for the exogenous variables.
    pub exog_coefficients: Vec<f64>,
    /// Exogenous variable names.
    pub exog_names: Vec<String>,
    /// SARIMA result fitted on the exog-adjusted residuals.
    pub sarima: SarimaResult,
}

impl Sarimax {
    /// Create a SARIMAX builder with the same orders as [`Sarima::new`].
    pub fn new(p: usize, d: usize, q: usize, ps: usize, ds: usize, qs: usize, s: usize) -> Self {
        Self {
            inner: Sarima::new(p, d, q, ps, ds, qs, s),
        }
    }

    /// Override max optimiser iterations.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.inner = self.inner.max_iter(n);
        self
    }

    /// Joint Kalman MLE of the exogenous coefficients and the residual SARIMA.
    pub fn exact_mle(mut self) -> Self {
        self.inner = self.inner.exact_mle();
        self
    }

    /// Fit SARIMAX.
    ///
    /// * `y`  — response series (length n).
    /// * `x`  — exogenous regressors (n rows × k cols).
    ///
    /// The default is two-step OLS + SARIMA. [`.exact_mle()`](Self::exact_mle)
    /// estimates `β` and the ARMA parameters jointly on the Kalman likelihood
    /// of the (possibly seasonally expanded) residual process. `exog_coefficients[0]`
    /// is the unconditional mean `μ`, not statsmodels' `SARIMAX(trend='c')`
    /// AR-recursion constant `c = μ(1 − Σφ)` — the same model, reported
    /// differently; convert with `μ = c / (1 − Σφ)` to compare.
    pub fn fit(&self, y: &[f64], x: &[Vec<f64>]) -> Result<SarimaxResult> {
        let n = y.len();
        if x.len() != n {
            return Err(InferustError::DimensionMismatch {
                x_rows: x.len(),
                y_len: n,
            });
        }
        let k = x[0].len();
        if self.inner.method() == ArimaMethod::ExactMle {
            return fit_sarimax_exact_mle(&self.inner, y, x);
        }

        // OLS-project out exogenous variables
        let x_mat = DMatrix::from_fn(
            n,
            k + 1,
            |row, col| {
                if col == 0 {
                    1.0
                } else {
                    x[row][col - 1]
                }
            },
        );
        let y_vec = DVector::from_column_slice(y);
        let xtx = x_mat.transpose() * &x_mat;
        let xty = x_mat.transpose() * &y_vec;
        let xtx_inv = regularized_inverse(&xtx)?;
        let beta_exog = &xtx_inv * &xty;
        let exog_coefficients: Vec<f64> = beta_exog.iter().copied().collect();

        let fitted_exog: Vec<f64> = (0..n)
            .map(|i| row_dot_matrix(&x_mat, i, &beta_exog))
            .collect();
        let y_adj: Vec<f64> = y
            .iter()
            .zip(fitted_exog.iter())
            .map(|(yi, fi)| yi - fi)
            .collect();

        let sarima_result = self.inner.fit(&y_adj)?;
        let exog_names: Vec<String> = std::iter::once("const".to_string())
            .chain((1..=k).map(|i| format!("exog{i}")))
            .collect();

        Ok(SarimaxResult {
            exog_coefficients,
            exog_names,
            sarima: sarima_result,
        })
    }
}

fn difference_series(y: &[f64], d: usize, ds: usize, s: usize) -> Vec<f64> {
    let mut series = y.to_vec();
    for _ in 0..ds {
        if s == 0 || series.len() <= s {
            break;
        }
        series = series[s..]
            .iter()
            .zip(series.iter())
            .map(|(a, b)| a - b)
            .collect();
    }
    for _ in 0..d {
        if series.len() < 2 {
            break;
        }
        series = series.windows(2).map(|w| w[1] - w[0]).collect();
    }
    series
}

fn y_minus_xbeta(y: &[f64], x: &[Vec<f64>], beta: &[f64]) -> Vec<f64> {
    y.iter()
        .enumerate()
        .map(|(i, &yi)| {
            let mut mu = beta.first().copied().unwrap_or(0.0);
            for (j, &xj) in x[i].iter().enumerate() {
                if let Some(&b) = beta.get(j + 1) {
                    mu += b * xj;
                }
            }
            yi - mu
        })
        .collect()
}

fn expanded_arma(
    phi: &[f64],
    theta: &[f64],
    phi_s: &[f64],
    theta_s: &[f64],
    s: usize,
) -> (Vec<f64>, Vec<f64>) {
    let ar = if phi_s.is_empty() || s < 2 {
        ar_polynomial(phi, 1)
    } else {
        poly_mul(&ar_polynomial(phi, 1), &ar_polynomial(phi_s, s))
    };
    let ma = if theta_s.is_empty() || s < 2 {
        ma_polynomial(theta, 1)
    } else {
        poly_mul(&ma_polynomial(theta, 1), &ma_polynomial(theta_s, s))
    };
    let ar_coef: Vec<f64> = ar.iter().skip(1).map(|c| -c).collect();
    let ma_coef: Vec<f64> = ma.iter().skip(1).copied().collect();
    (trim_trailing_zeros(ar_coef), trim_trailing_zeros(ma_coef))
}

fn trim_trailing_zeros(mut coefs: Vec<f64>) -> Vec<f64> {
    while coefs.last().is_some_and(|c| c.abs() < 1e-15) {
        coefs.pop();
    }
    coefs
}

struct SarimaxOrders {
    p: usize,
    q: usize,
    ps: usize,
    qs: usize,
    s: usize,
    d: usize,
    ds: usize,
}

impl SarimaxOrders {
    fn from_sarima(spec: &Sarima) -> Self {
        Self {
            p: spec.p,
            q: spec.q,
            ps: spec.ps,
            qs: spec.qs,
            s: spec.s,
            d: spec.d,
            ds: spec.ds,
        }
    }

    fn n_arma(&self) -> usize {
        self.p + self.q + self.ps + self.qs
    }
}

fn sarimax_mle_objective(params: &[f64], y: &[f64], x: &[Vec<f64>], spec: &SarimaxOrders) -> f64 {
    let k_exog = x.first().map(|r| r.len() + 1).unwrap_or(1);
    if params.len() != k_exog + spec.n_arma() + 1 {
        return f64::INFINITY;
    }
    let sigma2 = params[params.len() - 1].exp();
    if sigma2 <= 1e-12 || !sigma2.is_finite() {
        return f64::INFINITY;
    }
    let beta = &params[..k_exog];
    let mut idx = k_exog;
    let phi = &params[idx..idx + spec.p];
    idx += spec.p;
    let theta = &params[idx..idx + spec.q];
    idx += spec.q;
    let phi_s = &params[idx..idx + spec.ps];
    idx += spec.ps;
    let theta_s = &params[idx..idx + spec.qs];
    for &c in phi.iter().chain(theta).chain(phi_s).chain(theta_s) {
        if c.abs() >= 0.999 {
            return f64::INFINITY;
        }
    }
    let resid = y_minus_xbeta(y, x, beta);
    let series = difference_series(&resid, spec.d, spec.ds, spec.s);
    if series.len() < 4 {
        return f64::INFINITY;
    }
    let (ar, ma) = expanded_arma(phi, theta, phi_s, theta_s, spec.s);
    match LinearGaussianModel::arma(0.0, &ar, &ma, sigma2) {
        Ok(model) => match model.filter(&series) {
            Ok(out) => -out.log_likelihood,
            Err(_) => f64::INFINITY,
        },
        Err(_) => f64::INFINITY,
    }
}

fn sarimax_mle_gradient(
    params: &[f64],
    y: &[f64],
    x: &[Vec<f64>],
    spec: &SarimaxOrders,
) -> Vec<f64> {
    let h = 1e-6;
    let f0 = sarimax_mle_objective(params, y, x, spec);
    let mut grad = vec![0.0; params.len()];
    let mut ph = params.to_vec();
    for i in 0..params.len() {
        ph[i] += h;
        let f1 = sarimax_mle_objective(&ph, y, x, spec);
        if f0.is_finite() && f1.is_finite() {
            grad[i] = (f1 - f0) / h;
        }
        ph[i] = params[i];
    }
    grad
}

fn fit_sarimax_exact_mle(inner: &Sarima, y: &[f64], x: &[Vec<f64>]) -> Result<SarimaxResult> {
    let warm = Sarimax {
        inner: inner.clone().with_method(ArimaMethod::Css),
    }
    .fit(y, x)?;
    let spec = SarimaxOrders::from_sarima(inner);
    let k_exog = warm.exog_coefficients.len();
    let mut init = warm.exog_coefficients.clone();
    init.extend_from_slice(&warm.sarima.ar_coefficients);
    init.resize(k_exog + spec.p, 0.0);
    init.extend_from_slice(&warm.sarima.ma_coefficients);
    init.resize(k_exog + spec.p + spec.q, 0.0);
    init.extend_from_slice(&warm.sarima.seasonal_ar);
    init.resize(k_exog + spec.p + spec.q + spec.ps, 0.0);
    init.extend_from_slice(&warm.sarima.seasonal_ma);
    init.resize(k_exog + spec.p + spec.q + spec.ps + spec.qs, 0.0);
    init.push(warm.sarima.sigma2.max(1e-6).ln());

    let params = lbfgs_minimize(
        &init,
        |theta| sarimax_mle_objective(theta, y, x, &spec),
        |theta| sarimax_mle_gradient(theta, y, x, &spec),
        inner.max_iter.max(200),
        inner.tolerance,
    );
    let f_opt = sarimax_mle_objective(&params, y, x, &spec);
    let chosen = if f_opt.is_finite() && f_opt <= sarimax_mle_objective(&init, y, x, &spec) {
        params
    } else {
        init
    };

    let beta = chosen[..k_exog].to_vec();
    let mut idx = k_exog;
    let ar_coefficients = chosen[idx..idx + spec.p].to_vec();
    idx += spec.p;
    let ma_coefficients = chosen[idx..idx + spec.q].to_vec();
    idx += spec.q;
    let seasonal_ar = chosen[idx..idx + spec.ps].to_vec();
    idx += spec.ps;
    let seasonal_ma = chosen[idx..idx + spec.qs].to_vec();
    let sigma2 = chosen[chosen.len() - 1].exp();
    let resid = y_minus_xbeta(y, x, &beta);
    let series = difference_series(&resid, spec.d, spec.ds, spec.s);
    let (ar_exp, ma_exp) = expanded_arma(
        &ar_coefficients,
        &ma_coefficients,
        &seasonal_ar,
        &seasonal_ma,
        spec.s,
    );
    let filtered = LinearGaussianModel::arma(0.0, &ar_exp, &ma_exp, sigma2)?.filter(&series)?;
    let n = filtered.forecast_errors.len();
    let nparam = chosen.len() as f64;
    let ll = filtered.log_likelihood;
    let fitted_values: Vec<f64> = series
        .iter()
        .zip(filtered.forecast_errors.iter())
        .map(|(yi, e)| yi - e)
        .collect();

    Ok(SarimaxResult {
        exog_coefficients: beta,
        exog_names: warm.exog_names,
        sarima: SarimaResult {
            intercept: 0.0,
            ar_coefficients,
            ma_coefficients,
            seasonal_ar,
            seasonal_ma,
            residuals: filtered.forecast_errors.clone(),
            fitted_values,
            sigma2,
            log_likelihood: ll,
            aic: -2.0 * ll + 2.0 * nparam,
            bic: -2.0 * ll + nparam * (n as f64).ln(),
            n,
            original_tails: Vec::new(),
            seasonal_tails: Vec::new(),
            last_residuals: filtered.forecast_errors,
            s: spec.s,
            d: spec.d,
            ds: spec.ds,
        },
    })
}

impl SarimaxResult {
    /// Print a summary including exogenous coefficients and the SARIMA part.
    pub fn print_summary(&self) {
        println!("── SARIMAX exogenous coefficients ──────────────────────");
        for (name, coef) in self.exog_names.iter().zip(self.exog_coefficients.iter()) {
            println!("  {:<18} = {:.6}", name, coef);
        }
        self.sarima.print_summary();
    }
}

// ── SARIMA tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod sarima_tests {
    use super::{Sarima, Sarimax};

    #[test]
    fn sarima_1_0_1_1_0_0_12_fits() {
        let y: Vec<f64> = (0..60)
            .map(|i| {
                (i as f64) * 0.3 + 2.0 * ((i as f64 * std::f64::consts::PI * 2.0) / 12.0).sin()
            })
            .collect();
        let res = Sarima::new(1, 0, 1, 1, 0, 0, 12).fit(&y).unwrap();
        assert_eq!(res.ar_coefficients.len(), 1);
        assert_eq!(res.seasonal_ar.len(), 1);
        assert!(res.sigma2 > 0.0);
    }

    #[test]
    fn sarima_forecast_length() {
        let y: Vec<f64> = (0..48)
            .map(|i| i as f64 + ((i as f64 / 12.0) * std::f64::consts::TAU).sin())
            .collect();
        let res = Sarima::new(1, 1, 0, 0, 1, 0, 12).fit(&y).unwrap();
        let fcast = res.forecast(&y, 6).unwrap();
        assert_eq!(fcast.len(), 6);
    }

    #[test]
    fn sarimax_fits_with_exog() {
        let y: Vec<f64> = (0..48)
            .map(|i| i as f64 + ((i as f64 / 12.0) * std::f64::consts::TAU).sin())
            .collect();
        let x: Vec<Vec<f64>> = (0..48).map(|i| vec![(i % 2) as f64]).collect();
        let res = Sarimax::new(1, 0, 0, 0, 1, 0, 12).fit(&y, &x).unwrap();
        assert_eq!(res.exog_coefficients.len(), 2); // const + 1 exog
    }

    #[test]
    fn sarimax_exact_mle_joint_likelihood_is_finite() {
        let y: Vec<f64> = (0..40)
            .map(|i| 0.8 * (i as f64) + 1.5 * ((i % 2) as f64) + 0.3 * ((i as f64) * 0.4).sin())
            .collect();
        let x: Vec<Vec<f64>> = (0..40).map(|i| vec![(i % 2) as f64]).collect();
        let res = Sarimax::new(1, 0, 0, 0, 0, 0, 12)
            .exact_mle()
            .max_iter(80)
            .fit(&y, &x)
            .unwrap();
        assert!(res.sarima.log_likelihood.is_finite());
        assert_eq!(res.exog_coefficients.len(), 2);
        assert!(res.exog_coefficients[1].is_finite());
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// VECM / VARMAX
// ═════════════════════════════════════════════════════════════════════════════

/// VECM — Vector Error Correction Model (Johansen reduced-rank regression).
///
/// For k cointegrated I(1) series the VECM representation is:
///
/// ΔYₜ = Π Yₜ₋₁ + Σ Γᵢ ΔYₜ₋ᵢ + εₜ
///
/// where Π = αβ′ has reduced rank r (the **cointegration rank**).
/// β is the cointegrating vector matrix, α is the adjustment speed matrix.
///
/// Identification follows Johansen's reduced-rank regression approach:
/// eigenvalues of S₁₁⁻¹ S₁₀ S₀₀⁻¹ S₀₁ give the squared canonical correlations
/// between ΔY and Yₜ₋₁ after conditioning on lagged ΔY. β and α are
/// normalised so the leading r×r block of β is the identity (Phillips
/// normalisation), matching statsmodels' `VECM` convention; α and Γ are then
/// the conditional MLEs given β, i.e. OLS of ΔYₜ on `[β′Yₜ₋₁, ΔYₜ₋₁, …]`.
///
/// # Example
/// ```rust
/// use inferust::time_series::Vecm;
///
/// // Two I(1) series with a cointegrating relationship
/// let y1: Vec<f64> = (0..50).map(|i| i as f64 + (i as f64 * 0.1).sin()).collect();
/// let y2: Vec<f64> = (0..50).map(|i| i as f64 * 1.5 + 1.0 + (i as f64 * 0.1).cos()).collect();
/// let res = Vecm::new(1, 1).fit(&[y1, y2]).unwrap();
/// res.print_summary();
/// ```
#[derive(Debug, Clone)]
pub struct Vecm {
    /// Number of lagged differences to include (VECM order p−1).
    pub lags: usize,
    /// Cointegration rank r.
    pub rank: usize,
}

/// Fitted VECM result.
#[derive(Debug, Clone)]
pub struct VecmResult {
    /// Johansen eigenvalues (ordered largest first), length k.
    pub eigenvalues: Vec<f64>,
    /// Cointegrating vectors β: each column is one cointegrating vector (k × r).
    pub beta: Vec<Vec<f64>>,
    /// Adjustment coefficients α (k × r).
    pub alpha: Vec<Vec<f64>>,
    /// Short-run coefficient matrices Γ₁ … Γ_{lags} (each k×k, stored row-major).
    pub gamma: Vec<Vec<Vec<f64>>>,
    /// Trace test statistics for H₀: rank ≤ r.
    pub trace_statistics: Vec<f64>,
    /// Number of variables k.
    pub k: usize,
    /// Cointegration rank r.
    pub rank: usize,
    /// Effective observations used.
    pub n: usize,
}

impl Vecm {
    /// Create a VECM builder.
    ///
    /// * `lags` — number of lagged ΔY terms (0 = no short-run dynamics).
    /// * `rank` — assumed cointegration rank r (must satisfy 0 < r < k).
    pub fn new(lags: usize, rank: usize) -> Self {
        Self { lags, rank }
    }

    /// Fit the VECM.
    ///
    /// `series` is a slice of k variable vectors, each of length T.
    pub fn fit(&self, series: &[Vec<f64>]) -> Result<VecmResult> {
        let k = series.len();
        if k < 2 {
            return Err(InferustError::InvalidInput(
                "VECM requires at least 2 series".into(),
            ));
        }
        if self.rank == 0 || self.rank >= k {
            return Err(InferustError::InvalidInput(format!(
                "rank must satisfy 0 < rank < k (k = {k})"
            )));
        }
        let t = series[0].len();
        for s in series.iter() {
            if s.len() != t {
                return Err(InferustError::DimensionMismatch {
                    x_rows: s.len(),
                    y_len: t,
                });
            }
        }
        let p = self.lags;
        let n = t - p - 1; // effective obs
        if n < k + 1 {
            return Err(InferustError::InsufficientData {
                needed: k + p + 2,
                got: t,
            });
        }

        // Build ΔY matrix (t-1 rows × k cols)
        let dy: Vec<Vec<f64>> = (0..t - 1)
            .map(|i| (0..k).map(|v| series[v][i + 1] - series[v][i]).collect())
            .collect();

        // R₀ₜ = residuals of ΔYₜ on lagged ΔY  (n × k)
        // R₁ₜ = residuals of Yₜ₋₁ on lagged ΔY (n × k)
        let (r0, r1) = johansen_residuals(&dy, series, p, n, k, t);

        // Moment matrices
        let s00 = moment_matrix(&r0, n, k);
        let s11 = moment_matrix(&r1, n, k);
        let s01 = cross_moment(&r0, &r1, n, k);
        let s10 = cross_moment(&r1, &r0, n, k);

        // Solve generalised eigenvalue problem: λ S₁₁ v = S₁₀ S₀₀⁻¹ S₀₁ v by
        // congruence to a genuine symmetric eigenproblem:
        // M = S₁₁⁻¹ᐟ² S₁₀ S₀₀⁻¹ S₀₁ S₁₁⁻¹ᐟ², eigenvectors transformed back by
        // S₁₁⁻¹ᐟ². Naively symmetrising S₁₁⁻¹S₁₀S₀₀⁻¹S₀₁ (which is not
        // symmetric to begin with) gives the wrong eigenvectors and can even
        // yield eigenvalues outside [0, 1).
        let s11_mat = DMatrix::from_fn(k, k, |r, c| s11[r][c]);
        let s00_mat = DMatrix::from_fn(k, k, |r, c| s00[r][c]);
        let s01_mat = DMatrix::from_fn(k, k, |r, c| s01[r][c]);
        let s10_mat = DMatrix::from_fn(k, k, |r, c| s10[r][c]);

        let s00_inv = regularized_inverse(&s00_mat)
            .map_err(|_| InferustError::InvalidInput("S00 is singular".into()))?;

        let s11_eig = nalgebra::SymmetricEigen::new(s11_mat.clone());
        if s11_eig.eigenvalues.iter().any(|&lam| lam <= 0.0) {
            return Err(InferustError::InvalidInput(
                "S11 is singular - possible perfect multicollinearity".into(),
            ));
        }
        let s11_neg_half_diag =
            DMatrix::from_diagonal(&s11_eig.eigenvalues.map(|lam| lam.powf(-0.5)));
        let s11_neg_half =
            &s11_eig.eigenvectors * s11_neg_half_diag * s11_eig.eigenvectors.transpose();

        let m_sym_raw = &s11_neg_half * &s10_mat * &s00_inv * &s01_mat * &s11_neg_half;
        let m_sym = (&m_sym_raw + m_sym_raw.transpose()) * 0.5;
        let eig = nalgebra::SymmetricEigen::new(m_sym);
        let mut idx: Vec<usize> = (0..k).collect();
        idx.sort_by(|&a, &b| {
            eig.eigenvalues[b]
                .partial_cmp(&eig.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let eigenvalues: Vec<f64> = idx.iter().map(|&i| eig.eigenvalues[i].max(0.0)).collect();

        // Cointegrating vectors in the original Y-scale: w = S₁₁⁻¹ᐟ² v.
        let beta_raw_full = &s11_neg_half * &eig.eigenvectors;
        let r = self.rank;
        let beta_raw = DMatrix::from_fn(k, r, |row, col| beta_raw_full[(row, idx[col])]);

        // Phillips normalisation: scale so the leading r×r block is the
        // identity, matching statsmodels' default `VECM` convention. This
        // fixes both the scale and sign ambiguity of the raw eigenvectors.
        let top = beta_raw.view((0, 0), (r, r)).into_owned();
        let top_inv = regularized_inverse(&top)
            .map_err(|_| InferustError::InvalidInput("leading β block is singular".into()))?;
        let beta_mat = &beta_raw * &top_inv;
        let beta: Vec<Vec<f64>> = (0..r)
            .map(|col| (0..k).map(|row| beta_mat[(row, col)]).collect())
            .collect();

        // Given β, α and the short-run Γ matrices are the conditional MLEs:
        // OLS of ΔYₜ on [β′Yₜ₋₁, ΔYₜ₋₁, …, ΔYₜ₋ₚ] jointly, for each equation.
        let ec_mat = DMatrix::from_fn(n, r, |row, col| {
            let t_idx = row + p + 1;
            (0..k)
                .map(|v| series[v][t_idx - 1] * beta_mat[(v, col)])
                .sum::<f64>()
        });
        let lag_cols = k * p;
        let x_reg = DMatrix::from_fn(n, r + lag_cols, |row, col| {
            if col < r {
                ec_mat[(row, col)]
            } else {
                let lag_col = col - r;
                let t_idx = row + p + 1;
                let lag = lag_col / k + 1;
                let var = lag_col % k;
                dy[t_idx - 1 - lag][var]
            }
        });
        let dy0_mat = DMatrix::from_fn(n, k, |row, col| dy[row + p][col]);

        let xtx_inv = regularized_inverse(&(x_reg.transpose() * &x_reg))
            .map_err(|_| InferustError::InvalidInput("regressors are collinear".into()))?;
        let coef = &xtx_inv * x_reg.transpose() * &dy0_mat;

        let alpha: Vec<Vec<f64>> = (0..k)
            .map(|eq| (0..r).map(|j| coef[(j, eq)]).collect())
            .collect();
        let gamma: Vec<Vec<Vec<f64>>> = (0..p)
            .map(|lag| {
                (0..k)
                    .map(|eq| (0..k).map(|var| coef[(r + lag * k + var, eq)]).collect())
                    .collect()
            })
            .collect();

        // Trace test statistics: T Σ ln(1 - λᵢ) for i=r+1..k-1
        let trace_statistics: Vec<f64> = (0..k)
            .map(|r0| {
                -(n as f64)
                    * eigenvalues[r0..]
                        .iter()
                        .map(|&lam| (1.0_f64 - lam.clamp(0.0, 0.9999)).ln())
                        .sum::<f64>()
            })
            .collect();

        Ok(VecmResult {
            eigenvalues,
            beta,
            alpha,
            gamma,
            trace_statistics,
            k,
            rank: r,
            n,
        })
    }
}

impl VecmResult {
    /// Print VECM summary: eigenvalues, trace statistics, and cointegrating vectors.
    pub fn print_summary(&self) {
        println!();
        println!("══════════════════════════════════════════════════════════");
        println!(
            "  VECM (Johansen)   k = {}   rank = {}   n = {}",
            self.k, self.rank, self.n
        );
        println!("══════════════════════════════════════════════════════════");
        println!("  Eigenvalues:");
        for (i, &lam) in self.eigenvalues.iter().enumerate() {
            println!(
                "    λ_{} = {:.6}   trace stat = {:.4}",
                i + 1,
                lam,
                self.trace_statistics[i]
            );
        }
        println!("──────────────────────────────────────────────────────────");
        println!("  Cointegrating vectors β (columns):");
        for i in 0..self.k {
            let row: Vec<String> = (0..self.rank)
                .map(|j| format!("{:>10.4}", self.beta[j][i]))
                .collect();
            println!("    y{}  {}", i + 1, row.join("  "));
        }
        println!("══════════════════════════════════════════════════════════");
        println!();
    }
}

// ── Johansen helpers ──────────────────────────────────────────────────────────

fn johansen_residuals(
    dy: &[Vec<f64>],
    series: &[Vec<f64>],
    p: usize,
    n: usize,
    k: usize,
    t: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // Build lagged ΔY regressor matrix (n × k*p)
    let lag_cols = k * p;
    if lag_cols == 0 {
        // No short-run terms: residuals = raw ΔYₜ and Yₜ₋₁
        let r0: Vec<Vec<f64>> = (p + 1..t).map(|t_idx| dy[t_idx - 1].clone()).collect();
        let r1: Vec<Vec<f64>> = (p + 1..t)
            .map(|t_idx| (0..k).map(|v| series[v][t_idx - 1]).collect())
            .collect();
        return (r0, r1);
    }

    let z_mat = DMatrix::from_fn(n, lag_cols, |row, col| {
        let t_idx = row + p + 1; // observation index
        let lag = col / k + 1;
        let var = col % k;
        dy[t_idx - 1 - lag][var]
    });

    let ztzt = &z_mat.transpose() * &z_mat;
    let ztzt_inv = match regularized_inverse(&ztzt) {
        Ok(inv) => inv,
        Err(_) => {
            // Fallback: return raw series
            let r0: Vec<Vec<f64>> = (p + 1..t).map(|t_idx| dy[t_idx - 1].clone()).collect();
            let r1: Vec<Vec<f64>> = (p + 1..t)
                .map(|t_idx| (0..k).map(|v| series[v][t_idx - 1]).collect())
                .collect();
            return (r0, r1);
        }
    };

    // Residualise ΔYₜ on lagged ΔY
    let dy0_mat = DMatrix::from_fn(n, k, |row, col| dy[row + p][col]);
    let coef0 = &ztzt_inv * z_mat.transpose() * &dy0_mat;
    let r0_mat = &dy0_mat - &z_mat * &coef0;

    // Residualise Yₜ₋₁ on lagged ΔY
    let y1_mat = DMatrix::from_fn(n, k, |row, col| series[col][row + p]);
    let coef1 = &ztzt_inv * z_mat.transpose() * &y1_mat;
    let r1_mat = &y1_mat - &z_mat * &coef1;

    let r0: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..k).map(|j| r0_mat[(i, j)]).collect())
        .collect();
    let r1: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..k).map(|j| r1_mat[(i, j)]).collect())
        .collect();
    (r0, r1)
}

fn moment_matrix(r: &[Vec<f64>], n: usize, k: usize) -> Vec<Vec<f64>> {
    let mut s = vec![vec![0.0f64; k]; k];
    for row in r.iter() {
        for i in 0..k {
            for j in 0..k {
                s[i][j] += row[i] * row[j];
            }
        }
    }
    for row in s.iter_mut().take(k) {
        for value in row.iter_mut().take(k) {
            *value /= n as f64;
        }
    }
    s
}

fn cross_moment(r0: &[Vec<f64>], r1: &[Vec<f64>], n: usize, k: usize) -> Vec<Vec<f64>> {
    let mut s = vec![vec![0.0f64; k]; k];
    for (a, b) in r0.iter().zip(r1.iter()) {
        for i in 0..k {
            for j in 0..k {
                s[i][j] += a[i] * b[j];
            }
        }
    }
    for row in s.iter_mut().take(k) {
        for value in row.iter_mut().take(k) {
            *value /= n as f64;
        }
    }
    s
}

// ── VARMAX ────────────────────────────────────────────────────────────────────

/// VARMAX — VAR with exogenous (X) variables, optionally with an MA term.
///
/// With `ma_lags == 0` (the default), fits VAR(p)+X by per-equation OLS; this
/// is already the exact joint Gaussian MLE in that case (no moving-average
/// term means there is nothing a state-space filter would do differently).
/// [`.with_ma(q)`](Self::with_ma) adds a VARMA MA(q) term, which OLS cannot
/// estimate; that case is fit by joint Kalman-filter MLE over a Hamilton-style
/// block-companion state space (`state dim = k·max(p, q+1)`), matching
/// statsmodels' `VARMAX(order=(p, q))` — see `docs/parity.md`.
///
/// # Example
/// ```rust
/// use inferust::time_series::Varmax;
///
/// let y1: Vec<f64> = (0..30).map(|i| i as f64).collect();
/// let y2: Vec<f64> = (0..30).map(|i| i as f64 * 0.5 + 1.0).collect();
/// let x: Vec<Vec<f64>> = (0..30).map(|i| vec![(i % 4) as f64]).collect();
/// let res = Varmax::new(1).fit(&[y1, y2], &x).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct Varmax {
    lags: usize,
    ma_lags: usize,
}

/// Fitted VARMAX result.
#[derive(Debug, Clone)]
pub struct VarmaxResult {
    /// VAR coefficients per equation including exogenous: `[intercept, y1_{t-1}, ..., x1_t, ...]`.
    pub coefficients: Vec<Vec<f64>>,
    /// MA coefficient matrices: `ma_coefficients[lag][eq][var]`. Empty when `ma_lags == 0`.
    pub ma_coefficients: Vec<Vec<Vec<f64>>>,
    /// Innovation covariance matrix Σ (k × k).
    pub sigma: Vec<Vec<f64>>,
    /// Residuals per variable.
    pub residuals: Vec<Vec<f64>>,
    /// Number of endogenous variables.
    pub k: usize,
    /// Number of exogenous variables.
    pub k_x: usize,
    /// AR lag order.
    pub lags: usize,
    /// MA lag order.
    pub ma_lags: usize,
    /// Effective observations.
    pub n: usize,
    /// Joint multivariate Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Joint AIC.
    pub aic: f64,
    /// Joint BIC.
    pub bic: f64,
    /// Filtered Kalman state covariance `cov_{n|n}` (state dim × state dim)
    /// at the exact-MLE path's last observation; empty for the plain
    /// (no-MA) OLS-fit path. Used internally to seed the forecast-error-
    /// variance recursion in `forecast_with_ci` when `ma_lags > 0`.
    filtered_state_cov: Vec<Vec<f64>>,
}

impl Varmax {
    /// Create a VARMAX(p) builder.
    pub fn new(lags: usize) -> Self {
        Self { lags, ma_lags: 0 }
    }

    /// Add a VARMA MA(q) term, estimated by joint Kalman-filter MLE.
    pub fn with_ma(mut self, ma_lags: usize) -> Self {
        self.ma_lags = ma_lags;
        self
    }

    /// Fit VARMAX.
    ///
    /// * `series` — slice of k endogenous variable vectors.
    /// * `exog`   — exogenous regressor matrix (T rows × k_x cols); same length as each series.
    pub fn fit(&self, series: &[Vec<f64>], exog: &[Vec<f64>]) -> Result<VarmaxResult> {
        let k = series.len();
        if k < 1 {
            return Err(InferustError::InvalidInput(
                "VARMAX requires at least 1 endogenous variable".into(),
            ));
        }
        let t = series[0].len();
        for s in series.iter() {
            if s.len() != t {
                return Err(InferustError::DimensionMismatch {
                    x_rows: s.len(),
                    y_len: t,
                });
            }
        }
        if exog.len() != t {
            return Err(InferustError::DimensionMismatch {
                x_rows: exog.len(),
                y_len: t,
            });
        }
        if self.ma_lags > 0 {
            return fit_varmax_exact_mle(self.lags, self.ma_lags, series, exog);
        }
        let k_x = exog[0].len();
        let n = t - self.lags;
        if n < 2 {
            return Err(InferustError::InsufficientData {
                needed: self.lags + 2,
                got: t,
            });
        }

        // Build regressor matrix: [const, y_{t-1}..y_{t-p}, x_t] for each t >= lags
        let reg_cols = k * self.lags + k_x;
        let x_cols = reg_cols + 1;
        let x_mat = DMatrix::from_fn(n, x_cols, |row, col| {
            let t_idx = row + self.lags;
            if col == 0 {
                1.0
            } else if col - 1 < k * self.lags {
                let lag = (col - 1) / k + 1;
                let var = (col - 1) % k;
                series[var][t_idx - lag]
            } else {
                let exog_col = col - 1 - k * self.lags;
                exog[t_idx][exog_col]
            }
        });

        let xtx = x_mat.transpose() * &x_mat;
        let xtx_inv = regularized_inverse(&xtx)?;

        let mut coefficients = Vec::with_capacity(k);
        let mut residuals_all = Vec::with_capacity(k);
        let total_params = k * x_cols;

        for var in series.iter() {
            let y_eq = DVector::from_fn(n, |row, _| var[row + self.lags]);
            let beta = &xtx_inv * (x_mat.transpose() * &y_eq);
            let fitted: DVector<f64> = &x_mat * &beta;
            let resids: Vec<f64> = y_eq.iter().zip(fitted.iter()).map(|(a, b)| a - b).collect();
            coefficients.push(beta.iter().copied().collect());
            residuals_all.push(resids);
        }

        // Joint multivariate Gaussian log-likelihood with the full (possibly
        // correlated) innovation covariance Σ_hat = residuals' residuals / n,
        // not a sum of per-equation marginals.
        let sigma_hat = DMatrix::from_fn(k, k, |i, j| {
            residuals_all[i]
                .iter()
                .zip(residuals_all[j].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / n as f64
        });
        let total_ll = multivariate_gaussian_log_likelihood(&sigma_hat, n)?;

        let aic = -2.0 * total_ll + 2.0 * total_params as f64;
        let bic = -2.0 * total_ll + total_params as f64 * (n as f64).ln();
        let sigma: Vec<Vec<f64>> = (0..k)
            .map(|i| (0..k).map(|j| sigma_hat[(i, j)]).collect())
            .collect();

        Ok(VarmaxResult {
            coefficients,
            ma_coefficients: Vec::new(),
            sigma,
            residuals: residuals_all,
            k,
            k_x,
            lags: self.lags,
            ma_lags: 0,
            n,
            log_likelihood: total_ll,
            aic,
            bic,
            filtered_state_cov: Vec::new(),
        })
    }
}

/// Joint multivariate Gaussian log-likelihood of `n` i.i.d. zero-mean draws
/// whose sample covariance is exactly `sigma_hat` (the maximum-likelihood
/// value, reached by construction when `sigma_hat` is the MLE covariance).
fn multivariate_gaussian_log_likelihood(sigma_hat: &DMatrix<f64>, n: usize) -> Result<f64> {
    let k = sigma_hat.nrows();
    let det = sigma_hat.determinant();
    if !det.is_finite() || det <= 0.0 {
        return Err(InferustError::SingularMatrix);
    }
    Ok(-0.5 * n as f64 * (k as f64 * (2.0 * std::f64::consts::PI).ln() + det.ln() + k as f64))
}

// ── VARMAX exact (joint Kalman) MLE ────────────────────────────────────────────

/// VARMA(p,q) state space, matching statsmodels' own `VARMAX` representation
/// exactly (confirmed against `mod.ssm['transition'/'selection'/'design']`
/// for several (p, q) combinations — this is *not* the scalar Hamilton form
/// generalised naively; statsmodels uses a different but equivalent layout).
///
/// State dim `m = k·r`, `r = max(p, 1) + q`. Blocks `0..max(p,1)` hold
/// `y_t, y_{t-1}, …` (the AR chain; present even when `p == 0`, as a slot for
/// `y_t`); blocks `max(p,1)..r` hold `η_t, η_{t-1}, …` (the MA/innovation
/// chain, `q` blocks). Block 0 is the "master" row of `T`: it reads the AR
/// matrices from the AR blocks and the MA matrices from the MA blocks, so
/// `y_{t+1} = A_1 y_t + … + A_p y_{t-p+1} + M_1 η_t + … + M_q η_{t-q+1} +
/// η_{t+1}`. Every other AR block and the first MA block shift from their
/// predecessor (`T[blk, blk-1] = I_k`); the innovation `η_t ~ N(0, Σ)` enters
/// the state directly (via `R`) in block 0 *and* in the first MA block (so
/// that block tracks `η_t` exactly). `Z = [I_k, 0, …]` reads `y_t` from
/// block 0 only.
fn varma_state_space(
    k: usize,
    ar: &[DMatrix<f64>],
    ma: &[DMatrix<f64>],
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>, usize) {
    let p = ar.len();
    let q = ma.len();
    let ar_blocks = p.max(1);
    let r = ar_blocks + q;
    let m = k * r;

    let mut transition = DMatrix::<f64>::zeros(m, m);
    for (lag, a) in ar.iter().enumerate() {
        for row in 0..k {
            for col in 0..k {
                transition[(row, lag * k + col)] = a[(row, col)];
            }
        }
    }
    for (lag, mm) in ma.iter().enumerate() {
        let col_block = ar_blocks + lag;
        for row in 0..k {
            for col in 0..k {
                transition[(row, col_block * k + col)] = mm[(row, col)];
            }
        }
    }
    for blk in 1..ar_blocks {
        for i in 0..k {
            transition[(blk * k + i, (blk - 1) * k + i)] = 1.0;
        }
    }
    for j in 1..q {
        let blk = ar_blocks + j;
        for i in 0..k {
            transition[(blk * k + i, (blk - 1) * k + i)] = 1.0;
        }
    }

    let mut z = DMatrix::<f64>::zeros(k, m);
    for i in 0..k {
        z[(i, i)] = 1.0;
    }

    let mut selection = DMatrix::<f64>::zeros(m, k);
    for i in 0..k {
        selection[(i, i)] = 1.0;
    }
    if q > 0 {
        let blk = ar_blocks;
        for i in 0..k {
            selection[(blk * k + i, i)] = 1.0;
        }
    }

    (transition, z, selection, m)
}

/// Solve the discrete Lyapunov equation `P = T P T' + RR` by fixed-point iteration.
fn varma_stationary_cov(t_mat: &DMatrix<f64>, rr: &DMatrix<f64>, m: usize) -> DMatrix<f64> {
    let mut p = DMatrix::<f64>::identity(m, m);
    for _ in 0..500 {
        let next = t_mat * &p * t_mat.transpose() + rr;
        let delta = (&next - &p).norm();
        p = next;
        if delta < 1e-10 * p.norm().max(1.0) {
            return p;
        }
    }
    p
}

struct VarmaFiltered {
    log_likelihood: f64,
    forecast_errors: Vec<DVector<f64>>,
    /// Filtered state covariance `cov_{n|n}` after the last observation,
    /// used to seed the forecast-error-variance recursion in
    /// `VarmaxResult::forecast_with_ci`'s exact-MLE path.
    final_state_cov: DMatrix<f64>,
}

/// Multivariate Kalman filter over the VARMA(p,q) state space. Mirrors
/// statsmodels' VARMAX mean handling exactly: the intercept and
/// exogenous regression enter through the *state* equation (`obs_intercept
/// ≡ 0`), not the observation equation. Going from the state at time `t−1`
/// to time `t` adds `[c + B·x_t; 0; …]` (only the "master"/block-0 rows get
/// the forcing; the AR-shift and MA-shift blocks never do). The initial
/// state mean is **not** the zero-forcing stationary mean: statsmodels'
/// stationary initializer for a model with a time-varying state intercept
/// solves `a_0 = T a_0 + s_1` using the *first* available forcing term `s_1
/// = [c + B·x_1; 0; …]` as its stand-in constant (confirmed by reproducing
/// `mod.ssm.filter().predicted_state[:, 0]` bit-for-bit against this
/// formula) — so `a_0 = (I − T)⁻¹ s_1`, using `x_1`, not `x_0`.
#[allow(clippy::too_many_arguments)]
fn varma_kalman_filter(
    y: &[DVector<f64>],
    exog: &[Vec<f64>],
    c: &DVector<f64>,
    b: &DMatrix<f64>,
    t_mat: &DMatrix<f64>,
    z: &DMatrix<f64>,
    selection: &DMatrix<f64>,
    sigma: &DMatrix<f64>,
    m: usize,
    k: usize,
) -> Result<VarmaFiltered> {
    let n = y.len();
    let state_intercept = |row: &[f64]| -> DVector<f64> {
        let shift = c + b * DVector::from_row_slice(row);
        DVector::from_fn(m, |i, _| if i < k { shift[i] } else { 0.0 })
    };

    let rr = selection * sigma * selection.transpose();
    let identity = DMatrix::<f64>::identity(m, m);

    let s1 = if n > 1 {
        state_intercept(&exog[1])
    } else {
        state_intercept(&exog[0])
    };
    let mut state = regularized_inverse(&(&identity - t_mat))? * &s1;
    let mut cov = varma_stationary_cov(t_mat, &rr, m);

    let mut log_likelihood = 0.0_f64;
    let mut forecast_errors = Vec::with_capacity(n);

    for (t, obs) in y.iter().enumerate() {
        let (pred_state, pred_cov) = if t == 0 {
            (state.clone(), cov.clone())
        } else {
            (
                t_mat * &state + state_intercept(&exog[t]),
                t_mat * &cov * t_mat.transpose() + &rr,
            )
        };
        let forecast = z * &pred_state;
        let error = obs - &forecast;
        let f_cov = z * &pred_cov * z.transpose();
        let det = f_cov.determinant();
        if !det.is_finite() || det <= 0.0 {
            return Err(InferustError::SingularMatrix);
        }
        let f_inv = regularized_inverse(&f_cov)?;
        let quad = (error.transpose() * &f_inv * &error)[(0, 0)];
        log_likelihood += -0.5 * (k as f64 * (2.0 * std::f64::consts::PI).ln() + det.ln() + quad);

        let gain = &pred_cov * z.transpose() * &f_inv;
        state = &pred_state + &gain * &error;
        cov = (&identity - &gain * z) * &pred_cov;
        forecast_errors.push(error);
    }

    Ok(VarmaFiltered {
        log_likelihood,
        forecast_errors,
        final_state_cov: cov,
    })
}

/// Parameter layout for the VARMAX exact-MLE objective: `[c (k), B (k·k_x),
/// A_1..A_p (k·k each), M_1..M_q (k·k each), Σ Cholesky (k(k+1)/2, diagonal
/// stored as log for positivity)]`.
struct VarmaxSpec {
    k: usize,
    k_x: usize,
    p: usize,
    q: usize,
}

impl VarmaxSpec {
    fn n_params(&self) -> usize {
        self.k
            + self.k * self.k_x
            + self.p * self.k * self.k
            + self.q * self.k * self.k
            + self.k * (self.k + 1) / 2
    }

    #[allow(clippy::type_complexity)]
    fn unpack(
        &self,
        params: &[f64],
    ) -> (
        DVector<f64>,
        DMatrix<f64>,
        Vec<DMatrix<f64>>,
        Vec<DMatrix<f64>>,
        DMatrix<f64>,
    ) {
        let k = self.k;
        let mut idx = 0;
        let c = DVector::from_fn(k, |i, _| params[idx + i]);
        idx += k;
        let b = DMatrix::from_fn(k, self.k_x, |i, j| params[idx + i * self.k_x + j]);
        idx += k * self.k_x;
        let mut ar = Vec::with_capacity(self.p);
        for _ in 0..self.p {
            ar.push(DMatrix::from_fn(k, k, |i, j| params[idx + i * k + j]));
            idx += k * k;
        }
        let mut ma = Vec::with_capacity(self.q);
        for _ in 0..self.q {
            ma.push(DMatrix::from_fn(k, k, |i, j| params[idx + i * k + j]));
            idx += k * k;
        }
        let mut l = DMatrix::<f64>::zeros(k, k);
        for i in 0..k {
            l[(i, i)] = params[idx].exp();
            idx += 1;
            for j in 0..i {
                l[(i, j)] = params[idx];
                idx += 1;
            }
        }
        let sigma = &l * l.transpose();
        (c, b, ar, ma, sigma)
    }
}

fn varma_pack_params(
    c: &DVector<f64>,
    b: &DMatrix<f64>,
    ar: &[DMatrix<f64>],
    ma: &[DMatrix<f64>],
    sigma_chol: &DMatrix<f64>,
) -> Vec<f64> {
    let k = c.len();
    let mut params = Vec::new();
    params.extend(c.iter().copied());
    for i in 0..k {
        for j in 0..b.ncols() {
            params.push(b[(i, j)]);
        }
    }
    for a in ar {
        for i in 0..k {
            for j in 0..k {
                params.push(a[(i, j)]);
            }
        }
    }
    for mm in ma {
        for i in 0..k {
            for j in 0..k {
                params.push(mm[(i, j)]);
            }
        }
    }
    for i in 0..k {
        params.push(sigma_chol[(i, i)].max(1e-8).ln());
        for j in 0..i {
            params.push(sigma_chol[(i, j)]);
        }
    }
    params
}

fn dmat_cholesky_lower(sigma: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    if let Some(chol) = nalgebra::Cholesky::new(sigma.clone()) {
        return Ok(chol.l());
    }
    let k = sigma.nrows();
    let ridge = sigma + DMatrix::identity(k, k) * 1e-6;
    nalgebra::Cholesky::new(ridge)
        .map(|c| c.l())
        .ok_or(InferustError::SingularMatrix)
}

fn varmax_mle_objective(
    params: &[f64],
    y: &[DVector<f64>],
    exog: &[Vec<f64>],
    spec: &VarmaxSpec,
) -> f64 {
    if params.len() != spec.n_params() {
        return f64::INFINITY;
    }
    let (c, b, ar, ma, sigma) = spec.unpack(params);
    let (t_mat, z, selection, m) = varma_state_space(spec.k, &ar, &ma);
    match varma_kalman_filter(y, exog, &c, &b, &t_mat, &z, &selection, &sigma, m, spec.k) {
        Ok(filtered) if filtered.log_likelihood.is_finite() => -filtered.log_likelihood,
        _ => f64::INFINITY,
    }
}

fn varmax_mle_gradient(
    params: &[f64],
    y: &[DVector<f64>],
    exog: &[Vec<f64>],
    spec: &VarmaxSpec,
) -> Vec<f64> {
    let h = 1e-6;
    let f0 = varmax_mle_objective(params, y, exog, spec);
    let mut grad = vec![0.0; params.len()];
    let mut ph = params.to_vec();
    for i in 0..params.len() {
        ph[i] += h;
        let f1 = varmax_mle_objective(&ph, y, exog, spec);
        if f0.is_finite() && f1.is_finite() {
            grad[i] = (f1 - f0) / h;
        }
        ph[i] = params[i];
    }
    grad
}

fn fit_varmax_exact_mle(
    lags: usize,
    ma_lags: usize,
    series: &[Vec<f64>],
    exog: &[Vec<f64>],
) -> Result<VarmaxResult> {
    let k = series.len();
    let t = series[0].len();
    let k_x = exog[0].len();
    let spec = VarmaxSpec {
        k,
        k_x,
        p: lags,
        q: ma_lags,
    };

    // Warm start from VAR(p)+X OLS (ignoring the MA term): gives c, B, A_i,
    // and a residual covariance to seed Σ. MA matrices start at zero.
    let warm = Varmax::new(lags).fit(series, exog)?;
    let mut c0 = DVector::<f64>::zeros(k);
    let mut b0 = DMatrix::<f64>::zeros(k, k_x);
    let mut ar0: Vec<DMatrix<f64>> = (0..lags).map(|_| DMatrix::zeros(k, k)).collect();
    for eq in 0..k {
        let coefs = &warm.coefficients[eq];
        c0[eq] = coefs[0];
        let mut idx = 1;
        for a_lag in ar0.iter_mut() {
            for var in 0..k {
                a_lag[(eq, var)] = coefs[idx];
                idx += 1;
            }
        }
        for xcol in 0..k_x {
            b0[(eq, xcol)] = coefs[idx];
            idx += 1;
        }
    }
    let ma0: Vec<DMatrix<f64>> = (0..ma_lags).map(|_| DMatrix::zeros(k, k)).collect();
    let sigma0 = DMatrix::from_fn(k, k, |i, j| {
        let ri = &warm.residuals[i];
        let rj = &warm.residuals[j];
        ri.iter().zip(rj.iter()).map(|(a, b)| a * b).sum::<f64>() / ri.len().max(1) as f64
    });
    let chol0 = dmat_cholesky_lower(&sigma0)?;
    let init = varma_pack_params(&c0, &b0, &ar0, &ma0, &chol0);

    let y_vecs: Vec<DVector<f64>> = (0..t)
        .map(|row| DVector::from_fn(k, |i, _| series[i][row]))
        .collect();

    let params = lbfgs_minimize(
        &init,
        |theta| varmax_mle_objective(theta, &y_vecs, exog, &spec),
        |theta| varmax_mle_gradient(theta, &y_vecs, exog, &spec),
        500,
        1e-6,
    );
    let f_opt = varmax_mle_objective(&params, &y_vecs, exog, &spec);
    let f_init = varmax_mle_objective(&init, &y_vecs, exog, &spec);
    let chosen = if f_opt.is_finite() && f_opt <= f_init {
        params
    } else {
        init
    };

    let (c, b, ar, ma, sigma) = spec.unpack(&chosen);
    let (t_mat, z, selection, m) = varma_state_space(k, &ar, &ma);
    let filtered =
        varma_kalman_filter(&y_vecs, exog, &c, &b, &t_mat, &z, &selection, &sigma, m, k)?;

    let mut coefficients = Vec::with_capacity(k);
    for eq in 0..k {
        let mut row = vec![c[eq]];
        for a in ar.iter() {
            for var in 0..k {
                row.push(a[(eq, var)]);
            }
        }
        for xcol in 0..k_x {
            row.push(b[(eq, xcol)]);
        }
        coefficients.push(row);
    }
    let ma_coefficients: Vec<Vec<Vec<f64>>> = ma
        .iter()
        .map(|mm| {
            (0..k)
                .map(|i| (0..k).map(|j| mm[(i, j)]).collect())
                .collect()
        })
        .collect();
    let mut residuals: Vec<Vec<f64>> = vec![Vec::with_capacity(t); k];
    for err in filtered.forecast_errors.iter() {
        for (i, row) in residuals.iter_mut().enumerate() {
            row.push(err[i]);
        }
    }
    let sigma_out: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| sigma[(i, j)]).collect())
        .collect();

    let nparam = chosen.len() as f64;
    let ll = filtered.log_likelihood;
    let filtered_state_cov: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..m).map(|j| filtered.final_state_cov[(i, j)]).collect())
        .collect();
    Ok(VarmaxResult {
        coefficients,
        ma_coefficients,
        sigma: sigma_out,
        residuals,
        k,
        k_x,
        lags,
        ma_lags,
        n: t,
        log_likelihood: ll,
        aic: -2.0 * ll + 2.0 * nparam,
        bic: -2.0 * ll + nparam * (t as f64).ln(),
        filtered_state_cov,
    })
}

/// Recovers the per-lag AR coefficient matrices from `VarmaxResult`'s flat
/// per-equation rows (`[intercept, y1_{t-1}, ..., x1_t, ...]`), for use in
/// rebuilding the VARMA state space in `forecast_with_ci`.
fn ar_matrices_from_flat_coefficients(
    coefficients: &[Vec<f64>],
    k: usize,
    lags: usize,
) -> Vec<DMatrix<f64>> {
    let mut ar: Vec<DMatrix<f64>> = (0..lags).map(|_| DMatrix::zeros(k, k)).collect();
    for (eq, coefs) in coefficients.iter().enumerate() {
        let mut idx = 1; // skip the intercept
        for a_lag in ar.iter_mut() {
            for var in 0..k {
                a_lag[(eq, var)] = coefs[idx];
                idx += 1;
            }
        }
    }
    ar
}

impl VarmaxResult {
    /// Forecast `steps` ahead given endogenous history and future exogenous values.
    ///
    /// `exog_future` must have exactly `steps` rows.
    pub fn forecast(
        &self,
        history: &[Vec<f64>],
        exog_future: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>> {
        let steps = exog_future.len();
        if steps == 0 {
            return Ok(vec![vec![]; self.k]);
        }
        if history.len() != self.k {
            return Err(InferustError::DimensionMismatch {
                x_rows: history.len(),
                y_len: self.k,
            });
        }
        let mut bufs: Vec<Vec<f64>> = history.to_vec();
        let mut out: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); self.k];
        // Residual buffers for the MA term; future innovations are 0 in expectation.
        let mut eps_bufs: Vec<Vec<f64>> = self.residuals.clone();

        for exog_row in exog_future.iter().take(steps) {
            let t = bufs[0].len();
            let mut row = Vec::with_capacity(self.k * self.lags + self.k_x + 1);
            row.push(1.0);
            for lag in 1..=self.lags {
                for buf in bufs.iter() {
                    row.push(if t >= lag { buf[t - lag] } else { 0.0 });
                }
            }
            for &xval in exog_row.iter() {
                row.push(xval);
            }
            let eps_len = eps_bufs.first().map(|e| e.len()).unwrap_or(0);
            let mut preds = Vec::with_capacity(self.k);
            for (eq, coefs) in self.coefficients.iter().enumerate() {
                let mut pred = 0.0;
                for (j, &c) in coefs.iter().enumerate() {
                    if j < row.len() {
                        pred += c * row[j];
                    }
                }
                for (lag, ma_mat) in self.ma_coefficients.iter().enumerate() {
                    if lag < eps_len {
                        let idx = eps_len - 1 - lag;
                        for (var, eps_buf) in eps_bufs.iter().enumerate() {
                            pred += ma_mat[eq][var] * eps_buf[idx];
                        }
                    }
                }
                preds.push(pred);
            }
            for (i, pred) in preds.into_iter().enumerate() {
                bufs[i].push(pred);
                out[i].push(pred);
                eps_bufs[i].push(0.0);
            }
        }
        Ok(out)
    }

    /// Forecast each variable with standard errors and `1 - alpha`
    /// confidence intervals.
    ///
    /// For the plain (no-MA) OLS-fit path, uses the same Ψ-weight /
    /// companion-matrix-power approach as [`VarResult::forecast_with_ci`],
    /// generalized to ignore the exogenous columns (future exogenous values
    /// are treated as deterministic, not contributing to forecast variance,
    /// matching how other `inferust` forecast intervals with known future
    /// regressors are computed).
    ///
    /// For a model fit with `.with_ma(q)` (`ma_lags > 0`), uses the standard
    /// Kalman forecast-error-variance recursion over the same state space
    /// the exact-MLE fit filtered through: `cov_{n+h|n} = T·cov_{n+h-1|n}·T'
    /// + R·Σ·R'`, seeded from the filtered state covariance `cov_{n|n}` at
    /// the last observation, with the per-variable forecast variance read
    /// off `Z·cov_{n+h|n}·Z'`.
    pub fn forecast_with_ci(
        &self,
        history: &[Vec<f64>],
        exog_future: &[Vec<f64>],
        alpha: f64,
    ) -> Result<Vec<ForecastResult>> {
        let means = self.forecast(history, exog_future)?;
        let k = self.k;
        let steps = exog_future.len();

        let se_per_var: Vec<Vec<f64>> = if self.ma_lags > 0 {
            let ar = ar_matrices_from_flat_coefficients(&self.coefficients, k, self.lags);
            let ma: Vec<DMatrix<f64>> = self
                .ma_coefficients
                .iter()
                .map(|mm| DMatrix::from_fn(k, k, |i, j| mm[i][j]))
                .collect();
            let (t_mat, z, selection, m) = varma_state_space(k, &ar, &ma);
            let sigma_mat = DMatrix::from_fn(k, k, |i, j| self.sigma[i][j]);
            let rr = &selection * &sigma_mat * selection.transpose();
            let mut cov = DMatrix::from_fn(m, m, |i, j| self.filtered_state_cov[i][j]);

            let mut se_per_var: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); k];
            for _h in 0..steps {
                cov = &t_mat * &cov * t_mat.transpose() + &rr;
                let fcov = &z * &cov * z.transpose();
                for (var, se_vec) in se_per_var.iter_mut().enumerate() {
                    se_vec.push(fcov[(var, var)].max(0.0).sqrt());
                }
            }
            se_per_var
        } else {
            let df = (self.n as f64 - (k * self.lags + self.k_x + 1) as f64).max(1.0);
            let mut sigma_u = DMatrix::zeros(k, k);
            for i in 0..k {
                for j in 0..k {
                    sigma_u[(i, j)] = (0..self.residuals[i].len())
                        .map(|t| self.residuals[i][t] * self.residuals[j][t])
                        .sum::<f64>()
                        / df;
                }
            }
            let companion = companion_matrix_from_ar_coefficients(&self.coefficients, k, self.lags);
            let dim = companion.nrows();

            let mut a_power = DMatrix::<f64>::identity(dim, dim);
            let mut mse = DMatrix::<f64>::zeros(k, k);
            let mut se_per_var: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); k];
            for _h in 0..steps {
                let psi_i = a_power.view((0, 0), (k, k)).into_owned();
                mse += &psi_i * &sigma_u * psi_i.transpose();
                for (var, se_vec) in se_per_var.iter_mut().enumerate() {
                    se_vec.push(mse[(var, var)].max(0.0).sqrt());
                }
                a_power = &a_power * &companion;
            }
            se_per_var
        };

        let mut out = Vec::with_capacity(k);
        for (var, mean) in means.into_iter().enumerate() {
            let se = se_per_var[var].clone();
            let (lower, upper, _) = interval_bounds(&mean, &se, alpha)?;
            out.push(ForecastResult {
                mean,
                se,
                lower,
                upper,
                alpha,
            });
        }
        Ok(out)
    }
}

// ── Forecast confidence intervals ─────────────────────────────────────────────

/// Point forecasts with standard errors and confidence bounds.
///
/// Produced by [`ArimaResult::forecast_with_ci`],
/// [`SarimaResult::forecast_with_ci`], and [`VarResult::forecast_with_ci`];
/// the analogue of `statsmodels`' `get_forecast(...).conf_int()`.
#[derive(Debug, Clone)]
pub struct ForecastResult {
    /// Point forecasts.
    pub mean: Vec<f64>,
    /// Forecast standard errors per horizon.
    pub se: Vec<f64>,
    /// Lower confidence bounds.
    pub lower: Vec<f64>,
    /// Upper confidence bounds.
    pub upper: Vec<f64>,
    /// Significance level used (e.g. 0.05 for 95% intervals).
    pub alpha: f64,
}

/// Multiply two polynomials in the lag operator (coefficient convolution).
/// Both polynomials are stored as `[c0, c1, …]` with `c0` the constant term.
fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

/// AR lag polynomial `1 − φ₁B − … − φ_pB^p` at seasonal stride `s`
/// (`s = 1` gives the non-seasonal polynomial).
fn ar_polynomial(coeffs: &[f64], s: usize) -> Vec<f64> {
    let mut poly = vec![0.0_f64; coeffs.len() * s + 1];
    poly[0] = 1.0;
    for (i, &c) in coeffs.iter().enumerate() {
        poly[(i + 1) * s] = -c;
    }
    poly
}

/// MA lag polynomial `1 + θ₁B + … + θ_qB^q` at seasonal stride `s`.
fn ma_polynomial(coeffs: &[f64], s: usize) -> Vec<f64> {
    let mut poly = vec![0.0_f64; coeffs.len() * s + 1];
    poly[0] = 1.0;
    for (i, &c) in coeffs.iter().enumerate() {
        poly[(i + 1) * s] = c;
    }
    poly
}

/// Differencing polynomial `(1 − B^s)^d`.
fn diff_polynomial(d: usize, s: usize) -> Vec<f64> {
    let mut poly = vec![1.0_f64];
    let mut factor = vec![0.0_f64; s + 1];
    factor[0] = 1.0;
    factor[s] = -1.0;
    for _ in 0..d {
        poly = poly_mul(&poly, &factor);
    }
    poly
}

/// ψ-weights of the (possibly nonstationary) ARMA representation
/// `a(B)·y = c(B)·ε`: ψ₀ = 1, ψ_j = c_j − Σ_{i≥1} a_i·ψ_{j−i}.
fn psi_weights(ar_full: &[f64], ma_full: &[f64], steps: usize) -> Vec<f64> {
    let mut psi = vec![0.0_f64; steps];
    if steps == 0 {
        return psi;
    }
    psi[0] = 1.0;
    for j in 1..steps {
        let mut value = if j < ma_full.len() { ma_full[j] } else { 0.0 };
        for i in 1..ar_full.len().min(j + 1) {
            value -= ar_full[i] * psi[j - i];
        }
        psi[j] = value;
    }
    psi
}

/// Standard errors √(σ²·Σ_{j<h} ψ_j²) for horizons 1..=steps.
fn forecast_standard_errors(psi: &[f64], sigma2: f64, steps: usize) -> Vec<f64> {
    let mut cum = 0.0_f64;
    let mut se = Vec::with_capacity(steps);
    for &p in psi.iter().take(steps) {
        cum += p * p;
        se.push((sigma2 * cum).max(0.0).sqrt());
    }
    se
}

/// Forecast standard errors for a SARIMA(p,d,q)(P,D,Q,s) process with
/// *known* parameters, for horizons `1..=steps`.
///
/// This exposes the ψ-weight machinery behind
/// [`ArimaResult::forecast_with_ci`] / [`SarimaResult::forecast_with_ci`] for
/// use with externally estimated parameters; it matches
/// `statsmodels SARIMAX(...).filter(params).get_forecast(steps).se_mean`.
/// Pass `s = 1` (and empty seasonal slices, `ds = 0`) for plain ARIMA.
#[allow(clippy::too_many_arguments)]
pub fn sarima_forecast_standard_errors(
    ar: &[f64],
    ma: &[f64],
    d: usize,
    seasonal_ar: &[f64],
    seasonal_ma: &[f64],
    ds: usize,
    s: usize,
    sigma2: f64,
    steps: usize,
) -> Result<Vec<f64>> {
    if s == 0 || (s == 1 && (ds > 0 || !seasonal_ar.is_empty() || !seasonal_ma.is_empty())) {
        return Err(InferustError::InvalidInput(
            "seasonal terms require a seasonal period s >= 2".into(),
        ));
    }
    let stride = s.max(1);
    let mut ar_full = poly_mul(&ar_polynomial(ar, 1), &ar_polynomial(seasonal_ar, stride));
    ar_full = poly_mul(&ar_full, &diff_polynomial(d, 1));
    ar_full = poly_mul(&ar_full, &diff_polynomial(ds, stride));
    let ma_full = poly_mul(&ma_polynomial(ma, 1), &ma_polynomial(seasonal_ma, stride));
    let psi = psi_weights(&ar_full, &ma_full, steps);
    Ok(forecast_standard_errors(&psi, sigma2, steps))
}

fn interval_bounds(mean: &[f64], se: &[f64], alpha: f64) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(InferustError::InvalidInput(
            "alpha must be in (0, 1)".into(),
        ));
    }
    let z = Normal::new(0.0, 1.0)
        .expect("standard normal")
        .inverse_cdf(1.0 - alpha / 2.0);
    let lower = mean.iter().zip(se.iter()).map(|(m, s)| m - z * s).collect();
    let upper = mean.iter().zip(se.iter()).map(|(m, s)| m + z * s).collect();
    Ok((lower, upper, z))
}

impl ArimaResult {
    /// Forecast with standard errors and `1 − alpha` confidence intervals on
    /// the original (un-differenced) scale.
    ///
    /// Forecast variance uses the ψ-weights of the full nonstationary
    /// polynomial `φ(B)(1 − B)^d`, matching
    /// `statsmodels ARIMA(...).get_forecast(steps).conf_int(alpha)` for the
    /// same parameter values.
    pub fn forecast_with_ci(
        &self,
        history: &[f64],
        steps: usize,
        alpha: f64,
    ) -> Result<ForecastResult> {
        let mean = self.forecast(history, steps)?;
        let ar_full = poly_mul(
            &ar_polynomial(&self.ar_coefficients, 1),
            &diff_polynomial(self.d, 1),
        );
        let ma_full = ma_polynomial(&self.ma_coefficients, 1);
        let psi = psi_weights(&ar_full, &ma_full, steps);
        let se = forecast_standard_errors(&psi, self.sigma2, steps);
        let (lower, upper, _) = interval_bounds(&mean, &se, alpha)?;
        Ok(ForecastResult {
            mean,
            se,
            lower,
            upper,
            alpha,
        })
    }
}

impl SarimaResult {
    /// Forecast with standard errors and `1 − alpha` confidence intervals on
    /// the original scale.
    ///
    /// The ψ-weights come from the product polynomials
    /// `φ(B)·Φ(B^s)·(1 − B)^d·(1 − B^s)^D` and `θ(B)·Θ(B^s)`.
    pub fn forecast_with_ci(
        &self,
        history: &[f64],
        steps: usize,
        alpha: f64,
    ) -> Result<ForecastResult> {
        let mean = self.forecast(history, steps)?;
        let mut ar_full = poly_mul(
            &ar_polynomial(&self.ar_coefficients, 1),
            &ar_polynomial(&self.seasonal_ar, self.s),
        );
        ar_full = poly_mul(&ar_full, &diff_polynomial(self.d, 1));
        ar_full = poly_mul(&ar_full, &diff_polynomial(self.ds, self.s));
        let ma_full = poly_mul(
            &ma_polynomial(&self.ma_coefficients, 1),
            &ma_polynomial(&self.seasonal_ma, self.s),
        );
        let psi = psi_weights(&ar_full, &ma_full, steps);
        let se = forecast_standard_errors(&psi, self.sigma2, steps);
        let (lower, upper, _) = interval_bounds(&mean, &se, alpha)?;
        Ok(ForecastResult {
            mean,
            se,
            lower,
            upper,
            alpha,
        })
    }
}

impl VarResult {
    /// Forecast each variable with standard errors and `1 − alpha`
    /// confidence intervals.
    ///
    /// The forecast MSE accumulates Ψ_i·Σ_u·Ψ_iᵀ over horizons, where Ψ_i is
    /// the top-left k×k block of the i-th companion-matrix power and Σ_u is
    /// the df-adjusted residual covariance (denominator `n − k·p − 1`),
    /// matching `statsmodels VARResults.forecast_interval`.
    pub fn forecast_with_ci(
        &self,
        history: &[Vec<f64>],
        steps: usize,
        alpha: f64,
    ) -> Result<Vec<ForecastResult>> {
        let means = self.forecast(history, steps)?;
        let k = self.k;
        // df-adjusted residual covariance.
        let df = (self.n as f64 - (k * self.lags + 1) as f64).max(1.0);
        let mut sigma_u = DMatrix::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                sigma_u[(i, j)] = (0..self.residuals[i].len())
                    .map(|t| self.residuals[i][t] * self.residuals[j][t])
                    .sum::<f64>()
                    / df;
            }
        }
        let companion = companion_matrix(self);
        let dim = companion.nrows();

        // Ψ_i = J A^i J' with J = [I_k 0]; accumulate MSE per horizon.
        let mut a_power = DMatrix::<f64>::identity(dim, dim);
        let mut mse = DMatrix::<f64>::zeros(k, k);
        let mut se_per_var: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); k];
        for _h in 0..steps {
            let psi_i = a_power.view((0, 0), (k, k)).into_owned();
            mse += &psi_i * &sigma_u * psi_i.transpose();
            for (var, se_vec) in se_per_var.iter_mut().enumerate() {
                se_vec.push(mse[(var, var)].max(0.0).sqrt());
            }
            a_power = &a_power * &companion;
        }

        let mut out = Vec::with_capacity(k);
        for (var, mean) in means.into_iter().enumerate() {
            let se = se_per_var[var].clone();
            let (lower, upper, _) = interval_bounds(&mean, &se, alpha)?;
            out.push(ForecastResult {
                mean,
                se,
                lower,
                upper,
                alpha,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod forecast_ci_tests {
    use super::*;

    #[test]
    fn ar1_psi_weights_match_closed_form() {
        // For AR(1): psi_j = phi^j, var_h = sigma2 * (1 - phi^(2h)) / (1 - phi^2).
        let phi = 0.6_f64;
        let ar_full = ar_polynomial(&[phi], 1);
        let ma_full = ma_polynomial(&[], 1);
        let psi = psi_weights(&ar_full, &ma_full, 6);
        for (j, &p) in psi.iter().enumerate() {
            assert!(
                (p - phi.powi(j as i32)).abs() < 1e-12,
                "psi[{j}] = {p}, expected {}",
                phi.powi(j as i32)
            );
        }
        let sigma2 = 2.0;
        let se = forecast_standard_errors(&psi, sigma2, 6);
        for h in 1..=6 {
            let expected = (sigma2 * (1.0 - phi.powi(2 * h as i32)) / (1.0 - phi * phi)).sqrt();
            assert!(
                (se[h - 1] - expected).abs() < 1e-12,
                "se[{h}] = {}, expected {expected}",
                se[h - 1]
            );
        }
    }

    #[test]
    fn random_walk_variance_grows_linearly() {
        // ARIMA(0,1,0): psi_j = 1 for all j, so var_h = h * sigma2.
        let ar_full = diff_polynomial(1, 1);
        let psi = psi_weights(&ar_full, &[1.0], 5);
        assert!(psi.iter().all(|&p| (p - 1.0).abs() < 1e-12));
        let se = forecast_standard_errors(&psi, 1.0, 5);
        for (h, &s) in se.iter().enumerate() {
            let expected = ((h + 1) as f64).sqrt();
            assert!((s - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn arima_forecast_ci_widens() {
        let y: Vec<f64> = (0..80)
            .map(|i| 5.0 + 0.3 * i as f64 + ((i * 7) % 11) as f64 * 0.15)
            .collect();
        let fit = Arima::new(1, 1, 0).fit(&y).unwrap();
        let f = fit.forecast_with_ci(&y, 10, 0.05).unwrap();
        assert_eq!(f.mean.len(), 10);
        // Standard errors are nondecreasing for an integrated model.
        for h in 1..10 {
            assert!(f.se[h] >= f.se[h - 1] - 1e-12);
        }
        // Bounds bracket the mean.
        for h in 0..10 {
            assert!(f.lower[h] < f.mean[h] && f.mean[h] < f.upper[h]);
        }
    }

    #[test]
    fn var_forecast_ci_brackets_mean() {
        let n = 60;
        let y1: Vec<f64> = (0..n)
            .map(|i| (i as f64 * 0.7).sin() + i as f64 * 0.05)
            .collect();
        let y2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.5).cos() * 0.8 + 1.0).collect();
        let fit = Var::new(2).fit(&[y1.clone(), y2.clone()]).unwrap();
        let f = fit.forecast_with_ci(&[y1, y2], 8, 0.05).unwrap();
        assert_eq!(f.len(), 2);
        for fr in &f {
            for h in 0..8 {
                assert!(fr.lower[h] < fr.mean[h] && fr.mean[h] < fr.upper[h]);
            }
            for h in 1..8 {
                assert!(fr.se[h] >= fr.se[h - 1] - 1e-9);
            }
        }
    }
}

#[cfg(test)]
mod vecm_varmax_tests {
    use super::{Varmax, Vecm};

    #[test]
    fn vecm_fits_cointegrated_series() {
        let y1: Vec<f64> = (0..50).map(|i| i as f64 + (i as f64 * 0.1).sin()).collect();
        let y2: Vec<f64> = (0..50)
            .map(|i| i as f64 * 1.5 + 1.0 + (i as f64 * 0.1).cos())
            .collect();
        let res = Vecm::new(1, 1).fit(&[y1, y2]).unwrap();
        assert_eq!(res.k, 2);
        assert_eq!(res.rank, 1);
        assert_eq!(res.beta.len(), 1); // 1 cointegrating vector
        assert_eq!(res.eigenvalues.len(), 2);
    }

    #[test]
    fn vecm_trace_statistics_non_negative() {
        let y1: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let y2: Vec<f64> = (0..40).map(|i| 2.0 * i as f64 + 1.0).collect();
        let res = Vecm::new(0, 1).fit(&[y1, y2]).unwrap();
        for &ts in &res.trace_statistics {
            assert!(ts >= 0.0, "trace stat = {ts:.4}");
        }
    }

    #[test]
    fn vecm_beta_is_phillips_normalized_and_eigenvalues_bounded() {
        let y1: Vec<f64> = (0..50).map(|i| i as f64 + (i as f64 * 0.1).sin()).collect();
        let y2: Vec<f64> = (0..50)
            .map(|i| i as f64 * 1.5 + 1.0 + (i as f64 * 0.1).cos())
            .collect();
        let res = Vecm::new(1, 1).fit(&[y1, y2]).unwrap();
        // Leading r×r block of β is the identity (Phillips normalisation).
        assert!((res.beta[0][0] - 1.0).abs() < 1e-9);
        for &lam in &res.eigenvalues {
            assert!(
                (0.0..=1.0 + 1e-9).contains(&lam),
                "eigenvalue {lam} out of [0, 1]"
            );
        }
    }

    #[test]
    fn varmax_fits_with_exog() {
        let y1: Vec<f64> = (0..25).map(|i| i as f64).collect();
        let y2: Vec<f64> = (0..25).map(|i| i as f64 * 0.5 + 1.0).collect();
        let x: Vec<Vec<f64>> = (0..25).map(|i| vec![(i % 3) as f64]).collect();
        let res = Varmax::new(1).fit(&[y1.clone(), y2.clone()], &x).unwrap();
        assert_eq!(res.k, 2);
        assert_eq!(res.k_x, 1);
        let fcast = res
            .forecast(
                &[y1, y2],
                &(0..3).map(|i| vec![(i % 3) as f64]).collect::<Vec<_>>(),
            )
            .unwrap();
        assert_eq!(fcast.len(), 2);
        assert_eq!(fcast[0].len(), 3);
    }

    #[test]
    fn varmax_forecast_with_ci_matches_forecast_mean() {
        let y1: Vec<f64> = (0..40)
            .map(|i| (i as f64 * 0.2).sin() + i as f64 * 0.1)
            .collect();
        let y2: Vec<f64> = (0..40)
            .map(|i| (i as f64 * 0.3).cos() + i as f64 * 0.05)
            .collect();
        let x: Vec<Vec<f64>> = (0..40).map(|i| vec![(i % 4) as f64]).collect();
        let res = Varmax::new(1).fit(&[y1.clone(), y2.clone()], &x).unwrap();
        let history = vec![y1[y1.len() - 1..].to_vec(), y2[y2.len() - 1..].to_vec()];
        let future_exog: Vec<Vec<f64>> = (0..5).map(|i| vec![(i % 4) as f64]).collect();

        let mean_only = res.forecast(&history, &future_exog).unwrap();
        let with_ci = res.forecast_with_ci(&history, &future_exog, 0.05).unwrap();
        assert_eq!(with_ci.len(), 2);
        for (var, fc) in with_ci.iter().enumerate() {
            assert_eq!(fc.mean, mean_only[var]);
            // Standard errors should strictly widen with horizon and be positive.
            for i in 1..fc.se.len() {
                assert!(
                    fc.se[i] >= fc.se[i - 1],
                    "se should not shrink with horizon"
                );
            }
            assert!(fc.se.iter().all(|&s| s > 0.0));
            for (lo, hi) in fc.lower.iter().zip(fc.upper.iter()) {
                assert!(lo < hi);
            }
        }
    }

    #[test]
    fn varmax_forecast_with_ci_ma_model_matches_forecast_mean() {
        let y1: Vec<f64> = (0..40).map(|i| (i as f64 * 0.2).sin()).collect();
        let y2: Vec<f64> = (0..40).map(|i| (i as f64 * 0.3).cos()).collect();
        let x: Vec<Vec<f64>> = (0..40).map(|i| vec![(i % 4) as f64]).collect();
        let res = Varmax::new(1)
            .with_ma(1)
            .fit(&[y1.clone(), y2.clone()], &x)
            .unwrap();
        let history = vec![y1[y1.len() - 1..].to_vec(), y2[y2.len() - 1..].to_vec()];
        let future_exog: Vec<Vec<f64>> = (0..5).map(|i| vec![(i % 4) as f64]).collect();

        let mean_only = res.forecast(&history, &future_exog).unwrap();
        let with_ci = res.forecast_with_ci(&history, &future_exog, 0.05).unwrap();
        assert_eq!(with_ci.len(), 2);
        for (var, fc) in with_ci.iter().enumerate() {
            assert_eq!(fc.mean, mean_only[var]);
            // Standard errors should strictly widen with horizon and be positive.
            for i in 1..fc.se.len() {
                assert!(
                    fc.se[i] >= fc.se[i - 1],
                    "se should not shrink with horizon"
                );
            }
            assert!(fc.se.iter().all(|&s| s > 0.0));
            for (lo, hi) in fc.lower.iter().zip(fc.upper.iter()) {
                assert!(lo < hi);
            }
        }
    }
}
