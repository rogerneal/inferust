//! # inferust
//!
//! Fit statistical models in Rust and get a full summary: coefficients,
//! standard errors, p-values, and fit statistics. Inspired by Python statsmodels.
//!
//! A growing slice of the crate (OLS, WLS, logistic, Probit, Poisson, Gamma,
//! InverseGaussian, NegativeBinomial, MultinomialLogit, OrderedLogit,
//! ZeroInflatedPoisson, KaplanMeier, CoxPh, MixedLinear, Gee, Arima, Sarima,
//! Sarimax, Var, Vecm, Varmax, Gam, Iv2Sls, LocalLevelModel,
//! RobustLinearModel, ExponentialSmoothing, Stl, PropensityScore,
//! MiceImputer, TTestPower, TTestIndPower, NormalIndPower,
//! FTestAnovaPower, Plot, QuantileRegression, Ridge, Lasso, ElasticNet,
//! RollingOls, RecursiveOls, Gls, Fgls, and PanelOls, plus a
//! formula-based `DataFrame` whose formula methods now cover the full
//! model surface (OLS, WLS, quantile, logistic, Poisson, Probit, negative
//! binomial, multinomial/ordered logit, zero-inflated Poisson, Gamma,
//! inverse-Gaussian, Huber robust, panel fixed/random effects, and mixed
//! models), hypothesis tests, contingency tables, regression diagnostics, MANOVA,
//! PCA, seasonal decomposition, evaluation metrics, correlation,
//! descriptive statistics, imputation, proportion inference, and SVG
//! plotting, and panel random effects / Hausman testing) is also usable
//! directly from Python via `pip install
//! inferust` / `uv pip install inferust`; see
//! [`python/`](https://github.com/rogerneal/inferust/tree/master/python) for
//! the `pyo3`/`maturin`-based bindings and build-from-source instructions.
//!
//! ## Modules
//!
//! | Module | Contents |
//! |--------|---------|
//! | [`regression`] | OLS/WLS/GLS/FGLS, quantile regression, plus rolling and recursive OLS with fast/stable/HAC solvers, HC0-HC3 and Newey-West SEs, confidence intervals, influence diagnostics, full summary, and Ridge/Lasso/ElasticNet regularization |
//! | [`glm`] | Binary logistic, Poisson, Gamma, and InverseGaussian regression with Wald inference, LRT, residual diagnostics, prediction intervals, classification metrics |
//! | [`gam`] | Gaussian additive models with spline basis expansion |
//! | [`gmm`] | Instrumental variables / 2SLS econometrics starter |
//! | [`survival`] | Kaplan-Meier estimator, log-rank test, Cox proportional hazards regression, parametric AFT survival regression (Weibull/log-normal/exponential) |
//! | [`pls`] | Partial least squares regression (NIPALS) |
//! | [`cluster`] | K-means++ clustering and agglomerative hierarchical clustering |
//! | [`tree`] | CART decision trees and random forests (regression and classification) |
//! | [`statespace`] | Linear-Gaussian Kalman filter, RTS smoother, and forecasts |
//! | [`time_series`] | ARIMA/SARIMA/SARIMAX via CSS or exact state-space MLE, VAR/VECM/VARMAX, AR, ACF/PACF, Ljung-Box, ADF unit root, KPSS stationarity, Granger causality, Engle-Granger cointegration, automatic `(p, d, q)` order selection (`auto_arima`) |
//! | [`hypothesis`] | t-tests, chi-squared, ANOVA, Tukey HSD post-hoc, multiple-testing corrections (Bonferroni/Holm/BH/BY), Mann-Whitney U, Kruskal-Wallis, Wilcoxon signed-rank, sign test, KS tests, Shapiro-Wilk, Anderson-Darling, Lilliefors, Wald linear-restriction tests |
//! | [`contingency`] | 2x2 tables, odds/risk ratios, McNemar, CMH |
//! | [`diagnostics`] | VIF, Breusch-Pagan, White, and RESET diagnostics |
//! | [`discrete`] | Probit, ordered logit, negative binomial, multinomial logit, and zero-inflated Poisson |
//! | [`glm_family`] | Generic Gaussian/Binomial/Poisson/Gamma/InverseGaussian GLM front-end |
//! | [`multivariate`] | MANOVA and PCA starters |
//! | [`imputation`] | Mean imputation and MICE-style chained equations |
//! | [`treatment`] | Propensity scores, IPW treatment effects, and balance diagnostics |
//! | [`evaluation`] | Regression/classification metrics, bootstrap intervals (mean or arbitrary statistic), permutation tests, and k-fold/train-test-split/cross-validation utilities |
//! | [`graphics`] | Dependency-light SVG plots for lines, scatter, residuals, and ACF bars |
//! | [`plot`] | Full-featured SVG/ASCII plot builder: line, scatter, bar, step, band, ACF, survival, and residual charts |
//! | [`robust`] | Huber, Tukey biweight, and Hampel robust linear regression |
//! | [`gee`] | Independence-working-correlation GEE |
//! | [`mixed`] | Random-intercept mixed linear model |
//! | [`descriptive`] | Summary stats (mean, std, skewness, kurtosis, quartiles) |
//! | [`data`] | Named-column DataFrame with formula API for OLS/GLM/panel/robust/mixed and `predict` |
//! | [`correlation`] | Pearson, Spearman, correlation matrices |
//!
//! ## OLS covariance options
//!
//! [`regression::Ols`], GLM, discrete, and panel builders share [`covariance::CovType`].
//! Switch with `.robust()` (HC1), `.with_covariance(CovType::Hc3)`,
//! `.hac(lags)` (Newey-West), or `.cluster_robust(groups)`.
//!
//! ## Formula syntax
//!
//! [`data::DataFrame`] accepts R-style formulas:
//! - `"y ~ x1 + x2"`            -  main effects
//! - `"y ~ x1 + x2 - 1"`        -  no intercept
//! - `"y ~ C(group) + x1"`      -  inline one-hot encoding
//! - `"y ~ x1:x2"`              -  interaction term
//! - `"y ~ x1 * x2"`            -  main effects + interaction
//! - `"y ~ log(x) + sqrt(z)"`   -  numeric transforms
//! - `"y ~ x + offset(exp)"`    -  Poisson offset
//!
//! For Rust-native ergonomics, the [`formula!`] macro turns formula-like tokens
//! into a formula string:
//!
//! ```rust
//! let f = inferust::formula!(y ~ x1 + C(group));
//! assert_eq!(f, "y ~ x1 + C(group)");
//! ```
//!
//! ## Quick start
//!
//! ```rust
//! use inferust::regression::Ols;
//!
//! let x = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0]];
//! let y = vec![2.1, 3.9, 6.2, 7.8, 10.1];
//!
//! Ols::new()
//!     .with_feature_names(vec!["hours".to_string()])
//!     .fit(&x, &y)
//!     .unwrap()
//!     .print_summary();
//! ```

pub mod calibration;
pub mod cluster;
pub mod contingency;
pub mod correlation;
pub mod covariance;
pub mod data;
pub mod descriptive;
pub mod diagnostics;
pub mod discrete;
pub mod error;
pub mod evaluation;
pub mod gam;
pub mod gee;
pub mod glm;
pub mod glm_family;
pub mod gmm;
pub mod graphics;
pub mod hypothesis;
pub mod imputation;
mod irls;
pub mod mixed;
pub mod multivariate;
pub mod naive_bayes;
pub mod panel;
pub mod plot;
pub mod pls;
pub mod polars_bridge;
pub mod post_estimation;
pub mod power;
pub mod preprocessing;
pub mod proportion;
pub mod regression;
pub mod robust;
pub mod seasonal;
pub mod smoothing;
pub mod statespace;
pub mod survival;
pub mod time_series;
pub mod treatment;
pub mod tree;

pub use error::{InferustError, Result};

/// Build a formula string from Rust tokens.
///
/// This is a lightweight convenience for APIs that accept `&str`, such as
/// `DataFrame::ols`, `DataFrame::glm`, `DataFrame::panel_fe`, and
/// `DataFrame::predict`.
///
/// # Example
/// ```rust
/// let f = inferust::formula!(score ~ hours + C(classroom));
/// assert_eq!(f, "score ~ hours + C(classroom)");
/// ```
#[macro_export]
macro_rules! formula {
    ($lhs:ident ~ $($rhs:tt)+) => {
        concat!(stringify!($lhs), " ~ ", stringify!($($rhs)+))
    };
}
