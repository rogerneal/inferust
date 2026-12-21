//! Survival analysis: Kaplan-Meier estimator and Cox proportional hazards regression.
//!
//! # Models
//! - [`KaplanMeier`] — non-parametric survival curve estimator with log-rank test.
//! - [`CoxPh`] — semi-parametric Cox proportional hazards model via Newton-Raphson.
//!
//! # Quick start
//! ```rust
//! use inferust::survival::{KaplanMeier, CoxPh};
//!
//! // Times-to-event and event indicators (1 = event, 0 = censored)
//! let times = vec![5.0, 8.0, 12.0, 20.0, 3.0, 7.0, 15.0, 22.0];
//! let events = vec![1, 1, 0, 1, 1, 0, 1, 1];
//!
//! let km = KaplanMeier::new().fit(&times, &events).unwrap();
//! km.print_summary();
//!
//! // Cox regression with one covariate
//! let x = vec![vec![0.0], vec![1.0], vec![0.0], vec![1.0],
//!              vec![0.0], vec![1.0], vec![0.0], vec![1.0]];
//! let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
//! cox.print_summary();
//! ```

use crate::error::{InferustError, Result};
use nalgebra::DMatrix;
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};

// ── Kaplan-Meier ──────────────────────────────────────────────────────────────

/// Kaplan-Meier non-parametric survival estimator.
///
/// Handles right-censored data. Event times where `event = 0` are treated as
/// censored.
#[derive(Debug, Clone, Default)]
pub struct KaplanMeier;

/// A single step on the Kaplan-Meier survival curve.
#[derive(Debug, Clone)]
pub struct KmStep {
    /// Event time.
    pub time: f64,
    /// Number at risk just before this time.
    pub n_at_risk: usize,
    /// Number of events at this time.
    pub n_events: usize,
    /// Kaplan-Meier survival probability S(t).
    pub survival: f64,
    /// Lower bound of the 95 % Greenwood confidence interval on S(t).
    pub ci_lower: f64,
    /// Upper bound of the 95 % Greenwood confidence interval on S(t).
    pub ci_upper: f64,
}

/// Fitted Kaplan-Meier result.
#[derive(Debug, Clone)]
pub struct KaplanMeierResult {
    /// Survival curve steps, ordered by time.
    pub curve: Vec<KmStep>,
    /// Total number of subjects.
    pub n: usize,
    /// Total number of events (non-censored).
    pub n_events: usize,
    /// Restricted mean survival time (area under the curve up to the last event time).
    pub rmst: f64,
    /// Median survival time (smallest t where S(t) ≤ 0.5), or `None` if S never reaches 0.5.
    pub median_survival: Option<f64>,
}

impl KaplanMeier {
    /// Create a new Kaplan-Meier builder.
    pub fn new() -> Self {
        Self
    }

    /// Fit the Kaplan-Meier estimator.
    ///
    /// * `times` — observed times (must be > 0).
    /// * `events` — event indicators: 1 = event occurred, 0 = censored.
    pub fn fit(&self, times: &[f64], events: &[usize]) -> Result<KaplanMeierResult> {
        let n = times.len();
        if n < 1 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        if events.len() != n {
            return Err(InferustError::DimensionMismatch {
                x_rows: events.len(),
                y_len: n,
            });
        }

        // Sort by time, events before censoring at tied times
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            times[a]
                .partial_cmp(&times[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(events[b].cmp(&events[a])) // events first at ties
        });

        // Walk through unique event times
        let mut curve: Vec<KmStep> = Vec::new();
        let mut survival = 1.0_f64;
        let mut greenwood_sum = 0.0_f64; // for Greenwood's formula
        let mut n_at_risk = n;
        let total_events: usize = events.iter().sum();

        let mut i = 0;
        while i < n {
            let t = times[order[i]];
            // Count events and censored at this time
            let mut d = 0usize; // deaths/events
            let mut c = 0usize; // censored
            while i < n && (times[order[i]] - t).abs() < f64::EPSILON {
                if events[order[i]] == 1 {
                    d += 1;
                } else {
                    c += 1;
                }
                i += 1;
            }

            if d > 0 {
                // Kaplan-Meier update
                let factor = 1.0 - d as f64 / n_at_risk as f64;
                survival *= factor;
                // Greenwood's formula term
                if n_at_risk > d {
                    greenwood_sum += d as f64 / (n_at_risk as f64 * (n_at_risk - d) as f64);
                }
                let se = survival * (greenwood_sum.sqrt());
                let z = Normal::new(0.0, 1.0).unwrap().inverse_cdf(0.975);
                // Log-transformed CI (more accurate near 0 and 1)
                let (ci_lower, ci_upper) = if survival > 0.0 && survival < 1.0 {
                    let log_s = survival.ln();
                    let log_se = se / (survival * log_s.abs().max(f64::EPSILON));
                    let (lo, hi) = (log_s * (1.0 + z * log_se), log_s * (1.0 - z * log_se));
                    (lo.exp().clamp(0.0, 1.0), hi.exp().clamp(0.0, 1.0))
                } else {
                    (0.0, 1.0)
                };
                curve.push(KmStep {
                    time: t,
                    n_at_risk,
                    n_events: d,
                    survival,
                    ci_lower,
                    ci_upper,
                });
            }
            n_at_risk -= d + c;
        }

        // Restricted mean survival time (trapezoidal area under curve)
        let rmst = compute_rmst(&curve);
        let median_survival = curve.iter().find(|s| s.survival <= 0.5).map(|s| s.time);

        Ok(KaplanMeierResult {
            curve,
            n,
            n_events: total_events,
            rmst,
            median_survival,
        })
    }
}

impl KaplanMeierResult {
    /// S(t): interpolated survival probability at time `t`.
    pub fn survival_at(&self, t: f64) -> f64 {
        // Return last S before or at t
        let mut s = 1.0;
        for step in &self.curve {
            if step.time > t {
                break;
            }
            s = step.survival;
        }
        s
    }

    /// Print a text survival table to stdout.
    pub fn print_summary(&self) {
        println!();
        println!("── Kaplan-Meier Survival Estimate ─────────────────────────────────");
        println!(
            "  n = {}   events = {}   median survival = {}",
            self.n,
            self.n_events,
            self.median_survival
                .map_or("undefined".to_string(), |m| format!("{m:.3}"))
        );
        println!("  RMST = {:.4}", self.rmst);
        println!();
        println!(
            "{:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "Time", "N.risk", "N.event", "Survival", "CI lower", "CI upper"
        );
        println!("{}", "─".repeat(65));
        for s in &self.curve {
            println!(
                "{:>10.3} {:>10} {:>10} {:>10.4} {:>10.4} {:>10.4}",
                s.time, s.n_at_risk, s.n_events, s.survival, s.ci_lower, s.ci_upper
            );
        }
        println!();
    }
}

fn compute_rmst(curve: &[KmStep]) -> f64 {
    let mut area = 0.0;
    let mut prev_t = 0.0;
    let mut prev_s = 1.0;
    for step in curve {
        area += prev_s * (step.time - prev_t);
        prev_t = step.time;
        prev_s = step.survival;
    }
    area
}

// ── Concordance index ──────────────────────────────────────────────────────────

/// Harrell's concordance index (C-index) for a survival model's risk
/// scores, matching `lifelines.utils.concordance_index` /
/// `sksurv.metrics.concordance_index_censored`.
///
/// `risk_scores` should rank observations so that a *higher* score means
/// *higher* risk (shorter expected survival) — the convention used by a
/// Cox model's linear predictor (`CoxPhResult::coefficients` dotted with
/// each row of `x`), which is the usual way to call this.
///
/// A pair `(i, j)` is comparable, and oriented `i` before `j`, when `i` had
/// an observed event and either `times[j] > times[i]`, or `times[j] ==
/// times[i]` and `j` was censored (so `i`'s event is known to have
/// happened no later). Such a pair is concordant if `risk_scores[i] >
/// risk_scores[j]` (the model correctly ranked `i` as higher risk),
/// discordant if the reverse, and tied (counted as half a concordant pair)
/// if the risk scores are equal. Pairs where neither side has a
/// determinable order (both censored, or tied times with both events) are
/// excluded entirely.
pub fn concordance_index(times: &[f64], events: &[usize], risk_scores: &[f64]) -> Result<f64> {
    if times.len() != events.len() || times.len() != risk_scores.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: risk_scores.len(),
            y_len: times.len(),
        });
    }
    if times.len() < 2 {
        return Err(InferustError::InsufficientData {
            needed: 2,
            got: times.len(),
        });
    }
    if let Some(&bad) = events.iter().find(|&&e| e != 0 && e != 1) {
        return Err(InferustError::InvalidInput(format!(
            "events must be 0 or 1, got {bad}"
        )));
    }

    let n = times.len();
    let tied_tol = 1e-8;
    let mut concordant = 0.0_f64;
    let mut discordant = 0.0_f64;
    let mut tied_risk = 0.0_f64;

    for i in 0..n {
        if events[i] == 0 {
            continue;
        }
        for j in 0..n {
            if i == j {
                continue;
            }
            let comparable = times[j] > times[i] || (times[j] == times[i] && events[j] == 0);
            if !comparable {
                continue;
            }
            let diff = risk_scores[i] - risk_scores[j];
            if diff.abs() <= tied_tol {
                tied_risk += 1.0;
            } else if diff > 0.0 {
                concordant += 1.0;
            } else {
                discordant += 1.0;
            }
        }
    }

    let denominator = concordant + discordant + tied_risk;
    if denominator == 0.0 {
        return Err(InferustError::InvalidInput(
            "no comparable pairs: cannot estimate a concordance index".into(),
        ));
    }
    Ok((concordant + 0.5 * tied_risk) / denominator)
}

// ── Log-rank test ─────────────────────────────────────────────────────────────

/// Result of a log-rank test comparing two survival curves.
#[derive(Debug, Clone)]
pub struct LogRankResult {
    /// Log-rank χ² statistic.
    pub statistic: f64,
    /// p-value from χ²(1) distribution.
    pub p_value: f64,
}

impl LogRankResult {
    /// Print the log-rank test result.
    pub fn print(&self) {
        println!();
        println!("── Log-Rank Test ──────────────────────────────────────");
        println!(
            "  χ²({}) = {:.4}   p = {:.6}",
            1, self.statistic, self.p_value
        );
        if self.p_value < 0.05 {
            println!("  ✓ Reject H₀ (p < 0.05): survival curves differ.");
        } else {
            println!("  ✗ Fail to reject H₀ (p ≥ 0.05).");
        }
        println!();
    }
}

/// Log-rank test comparing two groups.
///
/// * `times1`, `events1` — group 1 observed times and event indicators.
/// * `times2`, `events2` — group 2 observed times and event indicators.
pub fn log_rank_test(
    times1: &[f64],
    events1: &[usize],
    times2: &[f64],
    events2: &[usize],
) -> Result<LogRankResult> {
    let n1 = times1.len();
    let n2 = times2.len();
    if n1 < 1 || n2 < 1 {
        return Err(InferustError::InsufficientData {
            needed: 1,
            got: n1.min(n2),
        });
    }

    // Collect all unique event times (not censored)
    let mut event_times: Vec<f64> = times1
        .iter()
        .zip(events1.iter())
        .filter(|(_, &e)| e == 1)
        .map(|(&t, _)| t)
        .chain(
            times2
                .iter()
                .zip(events2.iter())
                .filter(|(_, &e)| e == 1)
                .map(|(&t, _)| t),
        )
        .collect();
    event_times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    event_times.dedup_by(|a, b| (*a - *b).abs() < f64::EPSILON);

    let mut o_e = 0.0_f64; // Σ (O₁ - E₁)
    let mut var = 0.0_f64; // Σ Var(O₁)

    for &t in &event_times {
        let n_at_risk_1 = times1.iter().filter(|&&ti| ti >= t).count();
        let n_at_risk_2 = times2.iter().filter(|&&ti| ti >= t).count();
        let d1 = times1
            .iter()
            .zip(events1.iter())
            .filter(|(&ti, &ei)| (ti - t).abs() < f64::EPSILON && ei == 1)
            .count();
        let d2 = times2
            .iter()
            .zip(events2.iter())
            .filter(|(&ti, &ei)| (ti - t).abs() < f64::EPSILON && ei == 1)
            .count();

        let n = (n_at_risk_1 + n_at_risk_2) as f64;
        let d = (d1 + d2) as f64;
        if n < 2.0 {
            continue;
        }

        let e1 = n_at_risk_1 as f64 * d / n;
        o_e += d1 as f64 - e1;

        // Hypergeometric variance
        let n1f = n_at_risk_1 as f64;
        let n2f = n_at_risk_2 as f64;
        var += n1f * n2f * d * (n - d) / (n * n * (n - 1.0));
    }

    let stat = if var > f64::EPSILON {
        o_e * o_e / var
    } else {
        0.0
    };
    let chi = ChiSquared::new(1.0)
        .map_err(|_| InferustError::InvalidInput("chi-squared distribution error".into()))?;
    let p = 1.0 - chi.cdf(stat);

    Ok(LogRankResult {
        statistic: stat,
        p_value: p,
    })
}

// ── Cox PH ────────────────────────────────────────────────────────────────────

/// How tied event times are handled in the Cox partial likelihood.
///
/// When two or more events occur at the same observed time, the exact
/// partial likelihood requires summing over every ordering of the tied
/// events, which is combinatorially expensive. Both approximations below
/// instead treat every subject still at risk at the tied time (events and
/// censorings alike) as contributing to a single risk-set sum per distinct
/// time, but differ in how they discount the risk set for the tied events
/// that have already "died" within that same risk set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TieMethod {
    /// Breslow's (1972) approximation: every tied event at a given time
    /// uses the *same*, undiscounted risk-set sum. Simpler and faster, but
    /// increasingly biased as the number of ties at a time grows. Matches
    /// `statsmodels.PHReg(..., ties="breslow")` (the statsmodels default).
    #[default]
    Breslow,
    /// Efron's (1977) approximation: each of the `d` tied events at a time
    /// discounts the risk-set sum by an increasing fraction of the tied
    /// deaths' own contribution, closely approximating the exact
    /// likelihood. Matches R's `survival::coxph` and Python's `lifelines`
    /// (both default to Efron) and `statsmodels.PHReg(..., ties="efron")`.
    Efron,
}

/// Cox proportional hazards model fitted by partial likelihood Newton-Raphson.
///
/// Supports right-censored data with multiple covariates and ties via
/// [`TieMethod`] (Breslow by default; call [`CoxPh::efron_ties`] for Efron).
#[derive(Debug, Clone)]
pub struct CoxPh {
    feature_names: Vec<String>,
    max_iter: usize,
    tolerance: f64,
    ties: TieMethod,
}

/// Fitted Cox PH result.
#[derive(Debug, Clone)]
pub struct CoxPhResult {
    /// Estimated log-hazard coefficients β (one per covariate).
    pub coefficients: Vec<f64>,
    /// Hazard ratios exp(β).
    pub hazard_ratios: Vec<f64>,
    /// Standard errors of β (from the observed Fisher information).
    pub std_errors: Vec<f64>,
    /// Wald z-statistics β / SE(β).
    pub z_statistics: Vec<f64>,
    /// Two-sided p-values for each β.
    pub p_values: Vec<f64>,
    /// 95 % confidence intervals on the hazard ratios.
    pub hr_ci: Vec<(f64, f64)>,
    /// Partial log-likelihood at convergence.
    pub log_likelihood: f64,
    /// Likelihood-ratio test statistic vs. null model (−2 log LR).
    pub lr_statistic: f64,
    /// p-value of the likelihood-ratio test.
    pub lr_p_value: f64,
    /// Feature names.
    pub feature_names: Vec<String>,
    /// Number of observations.
    pub n: usize,
    /// Number of events.
    pub n_events: usize,
    /// Number of iterations until convergence.
    pub iterations: usize,
}

impl Default for CoxPh {
    fn default() -> Self {
        Self::new()
    }
}

impl CoxPh {
    /// Create a new Cox PH builder.
    pub fn new() -> Self {
        Self {
            feature_names: Vec::new(),
            max_iter: 200,
            tolerance: 1e-8,
            ties: TieMethod::Breslow,
        }
    }

    /// Set human-readable names for the covariate columns.
    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    /// Override the maximum number of Newton-Raphson iterations (default 200).
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Use Efron's (1977) tie-handling approximation instead of the default
    /// Breslow (1972) approximation. Matches R's `survival::coxph` and
    /// Python's `lifelines` defaults; more accurate than Breslow when
    /// several events share the same observed time.
    pub fn efron_ties(mut self) -> Self {
        self.ties = TieMethod::Efron;
        self
    }

    /// Explicitly set the tie-handling method (see [`TieMethod`]).
    pub fn with_ties(mut self, ties: TieMethod) -> Self {
        self.ties = ties;
        self
    }

    /// Fit the Cox PH model using partial likelihood Newton-Raphson.
    ///
    /// * `times`  — observed times (event or censoring time for each subject).
    /// * `events` — event indicators: 1 = event, 0 = censored.
    /// * `x`      — covariate matrix (n rows × p cols).
    pub fn fit(&self, times: &[f64], events: &[usize], x: &[Vec<f64>]) -> Result<CoxPhResult> {
        let n = times.len();
        if n < 2 {
            return Err(InferustError::InsufficientData { needed: 2, got: n });
        }
        if events.len() != n || x.len() != n {
            return Err(InferustError::DimensionMismatch {
                x_rows: x.len(),
                y_len: n,
            });
        }
        let p = x[0].len();
        if p == 0 {
            return Err(InferustError::InvalidInput(
                "CoxPh requires at least one covariate".into(),
            ));
        }
        for row in x.iter() {
            if row.len() != p {
                return Err(InferustError::DimensionMismatch {
                    x_rows: row.len(),
                    y_len: p,
                });
            }
        }

        let n_events: usize = events.iter().sum();
        if n_events == 0 {
            return Err(InferustError::InvalidInput("no events in the data".into()));
        }

        // Sort by time (events before censored at ties — Breslow tie handling)
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            times[a]
                .partial_cmp(&times[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(events[b].cmp(&events[a]))
        });

        let t_sorted: Vec<f64> = order.iter().map(|&i| times[i]).collect();
        let e_sorted: Vec<usize> = order.iter().map(|&i| events[i]).collect();
        let x_sorted: Vec<Vec<f64>> = order.iter().map(|&i| x[i].clone()).collect();

        // Newton-Raphson on partial log-likelihood
        let mut beta = vec![0.0_f64; p];
        let null_ll = cox_partial_ll(
            &t_sorted,
            &e_sorted,
            &x_sorted,
            &vec![0.0_f64; p],
            self.ties,
        );
        let mut iterations = 0;

        for iter in 0..self.max_iter {
            let (score, hessian) =
                cox_score_hessian(&t_sorted, &e_sorted, &x_sorted, &beta, self.ties);
            let step = solve_linear_regularized(hessian, score)?;
            let max_step: f64 = step.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
            for j in 0..p {
                beta[j] += step[j];
            }
            iterations = iter + 1;
            if max_step < self.tolerance {
                break;
            }
        }

        let ll = cox_partial_ll(&t_sorted, &e_sorted, &x_sorted, &beta, self.ties);
        let lr_stat = -2.0 * (null_ll - ll);
        let chi = ChiSquared::new(p as f64)
            .map_err(|_| InferustError::InvalidInput("chi-squared distribution error".into()))?;
        let lr_p = 1.0 - chi.cdf(lr_stat.max(0.0));

        // Standard errors from observed information (negated Hessian)
        let (_, hessian) = cox_score_hessian(&t_sorted, &e_sorted, &x_sorted, &beta, self.ties);
        let var_cov = invert_symmetric_regularized(hessian)?;
        let se: Vec<f64> = (0..p).map(|j| var_cov[j][j].abs().sqrt()).collect();

        let normal = Normal::new(0.0, 1.0)
            .map_err(|_| InferustError::InvalidInput("normal distribution error".into()))?;
        let z: Vec<f64> = beta.iter().zip(se.iter()).map(|(b, s)| b / s).collect();
        let pv: Vec<f64> = z
            .iter()
            .map(|&z| 2.0 * (1.0 - normal.cdf(z.abs())))
            .collect();
        let hr: Vec<f64> = beta.iter().map(|b| b.exp()).collect();
        let z196 = normal.inverse_cdf(0.975);
        let hr_ci: Vec<(f64, f64)> = beta
            .iter()
            .zip(se.iter())
            .map(|(b, s)| ((b - z196 * s).exp(), (b + z196 * s).exp()))
            .collect();

        let feat = if self.feature_names.len() == p {
            self.feature_names.clone()
        } else {
            (1..=p).map(|i| format!("x{i}")).collect()
        };

        Ok(CoxPhResult {
            coefficients: beta,
            hazard_ratios: hr,
            std_errors: se,
            z_statistics: z,
            p_values: pv,
            hr_ci,
            log_likelihood: ll,
            lr_statistic: lr_stat,
            lr_p_value: lr_p,
            feature_names: feat,
            n,
            n_events,
            iterations,
        })
    }
}

impl CoxPhResult {
    /// Print a statsmodels-style Cox PH summary.
    pub fn print_summary(&self) {
        println!();
        println!("══════════════════════════════════════════════════════════════════");
        println!("  Cox Proportional Hazards Model");
        println!("══════════════════════════════════════════════════════════════════");
        println!(
            "  n = {}   events = {}   iterations = {}",
            self.n, self.n_events, self.iterations
        );
        println!("  Log-likelihood: {:.4}", self.log_likelihood);
        println!(
            "  LR χ²({}) = {:.4}   p = {:.6}",
            self.feature_names.len(),
            self.lr_statistic,
            self.lr_p_value
        );
        println!("──────────────────────────────────────────────────────────────────");
        println!(
            "{:<18} {:>9} {:>9} {:>8} {:>9} {:>12}",
            "Variable", "coef", "HR", "SE", "z", "P>|z|"
        );
        println!("{}", "─".repeat(66));
        for i in 0..self.coefficients.len() {
            let (hr_lo, hr_hi) = self.hr_ci[i];
            println!(
                "{:<18} {:>9.4} {:>9.4} {:>8.4} {:>9.4} {:>9.6}  {}  [{:.4}, {:.4}]",
                self.feature_names[i],
                self.coefficients[i],
                self.hazard_ratios[i],
                self.std_errors[i],
                self.z_statistics[i],
                self.p_values[i],
                sig_stars(self.p_values[i]),
                hr_lo,
                hr_hi
            );
        }
        println!("──────────────────────────────────────────────────────────────────");
        println!("  Significance:  *** p<0.001  ** p<0.01  * p<0.05  . p<0.1");
        println!("══════════════════════════════════════════════════════════════════");
        println!();
    }

    /// Schoenfeld residuals, one row per *event* (censored observations
    /// don't contribute), one column per covariate: `x_j(event) -
    /// weighted_mean_j(risk set at the event's time)`, matching
    /// `lifelines.CoxPHFitter.compute_residuals(kind="schoenfeld")` /
    /// R's `residuals.coxph(type="schoenfeld")`. Pass the same `times`,
    /// `events`, and `x` used to [`fit`](CoxPh::fit) this result.
    ///
    /// Ties within one event time share the same risk-set mean (the
    /// standard Schoenfeld convention, independent of which [`TieMethod`]
    /// was used to estimate `coefficients`).
    pub fn schoenfeld_residuals(
        &self,
        times: &[f64],
        events: &[usize],
        x: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>> {
        schoenfeld_residuals(times, events, x, &self.coefficients)
    }

    /// Grambsch-Therneau-style test of the proportional-hazards assumption
    /// for each covariate, matching `lifelines`'
    /// `CoxPHFitter.check_assumptions` / R's `survival::cox.zph` in spirit:
    /// each covariate's scaled Schoenfeld residuals are regressed against
    /// (rank-transformed) event time, and a large chi-squared statistic
    /// (1 degree of freedom) indicates the covariate's effect is not
    /// constant over time. Returns `(chi_squared, p_value)` per covariate.
    ///
    /// Uses a per-covariate (diagonal) variance scaling rather than the
    /// full inverse covariance matrix across covariates that `cox.zph` uses
    /// by default — see `docs/parity.md`.
    pub fn proportional_hazards_test(
        &self,
        times: &[f64],
        events: &[usize],
        x: &[Vec<f64>],
    ) -> Result<Vec<(f64, f64)>> {
        proportional_hazards_test(times, events, x, &self.coefficients)
    }
}

// ── Cox internals ─────────────────────────────────────────────────────────────

/// Group consecutive indices of `times` (assumed sorted ascending) that share
/// the same observed time into contiguous `(start, end)` ranges, ascending.
///
/// Correct handling of tied event times — both Breslow's and Efron's
/// approximations — requires summing each distinct time's risk set and
/// death set *once*, not once per tied observation; a per-observation
/// backward pass without this grouping silently drifts from both standard
/// approximations as soon as any two times are exactly equal.
fn time_groups(times: &[f64]) -> Vec<(usize, usize)> {
    let n = times.len();
    let mut groups = Vec::new();
    let mut start = 0;
    for i in 1..=n {
        if i == n || times[i] != times[start] {
            groups.push((start, i));
            start = i;
        }
    }
    groups
}

/// Partial log-likelihood for sorted data, using the given tie-handling
/// method (see [`TieMethod`]).
fn cox_partial_ll(
    times: &[f64],
    events: &[usize],
    x: &[Vec<f64>],
    beta: &[f64],
    ties: TieMethod,
) -> f64 {
    let exp_xb: Vec<f64> = x
        .iter()
        .map(|row| {
            row.iter()
                .zip(beta)
                .map(|(xi, b)| xi * b)
                .sum::<f64>()
                .exp()
        })
        .collect();
    let groups = time_groups(times);

    let mut tail_s0 = 0.0_f64;
    let mut ll = 0.0_f64;
    for &(start, end) in groups.iter().rev() {
        let mut group_s0 = 0.0_f64;
        let mut death_s0 = 0.0_f64;
        let mut death_xb_sum = 0.0_f64;
        let mut d_k = 0usize;
        for j in start..end {
            group_s0 += exp_xb[j];
            if events[j] == 1 {
                d_k += 1;
                death_s0 += exp_xb[j];
                death_xb_sum += x[j].iter().zip(beta).map(|(xi, b)| xi * b).sum::<f64>();
            }
        }
        let full_s0 = tail_s0 + group_s0;
        if d_k > 0 && full_s0 > f64::EPSILON {
            match ties {
                TieMethod::Breslow => {
                    ll += death_xb_sum - (d_k as f64) * full_s0.ln();
                }
                TieMethod::Efron => {
                    ll += death_xb_sum;
                    for l in 0..d_k {
                        let frac = l as f64 / d_k as f64;
                        ll -= (full_s0 - frac * death_s0).ln();
                    }
                }
            }
        }
        tail_s0 += group_s0;
    }
    ll
}

/// Score vector and observed information (negated Hessian) for sorted data,
/// using the given tie-handling method (see [`TieMethod`]).
///
/// Uses a backward cumulative risk-set pass grouped by distinct time, so
/// each Newton step is O(n·p²) rather than O(n_events·n·p²) or, for Efron,
/// O(n_ties·n·p²).
fn cox_score_hessian(
    times: &[f64],
    events: &[usize],
    x: &[Vec<f64>],
    beta: &[f64],
    ties: TieMethod,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = beta.len();
    let exp_xb: Vec<f64> = x
        .iter()
        .map(|row| {
            row.iter()
                .zip(beta)
                .map(|(xi, b)| xi * b)
                .sum::<f64>()
                .exp()
        })
        .collect();
    let groups = time_groups(times);

    let mut score = vec![0.0_f64; p];
    let mut info = vec![vec![0.0_f64; p]; p];

    let mut tail_s0 = 0.0_f64;
    let mut tail_s1 = vec![0.0_f64; p];
    let mut tail_s2 = vec![vec![0.0_f64; p]; p];

    for &(start, end) in groups.iter().rev() {
        let mut group_s0 = 0.0_f64;
        let mut group_s1 = vec![0.0_f64; p];
        let mut group_s2 = vec![vec![0.0_f64; p]; p];
        let mut death_s0 = 0.0_f64;
        let mut death_s1 = vec![0.0_f64; p];
        let mut death_s2 = vec![vec![0.0_f64; p]; p];
        let mut death_x_sum = vec![0.0_f64; p];
        let mut d_k = 0usize;

        for j in start..end {
            let w = exp_xb[j];
            group_s0 += w;
            for k in 0..p {
                group_s1[k] += w * x[j][k];
                for l in 0..p {
                    group_s2[k][l] += w * x[j][k] * x[j][l];
                }
            }
            if events[j] == 1 {
                d_k += 1;
                death_s0 += w;
                for k in 0..p {
                    death_s1[k] += w * x[j][k];
                    death_x_sum[k] += x[j][k];
                    for l in 0..p {
                        death_s2[k][l] += w * x[j][k] * x[j][l];
                    }
                }
            }
        }

        let full_s0 = tail_s0 + group_s0;
        if d_k > 0 && full_s0 > f64::EPSILON {
            let full_s1: Vec<f64> = (0..p).map(|k| tail_s1[k] + group_s1[k]).collect();
            let full_s2: Vec<Vec<f64>> = (0..p)
                .map(|k| (0..p).map(|l| tail_s2[k][l] + group_s2[k][l]).collect())
                .collect();

            match ties {
                TieMethod::Breslow => {
                    let dk = d_k as f64;
                    for k in 0..p {
                        score[k] += death_x_sum[k] - dk * full_s1[k] / full_s0;
                        for l in 0..p {
                            info[k][l] += dk
                                * (full_s2[k][l] / full_s0
                                    - (full_s1[k] / full_s0) * (full_s1[l] / full_s0));
                        }
                    }
                }
                TieMethod::Efron => {
                    for k in 0..p {
                        score[k] += death_x_sum[k];
                    }
                    for l_idx in 0..d_k {
                        let frac = l_idx as f64 / d_k as f64;
                        let denom = full_s0 - frac * death_s0;
                        let s1_adj: Vec<f64> =
                            (0..p).map(|k| full_s1[k] - frac * death_s1[k]).collect();
                        for k in 0..p {
                            score[k] -= s1_adj[k] / denom;
                            for l in 0..p {
                                let s2_adj = full_s2[k][l] - frac * death_s2[k][l];
                                info[k][l] +=
                                    s2_adj / denom - (s1_adj[k] / denom) * (s1_adj[l] / denom);
                            }
                        }
                    }
                }
            }
        }

        tail_s0 += group_s0;
        for k in 0..p {
            tail_s1[k] += group_s1[k];
            for l in 0..p {
                tail_s2[k][l] += group_s2[k][l];
            }
        }
    }
    (score, info)
}

/// Solve the linear system A·x = b using Gaussian elimination with partial pivoting.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        // Partial pivot
        let max_row = (col..n)
            .max_by(|&r1, &r2| {
                a[r1][col]
                    .abs()
                    .partial_cmp(&a[r2][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        a.swap(col, max_row);
        b.swap(col, max_row);
        let pivot = a[col][col];
        if pivot.abs() < f64::EPSILON {
            return Err(InferustError::InvalidInput(
                "singular information matrix — model may be under-identified".into(),
            ));
        }
        for row in (col + 1)..n {
            let factor = a[row][col] / pivot;
            let pivot_tail: Vec<f64> = a[col][col..n].to_vec();
            for (value, pivot_value) in a[row][col..n].iter_mut().zip(pivot_tail.iter()) {
                *value -= factor * pivot_value;
            }
            b[row] -= factor * b[col];
        }
    }
    // Back substitution
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        x[i] = b[i];
        for j in (i + 1)..n {
            x[i] -= a[i][j] * x[j];
        }
        x[i] /= a[i][i];
    }
    Ok(x)
}

fn solve_linear_regularized(a: Vec<Vec<f64>>, b: Vec<f64>) -> Result<Vec<f64>> {
    match solve_linear(a.clone(), b.clone()) {
        Ok(solution) => Ok(solution),
        Err(_) => {
            let mut regularized = a;
            let ridge = diagonal_scale(&regularized) * 1e-8;
            for (i, row) in regularized.iter_mut().enumerate() {
                row[i] += ridge;
            }
            solve_linear(regularized, b)
        }
    }
}

/// Invert a symmetric positive-definite matrix using Cholesky-like Gaussian elimination.
fn invert_symmetric(a: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    // Augment [A | I] and row-reduce
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();

    for col in 0..n {
        let max_row = (col..n)
            .max_by(|&r1, &r2| {
                aug[r1][col]
                    .abs()
                    .partial_cmp(&aug[r2][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        aug.swap(col, max_row);
        let pivot = aug[col][col];
        if pivot.abs() < f64::EPSILON {
            return Err(InferustError::InvalidInput(
                "information matrix is singular".into(),
            ));
        }
        let inv_pivot = 1.0 / pivot;
        for value in aug[col].iter_mut().take(2 * n) {
            *value *= inv_pivot;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            let pivot_row = aug[col].clone();
            for (value, pivot_value) in aug[row].iter_mut().zip(pivot_row.iter()).take(2 * n) {
                *value -= factor * pivot_value;
            }
        }
    }
    Ok(aug.iter().map(|row| row[n..].to_vec()).collect())
}

fn invert_symmetric_regularized(a: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    match invert_symmetric(a.clone()) {
        Ok(inverse) => Ok(inverse),
        Err(_) => {
            let mut regularized = a;
            let ridge = diagonal_scale(&regularized) * 1e-8;
            for (i, row) in regularized.iter_mut().enumerate() {
                row[i] += ridge;
            }
            invert_symmetric(regularized)
        }
    }
}

fn diagonal_scale(a: &[Vec<f64>]) -> f64 {
    let scale = a
        .iter()
        .enumerate()
        .map(|(i, row)| row[i].abs())
        .fold(0.0_f64, f64::max);
    scale.max(1.0)
}

/// Core Schoenfeld-residual computation shared by
/// [`CoxPhResult::schoenfeld_residuals`] and
/// [`proportional_hazards_test`]. Groups observations by distinct event
/// time (Breslow-style ties), computes the risk-set's `exp(x·beta)`-weighted
/// covariate mean at each event time, and returns `x(event) - weighted_mean`
/// for every event (censored rows contribute to later risk sets but have no
/// residual row of their own).
fn schoenfeld_residuals(
    times: &[f64],
    events: &[usize],
    x: &[Vec<f64>],
    beta: &[f64],
) -> Result<Vec<Vec<f64>>> {
    let n = times.len();
    if events.len() != n || x.len() != n {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: n,
        });
    }
    let p = beta.len();
    if n == 0 || x.iter().any(|row| row.len() != p) {
        return Err(InferustError::InvalidInput(
            "schoenfeld_residuals requires non-empty x with one column per coefficient".into(),
        ));
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        times[a]
            .partial_cmp(&times[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let eta: Vec<f64> = x.iter().map(|row| dot(row, beta)).collect();
    let w: Vec<f64> = eta.iter().map(|e| e.exp()).collect();

    let mut residuals = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && times[order[j]] == times[order[i]] {
            j += 1;
        }
        // Risk set: everyone still at risk at this time, i.e. observed at
        // or after it (events and censored alike), from `order[i]` onward.
        let risk_set = &order[i..];
        let w_sum: f64 = risk_set.iter().map(|&k| w[k]).sum::<f64>().max(1e-300);
        let mut weighted_mean = vec![0.0; p];
        for &k in risk_set {
            for (col, mean) in weighted_mean.iter_mut().enumerate() {
                *mean += w[k] * x[k][col];
            }
        }
        for mean in weighted_mean.iter_mut() {
            *mean /= w_sum;
        }
        for &k in &order[i..j] {
            if events[k] == 1 {
                let row: Vec<f64> = x[k]
                    .iter()
                    .zip(weighted_mean.iter())
                    .map(|(xv, mv)| xv - mv)
                    .collect();
                residuals.push((times[k], row));
            }
        }
        i = j;
    }
    residuals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(residuals.into_iter().map(|(_, row)| row).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// See [`CoxPhResult::proportional_hazards_test`].
fn proportional_hazards_test(
    times: &[f64],
    events: &[usize],
    x: &[Vec<f64>],
    beta: &[f64],
) -> Result<Vec<(f64, f64)>> {
    let residuals = schoenfeld_residuals(times, events, x, beta)?;
    let n_events = residuals.len();
    let p = beta.len();
    if n_events < 3 {
        return Err(InferustError::InsufficientData {
            needed: 3,
            got: n_events,
        });
    }

    // Event times in the same order the residuals came out in (ascending),
    // rank-transformed (Harrell's default `km`-style transform is
    // approximated here by plain ranks, a documented simplification).
    let mut event_times: Vec<f64> = Vec::with_capacity(n_events);
    {
        let mut order: Vec<usize> = (0..times.len()).collect();
        order.sort_by(|&a, &b| times[a].partial_cmp(&times[b]).unwrap());
        for &i in &order {
            if events[i] == 1 {
                event_times.push(times[i]);
            }
        }
    }
    let ranks: Vec<f64> = (1..=n_events).map(|r| r as f64).collect();
    let rank_mean = (n_events as f64 + 1.0) / 2.0;
    let rank_var: f64 = ranks.iter().map(|r| (r - rank_mean).powi(2)).sum();

    let chi = ChiSquared::new(1.0)
        .map_err(|_| InferustError::InvalidInput("chi-squared distribution error".into()))?;

    let mut out = Vec::with_capacity(p);
    for col in 0..p {
        let values: Vec<f64> = residuals.iter().map(|row| row[col]).collect();
        let mean: f64 = values.iter().sum::<f64>() / n_events as f64;
        let var: f64 = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n_events as f64;
        let cov: f64 = ranks
            .iter()
            .zip(values.iter())
            .map(|(r, v)| (r - rank_mean) * (v - mean))
            .sum::<f64>()
            / n_events as f64;
        let r = if var > 1e-300 && rank_var > 1e-300 {
            cov / (var.sqrt() * (rank_var / n_events as f64).sqrt())
        } else {
            0.0
        };
        let r = r.clamp(-0.999_999, 0.999_999);
        let chi_sq = (n_events as f64 - 1.0) * r * r;
        let p_value = 1.0 - chi.cdf(chi_sq.max(0.0));
        out.push((chi_sq, p_value));
    }
    Ok(out)
}

fn sig_stars(p: f64) -> &'static str {
    if p < 0.001 {
        "***"
    } else if p < 0.01 {
        "**"
    } else if p < 0.05 {
        "*"
    } else if p < 0.1 {
        "."
    } else {
        ""
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

// ── Parametric accelerated failure time (AFT) regression ──────────────────────

/// Error distribution for [`AftRegression`], matching `lifelines`'
/// `WeibullAFTFitter`, `LogNormalAFTFitter`, and the Weibull-with-fixed-shape-1
/// special case used by exponential AFT models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AftDistribution {
    /// `log(T) = Xβ + σW`, `W` standard (minimum) extreme-value distributed.
    Weibull,
    /// `log(T) = Xβ + σW`, `W` standard normal distributed.
    LogNormal,
    /// Weibull AFT with the scale `σ` fixed at 1 (constant hazard).
    Exponential,
}

/// Fitted parametric AFT survival regression.
#[derive(Debug, Clone)]
pub struct AftResult {
    pub distribution: AftDistribution,
    pub feature_names: Vec<String>,
    /// `[intercept, β_1, ..., β_p]` on the `log(T)` scale.
    pub coefficients: Vec<f64>,
    pub std_errors: Vec<f64>,
    /// Scale parameter `σ` (fixed at 1.0 for [`AftDistribution::Exponential`]).
    pub scale: f64,
    /// Standard error of `log(σ)` (`None` for [`AftDistribution::Exponential`]).
    pub log_scale_std_error: Option<f64>,
    pub log_likelihood: f64,
    pub n_obs: usize,
    pub n_events: usize,
}

impl AftResult {
    /// Predicted `log(T)` (the linear predictor `Xβ`) for new observations.
    pub fn predict_log_time(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        let k = self.coefficients.len() - 1;
        x.iter()
            .map(|row| {
                if row.len() != k {
                    return Err(InferustError::InvalidInput(format!(
                        "expected {k} features, got {}",
                        row.len()
                    )));
                }
                let mut mu = self.coefficients[0];
                for (j, &v) in row.iter().enumerate() {
                    mu += self.coefficients[j + 1] * v;
                }
                Ok(mu)
            })
            .collect()
    }

    /// Predicted median survival time `exp(Xβ)` (plus the Weibull/exponential
    /// median correction `exp(σ·ln(ln 2))`, which is 1 at the median for
    /// log-normal since `Φ⁻¹(0.5) = 0`).
    pub fn predict_median_time(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        let median_shift = match self.distribution {
            AftDistribution::Weibull | AftDistribution::Exponential => {
                self.scale * (2.0_f64.ln()).ln()
            }
            AftDistribution::LogNormal => 0.0,
        };
        self.predict_log_time(x)
            .map(|v| v.into_iter().map(|mu| (mu + median_shift).exp()).collect())
    }

    pub fn print_summary(&self) {
        let dist = match self.distribution {
            AftDistribution::Weibull => "Weibull",
            AftDistribution::LogNormal => "LogNormal",
            AftDistribution::Exponential => "Exponential",
        };
        println!("AFT Regression Results ({dist})");
        println!("{:-<60}", "");
        println!(
            "No. observations: {:>10}    No. events: {:>10}",
            self.n_obs, self.n_events
        );
        println!("Log-likelihood: {:.4}", self.log_likelihood);
        println!("Scale (sigma): {:.6}", self.scale);
        println!("{:-<60}", "");
        println!("{:<20} {:>12} {:>12}", "", "coef", "std err");
        let names: Vec<String> = std::iter::once("Intercept".to_string())
            .chain(self.feature_names.iter().cloned())
            .collect();
        for (name, (coef, se)) in names
            .iter()
            .zip(self.coefficients.iter().zip(self.std_errors.iter()))
        {
            println!("{name:<20} {coef:>12.6} {se:>12.6}");
        }
    }
}

/// Parametric accelerated failure time (AFT) survival regression via maximum
/// likelihood, matching `lifelines.WeibullAFTFitter` / `LogNormalAFTFitter`.
///
/// Models `log(T) = Xβ + σW` for a right-censored response, fit by
/// quasi-Newton (BFGS) maximisation of the censored log-likelihood.
#[derive(Debug, Clone)]
pub struct AftRegression {
    distribution: AftDistribution,
    feature_names: Vec<String>,
    max_iter: usize,
    tolerance: f64,
}

impl AftRegression {
    pub fn new(distribution: AftDistribution) -> Self {
        Self {
            distribution,
            feature_names: Vec::new(),
            max_iter: 200,
            tolerance: 1e-9,
        }
    }

    pub fn weibull() -> Self {
        Self::new(AftDistribution::Weibull)
    }

    pub fn log_normal() -> Self {
        Self::new(AftDistribution::LogNormal)
    }

    pub fn exponential() -> Self {
        Self::new(AftDistribution::Exponential)
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn fit(&self, times: &[f64], events: &[u8], x: &[Vec<f64>]) -> Result<AftResult> {
        let n = times.len();
        if n == 0 || events.len() != n || x.len() != n {
            return Err(InferustError::InvalidInput(
                "times, events, and x must be the same non-zero length".into(),
            ));
        }
        if times.iter().any(|&t| !t.is_finite() || t <= 0.0) {
            return Err(InferustError::InvalidInput(
                "all survival times must be strictly positive and finite".into(),
            ));
        }
        if events.iter().any(|&e| e != 0 && e != 1) {
            return Err(InferustError::InvalidInput(
                "events must be 0 (censored) or 1 (event)".into(),
            ));
        }
        let k = x[0].len();
        if x.iter().any(|row| row.len() != k) {
            return Err(InferustError::InvalidInput(
                "all rows of x must have the same number of columns".into(),
            ));
        }
        let names = if self.feature_names.len() == k {
            self.feature_names.clone()
        } else {
            (1..=k).map(|i| format!("x{i}")).collect()
        };

        let log_t: Vec<f64> = times.iter().map(|t| t.ln()).collect();
        let has_scale_param = !matches!(self.distribution, AftDistribution::Exponential);
        let n_params = k + 1 + usize::from(has_scale_param);

        // Initial guess: OLS of log(t) on x (ignoring censoring) for beta,
        // residual log-std for log(sigma).
        let mut theta = ols_init(&log_t, x, k);
        if has_scale_param {
            let fitted: Vec<f64> = (0..n)
                .map(|i| {
                    let mut mu = theta[0];
                    for j in 0..k {
                        mu += theta[1 + j] * x[i][j];
                    }
                    mu
                })
                .collect();
            let resid_var = log_t
                .iter()
                .zip(fitted.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / (n as f64).max(1.0);
            theta.push(0.5 * resid_var.max(1e-6).ln());
        }

        let neg_ll = |th: &[f64]| -> f64 {
            -aft_log_likelihood(th, &log_t, events, x, k, self.distribution)
        };
        let (theta_hat, neg_ll_hat) = bfgs_minimize(&neg_ll, theta, self.max_iter, self.tolerance);

        let hessian = numerical_hessian(&neg_ll, &theta_hat);
        let cov = match DMatrix::from_row_slice(n_params, n_params, &hessian).try_inverse() {
            Some(inv) => inv,
            None => DMatrix::from_element(n_params, n_params, f64::NAN),
        };
        let se: Vec<f64> = (0..n_params).map(|i| cov[(i, i)].max(0.0).sqrt()).collect();

        let (coefficients, beta_se, scale, log_scale_se) = if has_scale_param {
            let sigma = theta_hat[k + 1].exp();
            (
                theta_hat[..=k].to_vec(),
                se[..=k].to_vec(),
                sigma,
                Some(se[k + 1]),
            )
        } else {
            (theta_hat.clone(), se.clone(), 1.0, None)
        };

        Ok(AftResult {
            distribution: self.distribution,
            feature_names: names,
            coefficients,
            std_errors: beta_se,
            scale,
            log_scale_std_error: log_scale_se,
            log_likelihood: -neg_ll_hat,
            n_obs: n,
            n_events: events.iter().filter(|&&e| e == 1).count(),
        })
    }
}

fn ols_init(log_t: &[f64], x: &[Vec<f64>], k: usize) -> Vec<f64> {
    let n = log_t.len();
    let mut xtx = DMatrix::<f64>::zeros(k + 1, k + 1);
    let mut xty = DMatrix::<f64>::zeros(k + 1, 1);
    for i in 0..n {
        let mut row = vec![1.0];
        row.extend_from_slice(&x[i]);
        for a in 0..=k {
            xty[(a, 0)] += row[a] * log_t[i];
            for b in 0..=k {
                xtx[(a, b)] += row[a] * row[b];
            }
        }
    }
    match xtx.clone().try_inverse() {
        Some(inv) => (inv * xty).iter().copied().collect(),
        None => {
            let mean = log_t.iter().sum::<f64>() / n.max(1) as f64;
            let mut v = vec![mean];
            v.extend(vec![0.0; k]);
            v
        }
    }
}

/// Censored log-likelihood for the AFT model at parameter vector
/// `theta = [intercept, beta_1..beta_k, (log_sigma)]`.
fn aft_log_likelihood(
    theta: &[f64],
    log_t: &[f64],
    events: &[u8],
    x: &[Vec<f64>],
    k: usize,
    dist: AftDistribution,
) -> f64 {
    let log_sigma = if matches!(dist, AftDistribution::Exponential) {
        0.0
    } else {
        theta[k + 1]
    };
    let sigma = log_sigma.exp().max(1e-10);
    let normal = Normal::new(0.0, 1.0).expect("standard normal");

    let mut ll = 0.0;
    for i in 0..log_t.len() {
        let mut mu = theta[0];
        for j in 0..k {
            mu += theta[1 + j] * x[i][j];
        }
        let z = ((log_t[i] - mu) / sigma).clamp(-30.0, 30.0);
        let d = events[i] as f64;
        ll += match dist {
            AftDistribution::Weibull | AftDistribution::Exponential => {
                // Extreme-value (Gumbel-min) error: f(z) = exp(z - exp(z)).
                d * (-log_sigma - log_t[i] + z) - z.exp()
            }
            AftDistribution::LogNormal => {
                if d > 0.5 {
                    -log_sigma - log_t[i] - 0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * z * z
                } else {
                    (1.0 - normal.cdf(z)).max(1e-300).ln()
                }
            }
        };
    }
    ll
}

fn numerical_gradient(f: &dyn Fn(&[f64]) -> f64, theta: &[f64]) -> Vec<f64> {
    let p = theta.len();
    let mut grad = vec![0.0; p];
    for i in 0..p {
        let h = 1e-6 * theta[i].abs().max(1.0);
        let mut up = theta.to_vec();
        let mut down = theta.to_vec();
        up[i] += h;
        down[i] -= h;
        grad[i] = (f(&up) - f(&down)) / (2.0 * h);
    }
    grad
}

fn numerical_hessian(f: &dyn Fn(&[f64]) -> f64, theta: &[f64]) -> Vec<f64> {
    let p = theta.len();
    let mut hess = vec![0.0; p * p];
    for i in 0..p {
        let hi = 1e-4 * theta[i].abs().max(1.0);
        let mut up = theta.to_vec();
        let mut down = theta.to_vec();
        up[i] += hi;
        down[i] -= hi;
        let g_up = numerical_gradient(f, &up);
        let g_down = numerical_gradient(f, &down);
        for j in 0..p {
            hess[i * p + j] = (g_up[j] - g_down[j]) / (2.0 * hi);
        }
    }
    // Symmetrize to cancel finite-difference asymmetry noise.
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = (hess[i * p + j] + hess[j * p + i]) / 2.0;
            hess[i * p + j] = avg;
            hess[j * p + i] = avg;
        }
    }
    hess
}

/// Minimal BFGS quasi-Newton minimiser with a backtracking (Armijo) line
/// search and a numerically differentiated gradient. Used for the AFT MLE,
/// where deriving and maintaining analytic gradients per distribution would
/// multiply the surface area without changing the fitted values.
fn bfgs_minimize(
    f: &dyn Fn(&[f64]) -> f64,
    x0: Vec<f64>,
    max_iter: usize,
    tolerance: f64,
) -> (Vec<f64>, f64) {
    let p = x0.len();
    let mut x = x0;
    let mut fx = f(&x);
    let mut h_inv = DMatrix::<f64>::identity(p, p);
    let mut grad = numerical_gradient(f, &x);

    for _ in 0..max_iter {
        if grad.iter().map(|g| g * g).sum::<f64>().sqrt() < tolerance {
            break;
        }
        let grad_mat = DMatrix::from_row_slice(p, 1, &grad);
        let direction = -(&h_inv * &grad_mat);

        // Backtracking line search.
        let mut step = 1.0;
        let dir_vec: Vec<f64> = direction.iter().copied().collect();
        let directional_deriv: f64 = grad.iter().zip(dir_vec.iter()).map(|(g, d)| g * d).sum();
        if directional_deriv >= 0.0 {
            // Not a descent direction (numerical noise); reset to identity.
            h_inv = DMatrix::<f64>::identity(p, p);
            continue;
        }
        let mut new_x: Vec<f64>;
        let mut new_fx;
        loop {
            new_x = x
                .iter()
                .zip(dir_vec.iter())
                .map(|(xi, di)| xi + step * di)
                .collect();
            new_fx = f(&new_x);
            if new_fx <= fx + 1e-4 * step * directional_deriv || step < 1e-12 {
                break;
            }
            step *= 0.5;
        }

        let s: Vec<f64> = new_x.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let new_grad = numerical_gradient(f, &new_x);
        let y: Vec<f64> = new_grad
            .iter()
            .zip(grad.iter())
            .map(|(a, b)| a - b)
            .collect();
        let sy: f64 = s.iter().zip(y.iter()).map(|(a, b)| a * b).sum();

        if sy.abs() > 1e-12 {
            let s_mat = DMatrix::from_row_slice(p, 1, &s);
            let y_mat = DMatrix::from_row_slice(p, 1, &y);
            let rho = 1.0 / sy;
            let identity = DMatrix::<f64>::identity(p, p);
            let term1 = &identity - &s_mat * y_mat.transpose() * rho;
            let term2 = &identity - &y_mat * s_mat.transpose() * rho;
            h_inv = &term1 * &h_inv * &term2 + &s_mat * s_mat.transpose() * rho;
        }

        x = new_x;
        fx = new_fx;
        grad = new_grad;
    }
    (x, fx)
}

#[cfg(test)]
mod tests {
    use super::{concordance_index, log_rank_test, AftRegression, CoxPh, KaplanMeier};

    #[test]
    fn km_basic_curve() {
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let events = vec![1, 1, 0, 1, 0, 1];
        let km = KaplanMeier::new().fit(&times, &events).unwrap();
        assert_eq!(km.n, 6);
        assert_eq!(km.n_events, 4);
        assert!(km.curve[0].survival < 1.0);
        // Survival should be non-increasing
        for w in km.curve.windows(2) {
            assert!(w[0].survival >= w[1].survival);
        }
    }

    #[test]
    fn km_all_censored_still_works() {
        let times = vec![5.0, 10.0, 15.0];
        let events = vec![0, 0, 0];
        let km = KaplanMeier::new().fit(&times, &events).unwrap();
        assert_eq!(km.n_events, 0);
        assert!(km.curve.is_empty());
    }

    #[test]
    fn log_rank_different_groups() {
        // Group 1 survives longer → expect significant difference
        let t1 = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let e1 = vec![1, 1, 1, 1, 1];
        let t2 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let e2 = vec![1, 1, 1, 1, 1];
        let res = log_rank_test(&t1, &e1, &t2, &e2).unwrap();
        assert!(res.p_value < 0.05, "expected p < 0.05, got {}", res.p_value);
    }

    #[test]
    fn cox_ph_fits_simple_covariate() {
        let times = vec![5.0, 8.0, 12.0, 20.0, 3.0, 7.0, 15.0, 22.0, 9.0, 11.0];
        let events = vec![1, 1, 0, 1, 1, 0, 1, 1, 1, 0];
        // Binary treatment covariate
        let x: Vec<Vec<f64>> = (0..10)
            .map(|i| vec![if i < 5 { 0.0 } else { 1.0 }])
            .collect();
        let cox = CoxPh::new()
            .with_feature_names(vec!["treatment".to_string()])
            .fit(&times, &events, &x)
            .unwrap();
        assert_eq!(cox.feature_names[0], "treatment");
        assert_eq!(cox.coefficients.len(), 1);
        assert!(cox.coefficients[0].is_finite());
        assert!(cox.hazard_ratios[0] > 0.0);
    }

    #[test]
    fn cox_ph_lr_test_statistic_positive() {
        let times: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let events: Vec<usize> = (0..20).map(|i| if i % 3 != 0 { 1 } else { 0 }).collect();
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![(i as f64) / 10.0]).collect();
        let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
        assert!(cox.lr_statistic >= 0.0);
    }

    #[test]
    fn schoenfeld_residuals_sum_to_zero_at_the_mle() {
        // A mathematical identity, not an approximation: the Cox partial
        // score equation at the MLE is `sum_events (x - weighted_mean) = 0`,
        // which is exactly the sum of the Schoenfeld residuals. Any nonzero
        // sum here means the residual formula and the fitted beta disagree
        // (checked on well-behaved, non-separating simulated data so the
        // Newton-Raphson fit actually converges rather than diverging).
        struct Xorshift64(u64);
        impl Xorshift64 {
            fn next_u01(&mut self) -> f64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as f64 / (1u64 << 53) as f64
            }
        }
        let mut rng = Xorshift64(0x5eed_fee1_600d_f00d);
        let n = 60;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![rng.next_u01() * 2.0 - 1.0, rng.next_u01() * 2.0 - 1.0])
            .collect();
        let times: Vec<f64> = x
            .iter()
            .map(|row| -rng.next_u01().max(1e-12).ln() * (-(0.5 * row[0] - 0.3 * row[1])).exp())
            .collect();
        let events: Vec<usize> = (0..n).map(|i| if i % 5 == 0 { 0 } else { 1 }).collect();

        let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
        assert!(cox.iterations < 200, "fit did not converge");
        let residuals = cox.schoenfeld_residuals(&times, &events, &x).unwrap();
        assert_eq!(residuals.len(), events.iter().filter(|&&e| e == 1).count());
        for col in 0..2 {
            let sum: f64 = residuals.iter().map(|r| r[col]).sum();
            assert!(sum.abs() < 1e-5, "column {col} sum = {sum}");
        }
    }

    #[test]
    fn proportional_hazards_test_flags_a_time_varying_effect() {
        // Build data where covariate 0 has a real effect that reverses sign
        // partway through follow-up (textbook PH violation): the test
        // should flag it with a small p-value, while a constant-effect
        // covariate in the same model should not.
        let n = 80;
        let mut times = Vec::with_capacity(n);
        let mut events = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let t = 1.0 + i as f64 * 0.2;
            let x0: f64 = if i % 2 == 0 { 1.0 } else { -1.0 };
            let x1 = ((i * 7) % 5) as f64 - 2.0;
            // Early (small t): x0 raises hazard; late (large t): it lowers
            // it. Baked directly into survival time rather than through a
            // fitted model, so the violation is unambiguous.
            let effect = if t < 9.0 { x0 } else { -x0 };
            let scaled_t = t * (-effect * 0.6).exp();
            times.push(scaled_t);
            events.push(if i % 5 == 0 { 0 } else { 1 });
            x.push(vec![x0, x1]);
        }
        let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
        let test = cox.proportional_hazards_test(&times, &events, &x).unwrap();
        assert_eq!(test.len(), 2);
        let (chi_varying, p_varying) = test[0];
        assert!(chi_varying > 0.0 && chi_varying.is_finite());
        assert!(p_varying < 0.1, "expected a small p-value, got {p_varying}");
    }

    #[test]
    fn proportional_hazards_test_rejects_too_few_events() {
        let times = vec![1.0, 2.0];
        let events = vec![1, 1];
        let x = vec![vec![0.0], vec![1.0]];
        let cox = CoxPh::new().fit(&times, &events, &x).unwrap();
        let err = cox
            .proportional_hazards_test(&times, &events, &x)
            .unwrap_err();
        assert!(err.to_string().contains("got 2") || err.to_string().contains("needed"));
    }

    #[test]
    fn aft_weibull_recovers_known_signal() {
        // Grid with a small perturbation on every other point (perfectly
        // noise-free data drives sigma to 0 and is numerically degenerate).
        let n = 40;
        let x: Vec<Vec<f64>> = (0..n).map(|i| vec![i as f64 / (n as f64 - 1.0)]).collect();
        let times: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let wobble = if i % 2 == 0 { 0.05 } else { -0.05 };
                (2.0 + 3.0 * row[0] + wobble).exp()
            })
            .collect();
        let events = vec![1u8; n];
        let fit = AftRegression::weibull().fit(&times, &events, &x).unwrap();
        assert!((fit.coefficients[0] - 2.0).abs() < 0.3);
        assert!((fit.coefficients[1] - 3.0).abs() < 0.3);
        assert!(fit.scale > 0.0 && fit.scale.is_finite());
        assert_eq!(fit.n_events, n);
    }

    #[test]
    fn aft_rejects_mismatched_lengths() {
        let times = vec![1.0, 2.0, 3.0];
        let events = vec![1u8, 0u8];
        let x = vec![vec![0.0], vec![1.0], vec![0.0]];
        assert!(AftRegression::weibull().fit(&times, &events, &x).is_err());
    }

    #[test]
    fn aft_rejects_non_positive_times() {
        let times = vec![1.0, -2.0, 3.0];
        let events = vec![1u8, 0u8, 1u8];
        let x = vec![vec![0.0], vec![1.0], vec![0.0]];
        assert!(AftRegression::weibull().fit(&times, &events, &x).is_err());
    }

    #[test]
    fn aft_exponential_scale_is_fixed() {
        let times = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let events = vec![1u8, 1, 0, 1, 1, 0];
        let x = vec![
            vec![0.0],
            vec![1.0],
            vec![0.0],
            vec![1.0],
            vec![0.0],
            vec![1.0],
        ];
        let fit = AftRegression::exponential()
            .fit(&times, &events, &x)
            .unwrap();
        assert_eq!(fit.scale, 1.0);
        assert!(fit.log_scale_std_error.is_none());
    }

    #[test]
    fn concordance_index_matches_sksurv_reference() {
        let events = vec![1, 0, 1, 1, 0, 1, 1, 0];
        let times = vec![5.0, 8.0, 3.0, 8.0, 12.0, 8.0, 15.0, 15.0];
        let risk = vec![0.9, 0.2, 1.5, 0.5, 0.1, 0.6, 0.3, 0.3];
        let c = concordance_index(&times, &events, &risk).unwrap();
        assert!((c - 0.977_272_727_272_727_3).abs() < 1e-12);
    }

    #[test]
    fn concordance_index_matches_sksurv_reference_on_random_data() {
        let events = vec![
            0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1,
        ];
        let times = vec![
            1.43, 7.41, 13.88, 11.06, 6.31, 2.29, 6.75, 4.66, 6.49, 4.56, 18.2, 14.64, 3.77, 8.5,
            3.23, 6.03, 4.35, 10.71, 4.63, 6.15, 12.71, 5.33, 23.69, 1.99, 13.51,
        ];
        let risk = vec![
            -1.708339203167056,
            -1.803098658479741,
            0.38312185175751196,
            2.2475950528076996,
            0.269411630507887,
            -0.5246046194008523,
            1.9120188623319405,
            0.23730184663719345,
            0.10143398521161544,
            0.25257773555531754,
            -0.13237719756684715,
            -0.3094763405888804,
            -1.4349634660355541,
            0.5016241231810408,
            -0.09477545043989416,
            1.1930859223440107,
            -0.3688184684478463,
            -1.9063698785304681,
            -0.0996106318948645,
            1.6995372967466809,
            -0.38342312293151254,
            -0.8898568610207493,
            -1.193591922258183,
            -1.0500168110753734,
            -0.30019373680016304,
        ];
        let c = concordance_index(&times, &events, &risk).unwrap();
        assert!((c - 0.404_255_319_148_936_14).abs() < 1e-9);
    }

    #[test]
    fn concordance_index_is_one_for_a_perfect_ranking() {
        let times = vec![1.0, 2.0, 3.0, 4.0];
        let events = vec![1, 1, 1, 1];
        let risk = vec![4.0, 3.0, 2.0, 1.0];
        let c = concordance_index(&times, &events, &risk).unwrap();
        assert!((c - 1.0).abs() < 1e-12);
    }

    #[test]
    fn concordance_index_rejects_all_censored_data() {
        let times = vec![1.0, 2.0, 3.0];
        let events = vec![0, 0, 0];
        let risk = vec![1.0, 2.0, 3.0];
        assert!(concordance_index(&times, &events, &risk).is_err());
    }

    #[test]
    fn concordance_index_rejects_mismatched_lengths() {
        let err = concordance_index(&[1.0, 2.0], &[1, 1], &[0.5]).unwrap_err();
        assert!(format!("{err}").contains("dimension") || format!("{err}").contains("mismatch"));
    }
}
