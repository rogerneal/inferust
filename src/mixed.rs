use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, StudentsT};

use crate::error::{InferustError, Result};

/// Variance components for a mixed linear model.
#[derive(Debug, Clone)]
pub struct VarianceComponents {
    /// Between-group variance (σ²_b) — random intercept variance.
    pub var_random: f64,
    /// Within-group (residual) variance (σ²_e).
    pub var_residual: f64,
    /// Random slope variance (σ²_u) when a random slope is estimated.
    pub var_slope: Option<f64>,
    /// Intra-class correlation: σ²_b / (σ²_b + σ²_e).
    pub icc: f64,
}

#[derive(Debug, Clone)]
pub struct MixedLinearResult {
    /// Fixed-effect coefficient estimates (intercept first).
    pub coefficients: Vec<f64>,
    /// Standard errors for fixed effects (from REML information matrix).
    pub std_errors: Vec<f64>,
    /// t-statistics for fixed effects.
    pub t_statistics: Vec<f64>,
    /// Two-sided p-values for fixed effects (large-df approximation).
    pub p_values: Vec<f64>,
    /// Feature names (intercept prepended).
    pub feature_names: Vec<String>,
    /// Estimated random intercepts (EBLUP) per group.
    pub random_intercepts: BTreeMap<usize, f64>,
    /// Estimated random slopes (EBLUP) per group when a slope is modelled.
    pub random_slopes: BTreeMap<usize, f64>,
    /// Fitted values (fixed + random).
    pub fitted_values: Vec<f64>,
    /// Residuals (y - fitted).
    pub residuals: Vec<f64>,
    /// Variance component estimates.
    pub variance_components: VarianceComponents,
    /// Number of unique groups.
    pub group_count: usize,
    /// Number of EM iterations used.
    pub iterations: usize,
    /// Exact REML log-likelihood at convergence (random-intercept model).
    pub reml_loglik: f64,
}

#[derive(Debug, Clone)]
pub struct MixedLinearModel {
    max_iter: usize,
    tolerance: f64,
    feature_names: Vec<String>,
}

impl Default for MixedLinearModel {
    fn default() -> Self {
        Self::new()
    }
}

impl MixedLinearModel {
    pub fn new() -> Self {
        Self {
            max_iter: 200,
            tolerance: 1e-6,
            feature_names: Vec::new(),
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fit a random-intercept LMM via EM, then polish variance components with
    /// profile REML.
    ///
    /// Model: yᵢⱼ = xᵢⱼ'β + bᵢ + εᵢⱼ,  bᵢ ~ N(0, σ²_b),  εᵢⱼ ~ N(0, σ²_e)
    ///
    /// After EM, γ = σ²_b / σ²_e is refined by maximizing the exact REML
    /// criterion using per-group Woodbury algebra. `reml_loglik` is the exact
    /// `-½[(N−p)ln(2π) + log|V| + log|X'V⁻¹X| + (y−Xβ)'V⁻¹(y−Xβ)]`.
    pub fn fit_random_intercept(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
    ) -> Result<MixedLinearResult> {
        let n = y.len();
        if n == 0 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        if groups.len() != n {
            return Err(InferustError::DimensionMismatch {
                x_rows: groups.len(),
                y_len: n,
            });
        }

        let k = if x.is_empty() { 1 } else { x[0].len() + 1 };

        // Build design matrix (intercept prepended)
        let mut x_mat = DMatrix::zeros(n, k);
        for (i, row) in x.iter().enumerate() {
            x_mat[(i, 0)] = 1.0;
            for (j, &v) in row.iter().enumerate() {
                x_mat[(i, j + 1)] = v;
            }
        }
        let y_vec = DVector::from_vec(y.to_vec());

        // Unique groups and per-group indices
        let mut group_ids: Vec<usize> = groups.to_vec();
        group_ids.sort_unstable();
        group_ids.dedup();
        let q = group_ids.len();

        let group_indices: Vec<Vec<usize>> = group_ids
            .iter()
            .map(|&gid| {
                groups
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &g)| if g == gid { Some(i) } else { None })
                    .collect()
            })
            .collect();

        // Initial variance components from OLS residuals
        let xt = x_mat.transpose();
        let xtwx = &xt * &x_mat;
        let beta_ols = xtwx
            .clone()
            .lu()
            .solve(&(&xt * &y_vec))
            .ok_or(InferustError::SingularMatrix)?;
        let resid_ols = &y_vec - &x_mat * &beta_ols;
        let var_total = resid_ols.iter().map(|r| r * r).sum::<f64>() / (n as f64 - k as f64);
        let mut sigma2_e = var_total * 0.5;
        let mut sigma2_b = var_total * 0.5;
        let mut beta = beta_ols;

        let mut iterations = 0;

        for _iter in 0..self.max_iter {
            iterations += 1;

            // E-step: compute EBLUP b̂ᵢ and posterior variance for each group
            let mut b_hat = vec![0.0_f64; q];
            let mut var_b_post = vec![0.0_f64; q]; // posterior var of bᵢ
            for (gi, idx) in group_indices.iter().enumerate() {
                let n_i = idx.len() as f64;
                // Shrinkage factor λᵢ = σ²_b / (σ²_b + σ²_e/n_i)
                let lambda = sigma2_b / (sigma2_b + sigma2_e / n_i);
                let resid_i: f64 = idx
                    .iter()
                    .map(|&j| y[j] - (x_mat.row(j) * &beta)[(0, 0)])
                    .sum::<f64>()
                    / n_i;
                b_hat[gi] = lambda * resid_i;
                // Posterior variance of bᵢ given y
                var_b_post[gi] = sigma2_b * (1.0 - lambda);
            }

            // M-step: update β via GLS with current Σ = σ²_b ZZ' + σ²_e I
            // Use the equivalence: β_GLS = (X' V⁻¹ X)⁻¹ X' V⁻¹ y
            // V⁻¹ is block-diagonal; for group i: V_i = σ²_e I_n_i + σ²_b 11'
            // V_i⁻¹ = (1/σ²_e)[I - σ²_b/(σ²_e + n_i σ²_b) 11']
            let mut xvx = DMatrix::zeros(k, k);
            let mut xvy = DVector::zeros(k);
            for idx in &group_indices {
                let n_i = idx.len() as f64;
                let c = sigma2_b / (sigma2_e + n_i * sigma2_b);
                // X_i' V_i⁻¹ X_i = (1/σ²_e)(X_i'X_i - c X_i'11'X_i)
                let (xtx_i, xt_ones_i, xt_y_i, y_sum) = group_moments(&x_mat, y, idx, k);
                xvx += (&xtx_i - c * &xt_ones_i * xt_ones_i.transpose()) / sigma2_e;
                xvy += (xt_y_i - c * &xt_ones_i * y_sum) / sigma2_e;
            }
            let new_beta = xvx
                .clone()
                .lu()
                .solve(&xvy)
                .ok_or(InferustError::SingularMatrix)?;

            // M-step: update variance components
            let mut sse = 0.0_f64;
            let mut trace_h_e = 0.0_f64; // tr(P_e * V_e) term for σ²_e
            let mut ssb = 0.0_f64;
            let mut trace_h_b = 0.0_f64; // shrinkage correction for σ²_b
            for (gi, idx) in group_indices.iter().enumerate() {
                let n_i = idx.len() as f64;
                for &j in idx {
                    let fitted_j = (x_mat.row(j) * &new_beta)[(0, 0)] + b_hat[gi];
                    sse += (y[j] - fitted_j).powi(2);
                }
                // EM correction: σ²_e contribution from posterior uncertainty of bᵢ
                trace_h_e += var_b_post[gi] * n_i;
                ssb += b_hat[gi].powi(2) + var_b_post[gi];
                trace_h_b += var_b_post[gi] / sigma2_b.max(1e-15);
            }
            let new_sigma2_e = (sse + trace_h_e) / (n as f64);
            let new_sigma2_b = ssb / (q as f64);

            let delta_beta = (&new_beta - &beta).norm();
            let delta_e = (new_sigma2_e - sigma2_e).abs();
            let delta_b = (new_sigma2_b - sigma2_b).abs();
            beta = new_beta;
            sigma2_e = new_sigma2_e.max(1e-10);
            sigma2_b = new_sigma2_b.max(0.0);

            let _ = (trace_h_b, delta_beta);
            if delta_e < self.tolerance && delta_b < self.tolerance {
                break;
            }
        }

        // Final EBLUP random intercepts
        let mut random_intercepts: BTreeMap<usize, f64> = BTreeMap::new();
        for (gi, &gid) in group_ids.iter().enumerate() {
            let idx = &group_indices[gi];
            let n_i = idx.len() as f64;
            let lambda = sigma2_b / (sigma2_b + sigma2_e / n_i);
            let resid_i: f64 = idx
                .iter()
                .map(|&j| y[j] - (x_mat.row(j) * &beta)[(0, 0)])
                .sum::<f64>()
                / n_i;
            random_intercepts.insert(gid, lambda * resid_i);
        }

        // Profile REML polish on γ = σ²_b / σ²_e (exact random-intercept REML).
        let (sigma2_e, sigma2_b, beta) =
            profile_reml_random_intercept(&x_mat, y, &group_indices, k, sigma2_e, sigma2_b)?;

        // Refresh EBLUPs at polished variance components.
        random_intercepts.clear();
        for (gi, &gid) in group_ids.iter().enumerate() {
            let idx = &group_indices[gi];
            let n_i = idx.len() as f64;
            let lambda = sigma2_b / (sigma2_b + sigma2_e / n_i.max(1e-15));
            let resid_i: f64 = idx
                .iter()
                .map(|&j| y[j] - (x_mat.row(j) * &beta)[(0, 0)])
                .sum::<f64>()
                / n_i;
            random_intercepts.insert(gid, lambda * resid_i);
        }

        // Fitted values and residuals
        let fitted_values: Vec<f64> = (0..n)
            .map(|i| {
                let gi = group_ids.iter().position(|&gid| gid == groups[i]).unwrap();
                (x_mat.row(i) * &beta)[(0, 0)] + random_intercepts[&group_ids[gi]]
            })
            .collect();
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted_values.iter())
            .map(|(yi, fi)| yi - fi)
            .collect();

        // Fixed-effect standard errors from GLS information matrix
        let (xvx, _) = accumulate_gls(&x_mat, y, &group_indices, k, sigma2_e, sigma2_b);
        let cov_beta = xvx.try_inverse().ok_or(InferustError::SingularMatrix)?;
        let std_errors: Vec<f64> = (0..k).map(|j| cov_beta[(j, j)].max(0.0).sqrt()).collect();

        let df = (n as f64) - (k as f64) - (q as f64);
        let t_dist = StudentsT::new(0.0, 1.0, df.max(1.0)).ok();
        let coefficients: Vec<f64> = beta.iter().cloned().collect();
        let t_statistics: Vec<f64> = coefficients
            .iter()
            .zip(std_errors.iter())
            .map(|(&c, &se)| if se > 0.0 { c / se } else { f64::NAN })
            .collect();
        let p_values: Vec<f64> = t_statistics
            .iter()
            .map(|&t| match &t_dist {
                Some(d) => 2.0 * d.cdf(-t.abs()),
                None => f64::NAN,
            })
            .collect();

        let icc = if sigma2_b + sigma2_e > 0.0 {
            sigma2_b / (sigma2_b + sigma2_e)
        } else {
            0.0
        };

        let reml_loglik = exact_reml_loglik(&x_mat, y, &group_indices, &beta, sigma2_e, sigma2_b)?;

        let mut feature_names = vec!["const".to_string()];
        feature_names.extend(self.feature_names.iter().cloned());

        Ok(MixedLinearResult {
            coefficients,
            std_errors,
            t_statistics,
            p_values,
            feature_names,
            random_intercepts,
            random_slopes: BTreeMap::new(),
            fitted_values,
            residuals,
            variance_components: VarianceComponents {
                var_random: sigma2_b,
                var_residual: sigma2_e,
                var_slope: None,
                icc,
            },
            group_count: q,
            iterations,
            reml_loglik,
        })
    }

    /// Fit a random-intercept + random-slope model on one covariate column.
    ///
    /// Model: `yᵢⱼ = xᵢⱼ'β + bᵢ + uᵢ · xᵢⱼₛ + εᵢⱼ` with independent
    /// `bᵢ ~ N(0, σ²_b)`, `uᵢ ~ N(0, σ²_u)`, `εᵢⱼ ~ N(0, σ²_e)`.
    pub fn fit_random_intercept_slope(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
        slope_col: usize,
    ) -> Result<MixedLinearResult> {
        let n = y.len();
        if n == 0 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        if !x.is_empty() && slope_col >= x[0].len() {
            return Err(InferustError::InvalidInput(format!(
                "slope_col {slope_col} out of range for {} predictors",
                x[0].len()
            )));
        }

        let k = if x.is_empty() { 1 } else { x[0].len() + 1 };
        let mut x_mat = DMatrix::zeros(n, k);
        for (i, row) in x.iter().enumerate() {
            x_mat[(i, 0)] = 1.0;
            for (j, &v) in row.iter().enumerate() {
                x_mat[(i, j + 1)] = v;
            }
        }
        let z_slope: Vec<f64> = if x.is_empty() {
            vec![0.0; n]
        } else {
            x.iter().map(|row| row[slope_col]).collect()
        };
        let y_vec = DVector::from_vec(y.to_vec());

        let mut group_ids: Vec<usize> = groups.to_vec();
        group_ids.sort_unstable();
        group_ids.dedup();
        let q = group_ids.len();
        let group_indices: Vec<Vec<usize>> = group_ids
            .iter()
            .map(|&gid| {
                groups
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &g)| if g == gid { Some(i) } else { None })
                    .collect()
            })
            .collect();

        let xt = x_mat.transpose();
        let beta_ols = (&xt * &x_mat)
            .lu()
            .solve(&(&xt * &y_vec))
            .ok_or(InferustError::SingularMatrix)?;
        let resid_ols = &y_vec - &x_mat * &beta_ols;
        let var_total = resid_ols.iter().map(|r| r * r).sum::<f64>() / (n as f64 - k as f64);
        let mut sigma2_e = var_total * 0.4;
        let mut sigma2_b = var_total * 0.3;
        let mut sigma2_u = var_total * 0.3;
        let mut beta = beta_ols;
        let mut iterations = 0;

        for _iter in 0..self.max_iter {
            iterations += 1;
            let mut b_hat = vec![0.0_f64; q];
            let mut u_hat = vec![0.0_f64; q];
            let mut var_b_post = vec![0.0_f64; q];
            let mut var_u_post = vec![0.0_f64; q];

            for (gi, idx) in group_indices.iter().enumerate() {
                let n_i = idx.len() as f64;
                let mean_z: f64 = idx.iter().map(|&j| z_slope[j]).sum::<f64>() / n_i;
                let var_z: f64 = idx
                    .iter()
                    .map(|&j| (z_slope[j] - mean_z).powi(2))
                    .sum::<f64>()
                    / n_i.max(1.0);
                let lambda_b = sigma2_b / (sigma2_b + sigma2_e / n_i);
                let lambda_u = sigma2_u / (sigma2_u + sigma2_e / var_z.max(1e-6));
                let resid_i: f64 = idx
                    .iter()
                    .map(|&j| y[j] - (x_mat.row(j) * &beta)[(0, 0)])
                    .sum::<f64>()
                    / n_i;
                let resid_slope: f64 = idx
                    .iter()
                    .map(|&j| {
                        (y[j] - (x_mat.row(j) * &beta)[(0, 0)] - lambda_b * resid_i) * z_slope[j]
                    })
                    .sum::<f64>()
                    / (idx.iter().map(|&j| z_slope[j].powi(2)).sum::<f64>() + 1e-6);
                b_hat[gi] = lambda_b * resid_i;
                u_hat[gi] = lambda_u * resid_slope;
                var_b_post[gi] = sigma2_b * (1.0 - lambda_b);
                var_u_post[gi] = sigma2_u * (1.0 - lambda_u);
            }

            let mut xvx = DMatrix::zeros(k, k);
            let mut xvy = DVector::zeros(k);
            for idx in &group_indices {
                let n_i = idx.len() as f64;
                let c = sigma2_b / (sigma2_e + n_i * sigma2_b);
                let (xtx_i, xt_ones_i, xt_y_i, y_sum) = group_moments(&x_mat, y, idx, k);
                xvx += (&xtx_i - c * &xt_ones_i * xt_ones_i.transpose()) / sigma2_e;
                xvy += (xt_y_i - c * &xt_ones_i * y_sum) / sigma2_e;
            }
            beta = xvx
                .clone()
                .lu()
                .solve(&xvy)
                .ok_or(InferustError::SingularMatrix)?;

            let mut sse = 0.0_f64;
            let mut trace_h_e = 0.0_f64;
            let mut ssb = 0.0_f64;
            let mut ssu = 0.0_f64;
            for (gi, idx) in group_indices.iter().enumerate() {
                for &j in idx {
                    let fitted_j =
                        (x_mat.row(j) * &beta)[(0, 0)] + b_hat[gi] + u_hat[gi] * z_slope[j];
                    sse += (y[j] - fitted_j).powi(2);
                }
                trace_h_e += (var_b_post[gi] + var_u_post[gi]) * idx.len() as f64;
                ssb += b_hat[gi].powi(2) + var_b_post[gi];
                ssu += u_hat[gi].powi(2) + var_u_post[gi];
            }
            let new_sigma2_e = (sse + trace_h_e) / (n as f64);
            let new_sigma2_b = ssb / (q as f64);
            let new_sigma2_u = ssu / (q as f64);
            let delta = (new_sigma2_e - sigma2_e).abs()
                + (new_sigma2_b - sigma2_b).abs()
                + (new_sigma2_u - sigma2_u).abs();
            sigma2_e = new_sigma2_e.max(1e-10);
            sigma2_b = new_sigma2_b.max(0.0);
            sigma2_u = new_sigma2_u.max(0.0);
            if delta < self.tolerance {
                break;
            }
        }

        let mut random_intercepts = BTreeMap::new();
        let mut random_slopes = BTreeMap::new();
        for (gi, &gid) in group_ids.iter().enumerate() {
            let idx = &group_indices[gi];
            let n_i = idx.len() as f64;
            let lambda_b = sigma2_b / (sigma2_b + sigma2_e / n_i);
            let mean_z: f64 = idx.iter().map(|&j| z_slope[j]).sum::<f64>() / n_i;
            let var_z: f64 = idx
                .iter()
                .map(|&j| (z_slope[j] - mean_z).powi(2))
                .sum::<f64>()
                / n_i.max(1.0);
            let lambda_u = sigma2_u / (sigma2_u + sigma2_e / var_z.max(1e-6));
            let resid_i: f64 = idx
                .iter()
                .map(|&j| y[j] - (x_mat.row(j) * &beta)[(0, 0)])
                .sum::<f64>()
                / n_i;
            let resid_slope: f64 = idx
                .iter()
                .map(|&j| (y[j] - (x_mat.row(j) * &beta)[(0, 0)] - lambda_b * resid_i) * z_slope[j])
                .sum::<f64>()
                / (idx.iter().map(|&j| z_slope[j].powi(2)).sum::<f64>() + 1e-6);
            random_intercepts.insert(gid, lambda_b * resid_i);
            random_slopes.insert(gid, lambda_u * resid_slope);
        }

        let fitted_values: Vec<f64> = (0..n)
            .map(|i| {
                let gi = group_ids.iter().position(|&gid| gid == groups[i]).unwrap();
                (x_mat.row(i) * &beta)[(0, 0)]
                    + random_intercepts[&group_ids[gi]]
                    + random_slopes[&group_ids[gi]] * z_slope[i]
            })
            .collect();
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted_values.iter())
            .map(|(yi, fi)| yi - fi)
            .collect();

        let mut xvx = DMatrix::zeros(k, k);
        for idx in &group_indices {
            let n_i = idx.len() as f64;
            let c = sigma2_b / (sigma2_e + n_i * sigma2_b);
            let x_i: DMatrix<f64> = DMatrix::from_rows(
                &idx.iter()
                    .map(|&j| x_mat.row(j).clone_owned())
                    .collect::<Vec<_>>(),
            );
            let xt_i = x_i.transpose();
            let ones = DVector::from_element(idx.len(), 1.0_f64);
            let xt_ones = &xt_i * &ones;
            xvx += (&xt_i * &x_i - c * &xt_ones * xt_ones.transpose()) / sigma2_e;
        }
        let cov_beta = xvx.try_inverse().ok_or(InferustError::SingularMatrix)?;
        let std_errors: Vec<f64> = (0..k).map(|j| cov_beta[(j, j)].max(0.0).sqrt()).collect();
        let df = (n as f64) - (k as f64) - 2.0 * (q as f64);
        let t_dist = StudentsT::new(0.0, 1.0, df.max(1.0)).ok();
        let coefficients: Vec<f64> = beta.iter().cloned().collect();
        let t_statistics: Vec<f64> = coefficients
            .iter()
            .zip(std_errors.iter())
            .map(|(&c, &se)| if se > 0.0 { c / se } else { f64::NAN })
            .collect();
        let p_values: Vec<f64> = t_statistics
            .iter()
            .map(|&t| match &t_dist {
                Some(d) => 2.0 * d.cdf(-t.abs()),
                None => f64::NAN,
            })
            .collect();
        let icc = if sigma2_b + sigma2_e > 0.0 {
            sigma2_b / (sigma2_b + sigma2_e)
        } else {
            0.0
        };
        let reml_loglik = -0.5
            * (residuals.iter().map(|r| r * r).sum::<f64>() / sigma2_e
                + (n as f64) * sigma2_e.ln()
                + (q as f64) * (sigma2_b + sigma2_u).ln());

        let mut feature_names = vec!["const".to_string()];
        feature_names.extend(self.feature_names.iter().cloned());

        Ok(MixedLinearResult {
            coefficients,
            std_errors,
            t_statistics,
            p_values,
            feature_names,
            random_intercepts,
            random_slopes,
            fitted_values,
            residuals,
            variance_components: VarianceComponents {
                var_random: sigma2_b,
                var_residual: sigma2_e,
                var_slope: Some(sigma2_u),
                icc,
            },
            group_count: q,
            iterations,
            reml_loglik,
        })
    }
}

/// Accumulate GLS cross-products X'V⁻¹X and X'V⁻¹y for a random-intercept model
/// using the Woodbury form of each group's Vᵢ = σ²_e I + σ²_b 11'.
/// Accumulates `X_i'X_i`, `X_i'1`, `X_i'y` and `sum(y_i)` for one group's
/// rows directly from `x_mat`, without allocating a temporary submatrix
/// (`DMatrix::from_rows` + per-row `clone_owned`) the way the EM and REML
/// loops here used to do on every iteration/evaluation for every group.
fn group_moments(
    x_mat: &DMatrix<f64>,
    y: &[f64],
    idx: &[usize],
    k: usize,
) -> (DMatrix<f64>, DVector<f64>, DVector<f64>, f64) {
    let mut xtx_i = DMatrix::zeros(k, k);
    let mut xt_ones_i = DVector::zeros(k);
    let mut xt_y_i = DVector::zeros(k);
    let mut y_sum = 0.0_f64;
    for &j in idx {
        let row = x_mat.row(j);
        let yj = y[j];
        y_sum += yj;
        for a in 0..k {
            let ra = row[a];
            xt_ones_i[a] += ra;
            xt_y_i[a] += ra * yj;
            for b in 0..k {
                xtx_i[(a, b)] += ra * row[b];
            }
        }
    }
    (xtx_i, xt_ones_i, xt_y_i, y_sum)
}

fn accumulate_gls(
    x_mat: &DMatrix<f64>,
    y: &[f64],
    group_indices: &[Vec<usize>],
    k: usize,
    sigma2_e: f64,
    sigma2_b: f64,
) -> (DMatrix<f64>, DVector<f64>) {
    let mut xvx = DMatrix::zeros(k, k);
    let mut xvy = DVector::zeros(k);
    for idx in group_indices {
        let n_i = idx.len() as f64;
        let c = sigma2_b / (sigma2_e + n_i * sigma2_b);
        let (xtx_i, xt_ones_i, xt_y_i, y_sum) = group_moments(x_mat, y, idx, k);
        xvx += (&xtx_i - c * &xt_ones_i * xt_ones_i.transpose()) / sigma2_e;
        xvy += (xt_y_i - c * &xt_ones_i * y_sum) / sigma2_e;
    }
    (xvx, xvy)
}

/// Exact random-intercept REML log-likelihood:
/// `-½[(N−p)ln(2π) + log|V| + log|X'V⁻¹X| + (y−Xβ)'V⁻¹(y−Xβ)]`.
fn exact_reml_loglik(
    x_mat: &DMatrix<f64>,
    y: &[f64],
    group_indices: &[Vec<usize>],
    beta: &DVector<f64>,
    sigma2_e: f64,
    sigma2_b: f64,
) -> Result<f64> {
    let n = y.len();
    let k = beta.len();
    let mut log_det_v = 0.0_f64;
    let mut xvx = DMatrix::zeros(k, k);
    let mut quad = 0.0_f64;
    for idx in group_indices {
        let n_i = idx.len() as f64;
        let c = sigma2_b / (sigma2_e + n_i * sigma2_b);
        log_det_v += (n_i - 1.0) * sigma2_e.ln() + (sigma2_e + n_i * sigma2_b).ln();
        let (xtx_i, xt_ones_i, _, _) = group_moments(x_mat, y, idx, k);
        xvx += (&xtx_i - c * &xt_ones_i * xt_ones_i.transpose()) / sigma2_e;
        let mut r_sum = 0.0_f64;
        let mut r_sq = 0.0_f64;
        for &j in idx {
            let rj = y[j] - (x_mat.row(j) * beta)[(0, 0)];
            r_sum += rj;
            r_sq += rj * rj;
        }
        quad += (r_sq - c * r_sum * r_sum) / sigma2_e;
    }
    let log_det_xvx = xvx
        .cholesky()
        .ok_or(InferustError::SingularMatrix)?
        .ln_determinant();
    if !log_det_xvx.is_finite() {
        return Err(InferustError::SingularMatrix);
    }
    Ok(
        -0.5 * ((n - k) as f64 * (2.0 * std::f64::consts::PI).ln()
            + log_det_v
            + log_det_xvx
            + quad),
    )
}

/// Profile REML over γ = σ²_b / σ²_e for a random-intercept model.
///
/// Starts from the EM estimates and searches a log-spaced grid around them,
/// refining with a local ternary search. Returns polished `(σ²_e, σ²_b, β)`.
fn profile_reml_random_intercept(
    x_mat: &DMatrix<f64>,
    y: &[f64],
    group_indices: &[Vec<usize>],
    k: usize,
    sigma2_e0: f64,
    sigma2_b0: f64,
) -> Result<(f64, f64, DVector<f64>)> {
    let n = y.len();
    let gamma0 = if sigma2_e0 > 0.0 {
        (sigma2_b0 / sigma2_e0).max(0.0)
    } else {
        0.0
    };

    let eval = |gamma: f64| -> Result<(f64, f64, f64, DVector<f64>)> {
        // Work with V_* = I + γ 11' so σ²_e profiles out.
        let mut xvx = DMatrix::zeros(k, k);
        let mut xvy = DVector::zeros(k);
        for idx in group_indices {
            let n_i = idx.len() as f64;
            let c = gamma / (1.0 + n_i * gamma);
            let (xtx_i, xt_ones_i, xt_y_i, y_sum) = group_moments(x_mat, y, idx, k);
            xvx += &xtx_i - c * &xt_ones_i * xt_ones_i.transpose();
            xvy += xt_y_i - c * &xt_ones_i * y_sum;
        }
        let beta = xvx
            .clone()
            .lu()
            .solve(&xvy)
            .ok_or(InferustError::SingularMatrix)?;
        let mut quad_star = 0.0_f64;
        for idx in group_indices {
            let n_i = idx.len() as f64;
            let c = gamma / (1.0 + n_i * gamma);
            let mut r_sum = 0.0_f64;
            let mut r_sq = 0.0_f64;
            for &j in idx {
                let rj = y[j] - (x_mat.row(j) * &beta)[(0, 0)];
                r_sum += rj;
                r_sq += rj * rj;
            }
            quad_star += r_sq - c * r_sum * r_sum;
        }
        let df = (n - k) as f64;
        let sigma2_e = (quad_star / df).max(1e-12);
        let sigma2_b = (gamma * sigma2_e).max(0.0);
        // Exact REML with these components.
        let ll = exact_reml_loglik(x_mat, y, group_indices, &beta, sigma2_e, sigma2_b)?;
        Ok((ll, sigma2_e, sigma2_b, beta))
    };

    let mut best = eval(gamma0)?;
    // Coarse log-grid covering near-zero through large γ.
    let mut gammas: Vec<f64> = vec![0.0];
    let mut g = 1e-12_f64;
    while g <= 1e3 {
        gammas.push(g);
        g *= 1.5;
    }
    if gamma0 > 0.0 {
        gammas.push(gamma0);
    }
    for &g in &gammas {
        if let Ok(cand) = eval(g) {
            if cand.0 > best.0 {
                best = cand;
            }
        }
    }

    // Local ternary refinement around the best γ (on log scale if > 0).
    let best_gamma = if best.1 > 0.0 { best.2 / best.1 } else { 0.0 };
    if best_gamma > 0.0 {
        let mut lo = (best_gamma / 4.0).max(1e-15);
        let mut hi = best_gamma * 4.0;
        for _ in 0..40 {
            let m1 = lo * (hi / lo).powf(1.0 / 3.0);
            let m2 = lo * (hi / lo).powf(2.0 / 3.0);
            let c1 = eval(m1)?;
            let c2 = eval(m2)?;
            if c1.0 > c2.0 {
                hi = m2;
                if c1.0 > best.0 {
                    best = c1;
                }
            } else {
                lo = m1;
                if c2.0 > best.0 {
                    best = c2;
                }
            }
        }
    } else {
        // Confirm boundary γ = 0 is best vs tiny γ.
        if let Ok(cand) = eval(0.0) {
            if cand.0 >= best.0 {
                best = cand;
            }
        }
    }

    Ok((best.1, best.2, best.3))
}

/// Generalized linear mixed model (GLMM) family for the random-intercept PQL
/// fit below. `statsmodels` has no GLMM at all (an open feature request);
/// the `glmm` Rust crate has one, so this closes that specific competitive
/// gap rather than being plain GLM/LMM parity work.
#[derive(Debug, Clone, Copy, PartialEq)]
enum GlmmFamily {
    /// Canonical logit link: `mu = 1/(1+exp(-eta))`, `V(mu) = mu(1-mu)`.
    Binomial,
    /// Canonical log link: `mu = exp(eta)`, `V(mu) = mu`.
    Poisson,
    /// Log link (non-canonical; the canonical link for Gamma is the
    /// reciprocal, but log keeps `mu` positive everywhere and matches
    /// `glm::Gamma`'s default link), `mu = exp(eta)`, `V(mu) = mu^2`.
    Gamma,
    /// Log link, NB2 variance `V(mu) = mu + alpha*mu^2` (matching
    /// `glm::NegativeBinomial`'s default parametrization). `alpha` is held
    /// fixed for one PQL fit; [`GlmmNegativeBinomial`] re-estimates it by
    /// alternating with the PQL fit, the same scheme the non-mixed
    /// [`crate::discrete::NegativeBinomial`] uses for its own alpha.
    NegativeBinomial { alpha: f64 },
}

impl GlmmFamily {
    /// Returns `(mu, dmu/deta)` at the given linear predictor.
    fn mu_and_dmu_deta(&self, eta: f64) -> (f64, f64) {
        match self {
            GlmmFamily::Binomial => {
                let mu = 1.0 / (1.0 + (-eta).clamp(-700.0, 700.0).exp());
                let mu = mu.clamp(1e-10, 1.0 - 1e-10);
                (mu, mu * (1.0 - mu))
            }
            GlmmFamily::Poisson | GlmmFamily::Gamma | GlmmFamily::NegativeBinomial { .. } => {
                let mu = eta.clamp(-700.0, 700.0).exp().max(1e-10);
                (mu, mu)
            }
        }
    }

    /// GLM variance function `V(mu)` (dispersion is treated as 1, as for
    /// the other canonical-dispersion-free families already fit here,
    /// except NegativeBinomial, whose overdispersion is captured by `alpha`
    /// directly in `V(mu)` rather than by a separate dispersion parameter).
    fn variance(&self, mu: f64) -> f64 {
        match self {
            GlmmFamily::Binomial => mu * (1.0 - mu),
            GlmmFamily::Poisson => mu,
            GlmmFamily::Gamma => mu * mu,
            GlmmFamily::NegativeBinomial { alpha } => mu + alpha * mu * mu,
        }
    }

    /// Returns `(mu, dmu/deta, IRLS weight)` where the weight is the
    /// standard GLM working weight `(dmu/deta)^2 / V(mu)`. For Binomial and
    /// Poisson's canonical links this weight equals `dmu/deta` exactly (a
    /// general identity for canonical links), so this is a pure
    /// generalization, not a behavior change, for those two families; it's
    /// needed to get the working-response correction term right for
    /// Gamma's non-canonical log link, where the two differ.
    fn mu_and_weight(&self, eta: f64) -> (f64, f64, f64) {
        let (mu, dmu_deta) = self.mu_and_dmu_deta(eta);
        let v = self.variance(mu).max(1e-12);
        let w = (dmu_deta * dmu_deta / v).max(1e-10);
        (mu, dmu_deta, w)
    }
}

/// Validates that every predictor value is finite, shared by both the
/// random-intercept-only and random-intercept-and-slope fits. Without this,
/// a NaN/Inf in `x` silently propagates into NaN coefficients instead of a
/// clear error.
fn validate_glmm_predictors(x: &[Vec<f64>]) -> Result<()> {
    for row in x {
        if let Some(value) = row.iter().find(|value| !value.is_finite()) {
            return Err(InferustError::InvalidInput(format!(
                "GLMM requires finite predictor values, got {value}"
            )));
        }
    }
    Ok(())
}

/// Validates the response vector against the family's support, shared by
/// both the random-intercept-only and random-intercept-and-slope fits.
fn validate_glmm_response(family: GlmmFamily, y: &[f64]) -> Result<()> {
    match family {
        GlmmFamily::Binomial => {
            if let Some(v) = y.iter().find(|v| !(**v == 0.0 || **v == 1.0)) {
                return Err(InferustError::InvalidInput(format!(
                    "GLMM binomial requires 0/1 responses, got {v}"
                )));
            }
        }
        GlmmFamily::Poisson => {
            if let Some(v) = y.iter().find(|v| **v < 0.0 || !v.is_finite()) {
                return Err(InferustError::InvalidInput(format!(
                    "GLMM Poisson requires finite, non-negative counts, got {v}"
                )));
            }
        }
        GlmmFamily::Gamma => {
            if let Some(v) = y.iter().find(|v| **v <= 0.0 || !v.is_finite()) {
                return Err(InferustError::InvalidInput(format!(
                    "GLMM Gamma requires finite, strictly positive responses, got {v}"
                )));
            }
        }
        GlmmFamily::NegativeBinomial { .. } => {
            if let Some(v) = y.iter().find(|v| **v < 0.0 || !v.is_finite()) {
                return Err(InferustError::InvalidInput(format!(
                    "GLMM NegativeBinomial requires finite, non-negative counts, got {v}"
                )));
            }
        }
    }
    Ok(())
}

/// Result of a [`GlmmBinomial`] or [`GlmmPoisson`] random-intercept PQL fit.
#[derive(Debug, Clone)]
pub struct GlmmResult {
    /// Fixed-effect coefficient estimates (intercept first).
    pub coefficients: Vec<f64>,
    /// Approximate standard errors (Breslow–Clayton PQL information matrix;
    /// like all PQL standard errors, these are known to be slightly
    /// anti-conservative versus exact Laplace/adaptive-quadrature GLMMs,
    /// which this crate does not implement).
    pub std_errors: Vec<f64>,
    pub z_statistics: Vec<f64>,
    pub p_values: Vec<f64>,
    pub feature_names: Vec<String>,
    /// Estimated random intercepts (EBLUP) per group, on the linear-predictor scale.
    pub random_intercepts: BTreeMap<usize, f64>,
    /// Fitted mean response (fixed + random effects, on the response scale).
    pub fitted_values: Vec<f64>,
    /// Random-intercept variance `σ²_b` on the linear-predictor scale.
    pub variance_random: f64,
    pub group_count: usize,
    /// Number of outer PQL iterations used.
    pub iterations: usize,
    /// NegativeBinomial's `alpha` dispersion parameter (`1.0`, a no-op
    /// placeholder, for every other family, whose dispersion this crate
    /// treats as fixed at 1).
    pub dispersion: f64,
}

/// Result of a [`GlmmBinomial`] or [`GlmmPoisson`] random-intercept +
/// random-slope PQL fit.
#[derive(Debug, Clone)]
pub struct GlmmSlopeResult {
    pub coefficients: Vec<f64>,
    pub std_errors: Vec<f64>,
    pub z_statistics: Vec<f64>,
    pub p_values: Vec<f64>,
    pub feature_names: Vec<String>,
    pub random_intercepts: BTreeMap<usize, f64>,
    pub random_slopes: BTreeMap<usize, f64>,
    pub fitted_values: Vec<f64>,
    pub variance_random: f64,
    pub variance_slope: f64,
    pub group_count: usize,
    pub iterations: usize,
    /// See [`GlmmResult::dispersion`].
    pub dispersion: f64,
}

/// Random-intercept + random-slope PQL fit (independent `b_i ~ N(0,σ²_b)`,
/// `u_i ~ N(0,σ²_u)`, one slope column `slope_col` of `x`), via the same
/// outer GLM-IRLS linearization as [`fit_glmm_random_intercept`]. Each
/// group's 2-dimensional random effect is solved by a per-group Woodbury
/// update on a 2×2 block instead of the scalar shrinkage used there.
#[allow(clippy::too_many_arguments)]
fn fit_glmm_random_intercept_slope(
    family: GlmmFamily,
    x: &[Vec<f64>],
    y: &[f64],
    groups: &[usize],
    slope_col: usize,
    feature_names: &[String],
    max_iter: usize,
) -> Result<GlmmSlopeResult> {
    let n = y.len();
    if n == 0 {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if x.len() != n || groups.len() != n {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: n,
        });
    }
    validate_glmm_predictors(x)?;
    if x.iter().any(|row| slope_col >= row.len()) {
        return Err(InferustError::InvalidInput(
            "slope_col out of range for x".into(),
        ));
    }
    validate_glmm_response(family, y)?;

    let k = if x.is_empty() { 1 } else { x[0].len() + 1 };
    let mut x_mat = DMatrix::zeros(n, k);
    for (i, row) in x.iter().enumerate() {
        x_mat[(i, 0)] = 1.0;
        for (j, &v) in row.iter().enumerate() {
            x_mat[(i, j + 1)] = v;
        }
    }
    let slope_values: Vec<f64> = x.iter().map(|row| row[slope_col]).collect();

    let mut group_ids: Vec<usize> = groups.to_vec();
    group_ids.sort_unstable();
    group_ids.dedup();
    let q = group_ids.len();
    let group_indices: Vec<Vec<usize>> = group_ids
        .iter()
        .map(|&gid| {
            groups
                .iter()
                .enumerate()
                .filter_map(|(i, &g)| if g == gid { Some(i) } else { None })
                .collect()
        })
        .collect();
    let group_of: Vec<usize> = groups
        .iter()
        .map(|gid| group_ids.iter().position(|g| g == gid).unwrap())
        .collect();

    let mut beta = DVector::zeros(k);
    let mut re_hat = vec![DVector::<f64>::zeros(2); q]; // (b_i, u_i) per group
    let mut sigma2_b = 1.0_f64;
    let mut sigma2_u = 1.0_f64;
    let mut iterations = 0;
    let mut final_w = vec![0.0_f64; n];

    let r_row = |j: usize| DVector::from_vec(vec![1.0, slope_values[j]]);

    for outer in 0..max_iter.max(1) {
        iterations = outer + 1;
        let eta: Vec<f64> = (0..n)
            .map(|i| {
                let gi = group_of[i];
                (x_mat.row(i) * &beta)[(0, 0)] + re_hat[gi][0] + re_hat[gi][1] * slope_values[i]
            })
            .collect();
        let mut w = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        for i in 0..n {
            let (mu_i, dmu_deta_i, w_i) = family.mu_and_weight(eta[i]);
            w[i] = w_i;
            z[i] = eta[i] + (y[i] - mu_i) / dmu_deta_i;
        }
        final_w = w.clone();

        let mut inner_beta = beta.clone();
        let mut inner_re = re_hat.clone();
        for _inner in 0..100 {
            let g_inv = DMatrix::from_diagonal(&DVector::from_vec(vec![
                1.0 / sigma2_b.max(1e-12),
                1.0 / sigma2_u.max(1e-12),
            ]));

            let mut new_re = vec![DVector::<f64>::zeros(2); q];
            let mut post_cov = vec![DMatrix::<f64>::zeros(2, 2); q];
            let mut xvx = DMatrix::zeros(k, k);
            let mut xvz = DVector::zeros(k);
            for (gi, idx) in group_indices.iter().enumerate() {
                let mut a_i = DMatrix::<f64>::zeros(2, 2);
                let mut b_i = DMatrix::<f64>::zeros(k, 2);
                let mut c_i = DVector::<f64>::zeros(2);
                let mut xtwx_i = DMatrix::<f64>::zeros(k, k);
                let mut xtwz_i = DVector::<f64>::zeros(k);
                for &j in idx {
                    let row = x_mat.row(j).transpose();
                    let r = r_row(j);
                    a_i += w[j] * &r * r.transpose();
                    b_i += w[j] * &row * r.transpose();
                    c_i += w[j] * z[j] * &r;
                    xtwx_i += w[j] * &row * row.transpose();
                    xtwz_i += w[j] * z[j] * &row;
                }
                let m_i = &g_inv + &a_i;
                let m_inv = m_i.try_inverse().ok_or(InferustError::SingularMatrix)?;

                new_re[gi] = &m_inv * &c_i;
                post_cov[gi] = m_inv.clone();

                xvx += &xtwx_i - &b_i * &m_inv * b_i.transpose();
                xvz += &xtwz_i - &b_i * &m_inv * &c_i;
            }
            let new_beta = xvx
                .clone()
                .lu()
                .solve(&xvz)
                .ok_or(InferustError::SingularMatrix)?;

            // Residualize the random-effect posterior means against the new
            // beta (the joint GLS solve above used raw `z`, not `z - Xβ`, so
            // the per-group means mix fixed and random signal: respin once
            // with the residual to separate them, matching the scalar EM's
            // `resid_i` step).
            for (gi, idx) in group_indices.iter().enumerate() {
                let mut a_i = DMatrix::<f64>::zeros(2, 2);
                let mut c_i = DVector::<f64>::zeros(2);
                for &j in idx {
                    let r = r_row(j);
                    let resid = z[j] - (x_mat.row(j) * &new_beta)[(0, 0)];
                    a_i += w[j] * &r * r.transpose();
                    c_i += w[j] * resid * &r;
                }
                let m_i = &g_inv + &a_i;
                let m_inv = m_i.try_inverse().ok_or(InferustError::SingularMatrix)?;
                new_re[gi] = &m_inv * &c_i;
                post_cov[gi] = m_inv;
            }

            let new_sigma2_b = ((0..q)
                .map(|gi| new_re[gi][0] * new_re[gi][0] + post_cov[gi][(0, 0)])
                .sum::<f64>()
                / q as f64)
                .max(1e-10);
            let new_sigma2_u = ((0..q)
                .map(|gi| new_re[gi][1] * new_re[gi][1] + post_cov[gi][(1, 1)])
                .sum::<f64>()
                / q as f64)
                .max(1e-10);

            let delta = (&new_beta - &inner_beta).norm()
                + (new_sigma2_b - sigma2_b).abs()
                + (new_sigma2_u - sigma2_u).abs()
                + (0..q)
                    .map(|gi| (&new_re[gi] - &inner_re[gi]).norm())
                    .sum::<f64>();
            inner_beta = new_beta;
            inner_re = new_re;
            sigma2_b = new_sigma2_b;
            sigma2_u = new_sigma2_u;
            if delta < 1e-9 {
                break;
            }
        }

        let delta_outer = (&inner_beta - &beta).norm()
            + (0..q)
                .map(|gi| (&inner_re[gi] - &re_hat[gi]).norm())
                .sum::<f64>();
        beta = inner_beta;
        re_hat = inner_re;
        if delta_outer < 1e-8 {
            break;
        }
    }

    // Final information matrix for fixed-effect SEs, mirroring the scalar
    // case's final Woodbury pass at the converged weights/variances.
    let g_inv = DMatrix::from_diagonal(&DVector::from_vec(vec![
        1.0 / sigma2_b.max(1e-12),
        1.0 / sigma2_u.max(1e-12),
    ]));
    let mut xvx = DMatrix::zeros(k, k);
    for idx in &group_indices {
        let mut a_i = DMatrix::<f64>::zeros(2, 2);
        let mut b_i = DMatrix::<f64>::zeros(k, 2);
        let mut xtwx_i = DMatrix::<f64>::zeros(k, k);
        for &j in idx {
            let row = x_mat.row(j).transpose();
            let r = r_row(j);
            a_i += final_w[j] * &r * r.transpose();
            b_i += final_w[j] * &row * r.transpose();
            xtwx_i += final_w[j] * &row * row.transpose();
        }
        let m_i = &g_inv + &a_i;
        let m_inv = m_i.try_inverse().ok_or(InferustError::SingularMatrix)?;
        xvx += &xtwx_i - &b_i * &m_inv * b_i.transpose();
    }
    let cov_beta = xvx.try_inverse().ok_or(InferustError::SingularMatrix)?;
    let std_errors: Vec<f64> = (0..k).map(|j| cov_beta[(j, j)].max(0.0).sqrt()).collect();
    let coefficients: Vec<f64> = beta.iter().cloned().collect();
    let z_statistics: Vec<f64> = coefficients
        .iter()
        .zip(std_errors.iter())
        .map(|(&c, &se)| if se > 0.0 { c / se } else { f64::NAN })
        .collect();
    let normal = statrs::distribution::Normal::new(0.0, 1.0)
        .map_err(|_| InferustError::InvalidInput("invalid normal distribution".into()))?;
    let p_values: Vec<f64> = z_statistics
        .iter()
        .map(|z| 2.0 * (1.0 - normal.cdf(z.abs())))
        .collect();

    let mut random_intercepts: BTreeMap<usize, f64> = BTreeMap::new();
    let mut random_slopes: BTreeMap<usize, f64> = BTreeMap::new();
    for (gi, &gid) in group_ids.iter().enumerate() {
        random_intercepts.insert(gid, re_hat[gi][0]);
        random_slopes.insert(gid, re_hat[gi][1]);
    }
    let fitted_values: Vec<f64> = (0..n)
        .map(|i| {
            let gi = group_of[i];
            let eta =
                (x_mat.row(i) * &beta)[(0, 0)] + re_hat[gi][0] + re_hat[gi][1] * slope_values[i];
            family.mu_and_weight(eta).0
        })
        .collect();

    let mut all_feature_names = vec!["const".to_string()];
    all_feature_names.extend(feature_names.iter().cloned());

    Ok(GlmmSlopeResult {
        coefficients,
        std_errors,
        z_statistics,
        p_values,
        feature_names: all_feature_names,
        random_intercepts,
        random_slopes,
        fitted_values,
        variance_random: sigma2_b,
        variance_slope: sigma2_u,
        group_count: q,
        iterations,
        dispersion: 1.0,
    })
}

fn fit_glmm_random_intercept(
    family: GlmmFamily,
    x: &[Vec<f64>],
    y: &[f64],
    groups: &[usize],
    feature_names: &[String],
    max_iter: usize,
) -> Result<GlmmResult> {
    let n = y.len();
    if n == 0 {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if x.len() != n || groups.len() != n {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: n,
        });
    }
    validate_glmm_predictors(x)?;
    validate_glmm_response(family, y)?;

    let k = if x.is_empty() { 1 } else { x[0].len() + 1 };
    let mut x_mat = DMatrix::zeros(n, k);
    for (i, row) in x.iter().enumerate() {
        x_mat[(i, 0)] = 1.0;
        for (j, &v) in row.iter().enumerate() {
            x_mat[(i, j + 1)] = v;
        }
    }

    let mut group_ids: Vec<usize> = groups.to_vec();
    group_ids.sort_unstable();
    group_ids.dedup();
    let q = group_ids.len();
    let group_indices: Vec<Vec<usize>> = group_ids
        .iter()
        .map(|&gid| {
            groups
                .iter()
                .enumerate()
                .filter_map(|(i, &g)| if g == gid { Some(i) } else { None })
                .collect()
        })
        .collect();
    let group_of: Vec<usize> = groups
        .iter()
        .map(|gid| group_ids.iter().position(|g| g == gid).unwrap())
        .collect();

    let mut beta = DVector::zeros(k);
    let mut b_hat = vec![0.0_f64; q];
    let mut sigma2_b = 1.0_f64;
    let mut iterations = 0;
    let mut final_w = vec![0.0_f64; n];

    for outer in 0..max_iter.max(1) {
        iterations = outer + 1;
        let eta: Vec<f64> = (0..n)
            .map(|i| (x_mat.row(i) * &beta)[(0, 0)] + b_hat[group_of[i]])
            .collect();
        let mut w = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];
        for i in 0..n {
            let (mu_i, dmu_deta_i, w_i) = family.mu_and_weight(eta[i]);
            w[i] = w_i;
            z[i] = eta[i] + (y[i] - mu_i) / dmu_deta_i;
        }
        final_w = w.clone();

        // Inner EM: weighted random-intercept LMM with known per-observation
        // precision `w[i]` (the GLM working weights), fixed-residual-variance
        // analog of `MixedLinearModel::fit_random_intercept`'s EM loop.
        let mut inner_beta = beta.clone();
        let mut inner_b = b_hat.clone();
        for _inner in 0..100 {
            let mut new_b = vec![0.0_f64; q];
            let mut var_b_post = vec![0.0_f64; q];
            for (gi, idx) in group_indices.iter().enumerate() {
                let w_sum: f64 = idx.iter().map(|&j| w[j]).sum();
                let resid_w_sum: f64 = idx
                    .iter()
                    .map(|&j| w[j] * (z[j] - (x_mat.row(j) * &inner_beta)[(0, 0)]))
                    .sum();
                let denom = 1.0 + sigma2_b * w_sum;
                new_b[gi] = sigma2_b * resid_w_sum / denom;
                var_b_post[gi] = sigma2_b / denom;
            }

            // Weighted GLS for beta given current b via per-group Woodbury:
            // V_i^-1 = diag(w_i) - sigma2_b * w_i w_i' / (1 + sigma2_b * sum(w_i))
            let mut xvx = DMatrix::zeros(k, k);
            let mut xvz = DVector::zeros(k);
            for idx in &group_indices {
                let w_sum: f64 = idx.iter().map(|&j| w[j]).sum();
                let c = sigma2_b / (1.0 + sigma2_b * w_sum);
                let mut xtwx_i = DMatrix::zeros(k, k);
                let mut xtw_ones_i = DVector::zeros(k);
                let mut xtwz_i = DVector::zeros(k);
                let mut wz_sum = 0.0_f64;
                for &j in idx {
                    let row = x_mat.row(j).transpose();
                    xtwx_i += w[j] * &row * row.transpose();
                    xtw_ones_i += w[j] * &row;
                    xtwz_i += w[j] * z[j] * &row;
                    wz_sum += w[j] * z[j];
                }
                xvx += &xtwx_i - c * &xtw_ones_i * xtw_ones_i.transpose();
                xvz += &xtwz_i - c * wz_sum * &xtw_ones_i;
            }
            let new_beta = xvx
                .clone()
                .lu()
                .solve(&xvz)
                .ok_or(InferustError::SingularMatrix)?;

            let new_sigma2_b = ((0..q)
                .map(|gi| new_b[gi] * new_b[gi] + var_b_post[gi])
                .sum::<f64>()
                / q as f64)
                .max(1e-10);

            let delta = (&new_beta - &inner_beta).norm()
                + (new_sigma2_b - sigma2_b).abs()
                + new_b
                    .iter()
                    .zip(inner_b.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            inner_beta = new_beta;
            inner_b = new_b;
            sigma2_b = new_sigma2_b;
            if delta < 1e-9 {
                break;
            }
        }

        let delta_outer = (&inner_beta - &beta).norm()
            + inner_b
                .iter()
                .zip(b_hat.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        beta = inner_beta;
        b_hat = inner_b;
        if delta_outer < 1e-8 {
            break;
        }
    }

    // Final weighted-GLS information matrix for fixed-effect standard errors,
    // at the converged working weights and variance component (the standard
    // Breslow–Clayton PQL approximation).
    let mut xvx = DMatrix::zeros(k, k);
    for idx in &group_indices {
        let w_sum: f64 = idx.iter().map(|&j| final_w[j]).sum();
        let c = sigma2_b / (1.0 + sigma2_b * w_sum);
        let mut xtwx_i = DMatrix::zeros(k, k);
        let mut xtw_ones_i = DVector::zeros(k);
        for &j in idx {
            let row = x_mat.row(j).transpose();
            xtwx_i += final_w[j] * &row * row.transpose();
            xtw_ones_i += final_w[j] * &row;
        }
        xvx += &xtwx_i - c * &xtw_ones_i * xtw_ones_i.transpose();
    }
    let cov_beta = xvx.try_inverse().ok_or(InferustError::SingularMatrix)?;
    let std_errors: Vec<f64> = (0..k).map(|j| cov_beta[(j, j)].max(0.0).sqrt()).collect();
    let coefficients: Vec<f64> = beta.iter().cloned().collect();
    let z_statistics: Vec<f64> = coefficients
        .iter()
        .zip(std_errors.iter())
        .map(|(&c, &se)| if se > 0.0 { c / se } else { f64::NAN })
        .collect();
    let normal = statrs::distribution::Normal::new(0.0, 1.0)
        .map_err(|_| InferustError::InvalidInput("invalid normal distribution".into()))?;
    let p_values: Vec<f64> = z_statistics
        .iter()
        .map(|z| 2.0 * (1.0 - normal.cdf(z.abs())))
        .collect();

    let mut random_intercepts: BTreeMap<usize, f64> = BTreeMap::new();
    for (gi, &gid) in group_ids.iter().enumerate() {
        random_intercepts.insert(gid, b_hat[gi]);
    }
    let fitted_values: Vec<f64> = (0..n)
        .map(|i| {
            let eta = (x_mat.row(i) * &beta)[(0, 0)] + b_hat[group_of[i]];
            family.mu_and_weight(eta).0
        })
        .collect();

    let mut all_feature_names = vec!["const".to_string()];
    all_feature_names.extend(feature_names.iter().cloned());

    Ok(GlmmResult {
        coefficients,
        std_errors,
        z_statistics,
        p_values,
        feature_names: all_feature_names,
        random_intercepts,
        fitted_values,
        variance_random: sigma2_b,
        group_count: q,
        iterations,
        dispersion: 1.0,
    })
}

/// Binomial (logistic) GLMM with a random intercept, fit via penalized
/// quasi-likelihood (PQL, Breslow & Clayton 1993): an inner weighted
/// random-intercept LMM is re-fit at each outer GLM-IRLS linearization of
/// `y` around the current fixed+random linear predictor, until both the
/// fixed effects and the random-intercept variance stop moving.
///
/// `statsmodels` has no GLMM; it offers `BinomialBayesMixedGLM`, a
/// variational-Bayes approximation with a different estimand, not a drop-in
/// comparison. This targets the same model class as R's `lme4::glmer` and
/// the `glmm` Rust crate's random-intercept binomial model.
#[derive(Debug, Clone)]
pub struct GlmmBinomial {
    max_iter: usize,
    feature_names: Vec<String>,
}

impl Default for GlmmBinomial {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmmBinomial {
    pub fn new() -> Self {
        Self {
            max_iter: 25,
            feature_names: Vec::new(),
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fit with a single random intercept per group. `y` must be 0/1.
    pub fn fit_random_intercept(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
    ) -> Result<GlmmResult> {
        fit_glmm_random_intercept(
            GlmmFamily::Binomial,
            x,
            y,
            groups,
            &self.feature_names,
            self.max_iter,
        )
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column, closing the gap against the `glmm` Rust
    /// crate's random-slope support (R's `lme4::glmer(y ~ x + (1 + x | group))`).
    pub fn fit_random_intercept_slope(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
        slope_col: usize,
    ) -> Result<GlmmSlopeResult> {
        fit_glmm_random_intercept_slope(
            GlmmFamily::Binomial,
            x,
            y,
            groups,
            slope_col,
            &self.feature_names,
            self.max_iter,
        )
    }
}

/// Poisson GLMM with a random intercept, fit via the same PQL scheme as
/// [`GlmmBinomial`]. See that type's docs for the method and its
/// statsmodels/`glmm`-crate comparison.
#[derive(Debug, Clone)]
pub struct GlmmPoisson {
    max_iter: usize,
    feature_names: Vec<String>,
}

impl Default for GlmmPoisson {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmmPoisson {
    pub fn new() -> Self {
        Self {
            max_iter: 25,
            feature_names: Vec::new(),
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fit with a single random intercept per group. `y` must be
    /// non-negative counts.
    pub fn fit_random_intercept(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
    ) -> Result<GlmmResult> {
        fit_glmm_random_intercept(
            GlmmFamily::Poisson,
            x,
            y,
            groups,
            &self.feature_names,
            self.max_iter,
        )
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    pub fn fit_random_intercept_slope(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
        slope_col: usize,
    ) -> Result<GlmmSlopeResult> {
        fit_glmm_random_intercept_slope(
            GlmmFamily::Poisson,
            x,
            y,
            groups,
            slope_col,
            &self.feature_names,
            self.max_iter,
        )
    }
}

/// Gamma GLMM (log link) with a random intercept, fit via the same PQL
/// scheme as [`GlmmBinomial`]. See that type's docs for the method and its
/// statsmodels/`glmm`-crate comparison; the `glmm` Rust crate covers Gamma
/// random-intercept and random-slope models too, so this closes that
/// remaining family gap.
#[derive(Debug, Clone)]
pub struct GlmmGamma {
    max_iter: usize,
    feature_names: Vec<String>,
}

impl Default for GlmmGamma {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmmGamma {
    pub fn new() -> Self {
        Self {
            max_iter: 25,
            feature_names: Vec::new(),
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fit with a single random intercept per group. `y` must be strictly
    /// positive.
    pub fn fit_random_intercept(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
    ) -> Result<GlmmResult> {
        fit_glmm_random_intercept(
            GlmmFamily::Gamma,
            x,
            y,
            groups,
            &self.feature_names,
            self.max_iter,
        )
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    pub fn fit_random_intercept_slope(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
        slope_col: usize,
    ) -> Result<GlmmSlopeResult> {
        fit_glmm_random_intercept_slope(
            GlmmFamily::Gamma,
            x,
            y,
            groups,
            slope_col,
            &self.feature_names,
            self.max_iter,
        )
    }
}

/// Method-of-moments re-estimate of NB2's `alpha` dispersion from a fit's
/// Pearson residuals, mirroring (in simplified, non-ML form) the alternating
/// scheme the non-mixed [`crate::discrete::NegativeBinomial`] uses for its
/// own alpha: `alpha = mean[(y - mu)^2 - mu] / mean[mu^2]`, clamped to stay
/// positive.
fn moment_alpha(y: &[f64], mu: &[f64]) -> f64 {
    let n = y.len().max(1) as f64;
    let numerator: f64 = y
        .iter()
        .zip(mu.iter())
        .map(|(yi, mui)| (yi - mui).powi(2) - mui)
        .sum::<f64>()
        / n;
    let denominator: f64 = mu.iter().map(|mui| mui * mui).sum::<f64>() / n;
    if denominator <= 1e-12 {
        1e-6
    } else {
        (numerator / denominator).max(1e-6)
    }
}

/// Negative binomial (NB2) GLMM with a random intercept, fit by alternating
/// PQL (fixed/random effects given `alpha`) with a method-of-moments update
/// of `alpha` given the current fit, matching `glmm::NegativeBinomial` /
/// (in spirit) `statsmodels`'s NB2 dispersion handling. `statsmodels` and
/// the `glmm` crate both lack a *mixed* negative-binomial model, so this
/// closes that gap rather than being parity work for an existing one.
#[derive(Debug, Clone)]
pub struct GlmmNegativeBinomial {
    max_iter: usize,
    alpha_iter: usize,
    feature_names: Vec<String>,
    alpha: Option<f64>,
}

impl Default for GlmmNegativeBinomial {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmmNegativeBinomial {
    pub fn new() -> Self {
        Self {
            max_iter: 25,
            alpha_iter: 8,
            feature_names: Vec::new(),
            alpha: None,
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Fix `alpha` instead of re-estimating it from the data.
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = Some(alpha);
        self
    }

    /// Fit with a single random intercept per group. `y` must be finite,
    /// non-negative counts.
    pub fn fit_random_intercept(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
    ) -> Result<GlmmResult> {
        if let Some(alpha) = self.alpha {
            let mut result = fit_glmm_random_intercept(
                GlmmFamily::NegativeBinomial { alpha },
                x,
                y,
                groups,
                &self.feature_names,
                self.max_iter,
            )?;
            result.dispersion = alpha;
            return Ok(result);
        }
        let mut alpha = 1.0_f64;
        let mut result = fit_glmm_random_intercept(
            GlmmFamily::NegativeBinomial { alpha },
            x,
            y,
            groups,
            &self.feature_names,
            self.max_iter,
        )?;
        for _ in 1..self.alpha_iter.max(1) {
            let new_alpha = moment_alpha(y, &result.fitted_values);
            if (new_alpha - alpha).abs() < 1e-6 * alpha.max(1.0) {
                alpha = new_alpha;
                break;
            }
            alpha = new_alpha;
            result = fit_glmm_random_intercept(
                GlmmFamily::NegativeBinomial { alpha },
                x,
                y,
                groups,
                &self.feature_names,
                self.max_iter,
            )?;
        }
        result.dispersion = alpha;
        Ok(result)
    }

    /// Fit with a random intercept and a random slope on `x`'s
    /// `slope_col`-th column. See [`GlmmBinomial::fit_random_intercept_slope`].
    pub fn fit_random_intercept_slope(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        groups: &[usize],
        slope_col: usize,
    ) -> Result<GlmmSlopeResult> {
        if let Some(alpha) = self.alpha {
            let mut result = fit_glmm_random_intercept_slope(
                GlmmFamily::NegativeBinomial { alpha },
                x,
                y,
                groups,
                slope_col,
                &self.feature_names,
                self.max_iter,
            )?;
            result.dispersion = alpha;
            return Ok(result);
        }
        let mut alpha = 1.0_f64;
        let mut result = fit_glmm_random_intercept_slope(
            GlmmFamily::NegativeBinomial { alpha },
            x,
            y,
            groups,
            slope_col,
            &self.feature_names,
            self.max_iter,
        )?;
        for _ in 1..self.alpha_iter.max(1) {
            let new_alpha = moment_alpha(y, &result.fitted_values);
            if (new_alpha - alpha).abs() < 1e-6 * alpha.max(1.0) {
                alpha = new_alpha;
                break;
            }
            alpha = new_alpha;
            result = fit_glmm_random_intercept_slope(
                GlmmFamily::NegativeBinomial { alpha },
                x,
                y,
                groups,
                slope_col,
                &self.feature_names,
                self.max_iter,
            )?;
        }
        result.dispersion = alpha;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::{GlmmBinomial, GlmmGamma, GlmmNegativeBinomial, GlmmPoisson, MixedLinearModel};

    /// Minimal deterministic xorshift64 PRNG, used only so the GLMM
    /// recovery tests below don't need a `rand` dependency.
    struct Xorshift64(u64);
    impl Xorshift64 {
        fn next_u01(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn standard_normal(&mut self) -> f64 {
            let u1 = self.next_u01().max(1e-12);
            let u2 = self.next_u01();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        /// Marsaglia-Tsang gamma sampler (shape >= 1, unit scale).
        fn gamma(&mut self, shape: f64) -> f64 {
            let d = shape - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();
            loop {
                let x = self.standard_normal();
                let v = (1.0 + c * x).powi(3);
                if v <= 0.0 {
                    continue;
                }
                let u = self.next_u01();
                if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                    return d * v;
                }
            }
        }
        fn poisson(&mut self, lambda: f64) -> u64 {
            let l = (-lambda).exp();
            let mut k = 0u64;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.next_u01();
                if p <= l {
                    return k - 1;
                }
            }
        }
    }

    #[test]
    fn estimates_random_intercepts() {
        let x = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![1.0],
            vec![2.0],
            vec![3.0],
        ];
        let y = vec![3.0, 5.0, 7.0, 6.0, 8.0, 10.0];
        let groups = vec![1, 1, 1, 2, 2, 2];
        let fit = MixedLinearModel::new()
            .fit_random_intercept(&x, &y, &groups)
            .unwrap();
        assert_eq!(fit.group_count, 2);
        assert!(fit.random_intercepts[&1] < fit.random_intercepts[&2]);
    }

    #[test]
    fn variance_components_nonnegative() {
        let x = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![1.5],
            vec![2.5],
            vec![3.5],
            vec![0.5],
            vec![1.5],
            vec![2.5],
        ];
        let y = vec![2.0, 4.0, 6.0, 3.0, 5.0, 7.0, 1.0, 3.0, 5.0];
        let groups = vec![1, 1, 1, 2, 2, 2, 3, 3, 3];
        let fit = MixedLinearModel::new()
            .fit_random_intercept(&x, &y, &groups)
            .unwrap();
        assert!(fit.variance_components.var_random >= 0.0);
        assert!(fit.variance_components.var_residual > 0.0);
        assert!((0.0..=1.0).contains(&fit.variance_components.icc));
    }

    #[test]
    fn std_errors_and_pvalues_finite() {
        let x = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![1.5],
            vec![2.5],
            vec![3.5],
        ];
        let y = vec![2.1, 4.0, 5.9, 3.0, 5.1, 7.0];
        let groups = vec![1, 1, 1, 2, 2, 2];
        let fit = MixedLinearModel::new()
            .fit_random_intercept(&x, &y, &groups)
            .unwrap();
        assert!(fit.std_errors.iter().all(|se| se.is_finite() && *se >= 0.0));
        assert!(fit
            .p_values
            .iter()
            .all(|p| p.is_finite() && *p >= 0.0 && *p <= 1.0));
    }

    #[test]
    fn random_slope_estimates_group_specific_slopes() {
        let x = vec![
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![1.0],
            vec![2.0],
            vec![3.0],
        ];
        let y = vec![2.0, 5.0, 8.0, 5.0, 8.0, 11.0];
        let groups = vec![1, 1, 1, 2, 2, 2];
        let fit = MixedLinearModel::new()
            .fit_random_intercept_slope(&x, &y, &groups, 0)
            .unwrap();
        assert_eq!(fit.group_count, 2);
        assert!(fit.variance_components.var_slope.is_some());
        assert!(fit.random_slopes.contains_key(&1));
        assert!(fit.random_slopes.contains_key(&2));
    }

    #[test]
    fn glmm_binomial_recovers_true_parameters() {
        // q=40 groups x n_i=25 obs; true intercept=0.3, slope=0.8, sigma_b=0.5
        // on the logit scale. No closed-form/statsmodels comparison exists
        // for GLMM (see module docs), so this checks PQL parameter recovery
        // against the simulation's ground truth instead.
        let mut rng = Xorshift64(0x5eed_1234_dead_beef);
        let q = 40;
        let n_i = 25;
        let true_beta0 = 0.3;
        let true_beta1 = 0.8;
        let true_sigma_b = 0.5;

        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for g in 0..q {
            let b_i = true_sigma_b * rng.standard_normal();
            for _ in 0..n_i {
                let xi = rng.standard_normal();
                let eta = true_beta0 + true_beta1 * xi + b_i;
                let mu = 1.0 / (1.0 + (-eta).exp());
                let yi = if rng.next_u01() < mu { 1.0 } else { 0.0 };
                x.push(vec![xi]);
                y.push(yi);
                groups.push(g);
            }
        }

        let fit = GlmmBinomial::new()
            .max_iter(25)
            .fit_random_intercept(&x, &y, &groups)
            .expect("GLMM binomial fit failed");

        assert_eq!(fit.group_count, q);
        assert!((fit.coefficients[0] - true_beta0).abs() < 0.2);
        assert!((fit.coefficients[1] - true_beta1).abs() < 0.2);
        assert!((fit.variance_random.sqrt() - true_sigma_b).abs() < 0.3);
        for se in &fit.std_errors {
            assert!(*se > 0.0 && se.is_finite());
        }
    }

    #[test]
    fn glmm_poisson_recovers_true_parameters() {
        let mut rng = Xorshift64(0x5eed_9876_cafe_babe);
        let q = 40;
        let n_i = 25;
        let true_beta0 = 0.5;
        let true_beta1 = 0.4;
        let true_sigma_b = 0.3;

        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for g in 0..q {
            let b_i = true_sigma_b * rng.standard_normal();
            for _ in 0..n_i {
                let xi = rng.standard_normal() * 0.5;
                let eta = true_beta0 + true_beta1 * xi + b_i;
                let mu = eta.exp();
                // Poisson draw via inverse-CDF (Knuth's method is overkill
                // at these small means; this direct CDF walk is adequate).
                let u = rng.next_u01();
                let mut cum = (-mu).exp();
                let mut k = 0.0_f64;
                let mut prob = cum;
                while cum < u && k < 200.0 {
                    k += 1.0;
                    prob *= mu / k;
                    cum += prob;
                }
                x.push(vec![xi]);
                y.push(k);
                groups.push(g);
            }
        }

        let fit = GlmmPoisson::new()
            .max_iter(25)
            .fit_random_intercept(&x, &y, &groups)
            .expect("GLMM Poisson fit failed");

        assert_eq!(fit.group_count, q);
        assert!((fit.coefficients[0] - true_beta0).abs() < 0.2);
        assert!((fit.coefficients[1] - true_beta1).abs() < 0.2);
        assert!((fit.variance_random.sqrt() - true_sigma_b).abs() < 0.3);
        for se in &fit.std_errors {
            assert!(*se > 0.0 && se.is_finite());
        }
    }

    #[test]
    fn glmm_binomial_random_slope_recovers_true_parameters() {
        // q=50 groups x n_i=30 obs; true intercept=0.2, slope=0.6; random
        // intercept sd=0.4, random slope sd=0.3 (independent), on the logit
        // scale.
        let mut rng = Xorshift64(0x5eed_a5a5_1357_2468);
        let q = 50;
        let n_i = 30;
        let true_beta0 = 0.2;
        let true_beta1 = 0.6;
        let true_sigma_b = 0.4;
        let true_sigma_u = 0.3;

        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for g in 0..q {
            let b_i = true_sigma_b * rng.standard_normal();
            let u_i = true_sigma_u * rng.standard_normal();
            for _ in 0..n_i {
                let xi = rng.standard_normal();
                let eta = true_beta0 + true_beta1 * xi + b_i + u_i * xi;
                let mu = 1.0 / (1.0 + (-eta).exp());
                let yi = if rng.next_u01() < mu { 1.0 } else { 0.0 };
                x.push(vec![xi]);
                y.push(yi);
                groups.push(g);
            }
        }

        let fit = GlmmBinomial::new()
            .max_iter(25)
            .fit_random_intercept_slope(&x, &y, &groups, 0)
            .expect("GLMM binomial random-slope fit failed");

        assert_eq!(fit.group_count, q);
        assert!((fit.coefficients[0] - true_beta0).abs() < 0.2);
        assert!((fit.coefficients[1] - true_beta1).abs() < 0.25);
        assert!((fit.variance_random.sqrt() - true_sigma_b).abs() < 0.3);
        assert!((fit.variance_slope.sqrt() - true_sigma_u).abs() < 0.3);
        assert_eq!(fit.random_intercepts.len(), q);
        assert_eq!(fit.random_slopes.len(), q);
        for se in &fit.std_errors {
            assert!(*se > 0.0 && se.is_finite());
        }
    }

    #[test]
    fn glmm_gamma_recovers_true_parameters() {
        let mut rng = Xorshift64(0x5eed_fee1_600d_f00d);
        let q = 40;
        let n_i = 25;
        let true_beta0 = 0.6;
        let true_beta1 = 0.3;
        let true_sigma_b = 0.25;

        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for g in 0..q {
            let b_i = true_sigma_b * rng.standard_normal();
            for _ in 0..n_i {
                let xi = rng.standard_normal() * 0.3;
                let eta = true_beta0 + true_beta1 * xi + b_i;
                let mu = eta.exp();
                // Erlang(shape=2, scale=mu/2): sum of two Exp(scale) draws,
                // mean = 2*scale = mu. A simple positive-support draw with
                // the right mean, no new RNG machinery needed.
                let scale = mu / 2.0;
                let e1 = -scale * rng.next_u01().max(1e-12).ln();
                let e2 = -scale * rng.next_u01().max(1e-12).ln();
                x.push(vec![xi]);
                y.push(e1 + e2);
                groups.push(g);
            }
        }

        let fit = GlmmGamma::new()
            .max_iter(25)
            .fit_random_intercept(&x, &y, &groups)
            .expect("GLMM Gamma fit failed");

        assert_eq!(fit.group_count, q);
        assert!((fit.coefficients[0] - true_beta0).abs() < 0.2);
        assert!((fit.coefficients[1] - true_beta1).abs() < 0.2);
        assert!((fit.variance_random.sqrt() - true_sigma_b).abs() < 0.3);
        for se in &fit.std_errors {
            assert!(*se > 0.0 && se.is_finite());
        }
    }

    #[test]
    fn glmm_negative_binomial_recovers_true_parameters() {
        let mut rng = Xorshift64(777);
        let alpha_true = 0.5_f64;
        let n_groups = 15;
        let per_group = 20;
        let beta0 = 1.0;
        let beta1 = 0.3;
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut groups = Vec::new();
        for g in 0..n_groups {
            let b_g = rng.standard_normal() * 0.4;
            for _ in 0..per_group {
                let xi = rng.next_u01() * 4.0 - 2.0;
                let eta = beta0 + beta1 * xi + b_g;
                let mu = eta.exp();
                let gamma_shape = 1.0 / alpha_true;
                let gamma_scale = mu * alpha_true;
                let lambda = rng.gamma(gamma_shape) * gamma_scale;
                let yi = rng.poisson(lambda.max(1e-6));
                x.push(vec![xi]);
                y.push(yi as f64);
                groups.push(g);
            }
        }

        let fit = GlmmNegativeBinomial::new()
            .fit_random_intercept(&x, &y, &groups)
            .expect("GLMM NegativeBinomial fit failed");

        assert_eq!(fit.group_count, n_groups);
        assert!((fit.coefficients[0] - beta0).abs() < 0.3);
        assert!((fit.coefficients[1] - beta1).abs() < 0.3);
        assert!(fit.dispersion > 0.0 && fit.dispersion.is_finite());
        assert!((fit.dispersion - alpha_true).abs() < 0.5);
    }

    #[test]
    fn glmm_negative_binomial_with_fixed_alpha_reports_it() {
        let x = vec![
            vec![0.0],
            vec![1.0],
            vec![2.0],
            vec![0.0],
            vec![1.0],
            vec![2.0],
        ];
        let y = vec![3.0, 5.0, 8.0, 4.0, 6.0, 9.0];
        let groups = vec![0, 0, 0, 1, 1, 1];
        let fit = GlmmNegativeBinomial::new()
            .with_alpha(0.3)
            .fit_random_intercept(&x, &y, &groups)
            .expect("GLMM NegativeBinomial fit failed");
        assert_eq!(fit.dispersion, 0.3);
    }

    #[test]
    fn glmm_negative_binomial_rejects_negative_counts() {
        let x = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]];
        let y = vec![1.0, -2.0, 3.0, 4.0];
        let groups = vec![0, 0, 1, 1];
        let err = GlmmNegativeBinomial::new()
            .fit_random_intercept(&x, &y, &groups)
            .unwrap_err();
        assert!(err.to_string().contains("non-negative counts"));
    }

    #[test]
    fn glmm_rejects_non_finite_predictors() {
        let x = vec![vec![1.0], vec![f64::NAN], vec![3.0], vec![4.0]];
        let y = vec![0.0, 1.0, 0.0, 1.0];
        let groups = vec![0, 0, 1, 1];
        let err = GlmmBinomial::new()
            .fit_random_intercept(&x, &y, &groups)
            .unwrap_err();
        assert!(err.to_string().contains("finite predictor values"));

        let err_slope = GlmmPoisson::new()
            .fit_random_intercept_slope(&x, &y, &groups, 0)
            .unwrap_err();
        assert!(err_slope.to_string().contains("finite predictor values"));
    }
}
