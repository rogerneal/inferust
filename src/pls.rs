//! Partial least squares (PLS) regression via the NIPALS algorithm, matching
//! `sklearn.cross_decomposition.PLSRegression` for a single response.
//!
//! PLS finds latent components that maximise covariance between predictors
//! and the response, which is useful when predictors are highly collinear or
//! outnumber observations (chemometrics, spectroscopy, genomics).

use crate::error::{InferustError, Result};

/// Fitted partial least squares regression model.
#[derive(Debug, Clone)]
pub struct PlsResult {
    pub feature_names: Vec<String>,
    pub n_components: usize,
    /// Regression coefficients on the original (unstandardized) predictor
    /// scale, one per feature.
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    /// `x_scores[i][c]` — latent component scores for observation `i`.
    pub x_scores: Vec<Vec<f64>>,
    /// `x_loadings[j][c]` — predictor loadings for feature `j`, component `c`.
    pub x_loadings: Vec<Vec<f64>>,
    /// Fraction of predictor variance captured by each component.
    pub explained_variance_ratio: Vec<f64>,
}

impl PlsResult {
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        let k = self.coefficients.len();
        x.iter()
            .map(|row| {
                if row.len() != k {
                    return Err(InferustError::InvalidInput(format!(
                        "expected {k} features, got {}",
                        row.len()
                    )));
                }
                let mut pred = self.intercept;
                for (j, &v) in row.iter().enumerate() {
                    pred += self.coefficients[j] * v;
                }
                Ok(pred)
            })
            .collect()
    }
}

/// Partial least squares regression builder (NIPALS, single response).
#[derive(Debug, Clone)]
pub struct PlsRegression {
    n_components: usize,
    feature_names: Vec<String>,
    scale: bool,
    max_iter: usize,
    tolerance: f64,
}

impl PlsRegression {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components: n_components.max(1),
            feature_names: Vec::new(),
            scale: true,
            max_iter: 500,
            tolerance: 1e-10,
        }
    }

    pub fn with_feature_names(mut self, names: Vec<String>) -> Self {
        self.feature_names = names;
        self
    }

    /// Disable standardizing predictors to unit variance before fitting
    /// (centering is always applied, matching sklearn's `scale=False`).
    pub fn no_scaling(mut self) -> Self {
        self.scale = false;
        self
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<PlsResult> {
        let n = y.len();
        if n == 0 || x.len() != n {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        let k = x[0].len();
        if k == 0 || x.iter().any(|row| row.len() != k) {
            return Err(InferustError::InvalidInput(
                "all rows of x must have the same positive number of columns".into(),
            ));
        }
        let n_components = self.n_components.min(k).min(n.saturating_sub(1).max(1));
        if n_components == 0 {
            return Err(InferustError::InvalidInput(
                "n_components must be at least 1".into(),
            ));
        }

        let x_mean: Vec<f64> = (0..k)
            .map(|j| x.iter().map(|row| row[j]).sum::<f64>() / n as f64)
            .collect();
        let x_std: Vec<f64> = if self.scale {
            (0..k)
                .map(|j| {
                    let var = x
                        .iter()
                        .map(|row| (row[j] - x_mean[j]).powi(2))
                        .sum::<f64>()
                        / n as f64;
                    var.sqrt().max(1e-12)
                })
                .collect()
        } else {
            vec![1.0; k]
        };
        let y_mean = y.iter().sum::<f64>() / n as f64;

        // Working residual matrices, row-major.
        let mut xk: Vec<Vec<f64>> = x
            .iter()
            .map(|row| (0..k).map(|j| (row[j] - x_mean[j]) / x_std[j]).collect())
            .collect();
        let mut yk: Vec<f64> = y.iter().map(|v| v - y_mean).collect();

        let total_x_var: f64 = xk.iter().flat_map(|row| row.iter()).map(|v| v * v).sum();

        let mut x_scores = vec![vec![0.0; n_components]; n];
        let mut x_loadings = vec![vec![0.0; n_components]; k];
        let mut y_loadings = vec![0.0; n_components];
        let mut x_weights_store = vec![vec![0.0; n_components]; k];
        let mut explained_variance_ratio = Vec::with_capacity(n_components);
        let mut fitted_components = 0usize;

        for c in 0..n_components {
            // The response residual has been fully explained by earlier
            // components (common when y is an exact linear combination of
            // the predictors); stop rather than fit a degenerate component.
            let y_resid_norm: f64 = yk.iter().map(|v| v * v).sum::<f64>().sqrt();
            if y_resid_norm < 1e-10 {
                break;
            }
            // NIPALS inner loop: for single-response PLS this converges in
            // one step since the weight vector is just X'y (normalized), but
            // we iterate for numerical robustness and to mirror the general
            // multi-response algorithm.
            let mut u: Vec<f64> = yk.clone();
            let mut w = vec![0.0; k];
            for _ in 0..self.max_iter {
                // w = X'u / (u'u)
                let uu: f64 = u.iter().map(|v| v * v).sum::<f64>().max(1e-15);
                for j in 0..k {
                    w[j] = xk
                        .iter()
                        .zip(u.iter())
                        .map(|(row, &ui)| row[j] * ui)
                        .sum::<f64>()
                        / uu;
                }
                let wnorm = w.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
                for wj in w.iter_mut() {
                    *wj /= wnorm;
                }
                // t = X w
                let t: Vec<f64> = xk
                    .iter()
                    .map(|row| row.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                // q = y't / (t't)   (scalar for single response)
                let tt: f64 = t.iter().map(|v| v * v).sum::<f64>().max(1e-15);
                let q = yk.iter().zip(t.iter()).map(|(a, b)| a * b).sum::<f64>() / tt;
                let new_u: Vec<f64> = yk.iter().map(|&y| y * q).collect();
                let diff: f64 = new_u
                    .iter()
                    .zip(u.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum();
                u = new_u;
                if diff.sqrt() < self.tolerance {
                    break;
                }
            }

            let t: Vec<f64> = xk
                .iter()
                .map(|row| row.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let tt: f64 = t.iter().map(|v| v * v).sum::<f64>().max(1e-15);
            // p = X't / (t't)  — x-loadings for deflation.
            let p: Vec<f64> = (0..k)
                .map(|j| {
                    xk.iter()
                        .zip(t.iter())
                        .map(|(row, &ti)| row[j] * ti)
                        .sum::<f64>()
                        / tt
                })
                .collect();
            let q_y = yk.iter().zip(t.iter()).map(|(a, b)| a * b).sum::<f64>() / tt;

            for i in 0..n {
                x_scores[i][c] = t[i];
            }
            for j in 0..k {
                x_loadings[j][c] = p[j];
                x_weights_store[j][c] = w[j];
            }
            y_loadings[c] = q_y;

            let component_var: f64 =
                t.iter().map(|v| v * v).sum::<f64>() * p.iter().map(|v| v * v).sum::<f64>();
            explained_variance_ratio.push(if total_x_var > 1e-15 {
                (component_var / total_x_var).clamp(0.0, 1.0)
            } else {
                0.0
            });

            // Deflate X and y.
            for i in 0..n {
                for j in 0..k {
                    xk[i][j] -= t[i] * p[j];
                }
                yk[i] -= t[i] * q_y;
            }
            fitted_components += 1;
        }

        let n_components = fitted_components.max(1);
        let x_loadings: Vec<Vec<f64>> = x_loadings
            .into_iter()
            .map(|row| row[..n_components].to_vec())
            .collect();
        let x_weights_store: Vec<Vec<f64>> = x_weights_store
            .into_iter()
            .map(|row| row[..n_components].to_vec())
            .collect();
        let y_loadings = y_loadings[..n_components].to_vec();
        let x_scores: Vec<Vec<f64>> = x_scores
            .into_iter()
            .map(|row| row[..n_components].to_vec())
            .collect();
        explained_variance_ratio.truncate(n_components);

        // Recover regression coefficients on standardized X via
        // B = W (P'W)^-1 Q', then unstandardize.
        let b_std = pls_coefficients(&x_weights_store, &x_loadings, &y_loadings, k, n_components)?;
        let coefficients: Vec<f64> = (0..k).map(|j| b_std[j] / x_std[j]).collect();
        let intercept = y_mean
            - coefficients
                .iter()
                .zip(x_mean.iter())
                .map(|(b, m)| b * m)
                .sum::<f64>();

        let names = if self.feature_names.len() == k {
            self.feature_names.clone()
        } else {
            (1..=k).map(|i| format!("x{i}")).collect()
        };

        Ok(PlsResult {
            feature_names: names,
            n_components,
            coefficients,
            intercept,
            x_scores,
            x_loadings,
            explained_variance_ratio,
        })
    }
}

/// Solve `B = W (P'W)^-1 q` via Gaussian elimination on the small
/// `n_components x n_components` system `P'W`.
fn pls_coefficients(
    w: &[Vec<f64>],
    p: &[Vec<f64>],
    q: &[f64],
    k: usize,
    c: usize,
) -> Result<Vec<f64>> {
    // m = P'W (c x c)
    let mut m = vec![vec![0.0; c]; c];
    for a in 0..c {
        for b in 0..c {
            m[a][b] = (0..k).map(|j| p[j][a] * w[j][b]).sum();
        }
    }
    let m_inv = invert_small(&m)?;
    // coef_in_component_space[a] = sum_b m_inv[a][b] * q[b]
    let z: Vec<f64> = (0..c)
        .map(|a| (0..c).map(|b| m_inv[a][b] * q[b]).sum())
        .collect();
    // B[j] = sum_a W[j][a] * z[a]
    Ok((0..k)
        .map(|j| (0..c).map(|a| w[j][a] * z[a]).sum())
        .collect())
}

fn invert_small(m: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = m.len();
    let mut a: Vec<Vec<f64>> = m.to_vec();
    let mut inv = vec![vec![0.0; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (row, candidate) in a.iter().enumerate().skip(col + 1) {
            if candidate[col].abs() > pivot_val {
                pivot_val = candidate[col].abs();
                pivot_row = row;
            }
        }
        if pivot_val < 1e-14 {
            return Err(InferustError::InvalidInput(
                "PLS component matrix is singular".into(),
            ));
        }
        a.swap(col, pivot_row);
        inv.swap(col, pivot_row);
        let pivot = a[col][col];
        for v in a[col].iter_mut() {
            *v /= pivot;
        }
        for v in inv[col].iter_mut() {
            *v /= pivot;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor.abs() > 1e-15 {
                for c in 0..n {
                    a[row][c] -= factor * a[col][c];
                    inv[row][c] -= factor * inv[col][c];
                }
            }
        }
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::PlsRegression;

    #[test]
    fn recovers_linear_signal_with_one_component() {
        let n = 50;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let v = i as f64 / 10.0;
                vec![v, 2.0 * v + 0.01 * (i as f64)] // collinear-ish predictors
            })
            .collect();
        let y: Vec<f64> = x.iter().map(|row| 3.0 + 2.0 * row[0]).collect();
        // n_components=2 requested but y is exactly explained by component 1;
        // fit() stops early rather than fitting a degenerate second one.
        let fit = PlsRegression::new(2).fit(&x, &y).unwrap();
        assert_eq!(fit.n_components, 1);
        let preds = fit.predict(&x).unwrap();
        for (p, actual) in preds.iter().zip(y.iter()) {
            assert!((p - actual).abs() < 1e-6);
        }
    }

    #[test]
    fn explained_variance_ratio_sums_within_bounds() {
        let x = vec![
            vec![1.0, 2.0, 1.5],
            vec![2.0, 1.0, 2.5],
            vec![3.0, 3.0, 1.0],
            vec![4.0, 2.0, 3.0],
            vec![5.0, 4.0, 2.0],
            vec![6.0, 3.0, 4.0],
        ];
        let y = vec![1.0, 1.5, 2.5, 3.0, 4.0, 4.5];
        let fit = PlsRegression::new(2).fit(&x, &y).unwrap();
        let total: f64 = fit.explained_variance_ratio.iter().sum();
        assert!(total <= 1.0 + 1e-9);
        assert!(fit.explained_variance_ratio.iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn rejects_empty_input() {
        let x: Vec<Vec<f64>> = vec![];
        let y: Vec<f64> = vec![];
        assert!(PlsRegression::new(1).fit(&x, &y).is_err());
    }
}
