//! Shared IRLS / weighted least-squares kernels used across GLM and discrete models.

use nalgebra::{DMatrix, DVector};

use crate::error::{InferustError, Result};

/// `X * beta` without cloning the design matrix.
pub fn mat_vec_mul(x_mat: &DMatrix<f64>, beta: &DVector<f64>) -> Vec<f64> {
    (x_mat * beta).iter().cloned().collect()
}

/// Incrementally accumulate `X' diag(w) X` for an `n x k` design matrix.
///
/// `x_mat` is stored column-major, so the loop iterates over the small
/// (j, l) coefficient pairs in the outer loop and rows in the inner loop
/// over contiguous column slices: this turns an O(n * k^2) walk of
/// strided scalar accesses into k*(k+1)/2 contiguous, auto-vectorizable
/// passes over the data, which matters a lot at large n since this runs
/// every IRLS iteration.
pub fn accumulate_xtwx(x_mat: &DMatrix<f64>, weights: &[f64], k: usize) -> DMatrix<f64> {
    let n = weights.len();
    let mut xtwx = DMatrix::zeros(k, k);
    let data = x_mat.as_slice();
    let column = |j: usize| &data[j * n..j * n + n];
    for j in 0..k {
        let col_j = column(j);
        for l in 0..=j {
            let col_l = column(l);
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += weights[i] * col_j[i] * col_l[i];
            }
            xtwx[(j, l)] = acc;
        }
    }
    for j in 0..k {
        for l in 0..j {
            xtwx[(l, j)] = xtwx[(j, l)];
        }
    }
    xtwx
}

/// Incrementally accumulate `X' diag(w) z`, with the same column-major,
/// cache-friendly access pattern as [`accumulate_xtwx`].
pub fn accumulate_xtwz(x_mat: &DMatrix<f64>, weights: &[f64], z: &[f64], k: usize) -> DVector<f64> {
    let n = weights.len();
    let mut xtwz = DVector::zeros(k);
    let data = x_mat.as_slice();
    let column = |j: usize| &data[j * n..j * n + n];
    for j in 0..k {
        let col_j = column(j);
        let mut acc = 0.0_f64;
        for i in 0..n {
            acc += col_j[i] * weights[i] * z[i];
        }
        xtwz[j] = acc;
    }
    xtwz
}

/// Solve weighted normal equations via incremental `X'WX` accumulation.
pub fn irls_weighted_solve(
    x_mat: &DMatrix<f64>,
    weights: &[f64],
    z: &[f64],
) -> Result<DVector<f64>> {
    let k = x_mat.ncols();
    let xtwx = accumulate_xtwx(x_mat, weights, k);
    let xtwz = accumulate_xtwz(x_mat, weights, z, k);
    xtwx.lu().solve(&xtwz).ok_or(InferustError::SingularMatrix)
}
