//! Multiple-imputation starters.
//!
//! Uses `Option<f64>` matrices so missing values are explicit and Rust-native.

use crate::error::{InferustError, Result};
use crate::regression::Ols;

/// Result of a single imputation pass.
#[derive(Debug, Clone)]
pub struct ImputationResult {
    pub data: Vec<Vec<f64>>,
    pub column_means: Vec<f64>,
    pub imputed_cells: usize,
}

/// Chained-equations imputer using linear regressions with mean-imputation fallback.
#[derive(Debug, Clone)]
pub struct MiceImputer {
    iterations: usize,
}

impl Default for MiceImputer {
    fn default() -> Self {
        Self::new()
    }
}

impl MiceImputer {
    pub fn new() -> Self {
        Self { iterations: 5 }
    }

    pub fn iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Mean-impute missing cells.
    pub fn mean_impute(&self, data: &[Vec<Option<f64>>]) -> Result<ImputationResult> {
        validate_option_matrix(data)?;
        let means = column_means(data)?;
        let mut imputed = Vec::with_capacity(data.len());
        let mut imputed_cells = 0;
        for row in data {
            let mut out = Vec::with_capacity(row.len());
            for (j, value) in row.iter().enumerate() {
                match value {
                    Some(value) => out.push(*value),
                    None => {
                        out.push(means[j]);
                        imputed_cells += 1;
                    }
                }
            }
            imputed.push(out);
        }
        Ok(ImputationResult {
            data: imputed,
            column_means: means,
            imputed_cells,
        })
    }

    /// Lightweight MICE pass. Missing cells are initialized with column means,
    /// then each incomplete column is refit from the other columns.
    pub fn fit_transform(&self, data: &[Vec<Option<f64>>]) -> Result<ImputationResult> {
        if self.iterations == 0 {
            return Err(InferustError::InvalidInput(
                "iterations must be at least 1".into(),
            ));
        }
        let initial = self.mean_impute(data)?;
        let means = initial.column_means.clone();
        let mut filled = initial.data;
        let missing = missing_mask(data);
        let p = filled[0].len();

        for _ in 0..self.iterations {
            for target_col in 0..p {
                if !missing.iter().any(|row| row[target_col]) {
                    continue;
                }
                let observed_rows = (0..filled.len())
                    .filter(|i| !missing[*i][target_col])
                    .collect::<Vec<_>>();
                if observed_rows.len() <= p {
                    continue;
                }
                let x_train = observed_rows
                    .iter()
                    .map(|&i| predictors_without(&filled[i], target_col))
                    .collect::<Vec<_>>();
                let y_train = observed_rows
                    .iter()
                    .map(|&i| filled[i][target_col])
                    .collect::<Vec<_>>();
                let Ok(model) = Ols::new().stable().fit(&x_train, &y_train) else {
                    continue;
                };
                for i in 0..filled.len() {
                    if missing[i][target_col] {
                        let pred = model.predict(&[predictors_without(&filled[i], target_col)]);
                        filled[i][target_col] = pred[0];
                    }
                }
            }
        }

        Ok(ImputationResult {
            data: filled,
            column_means: means,
            imputed_cells: missing.iter().flatten().filter(|cell| **cell).count(),
        })
    }
}

/// K-nearest-neighbors imputation, matching `sklearn.impute.KNNImputer`
/// with its default `weights="uniform"`.
///
/// Each missing cell is filled with the (uniformly weighted) mean of that
/// column among the `k` rows closest to it, where closeness is a
/// NaN-aware Euclidean distance: only columns observed in *both* rows
/// contribute, scaled up by `total_columns / columns_in_common` so rows
/// with more overlap aren't penalized for it (`sklearn`'s
/// `nan_euclidean_distances`). A cell with no row sharing any observed
/// column falls back to the column mean.
///
/// ```
/// use inferust::imputation::KnnImputer;
///
/// let data = vec![
///     vec![Some(1.0), Some(2.0)],
///     vec![Some(1.1), None],
///     vec![Some(5.0), Some(6.0)],
///     vec![Some(5.1), Some(6.1)],
/// ];
/// let result = KnnImputer::new(2).fit_transform(&data).unwrap();
/// // row 1's missing value is filled from the mean of its two nearest
/// // neighbors (by column 0 distance): row 0 and row 2, one from each
/// // cluster, so the filled value is their column-1 mean, (2.0 + 6.0) / 2.
/// assert!((result.data[1][1] - 4.0).abs() < 1e-9);
/// ```
#[derive(Debug, Clone)]
pub struct KnnImputer {
    k: usize,
}

impl KnnImputer {
    /// `k` is the number of nearest neighbors to average (must be >= 1).
    pub fn new(k: usize) -> Self {
        Self { k }
    }

    pub fn fit_transform(&self, data: &[Vec<Option<f64>>]) -> Result<ImputationResult> {
        if self.k == 0 {
            return Err(InferustError::InvalidInput("k must be at least 1".into()));
        }
        validate_option_matrix(data)?;
        let means = column_means(data)?;
        let p = data[0].len();
        let n = data.len();

        let mut filled: Vec<Vec<f64>> = data
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, v)| v.unwrap_or(means[j]))
                    .collect()
            })
            .collect();
        let mut imputed_cells = 0;

        for i in 0..n {
            for j in 0..p {
                if data[i][j].is_some() {
                    continue;
                }
                imputed_cells += 1;
                let mut neighbors: Vec<(f64, f64)> = Vec::new(); // (distance, value)
                for other in 0..n {
                    if other == i {
                        continue;
                    }
                    let Some(target_value) = data[other][j] else {
                        continue;
                    };
                    if let Some(distance) = nan_euclidean_distance(&data[i], &data[other], p) {
                        neighbors.push((distance, target_value));
                    }
                }
                if neighbors.is_empty() {
                    filled[i][j] = means[j];
                    continue;
                }
                neighbors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let take = self.k.min(neighbors.len());
                let sum: f64 = neighbors[..take].iter().map(|(_, v)| v).sum();
                filled[i][j] = sum / take as f64;
            }
        }

        Ok(ImputationResult {
            data: filled,
            column_means: means,
            imputed_cells,
        })
    }
}

/// NaN-aware Euclidean distance between two rows, scaled by
/// `total_columns / columns_in_common`, matching
/// `sklearn.metrics.pairwise.nan_euclidean_distances`. Returns `None` when
/// the two rows share no observed column.
fn nan_euclidean_distance(a: &[Option<f64>], b: &[Option<f64>], p: usize) -> Option<f64> {
    let mut sum_sq = 0.0;
    let mut present = 0usize;
    for (va, vb) in a.iter().zip(b.iter()) {
        if let (Some(va), Some(vb)) = (va, vb) {
            sum_sq += (va - vb).powi(2);
            present += 1;
        }
    }
    if present == 0 {
        return None;
    }
    Some((sum_sq * p as f64 / present as f64).sqrt())
}

fn validate_option_matrix(data: &[Vec<Option<f64>>]) -> Result<()> {
    if data.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    let p = data[0].len();
    if p == 0 {
        return Err(InferustError::InvalidInput(
            "imputation matrix needs at least one column".into(),
        ));
    }
    for row in data {
        if row.len() != p {
            return Err(InferustError::InvalidInput(
                "all imputation rows must have the same width".into(),
            ));
        }
        for value in row.iter().flatten() {
            if !value.is_finite() {
                return Err(InferustError::InvalidInput(
                    "observed values must be finite".into(),
                ));
            }
        }
    }
    Ok(())
}

fn column_means(data: &[Vec<Option<f64>>]) -> Result<Vec<f64>> {
    let p = data[0].len();
    let mut sums = vec![0.0; p];
    let mut counts = vec![0; p];
    for row in data {
        for (j, value) in row.iter().enumerate() {
            if let Some(value) = value {
                sums[j] += value;
                counts[j] += 1;
            }
        }
    }
    if let Some((j, _)) = counts.iter().enumerate().find(|(_, count)| **count == 0) {
        return Err(InferustError::InvalidInput(format!(
            "column {j} has no observed values"
        )));
    }
    Ok(sums
        .iter()
        .zip(counts.iter())
        .map(|(sum, count)| sum / *count as f64)
        .collect())
}

fn missing_mask(data: &[Vec<Option<f64>>]) -> Vec<Vec<bool>> {
    data.iter()
        .map(|row| row.iter().map(Option::is_none).collect())
        .collect()
}

fn predictors_without(row: &[f64], target_col: usize) -> Vec<f64> {
    row.iter()
        .enumerate()
        .filter_map(|(j, value)| (j != target_col).then_some(*value))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{KnnImputer, MiceImputer};

    #[test]
    fn mean_imputation_fills_missing_cells() {
        let data = vec![
            vec![Some(1.0), Some(2.0)],
            vec![None, Some(4.0)],
            vec![Some(3.0), None],
        ];
        let result = MiceImputer::new().mean_impute(&data).unwrap();
        assert_eq!(result.imputed_cells, 2);
        assert_eq!(result.data[1][0], 2.0);
        assert_eq!(result.data[2][1], 3.0);
    }

    #[test]
    fn mice_regression_pass_runs() {
        let data = vec![
            vec![Some(1.0), Some(2.0), Some(3.0)],
            vec![Some(2.0), None, Some(5.0)],
            vec![Some(3.0), Some(6.0), Some(9.0)],
            vec![Some(4.0), None, Some(11.0)],
            vec![Some(5.0), Some(10.0), Some(15.0)],
        ];
        let result = MiceImputer::new()
            .iterations(2)
            .fit_transform(&data)
            .unwrap();
        assert_eq!(result.imputed_cells, 2);
        assert!(result.data.iter().flatten().all(|value| value.is_finite()));
    }

    #[test]
    fn knn_imputer_matches_sklearn_reference() {
        let data = vec![
            vec![Some(1.0), Some(2.0), Some(3.0)],
            vec![Some(3.0), Some(4.0), None],
            vec![Some(1.0), Some(6.0), Some(5.0)],
            vec![Some(8.0), Some(8.0), Some(7.0)],
            vec![None, Some(3.0), Some(9.0)],
        ];
        let result = KnnImputer::new(2).fit_transform(&data).unwrap();
        assert_eq!(result.imputed_cells, 2);
        assert!((result.data[1][2] - 6.0).abs() < 1e-9);
        assert!((result.data[4][0] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn knn_imputer_falls_back_to_column_mean_with_no_overlap() {
        let data = vec![vec![Some(1.0), None], vec![None, Some(2.0)]];
        let result = KnnImputer::new(1).fit_transform(&data).unwrap();
        assert!((result.data[0][1] - 2.0).abs() < 1e-9);
        assert!((result.data[1][0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn knn_imputer_rejects_zero_k() {
        let data = vec![vec![Some(1.0), Some(2.0)], vec![Some(3.0), None]];
        assert!(KnnImputer::new(0).fit_transform(&data).is_err());
    }
}
