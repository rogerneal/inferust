//! Feature scaling, matching `sklearn.preprocessing`.
//!
//! Both scalers follow the standard fit/transform split: `fit` learns
//! per-column statistics from a training matrix, and `transform` applies
//! them (to the same or to new data, e.g. a held-out test set) without
//! recomputing them.

use crate::error::{InferustError, Result};

fn validate_matrix(x: &[Vec<f64>]) -> Result<usize> {
    if x.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    let n_features = x[0].len();
    if n_features == 0 {
        return Err(InferustError::InvalidInput(
            "matrix must have at least one column".into(),
        ));
    }
    if x.iter().any(|row| row.len() != n_features) {
        return Err(InferustError::InvalidInput(
            "all rows must have the same number of columns".into(),
        ));
    }
    Ok(n_features)
}

fn validate_fitted_width(x: &[Vec<f64>], n_features: usize) -> Result<()> {
    if x.iter().any(|row| row.len() != n_features) {
        return Err(InferustError::InvalidInput(format!(
            "expected {n_features} columns, got a row with a different width"
        )));
    }
    Ok(())
}

/// Standardizes features to zero mean and unit variance, matching
/// `sklearn.preprocessing.StandardScaler` (population variance, ddof=0).
#[derive(Debug, Clone)]
pub struct StandardScaler {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

impl StandardScaler {
    /// Learns per-column mean and standard deviation from `x`.
    ///
    /// A column with zero variance gets `scale = 1.0` (matching
    /// scikit-learn), so `transform` just centers it instead of dividing
    /// by zero.
    pub fn fit(x: &[Vec<f64>]) -> Result<Self> {
        let n_features = validate_matrix(x)?;
        let n = x.len() as f64;
        let mut mean = vec![0.0; n_features];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                mean[j] += v;
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut variance = vec![0.0; n_features];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                variance[j] += (v - mean[j]).powi(2);
            }
        }
        let scale = variance
            .into_iter()
            .map(|v| {
                let std = (v / n).sqrt();
                if std < 1e-12 {
                    1.0
                } else {
                    std
                }
            })
            .collect();
        Ok(Self { mean, scale })
    }

    /// Transforms `x` as `(x - mean) / scale`, column-wise.
    pub fn transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        validate_fitted_width(x, self.mean.len())?;
        Ok(x.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| (v - self.mean[j]) / self.scale[j])
                    .collect()
            })
            .collect())
    }

    /// Fits on `x` and transforms it in one step.
    pub fn fit_transform(x: &[Vec<f64>]) -> Result<(Self, Vec<Vec<f64>>)> {
        let scaler = Self::fit(x)?;
        let transformed = scaler.transform(x)?;
        Ok((scaler, transformed))
    }

    /// Undoes `transform`: `x * scale + mean`, column-wise.
    pub fn inverse_transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        validate_fitted_width(x, self.mean.len())?;
        Ok(x.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| v * self.scale[j] + self.mean[j])
                    .collect()
            })
            .collect())
    }
}

/// Rescales features into a fixed `[min, max]` range (default `[0, 1]`),
/// matching `sklearn.preprocessing.MinMaxScaler`.
#[derive(Debug, Clone)]
pub struct MinMaxScaler {
    pub data_min: Vec<f64>,
    pub data_max: Vec<f64>,
    pub feature_range: (f64, f64),
}

impl MinMaxScaler {
    /// Learns per-column min/max from `x`, scaling into `feature_range`
    /// (e.g. `(0.0, 1.0)`).
    pub fn fit(x: &[Vec<f64>], feature_range: (f64, f64)) -> Result<Self> {
        let n_features = validate_matrix(x)?;
        if feature_range.0 >= feature_range.1 {
            return Err(InferustError::InvalidInput(
                "feature_range must have min < max".into(),
            ));
        }
        let mut data_min = vec![f64::INFINITY; n_features];
        let mut data_max = vec![f64::NEG_INFINITY; n_features];
        for row in x {
            for (j, &v) in row.iter().enumerate() {
                if v < data_min[j] {
                    data_min[j] = v;
                }
                if v > data_max[j] {
                    data_max[j] = v;
                }
            }
        }
        Ok(Self {
            data_min,
            data_max,
            feature_range,
        })
    }

    /// Transforms `x` into `feature_range`, column-wise. A column that was
    /// constant at fit time (zero data range) maps to the lower bound of
    /// `feature_range`, matching scikit-learn's handling of that edge case.
    pub fn transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        validate_fitted_width(x, self.data_min.len())?;
        let (lo, hi) = self.feature_range;
        Ok(x.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let range = self.data_max[j] - self.data_min[j];
                        if range.abs() < 1e-12 {
                            lo
                        } else {
                            lo + (v - self.data_min[j]) / range * (hi - lo)
                        }
                    })
                    .collect()
            })
            .collect())
    }

    /// Fits on `x` and transforms it in one step.
    pub fn fit_transform(
        x: &[Vec<f64>],
        feature_range: (f64, f64),
    ) -> Result<(Self, Vec<Vec<f64>>)> {
        let scaler = Self::fit(x, feature_range)?;
        let transformed = scaler.transform(x)?;
        Ok((scaler, transformed))
    }

    /// Undoes `transform`.
    pub fn inverse_transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        validate_fitted_width(x, self.data_min.len())?;
        let (lo, hi) = self.feature_range;
        Ok(x.iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let range = self.data_max[j] - self.data_min[j];
                        self.data_min[j] + (v - lo) / (hi - lo) * range
                    })
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{MinMaxScaler, StandardScaler};

    #[test]
    fn standard_scaler_zero_means_and_unit_variance() {
        let x = vec![
            vec![1.0, 10.0],
            vec![2.0, 20.0],
            vec![3.0, 30.0],
            vec![4.0, 40.0],
        ];
        let (scaler, transformed) = StandardScaler::fit_transform(&x).unwrap();
        for j in 0..2 {
            let col: Vec<f64> = transformed.iter().map(|r| r[j]).collect();
            let mean: f64 = col.iter().sum::<f64>() / col.len() as f64;
            let var: f64 = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / col.len() as f64;
            assert!(mean.abs() < 1e-9);
            assert!((var - 1.0).abs() < 1e-9);
        }
        let roundtrip = scaler.inverse_transform(&transformed).unwrap();
        for (orig, back) in x.iter().zip(roundtrip.iter()) {
            for (a, b) in orig.iter().zip(back.iter()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn standard_scaler_handles_a_constant_column() {
        let x = vec![vec![5.0, 1.0], vec![5.0, 2.0], vec![5.0, 3.0]];
        let (_, transformed) = StandardScaler::fit_transform(&x).unwrap();
        for row in &transformed {
            assert!(row[0].abs() < 1e-9);
        }
    }

    #[test]
    fn min_max_scaler_maps_into_requested_range() {
        let x = vec![vec![0.0], vec![5.0], vec![10.0]];
        let (scaler, transformed) = MinMaxScaler::fit_transform(&x, (0.0, 1.0)).unwrap();
        assert!((transformed[0][0] - 0.0).abs() < 1e-9);
        assert!((transformed[1][0] - 0.5).abs() < 1e-9);
        assert!((transformed[2][0] - 1.0).abs() < 1e-9);
        let roundtrip = scaler.inverse_transform(&transformed).unwrap();
        for (orig, back) in x.iter().zip(roundtrip.iter()) {
            assert!((orig[0] - back[0]).abs() < 1e-9);
        }
    }

    #[test]
    fn min_max_scaler_supports_a_custom_range() {
        let x = vec![vec![0.0], vec![10.0]];
        let (_, transformed) = MinMaxScaler::fit_transform(&x, (-1.0, 1.0)).unwrap();
        assert!((transformed[0][0] - (-1.0)).abs() < 1e-9);
        assert!((transformed[1][0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn min_max_scaler_rejects_an_invalid_range() {
        let x = vec![vec![1.0], vec![2.0]];
        let err = MinMaxScaler::fit(&x, (1.0, 0.0)).unwrap_err();
        assert!(format!("{err}").contains("min < max"));
    }

    #[test]
    fn transform_rejects_mismatched_width() {
        let x = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let scaler = StandardScaler::fit(&x).unwrap();
        let err = scaler.transform(&[vec![1.0, 2.0, 3.0]]).unwrap_err();
        assert!(format!("{err}").contains("columns"));
    }
}
