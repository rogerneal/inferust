//! Probability calibration: Platt scaling (sigmoid) and isotonic
//! regression, matching the two methods behind
//! `sklearn.calibration.CalibratedClassifierCV`
//! (`method="sigmoid"` and `method="isotonic"`).
//!
//! Both take a classifier's raw scores (a decision function or an
//! uncalibrated `predict_proba`) together with the true binary labels,
//! and learn a monotone map from raw score to a better-calibrated
//! probability. Pair with [`crate::evaluation::brier_score_loss`] or
//! [`crate::evaluation::log_loss`] to check whether calibration helped.

use crate::error::{InferustError, Result};

fn validate_scores_and_labels(scores: &[f64], y: &[f64]) -> Result<()> {
    if scores.len() != y.len() {
        return Err(InferustError::InvalidInput(
            "scores and y must have the same length".into(),
        ));
    }
    if scores.len() < 2 {
        return Err(InferustError::InsufficientData {
            needed: 2,
            got: scores.len(),
        });
    }
    if y.iter().any(|&v| v != 0.0 && v != 1.0) {
        return Err(InferustError::InvalidInput(
            "y must be binary (0.0 or 1.0)".into(),
        ));
    }
    if y.iter().all(|&v| v == y[0]) {
        return Err(InferustError::InvalidInput(
            "y must contain both classes".into(),
        ));
    }
    Ok(())
}

// ── Platt (sigmoid) scaling ─────────────────────────────────────────────

/// Fits a 1-D logistic regression of Platt's label-smoothed targets on
/// raw classifier scores, matching
/// `sklearn.calibration._sigmoid_calibration` (Platt, 1999/2000).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlattScaling;

/// Fitted [`PlattScaling`] model: `P(y=1) = 1 / (1 + exp(a * score + b))`.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlattScalingResult {
    pub a: f64,
    pub b: f64,
}

impl PlattScalingResult {
    /// Calibrated `P(y = 1)` for each raw score.
    pub fn predict_proba(&self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&f| 1.0 / (1.0 + (self.a * f + self.b).exp()))
            .collect()
    }
}

impl PlattScaling {
    /// Fits `a` and `b` by Newton-Raphson on the cross-entropy loss
    /// against Platt's label-smoothed targets:
    /// `T_i = (n1 + 1) / (n1 + 2)` for positive examples and
    /// `T_i = 1 / (n0 + 2)` for negative ones, where `n0`/`n1` are the
    /// class counts. This is the same convex objective
    /// `sklearn`'s `_sigmoid_calibration` minimizes via L-BFGS-B, so both
    /// converge to the same `(a, b)`.
    ///
    /// ```
    /// use inferust::calibration::PlattScaling;
    ///
    /// // Raw scores that are already monotone in the true label, but not
    /// // on a probability scale.
    /// let scores = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
    /// let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    /// let fit = PlattScaling::fit(&scores, &y).unwrap();
    /// let proba = fit.predict_proba(&scores);
    /// assert!(proba[0] < 0.5 && proba[5] > 0.5);
    /// ```
    pub fn fit(scores: &[f64], y: &[f64]) -> Result<PlattScalingResult> {
        validate_scores_and_labels(scores, y)?;
        let n = y.len();
        let n1 = y.iter().filter(|&&v| v > 0.0).count() as f64;
        let n0 = n as f64 - n1;
        let targets: Vec<f64> = y
            .iter()
            .map(|&v| {
                if v > 0.0 {
                    (n1 + 1.0) / (n1 + 2.0)
                } else {
                    1.0 / (n0 + 2.0)
                }
            })
            .collect();

        let mut a = 0.0_f64;
        let mut b = ((n0 + 1.0) / (n1 + 1.0)).ln();

        for _ in 0..200 {
            let mut grad_a = 0.0;
            let mut grad_b = 0.0;
            let mut hess_aa = 0.0;
            let mut hess_ab = 0.0;
            let mut hess_bb = 0.0;
            for i in 0..n {
                let f = scores[i];
                let z = -(a * f + b);
                let p = 1.0 / (1.0 + (-z).exp());
                let diff = p - targets[i];
                let h = (p * (1.0 - p)).max(1e-12);
                grad_a += -diff * f;
                grad_b += -diff;
                hess_aa += h * f * f;
                hess_ab += h * f;
                hess_bb += h;
            }
            let det = hess_aa * hess_bb - hess_ab * hess_ab;
            if det.abs() < 1e-18 {
                break;
            }
            let delta_a = (hess_bb * grad_a - hess_ab * grad_b) / det;
            let delta_b = (hess_aa * grad_b - hess_ab * grad_a) / det;
            a -= delta_a;
            b -= delta_b;
            if delta_a.abs() < 1e-12 && delta_b.abs() < 1e-12 {
                break;
            }
        }

        Ok(PlattScalingResult { a, b })
    }
}

// ── Isotonic regression ─────────────────────────────────────────────────

/// Pool-adjacent-violators isotonic regression, matching
/// `sklearn.isotonic.IsotonicRegression` (ties in `x` are resolved by
/// weighted averaging before pooling, exactly as `sklearn` does).
///
/// Unlike `sklearn`'s default (`out_of_bounds="nan"`), [`predict`] always
/// clips to the boundary fitted value outside the training range
/// (`sklearn`'s `out_of_bounds="clip"`), which is almost always what a
/// calibration pipeline wants: a probability, never a `NaN`.
///
/// [`predict`]: IsotonicRegressionResult::predict
#[derive(Debug, Clone, Copy)]
pub struct IsotonicRegression {
    increasing: bool,
}

impl Default for IsotonicRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl IsotonicRegression {
    pub fn new() -> Self {
        Self { increasing: true }
    }

    /// Whether the fitted function must be non-decreasing (`true`,
    /// the default) or non-increasing (`false`).
    pub fn increasing(mut self, increasing: bool) -> Self {
        self.increasing = increasing;
        self
    }

    /// ```
    /// use inferust::calibration::IsotonicRegression;
    ///
    /// let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    /// // Not monotone as given; isotonic regression pools the violation.
    /// let y = vec![1.0, 3.0, 2.0, 4.0, 5.0];
    /// let fit = IsotonicRegression::new().fit(&x, &y).unwrap();
    /// let preds = fit.predict(&x);
    /// for w in preds.windows(2) {
    ///     assert!(w[1] >= w[0] - 1e-9);
    /// }
    /// ```
    pub fn fit(&self, x: &[f64], y: &[f64]) -> Result<IsotonicRegressionResult> {
        if x.len() != y.len() {
            return Err(InferustError::InvalidInput(
                "x and y must have the same length".into(),
            ));
        }
        if x.is_empty() {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }

        let mut order: Vec<usize> = (0..x.len()).collect();
        order.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap());

        // Merge ties in x via a weighted mean of y, so each unique x
        // contributes exactly one (possibly weighted) point to PAVA.
        let mut unique_x: Vec<f64> = Vec::new();
        let mut pooled_y: Vec<f64> = Vec::new();
        let mut pooled_w: Vec<f64> = Vec::new();
        for &idx in &order {
            let xi = x[idx];
            let yi = if self.increasing { y[idx] } else { -y[idx] };
            if let Some(last) = unique_x.last() {
                if (*last - xi).abs() < 1e-12 {
                    let last_i = unique_x.len() - 1;
                    let total_w = pooled_w[last_i] + 1.0;
                    pooled_y[last_i] = (pooled_y[last_i] * pooled_w[last_i] + yi) / total_w;
                    pooled_w[last_i] = total_w;
                    continue;
                }
            }
            unique_x.push(xi);
            pooled_y.push(yi);
            pooled_w.push(1.0);
        }

        // Pool-adjacent-violators: a stack of (value, weight) blocks,
        // merging whenever the newest block's value would violate
        // non-decreasing order against the one before it.
        let mut block_value: Vec<f64> = Vec::new();
        let mut block_weight: Vec<f64> = Vec::new();
        let mut block_count: Vec<usize> = Vec::new();
        for i in 0..unique_x.len() {
            block_value.push(pooled_y[i]);
            block_weight.push(pooled_w[i]);
            block_count.push(1);
            while block_value.len() >= 2 {
                let last = block_value.len() - 1;
                if block_value[last - 1] > block_value[last] {
                    let w1 = block_weight[last - 1];
                    let w2 = block_weight[last];
                    let merged_value =
                        (block_value[last - 1] * w1 + block_value[last] * w2) / (w1 + w2);
                    let merged_weight = w1 + w2;
                    let merged_count = block_count[last - 1] + block_count[last];
                    block_value.pop();
                    block_weight.pop();
                    block_count.pop();
                    block_value[last - 1] = merged_value;
                    block_weight[last - 1] = merged_weight;
                    block_count[last - 1] = merged_count;
                } else {
                    break;
                }
            }
        }

        // Expand pooled blocks back to one fitted value per unique x.
        let mut y_thresholds = Vec::with_capacity(unique_x.len());
        for (i, &value) in block_value.iter().enumerate() {
            for _ in 0..block_count[i] {
                y_thresholds.push(if self.increasing { value } else { -value });
            }
        }

        Ok(IsotonicRegressionResult {
            x_thresholds: unique_x,
            y_thresholds,
            increasing: self.increasing,
        })
    }
}

/// Fitted [`IsotonicRegression`] result.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IsotonicRegressionResult {
    x_thresholds: Vec<f64>,
    y_thresholds: Vec<f64>,
    increasing: bool,
}

impl IsotonicRegressionResult {
    /// Predicts by linear interpolation between the fitted step points,
    /// clipping to the boundary fitted value outside the training range.
    pub fn predict(&self, x: &[f64]) -> Vec<f64> {
        let n = self.x_thresholds.len();
        x.iter()
            .map(|&xi| {
                if xi <= self.x_thresholds[0] {
                    return self.y_thresholds[0];
                }
                if xi >= self.x_thresholds[n - 1] {
                    return self.y_thresholds[n - 1];
                }
                let pos = self
                    .x_thresholds
                    .partition_point(|&t| t <= xi)
                    .min(n - 1)
                    .max(1);
                let (x0, x1) = (self.x_thresholds[pos - 1], self.x_thresholds[pos]);
                let (y0, y1) = (self.y_thresholds[pos - 1], self.y_thresholds[pos]);
                if (x1 - x0).abs() < 1e-15 {
                    y1
                } else {
                    y0 + (y1 - y0) * (xi - x0) / (x1 - x0)
                }
            })
            .collect()
    }

    pub fn increasing(&self) -> bool {
        self.increasing
    }
}

#[cfg(test)]
mod tests {
    use super::{IsotonicRegression, PlattScaling};

    #[cfg(feature = "serde")]
    use super::{IsotonicRegressionResult, PlattScalingResult};

    #[test]
    fn platt_scaling_matches_sklearn_reference() {
        let scores = vec![-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0];
        let y = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let fit = PlattScaling::fit(&scores, &y).unwrap();
        // From sklearn.calibration._sigmoid_calibration on the same data.
        assert!((fit.a - (-0.618_847_132_086_057_3)).abs() < 1e-6);
        assert!((fit.b - 0.0).abs() < 1e-6);
    }

    #[test]
    fn platt_scaling_is_monotone_in_score() {
        let scores = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let fit = PlattScaling::fit(&scores, &y).unwrap();
        let proba = fit.predict_proba(&scores);
        for w in proba.windows(2) {
            assert!(w[1] >= w[0] - 1e-9);
        }
    }

    #[test]
    fn platt_scaling_rejects_single_class() {
        let scores = vec![1.0, 2.0, 3.0];
        let y = vec![1.0, 1.0, 1.0];
        assert!(PlattScaling::fit(&scores, &y).is_err());
    }

    #[test]
    fn isotonic_regression_matches_sklearn_reference() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let y = vec![1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0];
        let fit = IsotonicRegression::new().fit(&x, &y).unwrap();
        let preds = fit.predict(&x);
        // From sklearn.isotonic.IsotonicRegression().fit(x, y).predict(x).
        let expected = [1.0, 2.5, 2.5, 4.5, 4.5, 6.0, 8.0];
        for (p, e) in preds.iter().zip(expected.iter()) {
            assert!((p - e).abs() < 1e-9, "{p} vs {e}");
        }
    }

    #[test]
    fn isotonic_regression_handles_duplicate_x_like_sklearn() {
        let x = vec![1.0, 1.0, 2.0, 2.0, 3.0];
        let y = vec![1.0, 3.0, 2.0, 2.0, 5.0];
        let fit = IsotonicRegression::new().fit(&x, &y).unwrap();
        let preds = fit.predict(&x);
        // Both x=1 points pool to mean(1,3)=2; x=2 points are already 2,2.
        for p in &preds[0..4] {
            assert!((p - 2.0).abs() < 1e-9);
        }
        assert!((preds[4] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn isotonic_regression_decreasing_matches_negated_increasing() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let y = vec![4.0, 3.0, 5.0, 1.0];
        let fit_dec = IsotonicRegression::new()
            .increasing(false)
            .fit(&x, &y)
            .unwrap();
        let neg_y: Vec<f64> = y.iter().map(|v| -v).collect();
        let fit_inc = IsotonicRegression::new().fit(&x, &neg_y).unwrap();
        let preds_dec = fit_dec.predict(&x);
        let preds_inc = fit_inc.predict(&x);
        for (d, i) in preds_dec.iter().zip(preds_inc.iter()) {
            assert!((d - (-i)).abs() < 1e-9);
        }
        for w in preds_dec.windows(2) {
            assert!(w[1] <= w[0] + 1e-9);
        }
    }

    #[test]
    fn isotonic_regression_clips_outside_training_range() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![1.0, 2.0, 3.0];
        let fit = IsotonicRegression::new().fit(&x, &y).unwrap();
        let preds = fit.predict(&[-5.0, 10.0]);
        assert!((preds[0] - 1.0).abs() < 1e-9);
        assert!((preds[1] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn isotonic_regression_rejects_dimension_mismatch() {
        let x = vec![1.0, 2.0];
        let y = vec![1.0];
        assert!(IsotonicRegression::new().fit(&x, &y).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn platt_scaling_result_round_trips_through_json() {
        let scores = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let fit = PlattScaling::fit(&scores, &y).unwrap();
        let json = serde_json::to_string(&fit).unwrap();
        let restored: PlattScalingResult = serde_json::from_str(&json).unwrap();
        assert_eq!(fit.predict_proba(&scores), restored.predict_proba(&scores));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn isotonic_regression_result_round_trips_through_json() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![1.0, 3.0, 2.0, 4.0, 5.0];
        let fit = IsotonicRegression::new().fit(&x, &y).unwrap();
        let json = serde_json::to_string(&fit).unwrap();
        let restored: IsotonicRegressionResult = serde_json::from_str(&json).unwrap();
        assert_eq!(fit.predict(&x), restored.predict(&x));
    }
}
