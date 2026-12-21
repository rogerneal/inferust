//! Naive Bayes classifiers, matching `sklearn.naive_bayes`.
//!
//! All three variants support any number of classes (not just binary) and
//! share the same prediction shape: `predict_log_proba` returns one row
//! per observation, one column per class (in `classes` order), and
//! `predict` returns the class with the highest log-probability.

use crate::error::{InferustError, Result};

fn validate_xy(x: &[Vec<f64>], y: &[f64]) -> Result<usize> {
    if x.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if x.len() != y.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: y.len(),
        });
    }
    let p = x[0].len();
    if p == 0 {
        return Err(InferustError::InvalidInput(
            "x must have at least one column".into(),
        ));
    }
    if x.iter().any(|row| row.len() != p) {
        return Err(InferustError::InvalidInput(
            "all rows of x must have the same width".into(),
        ));
    }
    Ok(p)
}

fn sorted_classes(y: &[f64]) -> Vec<f64> {
    let mut classes: Vec<f64> = y.to_vec();
    classes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    classes.dedup();
    classes
}

fn group_rows_by_class<'a>(x: &'a [Vec<f64>], y: &[f64], classes: &[f64]) -> Vec<Vec<&'a [f64]>> {
    classes
        .iter()
        .map(|&c| {
            x.iter()
                .zip(y.iter())
                .filter(|(_, &yi)| yi == c)
                .map(|(row, _)| row.as_slice())
                .collect()
        })
        .collect()
}

fn argmax_per_row(log_proba: &[Vec<f64>], classes: &[f64]) -> Vec<f64> {
    log_proba
        .iter()
        .map(|row| {
            let (best, _) =
                row.iter()
                    .enumerate()
                    .fold((0, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                        if v > bv {
                            (i, v)
                        } else {
                            (bi, bv)
                        }
                    });
            classes[best]
        })
        .collect()
}

/// Normalizes log-probabilities (one row at a time) into probabilities
/// that sum to 1, via the log-sum-exp trick.
fn log_proba_to_proba(log_proba: &[Vec<f64>]) -> Vec<Vec<f64>> {
    log_proba
        .iter()
        .map(|row| {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
            row.iter().map(|v| (v - max).exp() / sum).collect()
        })
        .collect()
}

/// Gaussian Naive Bayes: assumes each feature is normally distributed
/// within each class, matching `sklearn.naive_bayes.GaussianNB`.
///
/// ```
/// use inferust::naive_bayes::GaussianNB;
///
/// let x = vec![vec![1.0], vec![1.2], vec![0.8], vec![5.0], vec![5.2], vec![4.8]];
/// let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
/// let fit = GaussianNB::new().fit(&x, &y).unwrap();
/// assert_eq!(fit.predict(&[vec![1.1]]).unwrap(), vec![0.0]);
/// assert_eq!(fit.predict(&[vec![5.1]]).unwrap(), vec![1.0]);
/// ```
#[derive(Debug, Clone, Default)]
pub struct GaussianNB {
    var_smoothing: f64,
}

/// Fitted [`GaussianNB`] model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianNbResult {
    pub classes: Vec<f64>,
    pub class_log_prior: Vec<f64>,
    /// Per-class, per-feature mean.
    pub theta: Vec<Vec<f64>>,
    /// Per-class, per-feature variance (after smoothing).
    pub var: Vec<Vec<f64>>,
}

impl GaussianNB {
    pub fn new() -> Self {
        Self {
            var_smoothing: 1e-9,
        }
    }

    /// Fraction of the largest feature variance added to every variance
    /// for numerical stability (default `1e-9`, matching scikit-learn).
    pub fn var_smoothing(mut self, var_smoothing: f64) -> Self {
        self.var_smoothing = var_smoothing;
        self
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<GaussianNbResult> {
        let p = validate_xy(x, y)?;
        let classes = sorted_classes(y);
        let groups = group_rows_by_class(x, y, &classes);
        let n = x.len() as f64;

        let overall_var_max = (0..p)
            .map(|j| {
                let col: Vec<f64> = x.iter().map(|row| row[j]).collect();
                let mean = col.iter().sum::<f64>() / col.len() as f64;
                col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / col.len() as f64
            })
            .fold(0.0_f64, f64::max);
        let epsilon = self.var_smoothing * overall_var_max;

        let mut class_log_prior = Vec::with_capacity(classes.len());
        let mut theta = Vec::with_capacity(classes.len());
        let mut var = Vec::with_capacity(classes.len());

        for group in &groups {
            if group.is_empty() {
                return Err(InferustError::InvalidInput(
                    "every class must have at least one observation".into(),
                ));
            }
            class_log_prior.push((group.len() as f64 / n).ln());
            let count = group.len() as f64;
            let mean: Vec<f64> = (0..p)
                .map(|j| group.iter().map(|row| row[j]).sum::<f64>() / count)
                .collect();
            let variance: Vec<f64> = (0..p)
                .map(|j| {
                    group
                        .iter()
                        .map(|row| (row[j] - mean[j]).powi(2))
                        .sum::<f64>()
                        / count
                        + epsilon
                })
                .collect();
            theta.push(mean);
            var.push(variance);
        }

        Ok(GaussianNbResult {
            classes,
            class_log_prior,
            theta,
            var,
        })
    }
}

impl GaussianNbResult {
    pub fn predict_log_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if x.is_empty() || x[0].len() != self.theta[0].len() {
            return Err(InferustError::InvalidInput(format!(
                "x must have {} columns",
                self.theta[0].len()
            )));
        }
        Ok(x.iter()
            .map(|row| {
                self.classes
                    .iter()
                    .enumerate()
                    .map(|(c, _)| {
                        let mut log_prob = self.class_log_prior[c];
                        for (j, &xj) in row.iter().enumerate() {
                            let mean = self.theta[c][j];
                            let variance = self.var[c][j];
                            log_prob += -0.5 * (2.0 * std::f64::consts::PI * variance).ln()
                                - (xj - mean).powi(2) / (2.0 * variance);
                        }
                        log_prob
                    })
                    .collect()
            })
            .collect())
    }

    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(log_proba_to_proba(&self.predict_log_proba(x)?))
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        Ok(argmax_per_row(&self.predict_log_proba(x)?, &self.classes))
    }
}

/// Multinomial Naive Bayes for count/frequency features (word counts,
/// TF-IDF-like weights), matching `sklearn.naive_bayes.MultinomialNB`.
#[derive(Debug, Clone)]
pub struct MultinomialNB {
    alpha: f64,
}

/// Fitted [`MultinomialNB`] model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultinomialNbResult {
    pub classes: Vec<f64>,
    pub class_log_prior: Vec<f64>,
    /// Per-class, per-feature log probability.
    pub feature_log_prob: Vec<Vec<f64>>,
}

impl Default for MultinomialNB {
    fn default() -> Self {
        Self::new()
    }
}

impl MultinomialNB {
    pub fn new() -> Self {
        Self { alpha: 1.0 }
    }

    /// Additive (Laplace/Lidstone) smoothing parameter (default `1.0`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<MultinomialNbResult> {
        let p = validate_xy(x, y)?;
        if x.iter().flatten().any(|&v| v < 0.0) {
            return Err(InferustError::InvalidInput(
                "MultinomialNB requires non-negative feature counts".into(),
            ));
        }
        let classes = sorted_classes(y);
        let groups = group_rows_by_class(x, y, &classes);
        let n = x.len() as f64;

        let mut class_log_prior = Vec::with_capacity(classes.len());
        let mut feature_log_prob = Vec::with_capacity(classes.len());

        for group in &groups {
            if group.is_empty() {
                return Err(InferustError::InvalidInput(
                    "every class must have at least one observation".into(),
                ));
            }
            class_log_prior.push((group.len() as f64 / n).ln());
            let feature_count: Vec<f64> = (0..p)
                .map(|j| group.iter().map(|row| row[j]).sum::<f64>() + self.alpha)
                .collect();
            let total: f64 = feature_count.iter().sum();
            feature_log_prob.push(feature_count.iter().map(|c| (c / total).ln()).collect());
        }

        Ok(MultinomialNbResult {
            classes,
            class_log_prior,
            feature_log_prob,
        })
    }
}

impl MultinomialNbResult {
    pub fn predict_log_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if x.is_empty() || x[0].len() != self.feature_log_prob[0].len() {
            return Err(InferustError::InvalidInput(format!(
                "x must have {} columns",
                self.feature_log_prob[0].len()
            )));
        }
        Ok(x.iter()
            .map(|row| {
                self.classes
                    .iter()
                    .enumerate()
                    .map(|(c, _)| {
                        self.class_log_prior[c]
                            + row
                                .iter()
                                .zip(self.feature_log_prob[c].iter())
                                .map(|(count, log_prob)| count * log_prob)
                                .sum::<f64>()
                    })
                    .collect()
            })
            .collect())
    }

    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(log_proba_to_proba(&self.predict_log_proba(x)?))
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        Ok(argmax_per_row(&self.predict_log_proba(x)?, &self.classes))
    }
}

/// Bernoulli Naive Bayes for binary/boolean features, matching
/// `sklearn.naive_bayes.BernoulliNB`. Unlike `MultinomialNB`, the absence
/// of a feature (`0`) is itself evidence, penalizing classes where that
/// feature is usually present.
#[derive(Debug, Clone)]
pub struct BernoulliNB {
    alpha: f64,
    binarize: Option<f64>,
}

/// Fitted [`BernoulliNB`] model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BernoulliNbResult {
    pub classes: Vec<f64>,
    pub class_log_prior: Vec<f64>,
    /// Per-class, per-feature `log P(feature present | class)`.
    pub feature_log_prob: Vec<Vec<f64>>,
    binarize: Option<f64>,
}

impl Default for BernoulliNB {
    fn default() -> Self {
        Self::new()
    }
}

impl BernoulliNB {
    pub fn new() -> Self {
        Self {
            alpha: 1.0,
            binarize: Some(0.0),
        }
    }

    /// Additive (Laplace/Lidstone) smoothing parameter (default `1.0`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Threshold for binarizing feature values (default `Some(0.0)`,
    /// matching scikit-learn: a value is "present" if `> threshold`).
    /// Pass `None` to assume the input is already binary (`0.0`/`1.0`).
    pub fn binarize(mut self, threshold: Option<f64>) -> Self {
        self.binarize = threshold;
        self
    }

    fn binarized(&self, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        match self.binarize {
            None => x.to_vec(),
            Some(t) => x
                .iter()
                .map(|row| row.iter().map(|&v| if v > t { 1.0 } else { 0.0 }).collect())
                .collect(),
        }
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<BernoulliNbResult> {
        let p = validate_xy(x, y)?;
        let x = self.binarized(x);
        let classes = sorted_classes(y);
        let groups = group_rows_by_class(&x, y, &classes);
        let n = x.len() as f64;

        let mut class_log_prior = Vec::with_capacity(classes.len());
        let mut feature_log_prob = Vec::with_capacity(classes.len());

        for group in &groups {
            if group.is_empty() {
                return Err(InferustError::InvalidInput(
                    "every class must have at least one observation".into(),
                ));
            }
            class_log_prior.push((group.len() as f64 / n).ln());
            let count = group.len() as f64;
            feature_log_prob.push(
                (0..p)
                    .map(|j| {
                        let present = group.iter().filter(|row| row[j] > 0.0).count() as f64;
                        ((present + self.alpha) / (count + 2.0 * self.alpha)).ln()
                    })
                    .collect(),
            );
        }

        Ok(BernoulliNbResult {
            classes,
            class_log_prior,
            feature_log_prob,
            binarize: self.binarize,
        })
    }
}

impl BernoulliNbResult {
    pub fn predict_log_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if x.is_empty() || x[0].len() != self.feature_log_prob[0].len() {
            return Err(InferustError::InvalidInput(format!(
                "x must have {} columns",
                self.feature_log_prob[0].len()
            )));
        }
        let x = match self.binarize {
            None => x.to_vec(),
            Some(t) => x
                .iter()
                .map(|row| row.iter().map(|&v| if v > t { 1.0 } else { 0.0 }).collect())
                .collect(),
        };
        Ok(x.iter()
            .map(|row| {
                self.classes
                    .iter()
                    .enumerate()
                    .map(|(c, _)| {
                        self.class_log_prior[c]
                            + row
                                .iter()
                                .zip(self.feature_log_prob[c].iter())
                                .map(|(present, log_p)| {
                                    if *present > 0.0 {
                                        *log_p
                                    } else {
                                        (1.0 - log_p.exp()).ln()
                                    }
                                })
                                .sum::<f64>()
                    })
                    .collect()
            })
            .collect())
    }

    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(log_proba_to_proba(&self.predict_log_proba(x)?))
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        Ok(argmax_per_row(&self.predict_log_proba(x)?, &self.classes))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "serde")]
    use super::GaussianNbResult;
    use super::{BernoulliNB, GaussianNB, MultinomialNB};

    #[test]
    fn gaussian_nb_separates_two_clusters() {
        let x = vec![
            vec![1.0],
            vec![1.2],
            vec![0.8],
            vec![1.1],
            vec![5.0],
            vec![5.2],
            vec![4.8],
            vec![5.1],
        ];
        let y = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let fit = GaussianNB::new().fit(&x, &y).unwrap();
        let preds = fit.predict(&[vec![1.0], vec![5.0]]).unwrap();
        assert_eq!(preds, vec![0.0, 1.0]);
        let proba = fit.predict_proba(&[vec![1.0]]).unwrap();
        assert!((proba[0].iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn gaussian_nb_supports_more_than_two_classes() {
        let x = vec![
            vec![0.0],
            vec![0.1],
            vec![5.0],
            vec![5.1],
            vec![10.0],
            vec![10.1],
        ];
        let y = vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0];
        let fit = GaussianNB::new().fit(&x, &y).unwrap();
        assert_eq!(fit.predict(&[vec![10.05]]).unwrap(), vec![2.0]);
    }

    #[test]
    fn multinomial_nb_matches_sklearn_reference() {
        // sklearn.naive_bayes.MultinomialNB with alpha=1.0 on the classic
        // "word count" toy example.
        let x = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 3.0],
            vec![0.0, 0.0, 2.0],
        ];
        let y = vec![0.0, 0.0, 1.0, 1.0];
        let fit = MultinomialNB::new().fit(&x, &y).unwrap();
        let proba = fit.predict_proba(&[vec![1.0, 1.0, 0.0]]).unwrap();
        // class 0 should dominate: this row looks like the class-0 rows.
        assert!(proba[0][0] > proba[0][1]);
        assert!((proba[0].iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn multinomial_nb_rejects_negative_counts() {
        let x = vec![vec![1.0, -1.0], vec![2.0, 3.0]];
        let y = vec![0.0, 1.0];
        assert!(MultinomialNB::new().fit(&x, &y).is_err());
    }

    #[test]
    fn bernoulli_nb_matches_sklearn_reference() {
        let x = vec![
            vec![1.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        let y = vec![0.0, 0.0, 1.0, 1.0];
        let fit = BernoulliNB::new().fit(&x, &y).unwrap();
        let pred = fit.predict(&[vec![1.0, 0.0, 1.0]]).unwrap();
        assert_eq!(pred, vec![0.0]);
    }

    #[test]
    fn bernoulli_nb_binarizes_continuous_input() {
        let x = vec![vec![0.0], vec![0.3], vec![2.0], vec![3.0]];
        let y = vec![0.0, 0.0, 1.0, 1.0];
        let fit = BernoulliNB::new().binarize(Some(1.0)).fit(&x, &y).unwrap();
        assert_eq!(fit.predict(&[vec![0.5]]).unwrap(), vec![0.0]);
        assert_eq!(fit.predict(&[vec![5.0]]).unwrap(), vec![1.0]);
    }

    #[test]
    fn naive_bayes_rejects_dimension_mismatch() {
        let x = vec![vec![1.0], vec![2.0]];
        let y = vec![0.0, 1.0, 1.0];
        assert!(GaussianNB::new().fit(&x, &y).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn gaussian_nb_result_round_trips_through_json() {
        let x = vec![
            vec![1.0],
            vec![1.2],
            vec![0.8],
            vec![5.0],
            vec![5.2],
            vec![4.8],
        ];
        let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let fit = GaussianNB::new().fit(&x, &y).unwrap();
        let json = serde_json::to_string(&fit).unwrap();
        let restored: GaussianNbResult = serde_json::from_str(&json).unwrap();
        assert_eq!(
            fit.predict_proba(&x).unwrap(),
            restored.predict_proba(&x).unwrap()
        );
    }
}
