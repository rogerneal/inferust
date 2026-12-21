use crate::error::{InferustError, Result};

#[derive(Debug, Clone)]
pub struct RegressionMetrics {
    pub mae: f64,
    pub mse: f64,
    pub rmse: f64,
    pub mape: f64,
    pub r_squared: f64,
}

#[derive(Debug, Clone)]
pub struct ConfusionMatrix {
    pub threshold: f64,
    pub true_positives: usize,
    pub false_positives: usize,
    pub true_negatives: usize,
    pub false_negatives: usize,
}

#[derive(Debug, Clone)]
pub struct BootstrapInterval {
    pub estimate: f64,
    pub lower: f64,
    pub upper: f64,
}

pub fn regression_metrics(y_true: &[f64], y_pred: &[f64]) -> Result<RegressionMetrics> {
    validate_same_len(y_true, y_pred)?;
    let n = y_true.len() as f64;
    let mean = y_true.iter().sum::<f64>() / n;
    let mae = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(actual, pred)| (actual - pred).abs())
        .sum::<f64>()
        / n;
    let mse = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(actual, pred)| (actual - pred).powi(2))
        .sum::<f64>()
        / n;
    let nonzero_actuals = y_true
        .iter()
        .zip(y_pred.iter())
        .filter(|(actual, _)| actual.abs() > f64::EPSILON)
        .collect::<Vec<_>>();
    let mape = if nonzero_actuals.is_empty() {
        f64::NAN
    } else {
        nonzero_actuals
            .iter()
            .map(|(actual, pred)| ((*actual - *pred) / *actual).abs())
            .sum::<f64>()
            / nonzero_actuals.len() as f64
    };
    let ss_res = y_true
        .iter()
        .zip(y_pred.iter())
        .map(|(actual, pred)| (actual - pred).powi(2))
        .sum::<f64>();
    let ss_tot = y_true
        .iter()
        .map(|actual| (actual - mean).powi(2))
        .sum::<f64>();
    Ok(RegressionMetrics {
        mae,
        mse,
        rmse: mse.sqrt(),
        mape,
        r_squared: 1.0 - ss_res / ss_tot.max(1e-12),
    })
}

pub fn confusion_matrix(
    y_true: &[f64],
    probabilities: &[f64],
    threshold: f64,
) -> Result<ConfusionMatrix> {
    validate_same_len(y_true, probabilities)?;
    if !(0.0..1.0).contains(&threshold) {
        return Err(InferustError::InvalidInput(
            "threshold must be between 0 and 1".into(),
        ));
    }
    let mut matrix = ConfusionMatrix {
        threshold,
        true_positives: 0,
        false_positives: 0,
        true_negatives: 0,
        false_negatives: 0,
    };
    for (actual, probability) in y_true.iter().zip(probabilities.iter()) {
        match (*probability >= threshold, *actual == 1.0) {
            (true, true) => matrix.true_positives += 1,
            (true, false) => matrix.false_positives += 1,
            (false, false) => matrix.true_negatives += 1,
            (false, true) => matrix.false_negatives += 1,
        }
    }
    Ok(matrix)
}

/// A point on the ROC curve, matching `sklearn.metrics.roc_curve`'s
/// `(fpr, tpr, thresholds)` triplet, one point per element.
#[derive(Debug, Clone)]
pub struct RocCurve {
    pub thresholds: Vec<f64>,
    pub false_positive_rate: Vec<f64>,
    pub true_positive_rate: Vec<f64>,
    /// Area under the curve, via the trapezoidal rule.
    pub auc: f64,
}

/// A point on the precision-recall curve, matching
/// `sklearn.metrics.precision_recall_curve`.
#[derive(Debug, Clone)]
pub struct PrecisionRecallCurve {
    pub thresholds: Vec<f64>,
    pub precision: Vec<f64>,
    pub recall: Vec<f64>,
    /// Area under the precision-recall curve (average precision), via the
    /// trapezoidal rule.
    pub average_precision: f64,
}

/// Validates a binary (0/1) response and non-empty, equal-length inputs,
/// shared by [`roc_curve`] and [`precision_recall_curve`].
fn validate_binary_scores(y_true: &[f64], scores: &[f64]) -> Result<()> {
    validate_same_len(y_true, scores)?;
    if let Some(v) = y_true.iter().find(|v| **v != 0.0 && **v != 1.0) {
        return Err(InferustError::InvalidInput(format!(
            "y_true must be 0/1, got {v}"
        )));
    }
    if y_true.iter().all(|&v| v == 0.0) || y_true.iter().all(|&v| v == 1.0) {
        return Err(InferustError::InvalidInput(
            "y_true must contain both classes".into(),
        ));
    }
    Ok(())
}

/// Receiver operating characteristic curve and its area (AUC), matching
/// `sklearn.metrics.roc_curve` / `roc_auc_score`.
///
/// `scores` are the predicted probabilities/decision scores for the
/// positive (`1.0`) class.
pub fn roc_curve(y_true: &[f64], scores: &[f64]) -> Result<RocCurve> {
    validate_binary_scores(y_true, scores)?;
    let n_pos = y_true.iter().filter(|&&v| v == 1.0).count() as f64;
    let n_neg = y_true.len() as f64 - n_pos;

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());

    let mut thresholds = Vec::with_capacity(order.len() + 1);
    let mut fpr = Vec::with_capacity(order.len() + 1);
    let mut tpr = Vec::with_capacity(order.len() + 1);
    thresholds.push(f64::INFINITY);
    fpr.push(0.0);
    tpr.push(0.0);

    let mut tp = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            if y_true[order[j]] == 1.0 {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            j += 1;
        }
        thresholds.push(scores[order[i]]);
        tpr.push(tp / n_pos);
        fpr.push(fp / n_neg);
        i = j;
    }

    let mut auc = 0.0;
    for w in fpr.windows(2).zip(tpr.windows(2)) {
        let (f, t) = w;
        auc += (f[1] - f[0]) * (t[0] + t[1]) / 2.0;
    }

    Ok(RocCurve {
        thresholds,
        false_positive_rate: fpr,
        true_positive_rate: tpr,
        auc,
    })
}

/// Area under the ROC curve alone, matching `sklearn.metrics.roc_auc_score`.
pub fn roc_auc_score(y_true: &[f64], scores: &[f64]) -> Result<f64> {
    roc_curve(y_true, scores).map(|c| c.auc)
}

/// Precision-recall curve and average precision, matching
/// `sklearn.metrics.precision_recall_curve` / `average_precision_score`.
pub fn precision_recall_curve(y_true: &[f64], scores: &[f64]) -> Result<PrecisionRecallCurve> {
    validate_binary_scores(y_true, scores)?;
    let n_pos = y_true.iter().filter(|&&v| v == 1.0).count() as f64;

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());

    // Built in order of decreasing score (strictest threshold first), so
    // recall rises monotonically from 0 toward 1 as the threshold relaxes;
    // the reverse of scikit-learn's own (increasing-threshold) ordering.
    let mut thresholds = Vec::new();
    let mut precision = vec![1.0];
    let mut recall = vec![0.0];

    let mut tp = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j < order.len() && scores[order[j]] == scores[order[i]] {
            if y_true[order[j]] == 1.0 {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            j += 1;
        }
        thresholds.push(scores[order[i]]);
        precision.push(tp / (tp + fp));
        recall.push(tp / n_pos);
        i = j;
    }

    // Average precision, matching `sklearn.metrics.average_precision_score`:
    // a step-function (not trapezoidal) integral, weighting each recall gap
    // by the precision at the point *after* the gap (the more relaxed
    // threshold, i.e. the higher-recall side), since precision is not
    // generally monotonic in recall.
    let mut average_precision = 0.0;
    for k in 1..recall.len() {
        average_precision += (recall[k] - recall[k - 1]) * precision[k];
    }

    // Drop the leading (recall=0, precision=1) sentinel from the returned
    // curve itself; it was only scaffolding for the integral above.
    precision.remove(0);
    recall.remove(0);

    Ok(PrecisionRecallCurve {
        thresholds,
        precision,
        recall,
        average_precision,
    })
}

/// Binary cross-entropy (log) loss, matching `sklearn.metrics.log_loss`.
/// `probabilities` are clipped to `[eps, 1 - eps]` before taking logs, as
/// scikit-learn does, to avoid `-inf` on a perfectly confident wrong guess.
pub fn log_loss(y_true: &[f64], probabilities: &[f64]) -> Result<f64> {
    validate_binary_scores(y_true, probabilities)?;
    let eps = 1e-15;
    let n = y_true.len() as f64;
    let sum: f64 = y_true
        .iter()
        .zip(probabilities.iter())
        .map(|(&y, &p)| {
            let p = p.clamp(eps, 1.0 - eps);
            -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
        })
        .sum();
    Ok(sum / n)
}

/// Brier score (mean squared error of predicted probabilities against the
/// 0/1 outcome), matching `sklearn.metrics.brier_score_loss`.
pub fn brier_score_loss(y_true: &[f64], probabilities: &[f64]) -> Result<f64> {
    validate_same_len(y_true, probabilities)?;
    if let Some(v) = y_true.iter().find(|v| **v != 0.0 && **v != 1.0) {
        return Err(InferustError::InvalidInput(format!(
            "y_true must be 0/1, got {v}"
        )));
    }
    let n = y_true.len() as f64;
    let sum: f64 = y_true
        .iter()
        .zip(probabilities.iter())
        .map(|(&y, &p)| (p - y).powi(2))
        .sum();
    Ok(sum / n)
}

pub fn bootstrap_mean_interval(
    data: &[f64],
    resamples: usize,
    alpha: f64,
) -> Result<BootstrapInterval> {
    if data.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if resamples < 2 {
        return Err(InferustError::InsufficientData {
            needed: 2,
            got: resamples,
        });
    }
    if !(0.0..1.0).contains(&alpha) {
        return Err(InferustError::InvalidInput(
            "alpha must be between 0 and 1".into(),
        ));
    }
    let estimate = data.iter().sum::<f64>() / data.len() as f64;
    let mut rng = Lcg::new(0x5eed_u64);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut total = 0.0;
        for _ in 0..data.len() {
            total += data[rng.next_index(data.len())];
        }
        means.push(total / data.len() as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lower_idx = ((alpha / 2.0) * (resamples - 1) as f64).round() as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * (resamples - 1) as f64).round() as usize;
    Ok(BootstrapInterval {
        estimate,
        lower: means[lower_idx],
        upper: means[upper_idx],
    })
}

// ── Cross-validation utilities ─────────────────────────────────────────────

/// Split `n` observation indices into `k` folds, matching
/// `sklearn.model_selection.KFold`. Returns `(train_indices, test_indices)`
/// for each of the `k` folds.
pub fn k_fold_split(
    n: usize,
    k: usize,
    shuffle: bool,
    seed: u64,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 || k > n {
        return Err(InferustError::InvalidInput(format!(
            "k must be in 2..={n}, got {k}"
        )));
    }
    let mut order: Vec<usize> = (0..n).collect();
    if shuffle {
        let mut rng = Lcg::new(seed);
        for i in (1..n).rev() {
            let j = rng.next_index(i + 1);
            order.swap(i, j);
        }
    }
    let base = n / k;
    let remainder = n % k;
    let mut folds = Vec::with_capacity(k);
    let mut start = 0;
    for fold in 0..k {
        let size = base + usize::from(fold < remainder);
        let test: Vec<usize> = order[start..start + size].to_vec();
        let train: Vec<usize> = order[..start]
            .iter()
            .chain(order[start + size..].iter())
            .copied()
            .collect();
        folds.push((train, test));
        start += size;
    }
    Ok(folds)
}

/// Split `n` observation indices into train/test index sets, matching
/// `sklearn.model_selection.train_test_split`.
pub fn train_test_split(
    n: usize,
    test_fraction: f64,
    shuffle: bool,
    seed: u64,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !(0.0..1.0).contains(&test_fraction) {
        return Err(InferustError::InvalidInput(
            "test_fraction must be in (0, 1)".into(),
        ));
    }
    if n < 2 {
        return Err(InferustError::InsufficientData { needed: 2, got: n });
    }
    let mut order: Vec<usize> = (0..n).collect();
    if shuffle {
        let mut rng = Lcg::new(seed);
        for i in (1..n).rev() {
            let j = rng.next_index(i + 1);
            order.swap(i, j);
        }
    }
    let n_test = ((n as f64) * test_fraction)
        .round()
        .clamp(1.0, (n - 1) as f64) as usize;
    let test = order[..n_test].to_vec();
    let train = order[n_test..].to_vec();
    Ok((train, test))
}

/// Run `k`-fold cross-validation for a generic `fit_predict` routine and
/// return the per-fold metric score, matching
/// `sklearn.model_selection.cross_val_score` in spirit.
pub fn cross_val_score<F, M>(
    x: &[Vec<f64>],
    y: &[f64],
    k: usize,
    shuffle: bool,
    seed: u64,
    fit_predict: F,
    metric: M,
) -> Result<Vec<f64>>
where
    F: Fn(&[Vec<f64>], &[f64], &[Vec<f64>]) -> Result<Vec<f64>>,
    M: Fn(&[f64], &[f64]) -> f64,
{
    if x.len() != y.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: y.len(),
        });
    }
    let folds = k_fold_split(y.len(), k, shuffle, seed)?;
    folds
        .into_iter()
        .map(|(train_idx, test_idx)| {
            let x_train: Vec<Vec<f64>> = train_idx.iter().map(|&i| x[i].clone()).collect();
            let y_train: Vec<f64> = train_idx.iter().map(|&i| y[i]).collect();
            let x_test: Vec<Vec<f64>> = test_idx.iter().map(|&i| x[i].clone()).collect();
            let y_test: Vec<f64> = test_idx.iter().map(|&i| y[i]).collect();
            let preds = fit_predict(&x_train, &y_train, &x_test)?;
            Ok(metric(&y_test, &preds))
        })
        .collect()
}

/// Output of [`grid_search`]: the best-scoring candidate and the full grid
/// of mean cross-validated scores, in the order `params` was given.
#[derive(Debug, Clone)]
pub struct GridSearchResult<P> {
    pub best_params: P,
    pub best_score: f64,
    /// `(params, mean_cv_score)` for every candidate tried, in order.
    pub cv_scores: Vec<(P, f64)>,
}

/// Generic hyperparameter search: cross-validates `fit_predict` for every
/// candidate in `params` and returns the best by mean score, matching
/// `sklearn.model_selection.GridSearchCV` in spirit (exhaustive search
/// over an explicit candidate list, rather than sklearn's declarative
/// parameter grid).
///
/// `fit_predict(params, x_train, y_train, x_test)` must fit on the
/// training fold and return predictions for the test fold; `metric` must
/// be "higher is better" (negate a loss before passing it in, as with
/// [`cross_val_score`]). Unlike the purpose-built
/// [`crate::regression::RidgeCV`] etc., this works with *any* estimator —
/// not just the regularized-regression family — since `P` can be any
/// `Clone` type (a struct of hyperparameters, a tuple, a single `f64`).
///
/// ```
/// use inferust::evaluation::grid_search;
/// use inferust::regression::Ridge;
///
/// let x = vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0], vec![6.0]];
/// let y = vec![2.1, 3.9, 6.2, 7.8, 10.1, 12.0];
/// let alphas = vec![0.01, 0.1, 1.0, 10.0];
/// let result = grid_search(
///     &x, &y, &alphas, 3, true, 0,
///     |alpha, x_train, y_train, x_test| Ridge::new(*alpha).fit(x_train, y_train)?.predict(x_test),
///     |y_true, y_pred| {
///         -y_true.iter().zip(y_pred).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y_true.len() as f64
///     },
/// ).unwrap();
/// assert!(result.cv_scores.len() == 4);
/// ```
#[allow(clippy::too_many_arguments)]
pub fn grid_search<P, F, M>(
    x: &[Vec<f64>],
    y: &[f64],
    params: &[P],
    k: usize,
    shuffle: bool,
    seed: u64,
    fit_predict: F,
    metric: M,
) -> Result<GridSearchResult<P>>
where
    P: Clone,
    F: Fn(&P, &[Vec<f64>], &[f64], &[Vec<f64>]) -> Result<Vec<f64>>,
    M: Fn(&[f64], &[f64]) -> f64,
{
    if params.is_empty() {
        return Err(InferustError::InvalidInput(
            "params must not be empty".into(),
        ));
    }
    let mut cv_scores = Vec::with_capacity(params.len());
    for p in params {
        let scores = cross_val_score(
            x,
            y,
            k,
            shuffle,
            seed,
            |xt, yt, xv| fit_predict(p, xt, yt, xv),
            &metric,
        )?;
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        cv_scores.push((p.clone(), mean));
    }
    let (best_params, best_score) = cv_scores
        .iter()
        .cloned()
        .fold(None, |best: Option<(P, f64)>, (p, s)| match best {
            Some((_, best_s)) if best_s >= s => best,
            _ => Some((p, s)),
        })
        .expect("params was checked non-empty above");
    Ok(GridSearchResult {
        best_params,
        best_score,
        cv_scores,
    })
}

// ── Generic bootstrap and permutation testing ──────────────────────────────

/// Bootstrap confidence interval for an arbitrary statistic (not just the
/// mean), matching `scipy.stats.bootstrap` in spirit (percentile method).
pub fn bootstrap_statistic_interval<S>(
    data: &[f64],
    statistic: S,
    resamples: usize,
    alpha: f64,
    seed: u64,
) -> Result<BootstrapInterval>
where
    S: Fn(&[f64]) -> f64,
{
    if data.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if resamples < 2 {
        return Err(InferustError::InsufficientData {
            needed: 2,
            got: resamples,
        });
    }
    if !(0.0..1.0).contains(&alpha) {
        return Err(InferustError::InvalidInput(
            "alpha must be between 0 and 1".into(),
        ));
    }
    let estimate = statistic(data);
    let mut rng = Lcg::new(seed);
    let mut stats = Vec::with_capacity(resamples);
    let mut sample = vec![0.0; data.len()];
    for _ in 0..resamples {
        for slot in sample.iter_mut() {
            *slot = data[rng.next_index(data.len())];
        }
        stats.push(statistic(&sample));
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lower_idx = ((alpha / 2.0) * (resamples - 1) as f64).round() as usize;
    let upper_idx = ((1.0 - alpha / 2.0) * (resamples - 1) as f64).round() as usize;
    Ok(BootstrapInterval {
        estimate,
        lower: stats[lower_idx],
        upper: stats[upper_idx],
    })
}

/// Two-sample permutation test for a difference-in-statistic null
/// hypothesis, matching `scipy.stats.permutation_test` in spirit. Returns
/// `(observed_statistic, p_value)` for a two-sided test.
pub fn permutation_test<S>(
    group_a: &[f64],
    group_b: &[f64],
    statistic: S,
    n_permutations: usize,
    seed: u64,
) -> Result<(f64, f64)>
where
    S: Fn(&[f64], &[f64]) -> f64,
{
    if group_a.is_empty() || group_b.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    if n_permutations == 0 {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    let observed = statistic(group_a, group_b);
    let mut pooled: Vec<f64> = group_a.iter().chain(group_b.iter()).copied().collect();
    let n_a = group_a.len();
    let mut rng = Lcg::new(seed);
    let mut extreme_count = 0usize;
    for _ in 0..n_permutations {
        for i in (1..pooled.len()).rev() {
            let j = rng.next_index(i + 1);
            pooled.swap(i, j);
        }
        let perm_stat = statistic(&pooled[..n_a], &pooled[n_a..]);
        if perm_stat.abs() >= observed.abs() {
            extreme_count += 1;
        }
    }
    let p_value = (extreme_count as f64 + 1.0) / (n_permutations as f64 + 1.0);
    Ok((observed, p_value))
}

/// Per-feature permutation importance, matching
/// `sklearn.inspection.permutation_importance`.
#[derive(Debug, Clone)]
pub struct PermutationImportance {
    /// Mean importance per feature, in column order: how much `metric`
    /// drops (for a "higher is better" metric) when that column is
    /// independently shuffled, averaged over `n_repeats` shuffles.
    pub importances_mean: Vec<f64>,
    /// Standard deviation of each feature's importance across repeats.
    pub importances_std: Vec<f64>,
}

/// Model-agnostic feature importance: for each column of `x` in turn,
/// shuffle that column (breaking its relationship with `y` while leaving
/// its marginal distribution and every other column untouched), re-run
/// `predict`, and see how much worse `metric(y, predictions)` gets.
/// Repeated `n_repeats` times per feature for a mean and standard
/// deviation, matching `sklearn.inspection.permutation_importance`'s
/// default behavior.
///
/// `predict` and `metric` take ordinary slices, so this works with any
/// already-fitted estimator and any of this module's own metrics (or a
/// custom closure) — not just tree-based models, unlike the Gini-based
/// `feature_importances` on [`crate::tree::DecisionTreeResult`] etc.
/// `metric` must be "higher is better"; for a "lower is better" loss
/// (e.g. [`log_loss`]), negate it before passing it in.
pub fn permutation_importance<P, M>(
    x: &[Vec<f64>],
    y: &[f64],
    predict: P,
    metric: M,
    n_repeats: usize,
    seed: u64,
) -> Result<PermutationImportance>
where
    P: Fn(&[Vec<f64>]) -> Vec<f64>,
    M: Fn(&[f64], &[f64]) -> f64,
{
    if x.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    let p = x[0].len();
    if p == 0 {
        return Err(InferustError::InvalidInput(
            "x must have at least one column".into(),
        ));
    }
    if x.len() != y.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: x.len(),
            y_len: y.len(),
        });
    }
    if n_repeats == 0 {
        return Err(InferustError::InvalidInput(
            "n_repeats must be at least 1".into(),
        ));
    }

    let baseline = metric(y, &predict(x));
    let mut rng = Lcg::new(seed);
    let mut importances_mean = Vec::with_capacity(p);
    let mut importances_std = Vec::with_capacity(p);

    for j in 0..p {
        let mut drops = Vec::with_capacity(n_repeats);
        let mut permuted = x.to_vec();
        let mut column: Vec<f64> = x.iter().map(|row| row[j]).collect();
        for _ in 0..n_repeats {
            for i in (1..column.len()).rev() {
                let k = rng.next_index(i + 1);
                column.swap(i, k);
            }
            for (row, &value) in permuted.iter_mut().zip(column.iter()) {
                row[j] = value;
            }
            let score = metric(y, &predict(&permuted));
            drops.push(baseline - score);
        }
        let mean = drops.iter().sum::<f64>() / n_repeats as f64;
        let variance = drops.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n_repeats as f64;
        importances_mean.push(mean);
        importances_std.push(variance.sqrt());
    }

    Ok(PermutationImportance {
        importances_mean,
        importances_std,
    })
}

fn validate_same_len(left: &[f64], right: &[f64]) -> Result<()> {
    if left.len() != right.len() {
        return Err(InferustError::DimensionMismatch {
            x_rows: right.len(),
            y_len: left.len(),
        });
    }
    if left.is_empty() {
        return Err(InferustError::InsufficientData { needed: 1, got: 0 });
    }
    Ok(())
}

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_index(&mut self, len: usize) -> usize {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.state >> 32) as usize) % len
    }
}

#[cfg(test)]
mod tests {
    use super::{bootstrap_mean_interval, confusion_matrix, regression_metrics};

    #[test]
    fn computes_evaluation_metrics() {
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let pred = vec![1.1, 1.9, 3.2, 3.8];
        let metrics = regression_metrics(&y, &pred).unwrap();
        assert!(metrics.rmse > 0.0);
        let matrix = confusion_matrix(&[0.0, 1.0, 1.0], &[0.2, 0.7, 0.4], 0.5).unwrap();
        assert_eq!(matrix.true_positives, 1);
        let interval = bootstrap_mean_interval(&y, 50, 0.05).unwrap();
        assert!(interval.lower <= interval.upper);
    }

    #[test]
    fn regression_metrics_handles_zero_actual_mape() {
        let metrics = regression_metrics(&[0.0, 0.0], &[0.1, 0.2]).unwrap();
        assert!(metrics.mape.is_nan());
    }

    #[test]
    fn k_fold_split_covers_every_index_exactly_once_as_test() {
        let folds = super::k_fold_split(10, 3, false, 0).unwrap();
        assert_eq!(folds.len(), 3);
        let mut seen: Vec<usize> = folds.iter().flat_map(|(_, test)| test.clone()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
        for (train, test) in &folds {
            assert_eq!(train.len() + test.len(), 10);
        }
    }

    #[test]
    fn k_fold_split_rejects_invalid_k() {
        assert!(super::k_fold_split(5, 1, false, 0).is_err());
        assert!(super::k_fold_split(5, 6, false, 0).is_err());
    }

    #[test]
    fn train_test_split_sizes_and_disjointness() {
        let (train, test) = super::train_test_split(20, 0.25, true, 7).unwrap();
        assert_eq!(train.len() + test.len(), 20);
        assert_eq!(test.len(), 5);
        let train_set: std::collections::HashSet<_> = train.iter().collect();
        assert!(test.iter().all(|t| !train_set.contains(t)));
    }

    #[test]
    fn cross_val_score_runs_ols_like_fit_predict() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| 2.0 * i as f64 + 1.0).collect();
        let scores = super::cross_val_score(
            &x,
            &y,
            4,
            false,
            0,
            |x_train, y_train, x_test| {
                // Trivial closed-form simple linear regression fit_predict.
                let n = y_train.len() as f64;
                let xm = x_train.iter().map(|r| r[0]).sum::<f64>() / n;
                let ym = y_train.iter().sum::<f64>() / n;
                let num: f64 = x_train
                    .iter()
                    .zip(y_train.iter())
                    .map(|(r, yv)| (r[0] - xm) * (yv - ym))
                    .sum();
                let den: f64 = x_train.iter().map(|r| (r[0] - xm).powi(2)).sum();
                let slope = num / den.max(1e-12);
                let intercept = ym - slope * xm;
                Ok(x_test.iter().map(|r| intercept + slope * r[0]).collect())
            },
            |y_true, y_pred| {
                y_true
                    .iter()
                    .zip(y_pred.iter())
                    .map(|(a, p)| (a - p).powi(2))
                    .sum::<f64>()
                    / y_true.len() as f64
            },
        )
        .unwrap();
        assert_eq!(scores.len(), 4);
        for s in scores {
            assert!(
                s < 1e-6,
                "expected near-zero MSE on an exact linear fit, got {s}"
            );
        }
    }

    #[test]
    fn bootstrap_statistic_interval_matches_mean_helper() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let via_mean = super::bootstrap_mean_interval(&data, 500, 0.05).unwrap();
        let via_generic = super::bootstrap_statistic_interval(
            &data,
            |d| d.iter().sum::<f64>() / d.len() as f64,
            500,
            0.05,
            0x5eed_u64,
        )
        .unwrap();
        assert!((via_mean.estimate - via_generic.estimate).abs() < 1e-9);
        assert!((via_mean.lower - via_generic.lower).abs() < 1e-9);
        assert!((via_mean.upper - via_generic.upper).abs() < 1e-9);
    }

    #[test]
    fn permutation_test_detects_real_mean_shift() {
        let a: Vec<f64> = (0..30).map(|i| i as f64 / 10.0).collect();
        let b: Vec<f64> = (0..30).map(|i| i as f64 / 10.0 + 5.0).collect();
        let mean_diff = |g1: &[f64], g2: &[f64]| {
            g1.iter().sum::<f64>() / g1.len() as f64 - g2.iter().sum::<f64>() / g2.len() as f64
        };
        let (observed, p) = super::permutation_test(&a, &b, mean_diff, 2000, 1).unwrap();
        assert!((observed + 5.0).abs() < 1e-9);
        assert!(p < 0.01);
    }

    #[test]
    fn permutation_test_null_case_gives_large_p_value() {
        let a: Vec<f64> = (0..40).map(|i| (i % 7) as f64).collect();
        let b: Vec<f64> = (0..40).map(|i| ((i + 3) % 7) as f64).collect();
        let mean_diff = |g1: &[f64], g2: &[f64]| {
            g1.iter().sum::<f64>() / g1.len() as f64 - g2.iter().sum::<f64>() / g2.len() as f64
        };
        let (_, p) = super::permutation_test(&a, &b, mean_diff, 2000, 2).unwrap();
        assert!(p > 0.1);
    }

    #[test]
    fn roc_auc_score_matches_sklearn_reference() {
        let y = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        let scores = vec![
            0.1, 0.4, 0.35, 0.8, 0.65, 0.9, 0.2, 0.3, 0.7, 0.5, 0.6, 0.45, 0.55, 0.75, 0.15,
        ];
        let auc = super::roc_auc_score(&y, &scores).unwrap();
        assert!((auc - 0.767_857_142_857_142_9).abs() < 1e-9);
    }

    #[test]
    fn roc_auc_score_is_one_for_a_perfect_separator() {
        let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let scores = vec![0.1, 0.2, 0.3, 0.7, 0.8, 0.9];
        let auc = super::roc_auc_score(&y, &scores).unwrap();
        assert!((auc - 1.0).abs() < 1e-12);
    }

    #[test]
    fn roc_auc_score_is_half_for_random_scores_tied_at_one_value() {
        let y = vec![0.0, 1.0, 0.0, 1.0];
        let scores = vec![0.5, 0.5, 0.5, 0.5];
        let auc = super::roc_auc_score(&y, &scores).unwrap();
        assert!((auc - 0.5).abs() < 1e-12);
    }

    #[test]
    fn roc_auc_score_rejects_a_single_class_response() {
        let err = super::roc_auc_score(&[1.0, 1.0, 1.0], &[0.1, 0.5, 0.9]).unwrap_err();
        assert!(format!("{err}").contains("both classes"));
    }

    #[test]
    fn precision_recall_curve_average_precision_matches_sklearn_reference() {
        let y = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        let scores = vec![
            0.1, 0.4, 0.35, 0.8, 0.65, 0.9, 0.2, 0.3, 0.7, 0.5, 0.6, 0.45, 0.55, 0.75, 0.15,
        ];
        let curve = super::precision_recall_curve(&y, &scores).unwrap();
        assert!((curve.average_precision - 0.776_271_645_021_645).abs() < 1e-9);
        assert_eq!(curve.precision.len(), curve.recall.len());
    }

    #[test]
    fn log_loss_matches_sklearn_reference() {
        let y = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        let p = vec![
            0.1, 0.4, 0.35, 0.8, 0.65, 0.9, 0.2, 0.3, 0.7, 0.5, 0.6, 0.45, 0.55, 0.75, 0.15,
        ];
        let loss = super::log_loss(&y, &p).unwrap();
        assert!((loss - 0.563_015_247_698_165_8).abs() < 1e-9);
    }

    #[test]
    fn log_loss_is_zero_for_perfectly_confident_correct_predictions() {
        let loss = super::log_loss(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
        assert!(loss.abs() < 1e-9);
    }

    #[test]
    fn brier_score_loss_matches_sklearn_reference() {
        let y = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        let p = vec![
            0.1, 0.4, 0.35, 0.8, 0.65, 0.9, 0.2, 0.3, 0.7, 0.5, 0.6, 0.45, 0.55, 0.75, 0.15,
        ];
        let brier = super::brier_score_loss(&y, &p).unwrap();
        assert!((brier - 0.192_333_333_333_333_38).abs() < 1e-9);
    }

    #[test]
    fn brier_score_loss_is_zero_for_perfect_predictions() {
        let brier = super::brier_score_loss(&[0.0, 1.0, 1.0], &[0.0, 1.0, 1.0]).unwrap();
        assert!(brier.abs() < 1e-12);
    }

    #[test]
    fn permutation_importance_ranks_the_dominant_feature_first() {
        let x: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![i as f64 / 5.0, ((i * 37) % 11) as f64])
            .collect();
        let y: Vec<f64> = x.iter().map(|r| 3.0 + 2.0 * r[0] + 0.001 * r[1]).collect();
        let coefs = [3.0, 2.0, 0.001];
        let predict = move |x: &[Vec<f64>]| -> Vec<f64> {
            x.iter()
                .map(|row| coefs[0] + coefs[1] * row[0] + coefs[2] * row[1])
                .collect()
        };
        let neg_mse = |y_true: &[f64], y_pred: &[f64]| -> f64 {
            -super::regression_metrics(y_true, y_pred).unwrap().mse
        };
        let result = super::permutation_importance(&x, &y, predict, neg_mse, 50, 0).unwrap();
        assert_eq!(result.importances_mean.len(), 2);
        assert!(result.importances_mean[0] > 1000.0 * result.importances_mean[1]);
        assert!(result.importances_mean[0] > 0.0);
    }

    #[test]
    fn permutation_importance_is_near_zero_for_an_irrelevant_feature() {
        let x: Vec<Vec<f64>> = (0..60)
            .map(|i| vec![i as f64 / 7.0, ((i * 53) % 17) as f64])
            .collect();
        // y depends only on column 0; column 1 is pure noise the model ignores.
        let predict = |x: &[Vec<f64>]| -> Vec<f64> { x.iter().map(|row| 5.0 * row[0]).collect() };
        let y: Vec<f64> = x.iter().map(|r| 5.0 * r[0]).collect();
        let neg_mse = |y_true: &[f64], y_pred: &[f64]| -> f64 {
            -super::regression_metrics(y_true, y_pred).unwrap().mse
        };
        let result = super::permutation_importance(&x, &y, predict, neg_mse, 30, 1).unwrap();
        assert!(result.importances_mean[1].abs() < 1e-9);
        assert!(result.importances_mean[0] > 0.0);
    }

    #[test]
    fn grid_search_matches_ridgecv_choice() {
        use crate::regression::{Ridge, RidgeCV};

        let x: Vec<Vec<f64>> = (1..=40)
            .map(|i| vec![i as f64 / 5.0, (i as f64 / 5.0).sin()])
            .collect();
        let y: Vec<f64> = x.iter().map(|r| 3.0 + 2.0 * r[0] - 0.5 * r[1]).collect();
        let alphas = vec![0.001, 0.01, 0.1, 1.0, 10.0];

        let ridge_cv = RidgeCV::new(alphas.clone())
            .k_folds(5)
            .seed(42)
            .fit(&x, &y)
            .unwrap();

        let gs = super::grid_search(
            &x,
            &y,
            &alphas,
            5,
            true,
            42,
            |alpha, xt, yt, xv| Ridge::new(*alpha).fit(xt, yt)?.predict(xv),
            |yt, yp| {
                -yt.iter().zip(yp).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / yt.len() as f64
            },
        )
        .unwrap();

        assert!((gs.best_params - ridge_cv.alpha).abs() < 1e-12);
        assert_eq!(gs.cv_scores.len(), alphas.len());
    }

    #[test]
    fn grid_search_rejects_empty_params() {
        let x = vec![vec![1.0], vec![2.0], vec![3.0]];
        let y = vec![1.0, 2.0, 3.0];
        let empty: Vec<f64> = vec![];
        let result = super::grid_search(
            &x,
            &y,
            &empty,
            2,
            false,
            0,
            |_, _, _, xv: &[Vec<f64>]| Ok(vec![0.0; xv.len()]),
            |_, _| 0.0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn permutation_importance_rejects_dimension_mismatch() {
        let x = vec![vec![1.0], vec![2.0]];
        let y = vec![1.0, 2.0, 3.0];
        let predict = |x: &[Vec<f64>]| -> Vec<f64> { x.iter().map(|r| r[0]).collect() };
        let identity = |_: &[f64], _: &[f64]| -> f64 { 0.0 };
        assert!(super::permutation_importance(&x, &y, predict, identity, 5, 0).is_err());
    }
}
