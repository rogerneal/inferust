//! CART decision trees and random forests for regression and binary
//! classification, matching `sklearn.tree.DecisionTreeRegressor` /
//! `DecisionTreeClassifier` and `sklearn.ensemble.RandomForestRegressor` /
//! `RandomForestClassifier` in spirit (greedy, axis-aligned splits;
//! variance / Gini impurity criteria).

use crate::error::{InferustError, Result};

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Node {
    Leaf {
        value: f64,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: Box<Node>,
        right: Box<Node>,
    },
}

fn predict_one(node: &Node, row: &[f64]) -> f64 {
    match node {
        Node::Leaf { value } => *value,
        Node::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            if row[*feature] <= *threshold {
                predict_one(left, row)
            } else {
                predict_one(right, row)
            }
        }
    }
}

fn feature_importance_into(node: &Node, n_total: usize, importance: &mut [f64], weight: f64) {
    if let Node::Split {
        feature,
        left,
        right,
        ..
    } = node
    {
        importance[*feature] += weight / n_total as f64;
        feature_importance_into(left, n_total, importance, weight);
        feature_importance_into(right, n_total, importance, weight);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Criterion {
    Variance,
    Gini,
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecisionTreeResult {
    root: Node,
    n_features: usize,
    pub feature_importances: Vec<f64>,
}

impl DecisionTreeResult {
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        x.iter()
            .map(|row| {
                if row.len() != self.n_features {
                    return Err(InferustError::InvalidInput(format!(
                        "expected {} features, got {}",
                        self.n_features,
                        row.len()
                    )));
                }
                Ok(predict_one(&self.root, row))
            })
            .collect()
    }
}

struct TreeBuilder {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
    criterion: Criterion,
    max_features: Option<usize>,
    rng: Option<std::cell::RefCell<SplitMix64>>,
}

impl TreeBuilder {
    fn build(&self, x: &[Vec<f64>], y: &[f64], indices: &[usize], depth: usize) -> Node {
        let n = indices.len();
        let leaf_value = match self.criterion {
            Criterion::Variance => mean_of(y, indices),
            Criterion::Gini => majority_class(y, indices),
        };

        if depth >= self.max_depth || n < self.min_samples_split || is_pure(y, indices) {
            return Node::Leaf { value: leaf_value };
        }

        match self.best_split(x, y, indices) {
            Some((feature, threshold, left_idx, right_idx)) => {
                let left = self.build(x, y, &left_idx, depth + 1);
                let right = self.build(x, y, &right_idx, depth + 1);
                Node::Split {
                    feature,
                    threshold,
                    left: Box::new(left),
                    right: Box::new(right),
                }
            }
            None => Node::Leaf { value: leaf_value },
        }
    }

    fn best_split(
        &self,
        x: &[Vec<f64>],
        y: &[f64],
        indices: &[usize],
    ) -> Option<(usize, f64, Vec<usize>, Vec<usize>)> {
        let n_features = x[0].len();
        let candidate_features: Vec<usize> = match (&self.max_features, &self.rng) {
            (Some(m), Some(rng)) => {
                let m = (*m).min(n_features).max(1);
                let mut all: Vec<usize> = (0..n_features).collect();
                let mut rng = rng.borrow_mut();
                for i in (1..n_features).rev() {
                    let j = rng.next_usize(i + 1);
                    all.swap(i, j);
                }
                all.truncate(m);
                all
            }
            _ => (0..n_features).collect(),
        };

        let parent_impurity = impurity(y, indices, self.criterion);
        type SplitCandidate = (usize, f64, f64, Vec<usize>, Vec<usize>);
        let mut best: Option<SplitCandidate> = None;

        for &feature in &candidate_features {
            let mut sorted = indices.to_vec();
            sorted.sort_by(|&a, &b| x[a][feature].partial_cmp(&x[b][feature]).unwrap());
            let n = sorted.len();
            for i in 1..n {
                let (a, b) = (sorted[i - 1], sorted[i]);
                if x[a][feature] == x[b][feature] {
                    continue;
                }
                let left_idx = &sorted[..i];
                let right_idx = &sorted[i..];
                if left_idx.len() < self.min_samples_leaf || right_idx.len() < self.min_samples_leaf
                {
                    continue;
                }
                let left_imp = impurity(y, left_idx, self.criterion);
                let right_imp = impurity(y, right_idx, self.criterion);
                let weighted = (left_idx.len() as f64 * left_imp
                    + right_idx.len() as f64 * right_imp)
                    / n as f64;
                let gain = parent_impurity - weighted;
                let threshold = (x[a][feature] + x[b][feature]) / 2.0;
                if best
                    .as_ref()
                    .map(|(_, _, best_gain, _, _)| gain > *best_gain)
                    .unwrap_or(true)
                    && gain > 1e-12
                {
                    best = Some((
                        feature,
                        threshold,
                        gain,
                        left_idx.to_vec(),
                        right_idx.to_vec(),
                    ));
                }
            }
        }

        best.map(|(f, t, _, l, r)| (f, t, l, r))
    }
}

fn mean_of(y: &[f64], indices: &[usize]) -> f64 {
    indices.iter().map(|&i| y[i]).sum::<f64>() / indices.len() as f64
}

fn majority_class(y: &[f64], indices: &[usize]) -> f64 {
    let positive = indices.iter().filter(|&&i| y[i] >= 0.5).count();
    if positive * 2 >= indices.len() {
        1.0
    } else {
        0.0
    }
}

fn is_pure(y: &[f64], indices: &[usize]) -> bool {
    let first = y[indices[0]];
    indices.iter().all(|&i| (y[i] - first).abs() < 1e-12)
}

fn impurity(y: &[f64], indices: &[usize], criterion: Criterion) -> f64 {
    match criterion {
        Criterion::Variance => {
            let m = mean_of(y, indices);
            indices.iter().map(|&i| (y[i] - m).powi(2)).sum::<f64>() / indices.len() as f64
        }
        Criterion::Gini => {
            let p = indices.iter().filter(|&&i| y[i] >= 0.5).count() as f64 / indices.len() as f64;
            1.0 - p * p - (1.0 - p) * (1.0 - p)
        }
    }
}

fn validate_inputs(x: &[Vec<f64>], y: &[f64]) -> Result<usize> {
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
    Ok(k)
}

macro_rules! tree_builder_methods {
    () => {
        pub fn max_depth(mut self, max_depth: usize) -> Self {
            self.max_depth = max_depth;
            self
        }

        pub fn min_samples_split(mut self, min_samples_split: usize) -> Self {
            self.min_samples_split = min_samples_split.max(2);
            self
        }

        pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
            self.min_samples_leaf = min_samples_leaf.max(1);
            self
        }
    };
}

/// CART regression tree (squared-error / variance reduction criterion).
#[derive(Debug, Clone)]
pub struct DecisionTreeRegressor {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeRegressor {
    pub fn new() -> Self {
        Self {
            max_depth: 10,
            min_samples_split: 2,
            min_samples_leaf: 1,
        }
    }

    tree_builder_methods!();

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<DecisionTreeResult> {
        let k = validate_inputs(x, y)?;
        let builder = TreeBuilder {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            criterion: Criterion::Variance,
            max_features: None,
            rng: None,
        };
        let indices: Vec<usize> = (0..y.len()).collect();
        let root = builder.build(x, y, &indices, 0);
        let mut importances = vec![0.0; k];
        feature_importance_into(&root, y.len(), &mut importances, 1.0);
        let total: f64 = importances.iter().sum();
        if total > 1e-15 {
            importances.iter_mut().for_each(|v| *v /= total);
        }
        Ok(DecisionTreeResult {
            root,
            n_features: k,
            feature_importances: importances,
        })
    }
}

/// CART classification tree for a binary (0/1) response (Gini impurity).
#[derive(Debug, Clone)]
pub struct DecisionTreeClassifier {
    max_depth: usize,
    min_samples_split: usize,
    min_samples_leaf: usize,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeClassifier {
    pub fn new() -> Self {
        Self {
            max_depth: 10,
            min_samples_split: 2,
            min_samples_leaf: 1,
        }
    }

    tree_builder_methods!();

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<DecisionTreeResult> {
        let k = validate_inputs(x, y)?;
        if y.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(InferustError::InvalidInput(
                "DecisionTreeClassifier requires a binary (0/1) response".into(),
            ));
        }
        let builder = TreeBuilder {
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            criterion: Criterion::Gini,
            max_features: None,
            rng: None,
        };
        let indices: Vec<usize> = (0..y.len()).collect();
        let root = builder.build(x, y, &indices, 0);
        let mut importances = vec![0.0; k];
        feature_importance_into(&root, y.len(), &mut importances, 1.0);
        let total: f64 = importances.iter().sum();
        if total > 1e-15 {
            importances.iter_mut().for_each(|v| *v /= total);
        }
        Ok(DecisionTreeResult {
            root,
            n_features: k,
            feature_importances: importances,
        })
    }
}

// ── Random forest (bagging + feature subsampling) ──────────────────────────

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomForestResult {
    trees: Vec<DecisionTreeResult>,
    n_features: usize,
    classifier: bool,
    pub feature_importances: Vec<f64>,
}

impl RandomForestResult {
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        x.iter()
            .map(|row| {
                if row.len() != self.n_features {
                    return Err(InferustError::InvalidInput(format!(
                        "expected {} features, got {}",
                        self.n_features,
                        row.len()
                    )));
                }
                let preds: Vec<f64> = self
                    .trees
                    .iter()
                    .map(|t| predict_one(&t.root, row))
                    .collect();
                if self.classifier {
                    let votes = preds.iter().filter(|&&p| p >= 0.5).count();
                    Ok(if votes * 2 >= preds.len() { 1.0 } else { 0.0 })
                } else {
                    Ok(preds.iter().sum::<f64>() / preds.len() as f64)
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct RandomForest {
    n_trees: usize,
    max_depth: usize,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    seed: u64,
    classifier: bool,
}

impl RandomForest {
    pub fn regressor(n_trees: usize) -> Self {
        Self {
            n_trees: n_trees.max(1),
            max_depth: 10,
            min_samples_leaf: 1,
            max_features: None,
            seed: 42,
            classifier: false,
        }
    }

    pub fn classifier(n_trees: usize) -> Self {
        let mut s = Self::regressor(n_trees);
        s.classifier = true;
        s
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = min_samples_leaf.max(1);
        self
    }

    pub fn max_features(mut self, max_features: usize) -> Self {
        self.max_features = Some(max_features.max(1));
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<RandomForestResult> {
        let k = validate_inputs(x, y)?;
        if self.classifier && y.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(InferustError::InvalidInput(
                "RandomForest classifier requires a binary (0/1) response".into(),
            ));
        }
        let n = y.len();
        let default_max_features = if self.classifier {
            (k as f64).sqrt().ceil() as usize
        } else {
            (k as f64 / 3.0).ceil() as usize
        };
        let max_features = self.max_features.unwrap_or(default_max_features.max(1));
        let criterion = if self.classifier {
            Criterion::Gini
        } else {
            Criterion::Variance
        };

        let mut trees = Vec::with_capacity(self.n_trees);
        let mut importances = vec![0.0; k];
        let mut global_rng = SplitMix64::new(self.seed);

        for _ in 0..self.n_trees {
            let bootstrap: Vec<usize> = (0..n).map(|_| global_rng.next_usize(n)).collect();
            let tree_seed = global_rng.next_u64();
            let builder = TreeBuilder {
                max_depth: self.max_depth,
                min_samples_split: 2,
                min_samples_leaf: self.min_samples_leaf,
                criterion,
                max_features: Some(max_features),
                rng: Some(std::cell::RefCell::new(SplitMix64::new(tree_seed))),
            };
            let root = builder.build(x, y, &bootstrap, 0);
            let mut tree_importance = vec![0.0; k];
            feature_importance_into(&root, n, &mut tree_importance, 1.0);
            for (acc, v) in importances.iter_mut().zip(tree_importance.iter()) {
                *acc += v / self.n_trees as f64;
            }
            trees.push(DecisionTreeResult {
                root,
                n_features: k,
                feature_importances: vec![],
            });
        }

        let total: f64 = importances.iter().sum();
        if total > 1e-15 {
            importances.iter_mut().for_each(|v| *v /= total);
        }

        Ok(RandomForestResult {
            trees,
            n_features: k,
            classifier: self.classifier,
            feature_importances: importances,
        })
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

// ── Gradient boosted trees ──────────────────────────────────────────────

/// One boosting stage: a regression tree fit to pseudo-residuals, plus
/// (for the classifier) a per-leaf Newton correction keyed by the tree's
/// raw (mean-residual) leaf output, following Friedman's gradient
/// boosting algorithm.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct BoostStage {
    tree: DecisionTreeResult,
    leaf_corrections: std::collections::HashMap<u64, f64>,
}

impl BoostStage {
    fn contribution(&self, raw_leaf_value: f64) -> f64 {
        match self.leaf_corrections.get(&raw_leaf_value.to_bits()) {
            Some(&c) => c,
            None => raw_leaf_value,
        }
    }
}

/// Fitted gradient boosting model, produced by [`GradientBoostingRegressor`]
/// or [`GradientBoostingClassifier`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GradientBoostingResult {
    init_value: f64,
    stages: Vec<BoostStage>,
    learning_rate: f64,
    n_features: usize,
    is_classifier: bool,
    pub feature_importances: Vec<f64>,
}

impl GradientBoostingResult {
    fn raw_score(&self, row: &[f64]) -> f64 {
        let mut f = self.init_value;
        for stage in &self.stages {
            let raw_leaf = predict_one(&stage.tree.root, row);
            f += self.learning_rate * stage.contribution(raw_leaf);
        }
        f
    }

    fn check_row(&self, row: &[f64]) -> Result<()> {
        if row.len() != self.n_features {
            return Err(InferustError::InvalidInput(format!(
                "expected {} features, got {}",
                self.n_features,
                row.len()
            )));
        }
        Ok(())
    }

    /// Predicted response. For a regressor this is the fitted value; for a
    /// classifier this is the predicted class label (threshold 0.5 on
    /// `predict_proba`).
    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        x.iter()
            .map(|row| {
                self.check_row(row)?;
                let f = self.raw_score(row);
                if self.is_classifier {
                    let p = 1.0 / (1.0 + (-f).exp());
                    Ok(if p >= 0.5 { 1.0 } else { 0.0 })
                } else {
                    Ok(f)
                }
            })
            .collect()
    }

    /// `P(y = 1)` for each row. Classifier only.
    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        if !self.is_classifier {
            return Err(InferustError::InvalidInput(
                "predict_proba is only defined for GradientBoostingClassifier".into(),
            ));
        }
        x.iter()
            .map(|row| {
                self.check_row(row)?;
                let f = self.raw_score(row);
                Ok(1.0 / (1.0 + (-f).exp()))
            })
            .collect()
    }
}

fn gb_validate_inputs(x: &[Vec<f64>], y: &[f64], n_estimators: usize) -> Result<usize> {
    let k = validate_inputs(x, y)?;
    if n_estimators == 0 {
        return Err(InferustError::InvalidInput(
            "n_estimators must be at least 1".into(),
        ));
    }
    Ok(k)
}

#[allow(clippy::too_many_arguments)]
fn gb_fit_stages(
    x: &[Vec<f64>],
    pseudo_residual_fn: impl Fn(&[f64]) -> Vec<f64>,
    hessian_fn: Option<impl Fn(&[f64]) -> Vec<f64>>,
    init_value: f64,
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_leaf: usize,
    n: usize,
    k: usize,
) -> (f64, Vec<BoostStage>, Vec<f64>) {
    let mut f = vec![init_value; n];
    let mut stages = Vec::with_capacity(n_estimators);
    let mut importances = vec![0.0; k];

    for _ in 0..n_estimators {
        let residual = pseudo_residual_fn(&f);
        let builder = TreeBuilder {
            max_depth,
            min_samples_split: 2,
            min_samples_leaf,
            criterion: Criterion::Variance,
            max_features: None,
            rng: None,
        };
        let indices: Vec<usize> = (0..n).collect();
        let root = builder.build(x, &residual, &indices, 0);

        let mut tree_importance = vec![0.0; k];
        feature_importance_into(&root, n, &mut tree_importance, 1.0);
        for (acc, v) in importances.iter_mut().zip(tree_importance.iter()) {
            *acc += v;
        }

        let raw_leaf_values: Vec<f64> = x.iter().map(|row| predict_one(&root, row)).collect();
        let mut leaf_corrections = std::collections::HashMap::new();
        if let Some(ref h_fn) = hessian_fn {
            let hessian = h_fn(&f);
            let mut sums: std::collections::HashMap<u64, (f64, f64)> =
                std::collections::HashMap::new();
            for i in 0..n {
                let key = raw_leaf_values[i].to_bits();
                let entry = sums.entry(key).or_insert((0.0, 0.0));
                entry.0 += residual[i];
                entry.1 += hessian[i];
            }
            for (key, (num, denom)) in sums {
                let correction = if denom.abs() > 1e-12 {
                    num / denom
                } else {
                    0.0
                };
                leaf_corrections.insert(key, correction);
            }
        }

        let tree = DecisionTreeResult {
            root,
            n_features: k,
            feature_importances: vec![],
        };
        let stage = BoostStage {
            tree,
            leaf_corrections,
        };

        for i in 0..n {
            f[i] += learning_rate * stage.contribution(raw_leaf_values[i]);
        }
        stages.push(stage);
    }

    let total: f64 = importances.iter().sum();
    if total > 1e-15 {
        importances.iter_mut().for_each(|v| *v /= total);
    }
    (init_value, stages, importances)
}

/// Gradient-boosted regression trees with squared-error loss, matching
/// `sklearn.ensemble.GradientBoostingRegressor(loss="squared_error")` in
/// spirit (Friedman's gradient boosting algorithm; a plain
/// variance-reduction tree criterion is used for each stage rather than
/// sklearn's `friedman_mse`, so stage-by-stage splits can differ on data
/// where the two criteria disagree, even though both converge to a
/// boosted additive model of regression trees).
#[derive(Debug, Clone)]
pub struct GradientBoostingRegressor {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_leaf: usize,
}

impl Default for GradientBoostingRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientBoostingRegressor {
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
            min_samples_leaf: 1,
        }
    }

    pub fn n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = n_estimators.max(1);
        self
    }

    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = min_samples_leaf.max(1);
        self
    }

    /// Fits the model. With squared-error loss the Newton leaf correction
    /// is the identity (the mean residual already is the optimal leaf
    /// value), so no `hessian_fn` is needed.
    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<GradientBoostingResult> {
        let k = gb_validate_inputs(x, y, self.n_estimators)?;
        let n = y.len();
        let init_value = y.iter().sum::<f64>() / n as f64;

        let y_owned = y.to_vec();
        let pseudo_residual_fn = |f: &[f64]| -> Vec<f64> {
            y_owned
                .iter()
                .zip(f.iter())
                .map(|(yi, fi)| yi - fi)
                .collect()
        };

        let (init_value, stages, importances) = gb_fit_stages(
            x,
            pseudo_residual_fn,
            None::<fn(&[f64]) -> Vec<f64>>,
            init_value,
            self.n_estimators,
            self.learning_rate,
            self.max_depth,
            self.min_samples_leaf,
            n,
            k,
        );

        Ok(GradientBoostingResult {
            init_value,
            stages,
            learning_rate: self.learning_rate,
            n_features: k,
            is_classifier: false,
            feature_importances: importances,
        })
    }
}

/// Gradient-boosted classification trees with binary log-loss (deviance),
/// matching `sklearn.ensemble.GradientBoostingClassifier(loss="log_loss")`
/// in spirit (see [`GradientBoostingRegressor`] for the caveat on tree
/// split criteria).
#[derive(Debug, Clone)]
pub struct GradientBoostingClassifier {
    n_estimators: usize,
    learning_rate: f64,
    max_depth: usize,
    min_samples_leaf: usize,
}

impl Default for GradientBoostingClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientBoostingClassifier {
    pub fn new() -> Self {
        Self {
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 3,
            min_samples_leaf: 1,
        }
    }

    pub fn n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = n_estimators.max(1);
        self
    }

    pub fn learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn min_samples_leaf(mut self, min_samples_leaf: usize) -> Self {
        self.min_samples_leaf = min_samples_leaf.max(1);
        self
    }

    pub fn fit(&self, x: &[Vec<f64>], y: &[f64]) -> Result<GradientBoostingResult> {
        let k = gb_validate_inputs(x, y, self.n_estimators)?;
        if y.iter().any(|&v| v != 0.0 && v != 1.0) {
            return Err(InferustError::InvalidInput(
                "GradientBoostingClassifier requires a binary (0/1) response".into(),
            ));
        }
        let n = y.len();
        let n_pos = y.iter().filter(|&&v| v == 1.0).count();
        let p0 = (n_pos as f64 / n as f64).clamp(1e-12, 1.0 - 1e-12);
        let init_value = (p0 / (1.0 - p0)).ln();

        let y_owned = y.to_vec();
        let pseudo_residual_fn = |f: &[f64]| -> Vec<f64> {
            y_owned
                .iter()
                .zip(f.iter())
                .map(|(yi, fi)| {
                    let p = 1.0 / (1.0 + (-fi).exp());
                    yi - p
                })
                .collect()
        };
        let hessian_fn = |f: &[f64]| -> Vec<f64> {
            f.iter()
                .map(|fi| {
                    let p = 1.0 / (1.0 + (-fi).exp());
                    p * (1.0 - p)
                })
                .collect()
        };

        let (init_value, stages, importances) = gb_fit_stages(
            x,
            pseudo_residual_fn,
            Some(hessian_fn),
            init_value,
            self.n_estimators,
            self.learning_rate,
            self.max_depth,
            self.min_samples_leaf,
            n,
            k,
        );

        Ok(GradientBoostingResult {
            init_value,
            stages,
            learning_rate: self.learning_rate,
            n_features: k,
            is_classifier: true,
            feature_importances: importances,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regression_tree_fits_step_function() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 5.0 }).collect();
        let tree = DecisionTreeRegressor::new()
            .max_depth(3)
            .fit(&x, &y)
            .unwrap();
        let preds = tree.predict(&x).unwrap();
        for (p, actual) in preds.iter().zip(y.iter()) {
            assert!((p - actual).abs() < 1e-9);
        }
        assert!(tree.feature_importances[0] > 0.0);
    }

    #[test]
    fn classification_tree_separates_linearly_separable_classes() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect();
        let tree = DecisionTreeClassifier::new().fit(&x, &y).unwrap();
        let preds = tree.predict(&x).unwrap();
        assert_eq!(preds, y);
    }

    #[test]
    fn classifier_rejects_non_binary_response() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0]];
        let y = vec![0.0, 1.0, 2.0];
        assert!(DecisionTreeClassifier::new().fit(&x, &y).is_err());
    }

    #[test]
    fn random_forest_regressor_beats_single_tree_on_noisy_data() {
        let mut rng = SplitMix64::new(7);
        let n = 200;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![(rng.next_u64() % 1000) as f64 / 100.0])
            .collect();
        let noise = |r: &mut SplitMix64| (r.next_u64() % 1000) as f64 / 1000.0 - 0.5;
        let y: Vec<f64> = x.iter().map(|row| 2.0 * row[0] + noise(&mut rng)).collect();

        let forest = RandomForest::regressor(30)
            .max_depth(6)
            .with_seed(99)
            .fit(&x, &y)
            .unwrap();
        let preds = forest.predict(&x).unwrap();
        let mse: f64 = preds
            .iter()
            .zip(y.iter())
            .map(|(p, a)| (p - a).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(mse.is_finite() && mse < 2.0);
        assert_eq!(forest.feature_importances.len(), 1);
    }

    #[test]
    fn random_forest_classifier_matches_known_split() {
        let x: Vec<Vec<f64>> = (0..30).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..30).map(|i| if i < 15 { 0.0 } else { 1.0 }).collect();
        let forest = RandomForest::classifier(20)
            .max_depth(4)
            .with_seed(3)
            .fit(&x, &y)
            .unwrap();
        let preds = forest.predict(&x).unwrap();
        let accuracy = preds
            .iter()
            .zip(y.iter())
            .filter(|(p, a)| (*p - *a).abs() < 1e-9)
            .count() as f64
            / y.len() as f64;
        assert!(accuracy > 0.9);
    }

    #[test]
    fn gradient_boosting_regressor_matches_sklearn_reference() {
        let x: Vec<Vec<f64>> = (0..30).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..30)
            .map(|i| {
                if i < 10 {
                    1.0
                } else if i < 20 {
                    5.0
                } else {
                    9.0
                }
            })
            .collect();
        let gbr = GradientBoostingRegressor::new()
            .n_estimators(50)
            .learning_rate(0.1)
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let preds = gbr.predict(&x).unwrap();
        assert!((preds[0] - 1.020_615_100_829_280_5).abs() < 1e-9);
        assert!((preds[10] - 5.0).abs() < 1e-9);
        assert!((preds[20] - 8.979_384_899_170_72).abs() < 1e-9);
    }

    #[test]
    fn gradient_boosting_classifier_matches_sklearn_reference() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect();
        let gbc = GradientBoostingClassifier::new()
            .n_estimators(50)
            .learning_rate(0.1)
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let proba = gbc.predict_proba(&x).unwrap();
        assert!((proba[0] - 0.003_251_039_643_295_365).abs() < 1e-9);
        assert!((proba[10] - 0.996_748_960_356_704_7).abs() < 1e-9);
        let preds = gbc.predict(&x).unwrap();
        assert_eq!(preds, y);
    }

    #[test]
    fn gradient_boosting_n_estimators_clamps_to_at_least_one() {
        let x = vec![vec![0.0], vec![1.0]];
        let y = vec![0.0, 1.0];
        let result = GradientBoostingRegressor::new().n_estimators(0).fit(&x, &y);
        assert!(result.is_ok());
    }

    #[test]
    fn gradient_boosting_classifier_rejects_non_binary_response() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0]];
        let y = vec![0.0, 1.0, 2.0];
        let result = GradientBoostingClassifier::new().fit(&x, &y);
        assert!(result.is_err());
    }

    #[test]
    fn gradient_boosting_rejects_dimension_mismatch() {
        let x = vec![vec![0.0, 1.0], vec![1.0, 2.0]];
        let y = vec![0.0];
        let result = GradientBoostingRegressor::new().fit(&x, &y);
        assert!(result.is_err());
    }

    #[test]
    fn gradient_boosting_reduces_training_error_with_more_estimators() {
        let mut rng = SplitMix64::new(11);
        let n = 60;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![(rng.next_u64() % 1000) as f64 / 100.0])
            .collect();
        let y: Vec<f64> = x.iter().map(|row| row[0].sin() * 3.0 + 5.0).collect();

        let mse = |preds: &[f64]| -> f64 {
            preds
                .iter()
                .zip(y.iter())
                .map(|(p, a)| (p - a).powi(2))
                .sum::<f64>()
                / n as f64
        };

        let gbr_few = GradientBoostingRegressor::new()
            .n_estimators(3)
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let gbr_many = GradientBoostingRegressor::new()
            .n_estimators(100)
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let mse_few = mse(&gbr_few.predict(&x).unwrap());
        let mse_many = mse(&gbr_many.predict(&x).unwrap());
        assert!(mse_many < mse_few);
        assert!(gbr_many.feature_importances.iter().sum::<f64>() > 0.99);
    }

    #[test]
    fn gradient_boosting_predict_proba_rejects_on_regressor() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let gbr = GradientBoostingRegressor::new()
            .n_estimators(5)
            .fit(&x, &y)
            .unwrap();
        assert!(gbr.predict_proba(&x).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn decision_tree_result_round_trips_through_json() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 5.0 }).collect();
        let tree = DecisionTreeRegressor::new()
            .max_depth(3)
            .fit(&x, &y)
            .unwrap();
        let json = serde_json::to_string(&tree).unwrap();
        let restored: DecisionTreeResult = serde_json::from_str(&json).unwrap();
        assert_eq!(tree.predict(&x).unwrap(), restored.predict(&x).unwrap());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn gradient_boosting_result_round_trips_through_json() {
        let x: Vec<Vec<f64>> = (0..30).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..30)
            .map(|i| {
                if i < 10 {
                    1.0
                } else if i < 20 {
                    5.0
                } else {
                    9.0
                }
            })
            .collect();
        let gbr = GradientBoostingRegressor::new()
            .n_estimators(20)
            .max_depth(2)
            .fit(&x, &y)
            .unwrap();
        let json = serde_json::to_string(&gbr).unwrap();
        let restored: GradientBoostingResult = serde_json::from_str(&json).unwrap();
        assert_eq!(gbr.predict(&x).unwrap(), restored.predict(&x).unwrap());
    }
}
