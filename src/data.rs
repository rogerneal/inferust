use std::collections::BTreeMap;

use crate::discrete::{
    MultinomialLogit, MultinomialLogitResult, NegativeBinomial, NegativeBinomialResult,
    OrderedLogit, OrderedLogitResult, Probit, ProbitResult, ZeroInflatedPoisson,
    ZeroInflatedPoissonResult,
};
use crate::error::{InferustError, Result};
use crate::glm::{
    Gamma, GammaResult, InverseGaussian, InverseGaussianResult, Logistic, LogisticResult, Poisson,
    PoissonResult,
};
use crate::glm_family::{Glm, GlmFamily, GlmResult};
use crate::mixed::{MixedLinearModel, MixedLinearResult};
use crate::panel::{PanelOls, PanelReResult};
use crate::post_estimation::{ModelResult, Prediction};
use crate::regression::{Ols, OlsResult, QuantileRegression, QuantileRegressionResult, Wls};
use crate::robust::{RobustLinearModel, RobustLinearResult};

/// A parsed formula term — what appears between `+` / `-` signs in the RHS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulaTerm {
    /// Plain numeric predictor, e.g. `hours`.
    Numeric(String),
    /// Inline categorical expansion, e.g. `C(group)` — one-hot encodes the column.
    Categorical(String),
    /// Two-way interaction, e.g. `x1:x2` — adds x1 * x2 as a column.
    Interaction(String, String),
    /// Numeric transform, e.g. `log(income)`.
    Transform(String, String),
    /// Poisson/GLM offset term, e.g. `offset(exposure)` — added to linear predictor as-is.
    Offset(String),
}

/// Parsed formula of the form `y ~ terms`.
///
/// Supported syntax:
/// - `y ~ x1 + x2`                  — main effects with intercept
/// - `y ~ x1 + x2 - 1`              — suppress intercept (`- 1` or `+ 0`)
/// - `y ~ C(group) + x`             — inline one-hot encoding for `group`
/// - `y ~ x1:x2`                    — interaction term (x1 × x2 column added)
/// - `y ~ x1 * x2`                  — main effects + interaction (expands to `x1 + x2 + x1:x2`)
/// - `y ~ log(x) + sqrt(z)`         — simple numeric transforms
/// - `y ~ x + offset(exposure)`     — exposure offset for Poisson/GLM models
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Formula {
    /// Response variable name.
    pub response: String,
    /// Ordered list of RHS terms after expansion.
    pub terms: Vec<FormulaTerm>,
    /// Whether an intercept should be included (default `true`; set `false` by `- 1` or `+ 0`).
    pub intercept: bool,
}

impl Formula {
    /// Parse a formula string.
    ///
    /// # Examples
    /// ```rust
    /// use inferust::data::Formula;
    ///
    /// let f = Formula::parse("y ~ x1 + C(group) + x1:x2 - 1").unwrap();
    /// assert!(!f.intercept);
    /// ```
    pub fn parse(input: &str) -> Result<Self> {
        let (lhs, rhs) = input
            .split_once('~')
            .ok_or_else(|| InferustError::InvalidInput("formula must contain `~`".into()))?;

        let response = lhs.trim();
        if response.is_empty() {
            return Err(InferustError::InvalidInput(
                "formula response cannot be empty".into(),
            ));
        }

        let mut intercept = true;
        let mut terms: Vec<FormulaTerm> = Vec::new();

        // Tokenise the RHS by splitting on `+` first, then handling `-` as subtraction
        // We split by `+` but also watch for tokens that start with `-`
        for raw_token in rhs.split('+') {
            // Each chunk may itself contain `- 1` or `- 0` at the end
            // Split by `-` to find suppressed intercept tokens
            let sub_parts: Vec<&str> = raw_token.split('-').collect();
            for (idx, part) in sub_parts.iter().enumerate() {
                let tok = part.trim();
                if tok.is_empty() {
                    continue;
                }
                if idx > 0 {
                    // This was after a `-`
                    if tok == "1" || tok == "0" {
                        intercept = false;
                        continue;
                    }
                    // Negative term is unusual in standard formulas — skip with error
                    return Err(InferustError::InvalidInput(
                        format!("unsupported negative term `{tok}` — only `- 1` / `- 0` is supported to drop the intercept"),
                    ));
                }
                // Positive token
                if tok == "0" {
                    intercept = false;
                    continue;
                }
                if tok == "1" {
                    // Explicit `+ 1` keeps intercept; just ignore
                    continue;
                }
                // offset(col)
                if let Some(inner) = strip_fn_call(tok, "offset") {
                    terms.push(FormulaTerm::Offset(inner.to_string()));
                    continue;
                }
                // C(col)
                if let Some(inner) = strip_fn_call(tok, "C") {
                    terms.push(FormulaTerm::Categorical(inner.to_string()));
                    continue;
                }
                if let Some((func, inner)) = parse_transform(tok) {
                    terms.push(FormulaTerm::Transform(func.to_string(), inner.to_string()));
                    continue;
                }
                // x1 * x2  →  x1 + x2 + x1:x2
                if let Some((a, b)) = tok.split_once('*') {
                    let a = a.trim().to_string();
                    let b = b.trim().to_string();
                    if a.is_empty() || b.is_empty() {
                        return Err(InferustError::InvalidInput(format!(
                            "invalid interaction term `{tok}`"
                        )));
                    }
                    terms.push(FormulaTerm::Numeric(a.clone()));
                    terms.push(FormulaTerm::Numeric(b.clone()));
                    terms.push(FormulaTerm::Interaction(a, b));
                    continue;
                }
                // x1:x2
                if let Some((a, b)) = tok.split_once(':') {
                    let a = a.trim().to_string();
                    let b = b.trim().to_string();
                    if a.is_empty() || b.is_empty() {
                        return Err(InferustError::InvalidInput(format!(
                            "invalid interaction term `{tok}`"
                        )));
                    }
                    terms.push(FormulaTerm::Interaction(a, b));
                    continue;
                }
                // Plain numeric
                terms.push(FormulaTerm::Numeric(tok.to_string()));
            }
        }

        // Deduplicate while preserving order
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        terms.retain(|t| {
            let key = format!("{t:?}");
            seen.insert(key)
        });

        if terms.is_empty() && intercept {
            return Err(InferustError::InvalidInput(
                "formula must contain at least one predictor term".into(),
            ));
        }

        Ok(Self {
            response: response.to_string(),
            terms,
            intercept,
        })
    }

    /// Convenience: predictor column names (numeric + interaction, not offsets).
    pub fn predictor_names(&self) -> Vec<String> {
        self.terms
            .iter()
            .filter_map(|t| match t {
                FormulaTerm::Numeric(n) => Some(n.clone()),
                FormulaTerm::Categorical(n) => Some(format!("C({n})")),
                FormulaTerm::Interaction(a, b) => Some(format!("{a}:{b}")),
                FormulaTerm::Transform(func, n) => Some(format!("{func}({n})")),
                FormulaTerm::Offset(_) => None,
            })
            .collect()
    }
}

/// Strip `func(inner)` → `inner` if the token matches `func(...)`.
fn strip_fn_call<'a>(tok: &'a str, func: &str) -> Option<&'a str> {
    let tok = tok.trim();
    if let Some(rest) = tok.strip_prefix(func) {
        let rest = rest.trim_start();
        if rest.starts_with('(') && rest.ends_with(')') {
            return Some(rest[1..rest.len() - 1].trim());
        }
        None
    } else {
        None
    }
}

fn parse_transform(tok: &str) -> Option<(&'static str, &str)> {
    for func in ["log", "sqrt", "exp"] {
        if let Some(inner) = strip_fn_call(tok, func) {
            return Some((func, inner));
        }
    }
    None
}

/// First-class alias for formula design output. Estimators still take `&x, &y`.
pub type Design = DesignMatrices;

/// Built design matrices from a formula and a [`DataFrame`].
#[derive(Debug, Clone)]
pub struct DesignMatrices {
    /// Predictor matrix (n_obs × n_predictors), no intercept column.
    pub x: Vec<Vec<f64>>,
    /// Response vector.
    pub y: Vec<f64>,
    /// Human-readable names for each column in `x`.
    pub predictor_names: Vec<String>,
    /// Whether the fitted model should include an intercept (from `Formula::intercept`).
    pub intercept: bool,
    /// Offset vector for GLM models (from `offset(...)` terms); `None` if not present.
    pub offset: Option<Vec<f64>>,
}

impl DesignMatrices {
    /// Parse `formula` against `frame`.
    pub fn from_formula(frame: &DataFrame, formula: &str) -> Result<Self> {
        frame.design_matrices(formula)
    }
}

/// The predictor encoding learned from a formula fit.
///
/// A schema retains categorical levels and column order, so new data is always
/// transformed exactly as the training data was. Use it for out-of-sample
/// prediction instead of rebuilding a formula design from the new frame.
#[derive(Debug, Clone)]
pub struct FormulaSchema {
    formula: Formula,
    categorical_levels: BTreeMap<String, CategoricalLevels>,
    predictor_names: Vec<String>,
}

#[derive(Debug, Clone)]
enum CategoricalLevels {
    Numeric(Vec<f64>),
    Labels(Vec<String>),
}

/// A model result paired with the formula schema that produced its design.
#[derive(Debug, Clone)]
pub struct FormulaFit<R> {
    pub result: R,
    pub schema: FormulaSchema,
}

impl<R: ModelResult> FormulaFit<R> {
    /// Predict from a frame containing only predictor columns.
    pub fn predict(&self, frame: &DataFrame) -> Result<Prediction> {
        let design = self.schema.predictors(frame)?;
        self.result.predict(&design.x)
    }

    /// Predict with a Wald interval from predictor-only data.
    pub fn predict_interval(&self, frame: &DataFrame, alpha: f64) -> Result<Prediction> {
        let design = self.schema.predictors(frame)?;
        self.result.predict_interval(&design.x, alpha)
    }
}

impl FormulaSchema {
    /// Original parsed formula, including its response name.
    pub fn formula(&self) -> &Formula {
        &self.formula
    }

    /// Names of the encoded predictor columns, excluding any intercept.
    pub fn predictor_names(&self) -> &[String] {
        &self.predictor_names
    }

    /// Transform a predictor-only frame using the levels learned during fitting.
    pub fn predictors(&self, frame: &DataFrame) -> Result<DesignMatrices> {
        let nrows = frame.nrows();
        if nrows == 0 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        let mut x = vec![Vec::new(); nrows];
        let mut predictor_names = Vec::new();
        let mut offset = None;
        for term in &self.formula.terms {
            match term {
                FormulaTerm::Numeric(col) => {
                    let values = frame.column(col)?;
                    predictor_names.push(col.clone());
                    for (row, value) in values.iter().enumerate() {
                        x[row].push(*value);
                    }
                }
                FormulaTerm::Categorical(col) => {
                    let levels = self.categorical_levels.get(col).ok_or_else(|| {
                        InferustError::InvalidInput(format!("missing fitted levels for `{col}`"))
                    })?;
                    match levels {
                        CategoricalLevels::Numeric(levels) => {
                            let values = frame.column(col)?;
                            for &value in values {
                                if !levels
                                    .iter()
                                    .any(|level| (value - level).abs() < f64::EPSILON)
                                {
                                    return Err(InferustError::InvalidInput(format!(
                                        "unseen category {value} in `{col}`"
                                    )));
                                }
                            }
                            for &level in levels.iter().skip(usize::from(self.formula.intercept)) {
                                predictor_names.push(format!("{col}[T.{level}]"));
                                for row in 0..nrows {
                                    x[row].push(f64::from(
                                        (values[row] - level).abs() < f64::EPSILON,
                                    ));
                                }
                            }
                        }
                        CategoricalLevels::Labels(levels) => {
                            let values = frame.categorical_column(col)?;
                            for value in values {
                                if !levels.contains(value) {
                                    return Err(InferustError::InvalidInput(format!(
                                        "unseen category `{value}` in `{col}`"
                                    )));
                                }
                            }
                            for level in levels.iter().skip(usize::from(self.formula.intercept)) {
                                predictor_names.push(format!("{col}[T.{level}]"));
                                for row in 0..nrows {
                                    x[row].push(f64::from(values[row] == *level));
                                }
                            }
                        }
                    }
                }
                FormulaTerm::Interaction(a, b) => {
                    let left = frame.column(a)?;
                    let right = frame.column(b)?;
                    predictor_names.push(format!("{a}:{b}"));
                    for row in 0..nrows {
                        x[row].push(left[row] * right[row]);
                    }
                }
                FormulaTerm::Transform(func, col) => {
                    let values = frame.transformed_column(func, col)?;
                    predictor_names.push(format!("{func}({col})"));
                    for (row, value) in values.iter().enumerate() {
                        x[row].push(*value);
                    }
                }
                FormulaTerm::Offset(col) => offset = Some(frame.column(col)?.to_vec()),
            }
        }
        if predictor_names != self.predictor_names {
            return Err(InferustError::InvalidInput(
                "prediction design does not match the fitted formula schema".into(),
            ));
        }
        Ok(DesignMatrices {
            x,
            y: Vec::new(),
            predictor_names,
            intercept: self.formula.intercept,
            offset,
        })
    }
}

/// Minimal named-column data frame for formula-based fitting.
#[derive(Debug, Clone, Default)]
pub struct DataFrame {
    columns: BTreeMap<String, Vec<f64>>,
    categorical_columns: BTreeMap<String, Vec<String>>,
    nrows: Option<usize>,
}

impl DataFrame {
    /// Create an empty frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a numeric column. All columns must have the same length.
    pub fn with_column(mut self, name: impl Into<String>, values: Vec<f64>) -> Result<Self> {
        self.add_column(name, values)?;
        Ok(self)
    }

    /// Add a string/categorical column. All columns must have the same length.
    ///
    /// Use `C(name)` in a formula to one-hot encode the labels with treatment
    /// coding. The lexicographically smallest level is used as the reference.
    ///
    /// This keeps `inferust` dependency-light while making it easy to pass
    /// labels collected from a Polars/String/Categorical column.
    pub fn with_categorical_column<S: Into<String>>(
        mut self,
        name: impl Into<String>,
        values: Vec<S>,
    ) -> Result<Self> {
        self.add_categorical_column(name, values)?;
        Ok(self)
    }

    /// Add a numeric column in-place. All columns must have the same length.
    pub fn add_column(&mut self, name: impl Into<String>, values: Vec<f64>) -> Result<()> {
        let name = name.into();
        self.validate_column(&name, values.len())?;
        if self.categorical_columns.contains_key(&name) {
            return Err(InferustError::InvalidInput(format!(
                "column `{name}` already exists as categorical"
            )));
        }
        self.columns.insert(name, values);
        Ok(())
    }

    /// Add a string/categorical column in-place. All columns must have the same length.
    pub fn add_categorical_column<S: Into<String>>(
        &mut self,
        name: impl Into<String>,
        values: Vec<S>,
    ) -> Result<()> {
        let name = name.into();
        self.validate_column(&name, values.len())?;
        if self.columns.contains_key(&name) {
            return Err(InferustError::InvalidInput(format!(
                "column `{name}` already exists as numeric"
            )));
        }
        let values = values.into_iter().map(Into::into).collect();
        self.categorical_columns.insert(name, values);
        Ok(())
    }

    fn validate_column(&mut self, name: &str, len: usize) -> Result<()> {
        if name.trim().is_empty() {
            return Err(InferustError::InvalidInput(
                "column name cannot be empty".into(),
            ));
        }
        if len == 0 {
            return Err(InferustError::InsufficientData { needed: 1, got: 0 });
        }
        if let Some(nrows) = self.nrows {
            if len != nrows {
                return Err(InferustError::DimensionMismatch {
                    x_rows: len,
                    y_len: nrows,
                });
            }
        } else {
            self.nrows = Some(len);
        }
        Ok(())
    }

    /// Number of rows in the frame.
    pub fn nrows(&self) -> usize {
        self.nrows.unwrap_or(0)
    }

    /// Borrow a column by name.
    pub fn column(&self, name: &str) -> Result<&[f64]> {
        if let Some(column) = self.columns.get(name) {
            return Ok(column.as_slice());
        }
        if self.categorical_columns.contains_key(name) {
            return Err(InferustError::InvalidInput(format!(
                "column `{name}` is categorical; use C({name}) in a formula"
            )));
        }
        Err(InferustError::InvalidInput(format!(
            "unknown column `{name}`"
        )))
    }

    /// Borrow a categorical column by name.
    pub fn categorical_column(&self, name: &str) -> Result<&[String]> {
        if let Some(column) = self.categorical_columns.get(name) {
            return Ok(column.as_slice());
        }
        if self.columns.contains_key(name) {
            return Err(InferustError::InvalidInput(format!(
                "column `{name}` is numeric"
            )));
        }
        Err(InferustError::InvalidInput(format!(
            "unknown column `{name}`"
        )))
    }

    /// Build design matrices from a formula string.
    ///
    /// Supports all [`Formula`] syntax: `- 1`, `C(var)`, `x1:x2`, `x1*x2`, `offset(var)`.
    pub fn design_matrices(&self, formula: &str) -> Result<DesignMatrices> {
        self.design_matrices_with_categorical(formula, &[])
    }

    /// Learn a reusable predictor schema from this frame and formula.
    pub fn formula_schema(&self, formula: &str) -> Result<FormulaSchema> {
        let parsed = Formula::parse(formula)?;
        // Build the training design first so schema column names are guaranteed
        // to match the model-fitting path.
        let design = self.design_matrices(formula)?;
        let mut categorical_levels = BTreeMap::new();
        for term in &parsed.terms {
            if let FormulaTerm::Categorical(column) = term {
                if let Some(values) = self.columns.get(column) {
                    let mut levels = values.clone();
                    levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    levels.dedup_by(|a, b| (*a - *b).abs() < f64::EPSILON);
                    categorical_levels.insert(column.clone(), CategoricalLevels::Numeric(levels));
                } else if let Some(values) = self.categorical_columns.get(column) {
                    let mut levels = values.clone();
                    levels.sort();
                    levels.dedup();
                    categorical_levels.insert(column.clone(), CategoricalLevels::Labels(levels));
                } else {
                    return Err(InferustError::InvalidInput(format!(
                        "unknown column `{column}`"
                    )));
                }
            }
        }
        Ok(FormulaSchema {
            formula: parsed,
            categorical_levels,
            predictor_names: design.predictor_names,
        })
    }

    /// Build design matrices, treating columns in `categorical` as one-hot encoded
    /// in addition to any `C(...)` terms in the formula.
    ///
    /// The smallest sorted category level is used as the reference (dropped) level.
    pub fn design_matrices_with_categorical(
        &self,
        formula: &str,
        extra_categorical: &[&str],
    ) -> Result<DesignMatrices> {
        let f = Formula::parse(formula)?;
        let y = self.column(&f.response)?.to_vec();
        let nrows = self.nrows();
        let mut x: Vec<Vec<f64>> = vec![Vec::new(); nrows];
        let mut predictor_names: Vec<String> = Vec::new();
        let mut offset_col: Option<Vec<f64>> = None;

        for term in &f.terms {
            match term {
                FormulaTerm::Numeric(col) => {
                    let is_cat = extra_categorical.contains(&col.as_str());
                    if is_cat {
                        self.expand_categorical(
                            col,
                            nrows,
                            f.intercept,
                            &mut x,
                            &mut predictor_names,
                        )?;
                    } else {
                        let col_data = self.column(col)?;
                        predictor_names.push(col.clone());
                        for row in 0..nrows {
                            x[row].push(col_data[row]);
                        }
                    }
                }
                FormulaTerm::Categorical(col) => {
                    self.expand_categorical(col, nrows, f.intercept, &mut x, &mut predictor_names)?;
                }
                FormulaTerm::Interaction(a, b) => {
                    let col_a = self.column(a)?;
                    let col_b = self.column(b)?;
                    predictor_names.push(format!("{a}:{b}"));
                    for row in 0..nrows {
                        x[row].push(col_a[row] * col_b[row]);
                    }
                }
                FormulaTerm::Transform(func, col) => {
                    let values = self.transformed_column(func, col)?;
                    predictor_names.push(format!("{func}({col})"));
                    for row in 0..nrows {
                        x[row].push(values[row]);
                    }
                }
                FormulaTerm::Offset(col) => {
                    offset_col = Some(self.column(col)?.to_vec());
                }
            }
        }

        Ok(DesignMatrices {
            x,
            y,
            predictor_names,
            intercept: f.intercept,
            offset: offset_col,
        })
    }

    /// One-hot expand a categorical column (reference = smallest sorted level).
    fn expand_categorical(
        &self,
        col: &str,
        nrows: usize,
        drop_reference: bool,
        x: &mut [Vec<f64>],
        names: &mut Vec<String>,
    ) -> Result<()> {
        if let Some(data) = self.columns.get(col) {
            let mut levels = data.clone();
            levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            levels.dedup_by(|a, b| (*a - *b).abs() < f64::EPSILON);
            for &level in levels.iter().skip(usize::from(drop_reference)) {
                names.push(format!("{col}[T.{level}]"));
                for row in 0..nrows {
                    x[row].push(f64::from((data[row] - level).abs() < f64::EPSILON));
                }
            }
            return Ok(());
        }

        if let Some(data) = self.categorical_columns.get(col) {
            let mut levels = data.clone();
            levels.sort();
            levels.dedup();
            for level in levels.iter().skip(usize::from(drop_reference)) {
                names.push(format!("{col}[T.{level}]"));
                for row in 0..nrows {
                    x[row].push(f64::from(data[row] == *level));
                }
            }
            return Ok(());
        }

        Err(InferustError::InvalidInput(format!(
            "unknown column `{col}`"
        )))
    }

    fn transformed_column(&self, func: &str, col: &str) -> Result<Vec<f64>> {
        let values = self.column(col)?;
        values
            .iter()
            .map(|value| match func {
                "log" => {
                    if *value <= 0.0 {
                        Err(InferustError::InvalidInput(format!(
                            "log({col}) requires positive values"
                        )))
                    } else {
                        Ok(value.ln())
                    }
                }
                "sqrt" => {
                    if *value < 0.0 {
                        Err(InferustError::InvalidInput(format!(
                            "sqrt({col}) requires non-negative values"
                        )))
                    } else {
                        Ok(value.sqrt())
                    }
                }
                "exp" => Ok(value.exp()),
                other => Err(InferustError::InvalidInput(format!(
                    "unsupported transform `{other}`"
                ))),
            })
            .collect()
    }

    /// Drop rows containing `NaN` in any numeric column.
    ///
    /// Categorical columns are filtered to the same retained rows.
    pub fn drop_missing(&self) -> Result<Self> {
        let nrows = self.nrows();
        let keep = (0..nrows)
            .filter(|row| self.columns.values().all(|col| !col[*row].is_nan()))
            .collect::<Vec<_>>();
        let mut out = DataFrame::new();
        for (name, values) in &self.columns {
            out.add_column(name.clone(), keep.iter().map(|&i| values[i]).collect())?;
        }
        for (name, values) in &self.categorical_columns {
            out.add_categorical_column(
                name.clone(),
                keep.iter().map(|&i| values[i].clone()).collect::<Vec<_>>(),
            )?;
        }
        Ok(out)
    }

    /// Fit OLS from a formula.
    ///
    /// Supports all formula syntax including `- 1`, `C()`, `:`, `*`.
    ///
    /// # Example
    /// ```rust,no_run
    /// # use inferust::data::DataFrame;
    /// # let df = DataFrame::new();
    /// // No intercept
    /// let r = df.ols("y ~ x1 + x2 - 1");
    /// // Interaction
    /// let r = df.ols("y ~ x1 * x2");
    /// // Inline categorical
    /// let r = df.ols("y ~ C(group) + x1");
    /// ```
    pub fn ols(&self, formula: &str) -> Result<OlsResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = Ols::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit OLS and retain the formula schema for safe predictor-only
    /// out-of-sample prediction.
    pub fn fit_ols(&self, formula: &str) -> Result<FormulaFit<OlsResult>> {
        let schema = self.formula_schema(formula)?;
        let d = self.design_matrices(formula)?;
        let mut builder = Ols::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        Ok(FormulaFit {
            result: builder.fit(&d.x, &d.y)?,
            schema,
        })
    }

    /// Fit binary logistic regression and retain the formula schema for safe
    /// predictor-only out-of-sample prediction (e.g. a new row with a
    /// categorical level seen during fitting).
    pub fn fit_logistic(&self, formula: &str) -> Result<FormulaFit<LogisticResult>> {
        let schema = self.formula_schema(formula)?;
        let d = self.design_matrices(formula)?;
        let mut builder = Logistic::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        Ok(FormulaFit {
            result: builder.fit(&d.x, &d.y)?,
            schema,
        })
    }

    /// Fit a generic GLM from a formula and family, retaining the formula
    /// schema for safe predictor-only out-of-sample prediction.
    pub fn fit_glm(&self, formula: &str, family: GlmFamily) -> Result<FormulaFit<GlmResult>> {
        let schema = self.formula_schema(formula)?;
        let d = self.design_matrices(formula)?;
        let mut builder = Glm::new(family).with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        Ok(FormulaFit {
            result: builder.fit(&d.x, &d.y)?,
            schema,
        })
    }

    /// Fit binary probit regression and retain the formula schema for safe
    /// predictor-only out-of-sample prediction.
    pub fn fit_probit(&self, formula: &str) -> Result<FormulaFit<ProbitResult>> {
        let schema = self.formula_schema(formula)?;
        let d = self.design_matrices(formula)?;
        let result = Probit::new()
            .with_feature_names(d.predictor_names)
            .max_iter(200)
            .tolerance(1e-10)
            .fit(&d.x, &d.y)?;
        Ok(FormulaFit { result, schema })
    }

    /// Fit NB2 negative binomial regression and retain the formula schema
    /// for safe predictor-only out-of-sample prediction.
    pub fn fit_negative_binomial(
        &self,
        formula: &str,
    ) -> Result<FormulaFit<NegativeBinomialResult>> {
        let schema = self.formula_schema(formula)?;
        let d = self.design_matrices(formula)?;
        let result = NegativeBinomial::new()
            .with_feature_names(d.predictor_names)
            .max_iter(200)
            .fit(&d.x, &d.y)?;
        Ok(FormulaFit { result, schema })
    }

    /// Fit OLS with explicit extra categorical columns (in addition to `C()` in the formula).
    pub fn ols_with_categorical(&self, formula: &str, categorical: &[&str]) -> Result<OlsResult> {
        let d = self.design_matrices_with_categorical(formula, categorical)?;
        let mut builder = Ols::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit WLS from a formula and a named weight column.
    pub fn wls(&self, formula: &str, weights: &str) -> Result<OlsResult> {
        let d = self.design_matrices(formula)?;
        let wts = self.column(weights)?;
        let mut builder = Wls::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y, wts)
    }

    /// Fit quantile regression from a formula.
    ///
    /// `quantile = 0.5` gives median regression, comparable to
    /// `statsmodels.formula.api.quantreg("y ~ x", data).fit(q=0.5)`.
    pub fn quantile(&self, formula: &str, quantile: f64) -> Result<QuantileRegressionResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = QuantileRegression::new(quantile).with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit binary logistic regression from a formula.
    pub fn logistic(&self, formula: &str) -> Result<LogisticResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = Logistic::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit Poisson regression from a formula.
    ///
    /// If the formula contains an `offset(col)` term, the column is added to the
    /// linear predictor as a fixed offset (equivalent to statsmodels' `exposure`).
    pub fn poisson(&self, formula: &str) -> Result<PoissonResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = Poisson::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        if let Some(offset) = d.offset {
            builder = builder.with_offset(offset);
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit binary probit regression from a formula.
    pub fn probit(&self, formula: &str) -> Result<ProbitResult> {
        let d = self.design_matrices(formula)?;
        Probit::new()
            .with_feature_names(d.predictor_names)
            .max_iter(200)
            .tolerance(1e-10)
            .fit(&d.x, &d.y)
    }

    /// Fit NB2 negative binomial regression from a formula.
    pub fn negative_binomial(&self, formula: &str) -> Result<NegativeBinomialResult> {
        let d = self.design_matrices(formula)?;
        NegativeBinomial::new()
            .with_feature_names(d.predictor_names)
            .max_iter(200)
            .fit(&d.x, &d.y)
    }

    /// Fit multinomial logit regression from a formula.
    ///
    /// The response column must contain integer class labels (0, 1, 2, …).
    pub fn multinomial(&self, formula: &str) -> Result<MultinomialLogitResult> {
        let d = self.design_matrices(formula)?;
        let y = d.y.into_iter().map(|v| v as usize).collect::<Vec<_>>();
        MultinomialLogit::new()
            .with_feature_names(d.predictor_names)
            .max_iter(400)
            .fit(&d.x, &y)
    }

    /// Fit proportional-odds ordered logit regression from a formula.
    pub fn ordered_logit(&self, formula: &str) -> Result<OrderedLogitResult> {
        let d = self.design_matrices(formula)?;
        let y = d.y.into_iter().map(|v| v as usize).collect::<Vec<_>>();
        OrderedLogit::new()
            .with_feature_names(d.predictor_names)
            .max_iter(400)
            .fit(&d.x, &y)
    }

    /// Fit a zero-inflated Poisson model from a formula.
    ///
    /// Uses the same predictors for the count and inflation components.
    pub fn zip(&self, formula: &str) -> Result<ZeroInflatedPoissonResult> {
        let d = self.design_matrices(formula)?;
        ZeroInflatedPoisson::new()
            .with_feature_names(d.predictor_names.clone())
            .with_inflation_feature_names(d.predictor_names)
            .max_iter(300)
            .fit(&d.x, &d.y, &d.x)
    }

    /// Build design matrices (`Design` is an alias for [`DesignMatrices`]).
    pub fn design(&self, formula: &str) -> Result<Design> {
        self.design_matrices(formula)
    }

    /// Fit Gamma regression from a formula.
    pub fn gamma(&self, formula: &str) -> Result<GammaResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = Gamma::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit inverse-Gaussian regression from a formula.
    pub fn inverse_gaussian(&self, formula: &str) -> Result<InverseGaussianResult> {
        let d = self.design_matrices(formula)?;
        let mut builder = InverseGaussian::new().with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit a generic GLM from a formula and family.
    pub fn glm(&self, formula: &str, family: GlmFamily) -> Result<GlmResult> {
        let d = self.design_matrices(formula)?;
        if family == GlmFamily::Poisson {
            if let Some(offset) = &d.offset {
                let mut builder = Poisson::new()
                    .with_feature_names(d.predictor_names.clone())
                    .with_offset(offset.clone());
                if !d.intercept {
                    builder = builder.no_intercept();
                }
                return builder.fit(&d.x, &d.y).map(GlmResult::Poisson);
            }
        }
        let mut builder = Glm::new(family).with_feature_names(d.predictor_names);
        if !d.intercept {
            builder = builder.no_intercept();
        }
        builder.fit(&d.x, &d.y)
    }

    /// Fit Huber robust linear regression from a formula.
    pub fn robust(&self, formula: &str) -> Result<RobustLinearResult> {
        let d = self.design_matrices(formula)?;
        RobustLinearModel::new()
            .with_feature_names(d.predictor_names)
            .fit(&d.x, &d.y)
    }

    /// Fit entity fixed-effects panel OLS from a formula.
    pub fn panel_fe(&self, formula: &str, entity: &str) -> Result<OlsResult> {
        let d = self.design_matrices(formula)?;
        let entities = self.group_ids(entity)?;
        PanelOls::new()
            .with_feature_names(d.predictor_names)
            .fit_entity_fe(&d.x, &d.y, &entities)
    }

    /// Fit time fixed-effects panel OLS from a formula.
    pub fn panel_time_fe(&self, formula: &str, time: &str) -> Result<OlsResult> {
        let d = self.design_matrices(formula)?;
        let times = self.group_ids(time)?;
        PanelOls::new()
            .with_feature_names(d.predictor_names)
            .fit_time_fe(&d.x, &d.y, &times)
    }

    /// Fit random-effects (Swamy–Arora) panel GLS from a formula.
    pub fn panel_re(&self, formula: &str, entity: &str) -> Result<PanelReResult> {
        let d = self.design_matrices(formula)?;
        let entities = self.group_ids(entity)?;
        PanelOls::new()
            .with_feature_names(d.predictor_names)
            .fit_random_effects(&d.x, &d.y, &entities)
    }

    /// Fit a random-intercept mixed model from a formula.
    pub fn mixed(&self, formula: &str, group: &str) -> Result<MixedLinearResult> {
        let d = self.design_matrices(formula)?;
        let groups = self.group_ids(group)?;
        MixedLinearModel::new()
            .with_feature_names(d.predictor_names)
            .fit_random_intercept(&d.x, &d.y, &groups)
    }

    /// Predict from a fitted result using the same formula (response is ignored).
    pub fn predict<R: ModelResult>(&self, formula: &str, result: &R) -> Result<Prediction> {
        let d = self.design_matrices(formula)?;
        result.predict(&d.x)
    }

    /// Predict with a Wald interval from a fitted result and formula.
    pub fn predict_interval<R: ModelResult>(
        &self,
        formula: &str,
        result: &R,
        alpha: f64,
    ) -> Result<Prediction> {
        let d = self.design_matrices(formula)?;
        result.predict_interval(&d.x, alpha)
    }

    fn group_ids(&self, name: &str) -> Result<Vec<usize>> {
        if let Ok(values) = self.column(name) {
            let all_int = values
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0);
            if all_int {
                return Ok(values.iter().map(|v| *v as usize).collect());
            }
            let mut levels = values.to_vec();
            levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            levels.dedup();
            return Ok(values
                .iter()
                .map(|v| levels.iter().position(|u| u == v).expect("level present"))
                .collect());
        }
        let labels = self.categorical_column(name)?;
        let mut levels = labels.to_vec();
        levels.sort();
        levels.dedup();
        Ok(labels
            .iter()
            .map(|label| {
                levels
                    .iter()
                    .position(|u| u == label)
                    .expect("level present")
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::{DataFrame, Formula, GlmFamily};

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual} differed from expected {expected} by more than {tolerance}"
        );
    }

    fn frame() -> DataFrame {
        DataFrame::new()
            .with_column("x1", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_column("x2", vec![2.0, 1.0, 4.0, 3.0, 5.0, 7.0])
            .unwrap()
            .with_column("y", vec![5.1, 5.9, 10.2, 10.8, 14.9, 19.1])
            .unwrap()
            .with_column("weights", vec![1.0, 0.8, 1.2, 1.5, 0.9, 1.1])
            .unwrap()
    }

    #[test]
    fn parses_basic_formula() {
        use super::FormulaTerm;
        let formula = Formula::parse("y ~ x1 + x2").unwrap();
        assert_eq!(formula.response, "y");
        assert!(formula.intercept);
        assert_eq!(
            formula.terms,
            vec![
                FormulaTerm::Numeric("x1".to_string()),
                FormulaTerm::Numeric("x2".to_string()),
            ]
        );
    }

    #[test]
    fn formula_no_intercept() {
        let f = Formula::parse("y ~ x1 + x2 - 1").unwrap();
        assert!(!f.intercept);
    }

    #[test]
    fn formula_interaction_colon() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ x1:x2").unwrap();
        assert_eq!(
            f.terms,
            vec![FormulaTerm::Interaction("x1".into(), "x2".into())]
        );
    }

    #[test]
    fn formula_star_expands_to_main_plus_interaction() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ x1 * x2").unwrap();
        assert!(f.terms.contains(&FormulaTerm::Numeric("x1".into())));
        assert!(f.terms.contains(&FormulaTerm::Numeric("x2".into())));
        assert!(f
            .terms
            .contains(&FormulaTerm::Interaction("x1".into(), "x2".into())));
    }

    #[test]
    fn formula_c_is_categorical() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ C(group) + x1").unwrap();
        assert!(f.terms.contains(&FormulaTerm::Categorical("group".into())));
    }

    #[test]
    fn fitted_formula_schema_predicts_subset_of_training_categories() {
        let training = DataFrame::new()
            .with_column("y", vec![1.0, 2.0, 11.0, 12.0])
            .unwrap()
            .with_categorical_column("group", vec!["A", "A", "B", "B"])
            .unwrap();
        let fitted = training.fit_ols("y ~ C(group)").unwrap();
        let new_data = DataFrame::new()
            .with_categorical_column("group", vec!["B", "B"])
            .unwrap();

        let prediction = fitted.predict(&new_data).unwrap();
        assert_eq!(prediction.mean, vec![11.5, 11.5]);
    }

    #[test]
    fn fitted_formula_schema_rejects_unseen_category() {
        let training = DataFrame::new()
            .with_column("y", vec![1.0, 2.0, 11.0, 12.0])
            .unwrap()
            .with_categorical_column("group", vec!["A", "A", "B", "B"])
            .unwrap();
        let fitted = training.fit_ols("y ~ C(group)").unwrap();
        let new_data = DataFrame::new()
            .with_categorical_column("group", vec!["C"])
            .unwrap();

        assert!(fitted.predict(&new_data).is_err());
    }

    #[test]
    fn no_intercept_categorical_formula_keeps_all_levels() {
        let training = DataFrame::new()
            .with_column("y", vec![1.0, 2.0, 11.0, 12.0])
            .unwrap()
            .with_categorical_column("group", vec!["A", "A", "B", "B"])
            .unwrap();
        let design = training.design_matrices("y ~ C(group) - 1").unwrap();
        assert_eq!(design.predictor_names, vec!["group[T.A]", "group[T.B]"]);
    }

    #[test]
    fn formula_accepts_macro_stringified_function_spacing() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ x1 + C ( group )").unwrap();
        assert!(f.terms.contains(&FormulaTerm::Categorical("group".into())));
    }

    #[test]
    fn formula_offset() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ x1 + offset(exposure)").unwrap();
        assert!(f.terms.contains(&FormulaTerm::Offset("exposure".into())));
    }

    #[test]
    fn formula_transform() {
        use super::FormulaTerm;
        let f = Formula::parse("y ~ log(x1) + sqrt(x2)").unwrap();
        assert!(f
            .terms
            .contains(&FormulaTerm::Transform("log".into(), "x1".into())));
        assert!(f
            .terms
            .contains(&FormulaTerm::Transform("sqrt".into(), "x2".into())));
    }

    #[test]
    fn builds_design_matrices_from_named_columns() {
        let design = frame().design_matrices("y ~ x1 + x2").unwrap();
        assert_eq!(design.predictor_names, vec!["x1", "x2"]);
        assert_eq!(design.y[0], 5.1);
        assert_eq!(design.x[0], vec![1.0, 2.0]);
        assert_eq!(design.x[5], vec![6.0, 7.0]);
    }

    #[test]
    fn design_matrices_support_transforms() {
        let design = frame().design_matrices("y ~ log(x1) + sqrt(x2)").unwrap();
        assert_eq!(design.predictor_names, vec!["log(x1)", "sqrt(x2)"]);
        assert_close(design.x[0][0], 0.0, 1e-12);
        assert_close(design.x[0][1], 2.0_f64.sqrt(), 1e-12);
    }

    #[test]
    fn drop_missing_removes_nan_numeric_rows() {
        let frame = DataFrame::new()
            .with_column("x", vec![1.0, f64::NAN, 3.0])
            .unwrap()
            .with_column("y", vec![2.0, 4.0, 6.0])
            .unwrap()
            .with_categorical_column("g", vec!["a", "b", "c"])
            .unwrap();
        let cleaned = frame.drop_missing().unwrap();
        assert_eq!(cleaned.nrows(), 2);
        assert_eq!(cleaned.column("x").unwrap(), &[1.0, 3.0]);
        assert_eq!(
            cleaned.categorical_column("g").unwrap(),
            &["a".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn categorical_formula_expands_treatment_dummies() {
        let frame = DataFrame::new()
            .with_column("group", vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
            .unwrap()
            .with_column("x", vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
            .unwrap()
            .with_column("y", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let design = frame
            .design_matrices_with_categorical("y ~ group + x", &["group"])
            .unwrap();
        assert_eq!(
            design.predictor_names,
            vec!["group[T.2]", "group[T.3]", "x"]
        );
        assert_eq!(design.x[2], vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn string_categorical_formula_expands_treatment_dummies() {
        let frame = DataFrame::new()
            .with_categorical_column("group", vec!["a", "a", "b", "b", "c", "c"])
            .unwrap()
            .with_column("x", vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
            .unwrap()
            .with_column("y", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let design = frame.design_matrices("y ~ C(group) + x").unwrap();
        assert_eq!(
            design.predictor_names,
            vec!["group[T.b]", "group[T.c]", "x"]
        );
        assert_eq!(design.x[2], vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn categorical_column_requires_c_formula_term() {
        let frame = DataFrame::new()
            .with_categorical_column("group", vec!["a", "b"])
            .unwrap()
            .with_column("y", vec![1.0, 2.0])
            .unwrap();
        let err = frame.design_matrices("y ~ group").unwrap_err();
        assert!(format!("{err}").contains("use C(group)"));
    }

    #[test]
    fn formula_ols_matches_matrix_ols_reference() {
        let result = frame().ols("y ~ x1 + x2").unwrap();
        assert_close(result.coefficients[0], 1.1666007905138316, 1e-10);
        assert_close(result.coefficients[1], 1.656126482213441, 1e-10);
        assert_close(result.coefficients[2], 1.100988142292489, 1e-10);
        assert_eq!(result.feature_names, vec!["const", "x1", "x2"]);
    }

    #[test]
    fn formula_wls_matches_matrix_wls_reference() {
        let result = frame().wls("y ~ x1 + x2", "weights").unwrap();
        assert_close(result.coefficients[0], 1.0910621653414276, 1e-10);
        assert_close(result.coefficients[1], 1.6265313140792843, 1e-10);
        assert_close(result.coefficients[2], 1.139502728692733, 1e-10);
        assert_eq!(result.feature_names, vec!["const", "x1", "x2"]);
    }

    #[test]
    fn formula_quantile_fits_named_columns() {
        let frame = DataFrame::new()
            .with_column("x", vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap()
            .with_column("y", vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 60.0])
            .unwrap();
        let result = frame.quantile("y ~ x", 0.5).unwrap();
        assert_close(result.coefficients[0], 1.0, 1e-3);
        assert_close(result.coefficients[1], 2.0, 1e-3);
        assert_eq!(result.feature_names, vec!["const", "x"]);
    }

    #[test]
    fn formula_poisson_fits_named_columns() {
        let frame = DataFrame::new()
            .with_column(
                "x1",
                vec![0.2, 0.8, 1.2, 1.9, 2.4, 2.9, 3.4, 3.9, 4.5, 5.0, 5.5, 6.0],
            )
            .unwrap()
            .with_column(
                "x2",
                vec![1.0, 1.4, 1.1, 1.7, 2.2, 2.0, 2.8, 3.1, 3.5, 3.8, 4.0, 4.4],
            )
            .unwrap()
            .with_column(
                "y",
                vec![
                    1.0, 2.0, 1.0, 3.0, 4.0, 3.0, 6.0, 7.0, 8.0, 11.0, 12.0, 15.0,
                ],
            )
            .unwrap();
        let result = frame.poisson("y ~ x1 + x2").unwrap();
        assert_close(result.coefficients[0], -0.2951503394477173, 1e-8);
        assert_eq!(result.feature_names, vec!["const", "x1", "x2"]);
    }

    #[test]
    fn formula_logistic_fits_named_columns() {
        let frame = DataFrame::new()
            .with_column(
                "x1",
                vec![0.2, 1.1, 1.8, 2.4, 3.0, 3.7, 4.1, 4.8, 5.2, 5.9, 2.2, 4.6],
            )
            .unwrap()
            .with_column(
                "x2",
                vec![1.0, 0.9, 1.5, 1.9, 2.5, 2.9, 3.4, 3.8, 4.2, 4.8, 3.6, 1.2],
            )
            .unwrap()
            .with_column(
                "y",
                vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            )
            .unwrap();
        let result = frame.logistic("y ~ x1 + x2").unwrap();
        assert_close(result.coefficients[0], -1.7689272112231273, 1e-8);
        assert_eq!(result.feature_names, vec!["const", "x1", "x2"]);
    }

    #[test]
    fn formula_gamma_and_predict_round_trip() {
        use crate::post_estimation::ModelResult;
        let frame = DataFrame::new()
            .with_column("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_column("y", vec![2.0, 3.2, 4.1, 6.0, 7.5, 9.8])
            .unwrap();
        let fit = frame.gamma("y ~ x").unwrap();
        let pred = frame.predict("y ~ x", &fit).unwrap();
        assert_eq!(pred.mean.len(), 6);
        assert!(
            (pred.mean[0]
                - ModelResult::predict(&fit, &frame.design("y ~ x").unwrap().x)
                    .unwrap()
                    .mean[0])
                .abs()
                < 1e-12
        );
        let iv = frame.predict_interval("y ~ x", &fit, 0.05).unwrap();
        assert!(iv.lower.unwrap()[0] <= iv.mean[0]);
    }

    #[test]
    fn formula_robust_and_glm_dispatch() {
        use crate::glm_family::GlmFamily;
        let result = frame().robust("y ~ x1 + x2").unwrap();
        assert_eq!(result.fit.feature_names, vec!["const", "x1", "x2"]);
        let glm = frame().glm("y ~ x1 + x2", GlmFamily::Gaussian).unwrap();
        assert_eq!(glm.coefficients().len(), 3);
    }

    #[test]
    fn formula_panel_and_mixed() {
        let mut entity = Vec::new();
        let mut x = Vec::new();
        let mut y = Vec::new();
        for e in 1..=4 {
            for t in 0..4 {
                entity.push(e as f64);
                let xi = e as f64 * 0.5 + t as f64;
                x.push(xi);
                y.push(e as f64 + 2.0 * xi + 0.05 * t as f64);
            }
        }
        let frame = DataFrame::new()
            .with_column("entity", entity)
            .unwrap()
            .with_column("x", x)
            .unwrap()
            .with_column("y", y)
            .unwrap();
        let fe = frame.panel_fe("y ~ x", "entity").unwrap();
        assert!(fe.coefficients[0].is_finite());
        let re = frame.panel_re("y ~ x", "entity").unwrap();
        assert!(re.coefficients[1].is_finite());
        let mixed = frame.mixed("y ~ x", "entity").unwrap();
        assert_eq!(mixed.group_count, 4);
    }

    #[test]
    fn fit_ols_predicts_out_of_sample_with_categorical_schema() {
        let train = DataFrame::new()
            .with_column("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap()
            .with_column("y", vec![10.0, 12.0, 23.0, 25.0, 36.0, 38.0])
            .unwrap()
            .with_categorical_column("grp", vec!["a", "a", "b", "b", "c", "c"])
            .unwrap();

        let fit = train.fit_ols("y ~ x + C(grp)").expect("fit_ols failed");
        // A new row whose `grp` level was present at fit time but a
        // different row order than the training categories, proving the
        // schema (not the frame's own column order) drives the encoding.
        let new_rows = DataFrame::new()
            .with_column("x", vec![2.5, 5.5])
            .unwrap()
            .with_categorical_column("grp", vec!["c", "a"])
            .unwrap();
        let pred = fit.predict(&new_rows).expect("predict failed");
        assert_eq!(pred.mean.len(), 2);
        assert!(pred.mean.iter().all(|v| v.is_finite()));

        let interval = fit
            .predict_interval(&new_rows, 0.05)
            .expect("predict_interval failed");
        let lower = interval.lower.expect("lower bound");
        let upper = interval.upper.expect("upper bound");
        for (lo, hi) in lower.iter().zip(upper.iter()) {
            assert!(lo < hi);
        }
    }

    #[test]
    fn fit_logistic_and_fit_glm_predict_out_of_sample() {
        let train = DataFrame::new()
            .with_column("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap()
            .with_column("y", vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
            .unwrap();

        let logit_fit = train.fit_logistic("y ~ x").expect("fit_logistic failed");
        let new_rows = DataFrame::new().with_column("x", vec![1.5, 7.5]).unwrap();
        let pred = logit_fit.predict(&new_rows).expect("predict failed");
        assert_eq!(pred.mean.len(), 2);
        assert!(pred.mean[0] < pred.mean[1]);

        let glm_fit = train
            .fit_glm("y ~ x", GlmFamily::Binomial)
            .expect("fit_glm failed");
        let glm_pred = glm_fit.predict(&new_rows).expect("predict failed");
        assert_eq!(glm_pred.mean.len(), 2);
        assert_close(glm_pred.mean[0], pred.mean[0], 1e-10);
    }

    #[test]
    fn fit_probit_and_fit_negative_binomial_predict_out_of_sample() {
        let binary_train = DataFrame::new()
            .with_column("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap()
            .with_column("y", vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
            .unwrap();
        let probit_fit = binary_train.fit_probit("y ~ x").expect("fit_probit failed");
        let new_rows = DataFrame::new().with_column("x", vec![1.5, 7.5]).unwrap();
        let pred = probit_fit.predict(&new_rows).expect("predict failed");
        assert_eq!(pred.mean.len(), 2);
        assert!(pred.mean[0] < pred.mean[1]);

        let count_train = DataFrame::new()
            .with_column("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
            .unwrap()
            .with_column("y", vec![0.0, 1.0, 1.0, 2.0, 3.0, 2.0, 5.0, 6.0, 7.0, 9.0])
            .unwrap();
        let nb_fit = count_train
            .fit_negative_binomial("y ~ x")
            .expect("fit_negative_binomial failed");
        let new_count_rows = DataFrame::new().with_column("x", vec![1.0, 10.0]).unwrap();
        let nb_pred = nb_fit.predict(&new_count_rows).expect("predict failed");
        assert_eq!(nb_pred.mean.len(), 2);
        assert!(nb_pred.mean[0] < nb_pred.mean[1]);

        // `NegativeBinomialResult` has no covariance-based interval yet
        // (`ModelResult::predict_interval` falls back to mean-only), so this
        // just confirms the schema-driven `predict_interval` entry point
        // still works end-to-end rather than asserting bounds it can't give.
        let interval = nb_fit
            .predict_interval(&new_count_rows, 0.05)
            .expect("predict_interval failed");
        assert_eq!(interval.mean.len(), 2);
        assert!(interval.mean[0] < interval.mean[1]);
    }
}
