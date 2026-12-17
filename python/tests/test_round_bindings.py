"""Smoke tests for the Python bindings added for the 10 Rust-only
estimators/utilities introduced alongside this file (robust norms, AFT
survival regression, PLS, clustering, trees/forests, CV/bootstrap/
permutation utilities, and auto_arima).

Like test_bindings.py, these check shape and finiteness rather than
statistical correctness - the Rust crate's own `cargo test` suite (and its
parity tests against statsmodels/scipy/sklearn) covers that.
"""

import math

import inferust


def _all_finite(values):
    return all(math.isfinite(v) for v in values)


def test_robust_linear_model_tukey_biweight():
    x = [[float(i)] for i in range(30)]
    y = [2.0 * i[0] + 1.0 + (50.0 if i[0] in (25, 26, 27) else 0.0) for i in x]
    result = inferust.RobustLinearModel(norm="tukey_biweight").fit(x, y)
    assert _all_finite(result.fit.coefficients)
    assert abs(result.fit.coefficients[1] - 2.0) < 0.1


def test_robust_linear_model_hampel():
    x = [[float(i)] for i in range(30)]
    y = [2.0 * i[0] + 1.0 + (50.0 if i[0] in (25, 26, 27) else 0.0) for i in x]
    result = inferust.RobustLinearModel(norm="hampel").fit(x, y)
    assert _all_finite(result.fit.coefficients)
    assert abs(result.fit.coefficients[1] - 2.0) < 0.1


def test_robust_linear_model_invalid_norm_rejected():
    try:
        inferust.RobustLinearModel(norm="not_a_norm")
        assert False, "expected an error"
    except ValueError:
        pass


def test_aft_weibull():
    times = [float(i + 1) ** 1.1 for i in range(1, 61)]
    events = [1 if i % 3 else 0 for i in range(60)]
    x = [[float(i % 5)] for i in range(60)]
    result = inferust.AftRegression("weibull").fit(times, events, x)
    assert result.distribution == "weibull"
    assert _all_finite(result.coefficients)
    assert len(result.predict_median_time(x[:3])) == 3


def test_aft_exponential_has_no_log_scale_std_error():
    times = [float(i + 1) ** 1.1 for i in range(1, 61)]
    events = [1 if i % 3 else 0 for i in range(60)]
    x = [[float(i % 5)] for i in range(60)]
    result = inferust.AftRegression("exponential").fit(times, events, x)
    assert result.log_scale_std_error is None
    assert result.scale == 1.0


def test_pls_regression():
    x = [[float(i), float(i * 2) + 0.1 * ((-1) ** i)] for i in range(40)]
    y = [3.0 * row[0] - row[1] for row in x]
    result = inferust.PlsRegression(n_components=1).fit(x, y)
    assert result.n_components == 1
    preds = result.predict(x[:3])
    assert _all_finite(preds)


def test_kmeans_separates_two_clusters():
    x = [
        [0.0, 0.0],
        [0.1, 0.1],
        [0.0, 0.2],
        [10.0, 10.0],
        [10.1, 9.9],
        [9.9, 10.1],
    ]
    result = inferust.KMeans(k=2, seed=0).fit(x)
    assert result.labels[0] == result.labels[1] == result.labels[2]
    assert result.labels[3] == result.labels[4] == result.labels[5]
    assert result.labels[0] != result.labels[3]
    assert result.predict([[0.05, 0.05]])[0] == result.labels[0]


def test_agglomerative_clustering_ward():
    x = [
        [0.0, 0.0],
        [0.1, 0.1],
        [0.0, 0.2],
        [10.0, 10.0],
        [10.1, 9.9],
        [9.9, 10.1],
    ]
    result = inferust.AgglomerativeClustering(linkage="ward").fit(x)
    labels = result.labels(2)
    assert len(labels) == 6
    assert len(set(labels)) == 2
    assert len(result.merges) == 5


def test_decision_tree_regressor():
    x = [[float(i)] for i in range(20)]
    y = [0.0 if i < 10 else 1.0 for i in range(20)]
    result = inferust.DecisionTreeRegressor(max_depth=3).fit(x, y)
    preds = result.predict([[2.0], [15.0]])
    assert preds[0] < 0.5 < preds[1]
    assert len(result.feature_importances) == 1


def test_decision_tree_classifier():
    x = [[float(i)] for i in range(20)]
    y = [0.0 if i < 10 else 1.0 for i in range(20)]
    result = inferust.DecisionTreeClassifier(max_depth=3).fit(x, y)
    preds = result.predict([[2.0], [15.0]])
    assert preds == [0.0, 1.0]


def test_random_forest_classifier():
    x = [[float(i)] for i in range(20)]
    y = [0.0 if i < 10 else 1.0 for i in range(20)]
    result = inferust.RandomForest(n_trees=20, classifier=True, seed=1).fit(x, y)
    preds = result.predict([[2.0], [15.0]])
    assert preds == [0.0, 1.0]


def test_k_fold_split_covers_all_indices():
    folds = inferust.k_fold_split(20, k=4, shuffle=True, seed=0)
    assert len(folds) == 4
    seen = set()
    for _, test_idx in folds:
        seen.update(test_idx)
    assert seen == set(range(20))


def test_train_test_split_sizes():
    train_idx, test_idx = inferust.train_test_split(20, test_fraction=0.25, shuffle=True, seed=0)
    assert len(train_idx) + len(test_idx) == 20
    assert len(set(train_idx) & set(test_idx)) == 0


def test_bootstrap_statistic_interval_mean():
    data = [float(i) for i in range(50)]
    result = inferust.bootstrap_statistic_interval(
        data, lambda s: sum(s) / len(s), resamples=500, seed=0
    )
    assert result.lower <= result.estimate <= result.upper


def test_permutation_test_detects_shift():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [10.0, 11.0, 12.0, 13.0, 14.0]
    stat, p_value = inferust.permutation_test(
        a, b, lambda x, y: sum(x) / len(x) - sum(y) / len(y), n_permutations=500, seed=0
    )
    assert stat < 0
    assert p_value < 0.05


def test_glmm_negative_binomial_fixed_alpha():
    x = [[0.0], [1.0], [2.0], [0.0], [1.0], [2.0]]
    y = [3.0, 5.0, 8.0, 4.0, 6.0, 9.0]
    groups = [0, 0, 0, 1, 1, 1]
    result = inferust.GlmmNegativeBinomial(alpha=0.3).fit_random_intercept(x, y, groups)
    assert result.dispersion == 0.3
    assert _all_finite(result.coefficients)


def test_glmm_negative_binomial_estimates_alpha():
    x = [[float(i % 5)] for i in range(60)]
    y = [float(2 + (i % 5) + (i % 7)) for i in range(60)]
    groups = [i // 20 for i in range(60)]
    result = inferust.GlmmNegativeBinomial().fit_random_intercept(x, y, groups)
    assert result.dispersion > 0.0 and math.isfinite(result.dispersion)


def test_auto_arima_selects_a_finite_order():
    y = [math.sin(i / 5.0) + 0.1 * i for i in range(60)]
    result = inferust.auto_arima(y, max_p=3, max_d=1, max_q=3)
    p, d, q = result.best_order
    assert p <= 3 and d <= 1 and q <= 3
    assert math.isfinite(result.best_fit.aic)
    assert len(result.candidates) > 0
